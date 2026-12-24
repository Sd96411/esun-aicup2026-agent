"""策略插件。介面：decide(ctx) → 目標權重 dict（占 NAV）／None（零交易）。
mode="lots" 的策略改回傳 {代號: 張數增減}。

這裡的策略是「機制驗證用範例」，不是推薦：
  CapWeight  市值加權前 N 檔（≈ 大盤，用來看 Active Share 會不會撞主動 ETF）
  BetaCore   2330 頂到 SAFE 上限＋K 檔動能集中＋最便宜的 stub 補足檔數
  Laggard    SPEC §5.2 補漲原型：族群龍頭近高點、自己落後、且轉強確認
"""
from __future__ import annotations

import pandas as pd

from rules import LOT, TSMC

STUB_W = 1e-6   # 給 make_orders 的極小權重 → 會被取成 1 張


class Base:
    name = "base"
    rebalance_every = 5          # 第 1 天建倉，之後每 N 天調整一次
    tsmc_w = 0.225
    sat_w = 0.09
    n_hold = 22                  # 目標檔數：留 2 檔緩衝，1 筆不成交也不會跌破 20

    def reset(self):
        self._last = None

    def pick(self, ctx) -> list[str]:
        raise NotImplementedError

    def stubs(self, ctx, exclude: set[str], k: int) -> list[str]:
        """補檔數用：每張價值最低的股票（對組合影響最小）。"""
        pc = ctx.prev_close.reindex(ctx.tradable()).dropna()
        pc = pc[~pc.index.isin(exclude)]
        return list(pc.nsmallest(k).index)

    def decide(self, ctx):
        due = ctx.day_no == 1 or (ctx.day_no - 1) % self.rebalance_every == 0
        return self.target(ctx) if due else self.maintain(ctx)

    def target(self, ctx):
        ok = set(ctx.tradable())
        held = {c for c, x in ctx.shares.items() if x >= LOT}
        # 當日除權息的股票官方公式會算錯 → 引擎會擋；未持有的就先不建倉，換下一檔
        core = [c for c in self.pick(ctx) if c != TSMC and c in ok]
        w = {TSMC: self.tsmc_w} if self.tsmc_w > 0 else {}
        for c in core:
            w[c] = self.sat_w
        need = self.n_hold - len(w)
        for c in self.stubs(ctx, set(w) | (ctx.events_today - held), max(0, need)):
            w[c] = STUB_W
        self._last = w
        return self._defer(ctx, w)

    @staticmethod
    def _defer(ctx, w):
        """當日股數變動（分割／配股／減資）的股票不能建倉（引擎會擋）：先跳過，維持日再補。"""
        held = {c for c, x in ctx.shares.items() if x >= LOT}
        return {c: v for c, v in w.items() if c not in ctx.events_today or c in held}

    def maintain(self, ctx):
        """非調整日：只有漂移逼近 HARD 上限才修（避免註3 第 6 日警告），其餘零交易。"""
        pc = ctx.prev_close
        mv = {c: s * pc[c] for c, s in ctx.shares.items() if s > 0}
        nav = sum(mv.values()) + ctx.cash
        over = any(v / nav > (0.245 if c == TSMC else 0.098) for c, v in mv.items())
        if over or ctx.cash / nav > 0.06:     # 首日壓力現金閒置／除權息日延後的部分，隔天補進去
            return self._defer(ctx, self._last) if self._last else None   # 不重選股，只補足既定目標
        # 審查 #4：換股日委託沒執行（作廢／漏交／事件股被跳過）→ 之後每天自動補做，不會整場卡住
        if self._last:
            ok = set(ctx.tradable()) - set(ctx.events_today)
            held = {c for c, s in ctx.shares.items() if s >= LOT}
            n_bad = not (21 <= len(held) <= 29)
            core_missing = any(w >= 0.05 and c not in held and c in ok for c, w in self._last.items())
            stale = any(c not in self._last and c in ok for c in held)
            if n_bad or core_missing or stale:
                return self._defer(ctx, self._last)
        return None


class CapWeight(Base):
    name = "cap_weight"

    def __init__(self, n=25):   # 25 檔：前後都有緩衝
        self.n_hold = n

    def decide(self, ctx):
        return self.target(ctx) if ctx.day_no == 1 else self.maintain(ctx)

    def target(self, ctx):
        ok = ctx.tradable()
        mv = ctx.hist("mv").iloc[-1].reindex(ok).dropna().nlargest(self.n_hold)
        w = (mv / mv.sum() * 0.97).to_dict()
        for _ in range(20):                       # 封頂後把多出的權重按市值比例分給未封頂者
            cap = {c: 0.225 if c == TSMC else 0.09 for c in w}
            extra = sum(max(0, v - cap[c]) for c, v in w.items())
            w = {c: min(v, cap[c]) for c, v in w.items()}
            free = {c: v for c, v in w.items() if v < cap[c]}
            if extra < 1e-6 or not free:
                break
            s = sum(free.values())
            for c, v in free.items():
                w[c] = v + extra * v / s
        self._last = w
        return self._defer(ctx, w)


class BetaCore(Base):
    name = "beta_core"

    def __init__(self, k=8, lookback=60, skip=5):
        self.k, self.lookback, self.skip = k, lookback, skip

    def pick(self, ctx):
        c = ctx.hist("close", self.lookback + self.skip + 1)[ctx.universe]
        mom = c.iloc[-1 - self.skip] / c.iloc[0] - 1
        return list(mom.drop(TSMC, errors="ignore").dropna().nlargest(self.k).index)


class Laggard(Base):
    """SPEC §5.2 草案的可操作化。參數未調，僅示範介面。"""
    name = "laggard"

    def __init__(self, k=8, high_lb=120, lag_min=0.15, leader_near=0.05):
        self.k, self.high_lb, self.lag_min, self.leader_near = k, high_lb, lag_min, leader_near

    def pick(self, ctx):
        u = ctx.universe
        c = ctx.hist("close", self.high_lb)[u].ffill()
        amt = ctx.hist("amount", 20)[u]
        mv = ctx.hist("mv").iloc[-1].reindex(u)
        dd = c.iloc[-1] / c.max() - 1
        ma20 = c.iloc[-20:].mean()
        ma20_prev = c.iloc[-25:-5].mean()
        confirm = (c.iloc[-1] > ma20) & (ma20 > ma20_prev) & (amt.iloc[-5:].mean() > amt.mean())
        cat = pd.Series({s: ctx.category.get(s, "?") for s in u})
        leader = mv.dropna().groupby(cat).idxmax()      # 整個產業都沒市值 → 該產業無龍頭
        leader_dd = cat.map(lambda g: dd.get(leader.get(g), -1))
        cand = dd[(dd <= -self.lag_min) & confirm & (leader_dd >= -self.leader_near) & (cat.index != leader.reindex(cat).values)]
        picks = list(cand.sort_values().index[: self.k])
        if len(picks) < self.k:                       # 不足用 60 日動能補
            mom = c.iloc[-1] / c.iloc[-60] - 1
            picks += [s for s in mom.dropna().sort_values(ascending=False).index if s not in picks and s != TSMC][: self.k - len(picks)]
        return picks


class RevMom(Base):
    """營收動能：最新已公布月營收 3 個月均 / 12 個月均，取前 k 名（seasonal.py 的 H3）。
    第 1 天建倉，第 11 天（約 11/10 十月營收公布後）再調一次。"""
    name = "rev_mom"
    rebalance_every = 10

    def __init__(self, k=8):
        self.k = k
        self._rev = None

    def pick(self, ctx):
        if self._rev is None:
            from seasonal import load_extra
            self._rev = load_extra()["rev"]
        rev = self._rev.reindex(columns=ctx.universe).loc[:ctx.asof]   # 索引＝公布期限日，<= T−1 已公布
        score = (rev.iloc[-3:].mean() / rev.iloc[-12:].mean()).drop(TSMC, errors="ignore")
        return list(score.dropna().nlargest(self.k).index)


class RevConfirm(Base):
    """正式比賽策略的回測包裝：邏輯全在 src/strategy.py（與每日管線共用同一份程式碼）。"""
    name = "rev_confirm"

    def __init__(self, params=None):
        import strategy as SP
        self.SP = SP
        self.p = params or SP.Params()
        self.tsmc_w = self.p.tsmc_w
        self.n_hold = self.p.n_hold
        self._rev = None
        self.last_ft = self.last_role = None

    def decide(self, ctx):
        held_spo = {c for c, x in ctx.shares.items() if x >= LOT} & ctx.spo_soon
        if ctx.day_no in self.p.rebalance_days or self._last is None or held_spo:
            return self.target(ctx)
        return self.maintain(ctx)

    def target(self, ctx):
        if self._rev is None:
            from seasonal import load_extra
            self._rev = load_extra()["rev"]
        ft = self.SP.factor_table(ctx.universe, ctx._m.close, self._rev, ctx.asof)
        held = {c for c, x in ctx.shares.items() if x >= LOT}
        pc = ctx.prev_close.reindex(ctx.universe).dropna()
        w, role = self.SP.target_weights(ft, set(ctx.tradable()), held, set(ctx.events_today),
                                         list(pc.sort_values().index), self.p, avoid=set(ctx.spo_soon))
        self._last, self.last_ft, self.last_role = w, ft, role
        return self._defer(ctx, w)


class Comp4Live(RevConfirm):
    """comp4 正式版（五項等權：營收 3v12、60 日動能、貼近 252 日高點、core5、單月營收年增）：core5 由 src/factors_live 重算；營收依「實際公布日」可得性（src/revenue.py：
    公開資訊觀測站快照＞TEJ 發布日＞FinLab 申報期限日）。回測、空跑、實盤共用 comp4_ft()。"""
    name = "comp4"
    _panels = None
    _avail = None

    @classmethod
    def comp4_ft(cls, m, universe, asof):
        import factors_live as FL
        import strategy as SPm
        import data as _data
        import revenue
        from seasonal import load_extra
        rev = load_extra()["rev"]
        if cls._panels is None:
            cls._panels = FL.build(m.days, _data.load_core5_raw())
        if cls._avail is None:
            cls._avail = revenue.Availability(revenue.build_long(rev))
        ft = SPm.factor_table(universe, m.close, rev, asof)
        r = cls._avail.rev3v12(list(ft.index), asof)
        ft["rev3v12"] = r.where(r.notna(), ft["rev3v12"])
        ft["rev_pct"] = ft["rev3v12"].rank(pct=True)
        c5 = FL.core5_score(cls._panels, universe, asof)
        t = SPm.comp4_table(ft, m.close, c5, asof)
        # 第五因子：單月營收年增（隊友 10/18 消融；定版重驗：進前 6 機率 13.4%→17.8%，2013–22 與 2023+ 皆勝）
        y = cls._avail.yoy(list(t.index), asof)
        t["yoy"] = y
        t["yoy_pct"] = y.rank(pct=True)
        sc = (4 * t["score"] + t["yoy_pct"].fillna(0.5)) / 5
        t["score"], t["rev3v12"] = sc, sc
        t["rev_pct"] = sc.rank(pct=True)
        return t

    def target(self, ctx):
        t = self.comp4_ft(ctx._m, ctx.universe, ctx.asof)
        held = {c for c, x in ctx.shares.items() if x >= LOT}
        pc = ctx.prev_close.reindex(ctx.universe).dropna()
        w, role = self.SP.target_weights(t, set(ctx.tradable()), held, set(ctx.events_today),
                                         list(pc.sort_values().index), self.p, avoid=set(ctx.spo_soon))
        self._last, self.last_ft, self.last_role = w, t, role
        return self._defer(ctx, w)


ALL = {"cap_weight": CapWeight, "beta_core": BetaCore, "laggard": Laggard, "rev_mom": RevMom,
       "rev_confirm": RevConfirm, "comp4": Comp4Live}
