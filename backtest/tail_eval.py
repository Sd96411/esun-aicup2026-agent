"""晉級機率實驗：學生組前 6 名晉級 → 比的是「進前 ~5% 的機率」，不是期望超額。

變體（comp4 的高變異版本）：台積電 0／10／20／24%、核心檔數讓核心吃滿（或保留補檔）、主題集中（核心優先取同一產業）。
對手場（每個 24 日窗）：
  smart：一組系統化策略（市值加權、beta 核心、營收動能、rev_confirm、comp4 預設、rev_confirm 台積電 0%/24%）實際跑比賽引擎，
         每支被多隊複製，每隊加 N(0, σ) 的實作差異雜訊
  random：windows.random_field 的無技能合規組合
場地 = n_teams 隊（smart 比例 share），算變體名次 ≤ 6 的機率（蒙地卡羅）。σ、share、n_teams 都做敏感度。
窗：2013 起每月 26 日附近 152 窗＋13 個比賽季。結果拆 2013–2022／2023+。
用法：python -X utf8 tail_eval.py [--extra 模組:類別] → results/tail_eval.json、tail_windows.csv、tail_summary.md
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import data
import engine
import strategies as S
from seasonal import N, window_starts
from windows import growth, random_field

B = Path(__file__).resolve().parent
R = B / "results"
sys.path.insert(0, str(B.parent / "src"))
import strategy as SP  # noqa: E402
from orders import SafeParams  # noqa: E402

SPLIT = pd.Timestamp("2023-01-01")
TOP = 6


class Comp4Theme(S.Comp4Live):
    """主題集中：分數前 20 名中平均分數最高的產業，其成員優先排進核心。"""
    name = "comp4_theme"

    def target(self, ctx):
        orig = self.SP.comp4_table

        def themed(ft, close, core5, asof):
            t = orig(ft, close, core5, asof)
            cat = pd.Series({c: ctx._m.category.get(c, "") for c in t.index})
            top = t["score"].nlargest(20)
            best = top.groupby(cat.reindex(top.index)).mean().idxmax()
            boost = (cat == best).astype(float)
            t["rev3v12"] = t["score"] + boost
            t["rev_pct"] = t["rev3v12"].rank(pct=True)
            return t
        self.SP.comp4_table = themed
        try:
            return super().target(ctx)
        finally:
            self.SP.comp4_table = orig


def variants():
    out = {}
    for tw in (0.0, 0.10, 0.20, 0.24):
        k_full = int(round((0.97 - tw) / 0.095))
        for k, tag in ((k_full, "核心吃滿"), (6, "核心6＋補檔")):
            p = dataclasses.replace(SP.Params(), tsmc_w=tw, k=k)
            sp = SafeParams(tsmc_max=max(0.225, tw))
            out[f"台積{tw:.0%}｜{tag}（k={k}）"] = (lambda p=p: S.Comp4Live(p), sp)
        p = dataclasses.replace(SP.Params(), tsmc_w=tw, k=k_full)
        out[f"台積{tw:.0%}｜主題集中（k={k_full}）"] = (lambda p=p: Comp4Theme(p), SafeParams(tsmc_max=max(0.225, tw)))
    return out


class Comp4ScoreW(S.Comp4Live):
    """核心依分數加權：k 檔核心權重由 9.5% 線性遞減到 low，合計縮放到 room。"""
    name = "comp4_scorew"

    def __init__(self, p=None, low=0.05):
        super().__init__(p)
        self.low = low

    def target(self, ctx):
        w = super().target(ctx)
        if w is None or self.last_role is None:
            return w
        tgt = dict(self._last)
        cores = sorted([c for c, r in self.last_role.items() if r == "core"], key=lambda c: -self.last_ft.loc[c, "score"])
        if len(cores) < 2:
            return w
        raw = np.linspace(self.p.core_cap, self.low, len(cores))
        raw *= min(1.0, sum(tgt[c] for c in cores) / raw.sum())
        for c, x in zip(cores, raw):
            tgt[c] = float(min(x, self.p.core_cap))
        self._last = tgt
        return self._defer(ctx, tgt)


def variants_phase1():
    base = SP.Params()
    sp = SafeParams()
    R_ = lambda **kw: dataclasses.replace(base, **kw)
    return {
        "現行（1/11/21 日重算）": (lambda: S.Comp4Live(base), sp),
        "只在第 1 日建倉": (lambda: S.Comp4Live(R_(rebalance_days=(1,))), sp),
        "第 1、11 日": (lambda: S.Comp4Live(R_(rebalance_days=(1, 11))), sp),
        "每 5 日": (lambda: S.Comp4Live(R_(rebalance_days=(1, 6, 11, 16, 21))), sp),
        "分數加權 12 檔": (lambda: Comp4ScoreW(R_(k=12)), sp),
        "單檔上限 9.8%": (lambda: S.Comp4Live(R_(core_cap=0.098)), SafeParams(single_max=0.098)),
    }


def rev_block(rev: pd.DataFrame, uni, asof) -> pd.DataFrame:
    """隊友報告的營收子因子（月頻、索引＝申報期限日，<= asof 即已公布）：股池內百分位。"""
    r = rev.reindex(columns=uni).loc[:asof]
    r3 = r.rolling(3).mean()
    yoy1 = r / r.shift(12) - 1
    s3 = r.rolling(3).sum()
    yoy3 = s3 / s3.shift(12) - 1
    F = {"rev_3v12": r3 / r.rolling(12).mean(), "rev_newhigh": r3 / r.rolling(24).max(),
         "rev_accel": yoy3 - yoy3.shift(3), "rev_surprise": yoy1 - yoy1.rolling(12).mean(),
         "rev_yoy_1m": yoy1, "rev_yoy_3m": yoy3}
    return pd.DataFrame({k: v.iloc[-1] for k, v in F.items()}).replace([np.inf, -np.inf], np.nan).rank(pct=True)


REV_TM = ["rev_3v12", "rev_newhigh", "rev_accel", "rev_surprise", "rev_yoy_1m"]   # 隊友的營收因子定義


def rev_block_tm(uni, asof) -> pd.DataFrame:
    """隊友的營收因子原定義（年增用去年當月營收 rev_ly），股池內百分位。"""
    ex = load_extra_cached()
    r = ex["rev"].reindex(columns=uni).loc[:asof]
    ly = ex["rev_ly"].reindex(columns=uni).loc[:asof]
    s3, s3l = r.rolling(3, min_periods=3).sum(), ly.rolling(3, min_periods=3).sum()
    y1 = r / ly - 1
    y3 = s3 / s3l - 1
    m3 = s3 / 3
    F = {"rev_3v12": m3 / (r.rolling(12, min_periods=12).sum() / 12),
         "rev_newhigh": m3 / m3.shift(1).rolling(24, min_periods=12).max(),
         "rev_accel": y3 - y3.shift(3), "rev_surprise": y1 - y1.shift(1).rolling(12, min_periods=6).mean(),
         "rev_yoy_1m": y1}
    return pd.DataFrame({k: F[k].iloc[-1] for k in REV_TM}).replace([np.inf, -np.inf], np.nan).rank(pct=True)


_EX = None


def load_extra_cached():
    global _EX
    if _EX is None:
        from seasonal import load_extra
        _EX = load_extra()
    return _EX


class Comp4Rev(S.Comp4Live):
    """mode=rev6：只用 6 個營收子因子；mode=swap：comp4 去掉 60 日動能，營收那一格換成 6 子因子合成。"""
    name = "comp4_rev"

    def __init__(self, p=None, mode="rev6"):
        super().__init__(p)
        self.mode = mode

    def target(self, ctx):
        orig, mode, me = self.SP.comp4_table, self.mode, self

        def tbl(ft, close, core5, asof):
            t = orig(ft, close, core5, asof)
            blk = rev_block_tm(list(t.index), asof) if mode.endswith("_tm") else rev_block(me._rev, list(t.index), asof)
            rb = blk.mean(axis=1).rank(pct=True)
            sc = rb if mode.startswith("rev6") else pd.concat([rb, t["near_pct"], t["core5"]], axis=1).mean(axis=1)
            t["score"], t["rev3v12"] = sc, sc
            t["rev_pct"] = sc.rank(pct=True)
            return t
        self.SP.comp4_table = tbl
        try:
            return super().target(ctx)
        finally:
            self.SP.comp4_table = orig


def variants_phase2():
    p = dataclasses.replace(SP.Params(), rebalance_days=(1, 11))
    return {"comp4（1、11 日）": (lambda: S.Comp4Live(p), SafeParams()),
            "營收 6 子因子（1、11 日）": (lambda: Comp4Rev(p, "rev6"), SafeParams()),
            "comp4 去動能＋營收子因子（1、11 日）": (lambda: Comp4Rev(p, "swap"), SafeParams()),
            "comp4 去動能＋營收子因子（1/11/21 日）": (lambda: Comp4Rev(SP.Params(), "swap"), SafeParams())}


def teammate_revmom():
    """隊友首選「營收動能」原樣：5 營收因子等權、台積電 20%＋24 檔各約 3%（總持股 93%）、營收期限後調整（≈第 1、11 日）。"""
    p = dataclasses.replace(SP.Params(), tsmc_w=0.20, k=24, invest=0.93, n_hold=25, rebalance_days=(1, 11))
    return Comp4Rev(p, "rev6_tm")


def variants_phase3():
    p = dataclasses.replace(SP.Params(), rebalance_days=(1, 11))
    return {"comp4（1、11 日）": (lambda: S.Comp4Live(p), SafeParams()),
            "隊友營收動能 原樣（台積 20%＋24 檔）": (teammate_revmom, SafeParams()),
            "隊友營收動能分數＋我們結構（台積 0%＋10 核心）": (lambda: Comp4Rev(p, "rev6_tm"), SafeParams()),
            "comp4 去動能＋隊友營收因子（台積 0%＋10 核心）": (lambda: Comp4Rev(p, "swap_tm"), SafeParams())}


_TEJ = None


class Comp4TejRev(S.Comp4Live):
    """comp4，但營收 3v12 改用 TEJ「實際發布日」：asof 以前已發布的月份才算（多數公司比申報期限早 3 天，2.8% 晚於期限）。"""
    name = "comp4_tejrev"

    def target(self, ctx):
        global _TEJ
        import tej_rev
        if _TEJ is None:
            _TEJ = tej_rev.panels(tej_rev.load_tej())
        orig = self.SP.factor_table

        def ft_tej(universe, close, rev, asof):
            ft = orig(universe, close, rev, asof)
            r = tej_rev.rev3v12_asof(*_TEJ, list(ft.index), asof)
            ft["rev3v12"] = r.where(r.notna(), ft["rev3v12"])
            ft["rev_pct"] = ft["rev3v12"].rank(pct=True)
            return ft
        self.SP.factor_table = ft_tej
        try:
            return super().target(ctx)
        finally:
            self.SP.factor_table = orig


def variants_phase5():
    p = dataclasses.replace(SP.Params(), rebalance_days=(1, 11))
    return {"comp4（1、11 日，營收用申報期限）": (lambda: S.Comp4Live(p), SafeParams()),
            "comp4（1、11 日，營收用 TEJ 實際發布日）": (lambda: Comp4TejRev(p), SafeParams()),
            "comp4（1/11/21 日，營收用 TEJ 實際發布日）": (lambda: Comp4TejRev(SP.Params()), SafeParams())}


class Comp4Yoy(S.Comp4Live):
    """定版 comp4（1、11 日、營收實際公布日）＋單月營收年增，五項等權。"""
    name = "comp4_yoy"

    @classmethod
    def comp4_ft(cls, m, universe, asof):
        t = super().comp4_ft(m, universe, asof)
        y = cls._avail.yoy(list(t.index), asof).rank(pct=True)
        sc = (4 * t["score"] + y.fillna(0.5)) / 5
        t["yoy_pct"] = y
        t["score"], t["rev3v12"] = sc, sc
        t["rev_pct"] = sc.rank(pct=True)
        return t


def variants_phase6():
    return {"定版 comp4": (lambda: S.Comp4Live(), SafeParams()),
            "定版 comp4＋營收年增": (lambda: Comp4Yoy(), SafeParams())}


class Comp4Four(S.Comp4Live):
    """四因子版（10/18 以前）：不含營收年增。"""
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
        return SPm.comp4_table(ft, m.close, FL.core5_score(cls._panels, universe, asof), asof)


class PredStructure(S.Comp4Live):
    """ML 預測分數（pickle：日期 × 股票）＋我們的定版結構（台積 0%、核心 10 檔、1、11 日）。"""
    _cache = {}

    def __init__(self, path, p=None):
        super().__init__(p)
        if path not in PredStructure._cache:
            x = pd.read_pickle(path)
            if isinstance(x, pd.Series):
                x = x.unstack()
            x.index = pd.to_datetime(x.index)
            x.columns = x.columns.astype(str)
            PredStructure._cache[path] = x.sort_index()
        self.P = PredStructure._cache[path]

    def comp4_ft(self, m, universe, asof):
        t = S.Comp4Live.comp4_ft.__func__(S.Comp4Live, m, universe, asof)
        rows = self.P.loc[:asof]
        if not len(rows):
            return t
        sc = rows.iloc[-1].reindex(t.index).rank(pct=True).fillna(0.0)
        t["score"], t["rev3v12"] = sc, sc
        t["rev_pct"] = sc.rank(pct=True)
        return t


def variants_phase7a():
    V = {}
    for tw in (0.0, 0.10, 0.20):
        for k in (8, 10):
            if tw == 0.20 and k == 10:
                continue                                   # 20%＋10×9.5% 超過 100%
            for rb, lab in (((1,), "只第1日"), ((1, 11), "1、11日"), ((1, 11, 21), "1/11/21日")):
                p = dataclasses.replace(SP.Params(), tsmc_w=tw, k=k, rebalance_days=rb)
                sp = SafeParams(tsmc_max=max(0.225, tw))
                V[f"五因子｜台積{tw:.0%}｜核心{k}｜{lab}"] = (lambda p=p: S.Comp4Live(p), sp)
    V["四因子｜台積0%｜核心10｜1、11日"] = (lambda: Comp4Four(), SafeParams())
    V["rev_confirm｜台積0%｜核心10｜1、11日"] = (lambda: S.RevConfirm(SP.Params()), SafeParams())
    V["隊友營收動能 原樣"] = (teammate_revmom, SafeParams())
    V["隊友營收動能分數＋定版結構"] = (lambda: Comp4Rev(SP.Params(), "rev6_tm"), SafeParams())
    return V


def variants_phase7b():
    from pathlib import Path as _P
    LDp = B.parent / "第二輪論文探索"
    V = {"五因子 comp4（定版）": (lambda: S.Comp4Live(), SafeParams())}
    files = sorted(LDp.glob("*preds*.pkl")) + [R / "limt_preds_embargo.pkl"]
    for f in files:
        name = f.stem.replace("_preds", "")
        if name in ("limt_v23_mixed_gp",):                # 索引格式不同（多層），略過
            continue
        V[f"ML {name}＋定版結構"] = (lambda f=str(f): PredStructure(f), SafeParams())
    return V


class Comp4Cash(S.Comp4Live):
    """現金運用變體。mode：
      low   ：目標投入 99%、現金超過 3% 就補（原 97%／6%）
      dip   ：維護日現金 >3% 時，加碼自上次重算以來「跌最多」的核心（抄底），單檔不超過 9.5%
      chase ：同上但加碼「漲最多」的核心（追漲）
    """
    def __init__(self, mode, p=None):
        super().__init__(p)
        self.mode, self._base_px = mode, None

    def target(self, ctx):
        w = super().target(ctx)
        self._base_px = ctx.prev_close.copy()
        return w

    def maintain(self, ctx):
        if self.mode == "low":
            pc = ctx.prev_close
            mv = {c: s * pc[c] for c, s in ctx.shares.items() if s > 0}
            nav = sum(mv.values()) + ctx.cash
            over = any(v / nav > (0.245 if c == TSMC else 0.098) for c, v in mv.items())
            if over or ctx.cash / nav > 0.03:
                return self._defer(ctx, self._last) if self._last else None
            return None
        base = super().maintain(ctx)
        pc = ctx.prev_close
        mv = {c: s * pc[c] for c, s in ctx.shares.items() if s > 0}
        nav = sum(mv.values()) + ctx.cash
        free = ctx.cash / nav - 0.02
        if free <= 0.01 or not self._last or self._base_px is None:
            return base
        cores = [c for c, r in (self.last_role or {}).items() if r == "core" and c in mv]
        if not cores:
            return base
        chg = pd.Series({c: pc[c] / self._base_px.get(c, pc[c]) - 1 for c in cores})
        pick = list((chg.nsmallest(3) if self.mode == "dip" else chg.nlargest(3)).index)
        w = dict(base or self._last)
        for c in pick:
            room = self.p.core_cap - mv[c] / nav
            add = min(room, free / len(pick))
            if add > 0:
                w[c] = mv[c] / nav + add
        return self._defer(ctx, w)


def variants_phase8():
    V = {"定版（買單壓力 +10%）": (lambda: S.Comp4Live(), SafeParams())}
    for su in (0.07, 0.05, 0.03):
        V[f"買單壓力 +{su:.0%}"] = (lambda: S.Comp4Live(), SafeParams(stress_up=su))
    V["買單壓力 +5%＋閒錢抄底"] = (lambda: Comp4Cash("dip"), SafeParams(stress_up=0.05))
    V["買單壓力 +5%＋閒錢追漲"] = (lambda: Comp4Cash("chase"), SafeParams(stress_up=0.05))
    return V


class Comp4Sweep(S.Comp4Live):
    """閒錢掃入（10/20）：任何一天預估現金 > trig 就把超出 keep 的部分投入。
      next：評分第 N+1 名起、未持有、可交易的股票（單檔 ≤ 9.5%）
      dip ：自上次重算以來跌最多的 3 檔核心攤平（單檔 ≤ 9.5%）
    """
    def __init__(self, mode, trig=0.05, keep=0.02, p=None):
        super().__init__(p)
        self.mode, self.trig, self.keep, self._base_px = mode, trig, keep, None

    def _sweep(self, ctx, w):
        pc = ctx.prev_close
        mv = {c: s * pc[c] for c, s in ctx.shares.items() if s > 0}
        nav = sum(mv.values()) + ctx.cash
        act = {c: v / nav for c, v in mv.items()}
        # 10/20 修正：只看實際持股＋實際現金（目標權重和永遠 97%、且換手帶讓補足目標的小單不成交 → 原版從不觸發）
        cur = dict(act)
        for c, v in (w or {}).items():                # 保留原維護邏輯的減碼（漂移修剪）
            if c in cur and v < cur[c]:
                cur[c] = v
        left = 1 - sum(cur.values())
        if left <= self.trig:
            return w
        free = left - self.keep
        cap = self.p.core_cap
        if self.mode == "next":
            if self.last_ft is None:
                return w
            ok = set(ctx.tradable()) - set(ctx.events_today) - set(ctx.spo_soon)
            cand = [c for c in self.last_ft["score"].dropna().sort_values(ascending=False).index
                    if c != "2330" and c in ok and cur.get(c, 0) == 0 and pd.notna(pc.get(c))]
            for c in cand:
                if free < 0.012:                      # 換手帶 1%：太小的單會被濾掉
                    break
                cur[c] = min(cap, free)
                free -= cur[c]
        else:
            if self._base_px is None:
                return w
            cores = [c for c, r in (self.last_role or {}).items() if r == "core" and cur.get(c, 0) > 0]
            if not cores:
                return w
            chg = pd.Series({c: pc[c] / self._base_px.get(c, pc[c]) - 1 for c in cores})
            for c in chg.nsmallest(3).index:          # 跌最多的先補滿，每筆 ≥1.2%（換手帶）
                base_w = max(cur[c], act.get(c, 0))
                add = min(cap - base_w, free)
                if add >= 0.012:
                    cur[c] = base_w + add
                    free -= add
        return cur

    def target(self, ctx):
        w = super().target(ctx)
        self._base_px = ctx.prev_close.copy()
        return w                                      # 換股日照舊；閒錢隔天（維護日）才掃

    def maintain(self, ctx):
        base = super().maintain(ctx)
        w2 = self._sweep(ctx, base)
        return base if w2 is base else self._defer(ctx, w2)


def variants_phase10():
    sp = SafeParams()
    return {"定版（同日完成）": (lambda: S.Comp4Live(), sp),
            "現金>5% 買第 N+1 名": (lambda: Comp4Sweep("next"), sp),
            "現金>5% 攤平跌最多核心": (lambda: Comp4Sweep("dip"), sp),
            "現金>3% 買第 N+1 名": (lambda: Comp4Sweep("next", trig=0.03, keep=0.01), sp)}


def variants_phase11():
    """對抗審查（10/20）：修正後定版回歸 ＋ #12 第二次換股日延後（等 10 月營收齊）。"""
    import dataclasses
    import strategy as SPm
    base = SPm.Params()
    sp = SafeParams()
    V = {"修正後定版（1、11 日）": (lambda: S.Comp4Live(), sp)}
    for rd in [(1, 12), (1, 13)]:
        V[f"換股日 {rd[0]}、{rd[1]} 日"] = (lambda rd=rd: S.Comp4Live(dataclasses.replace(base, rebalance_days=rd)), sp)
    return V


def variants_phase9():
    return {"定版（價格壓力10%＋最大賣單不成交）": (lambda: S.Comp4Live(), SafeParams()),
            "同日完成：價格壓力10%、不假設賣單失敗": (lambda: S.Comp4Live(), SafeParams(sell_fail_worst=False)),
            "同日完成：價格壓力7%、不假設賣單失敗": (lambda: S.Comp4Live(), SafeParams(sell_fail_worst=False, stress_up=0.07)),
            "同日完成：價格壓力5%、不假設賣單失敗": (lambda: S.Comp4Live(), SafeParams(sell_fail_worst=False, stress_up=0.05))}


def smart_field():
    rc = lambda tw: (lambda: S.RevConfirm(dataclasses.replace(SP.Params(), tsmc_w=tw)))
    return {"cap_weight": (lambda: S.CapWeight(), SafeParams()), "beta_core": (lambda: S.BetaCore(), SafeParams()),
            "rev_mom": (lambda: S.RevMom(), SafeParams()), "laggard": (lambda: S.Laggard(), SafeParams()),
            "rev_confirm": (rc(0.20), SafeParams()), "rev_confirm_t0": (rc(0.0), SafeParams()),
            "rev_confirm_t24": (rc(0.24), SafeParams(tsmc_max=0.24)), "comp4": (lambda: S.Comp4Live(), SafeParams()),
            "teammate_rev_mom": (teammate_revmom, SafeParams())}


def p_top(r: float, smart: np.ndarray, rnd: np.ndarray, rng, n_teams=120, share=0.4, sigma=0.015, sims=400) -> float:
    ns = int(round(n_teams * share))
    hits = 0
    for _ in range(sims):
        f = np.concatenate([rng.choice(smart, ns) + rng.normal(0, sigma, ns), rng.choice(rnd, n_teams - ns)])
        hits += (f > r).sum() < TOP
    return hits / sims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", default="", help="隊友策略 模組:類別（放在 backtest/ 下）")
    ap.add_argument("--since", default="2013-01-01")
    ap.add_argument("--set", default="base", choices=["base", "phase1", "phase2", "phase3", "phase5", "phase6", "phase7a", "phase7b", "phase8", "phase9", "phase10", "phase11"])
    a = ap.parse_args()
    m = data.load()
    d = m.days
    V = {"base": variants, "phase1": variants_phase1, "phase2": variants_phase2, "phase3": variants_phase3, "phase5": variants_phase5, "phase6": variants_phase6, "phase7a": variants_phase7a, "phase7b": variants_phase7b, "phase8": variants_phase8, "phase9": variants_phase9, "phase10": variants_phase10, "phase11": variants_phase11}[a.set]()
    F = smart_field()
    if a.extra:
        sys.path.insert(0, str(B.parent / "第二輪論文探索"))
        mod, cls = a.extra.split(":")
        V[f"隊友 {cls}"] = (lambda: getattr(__import__(mod), cls)(), SafeParams())
        F[f"teammate_{cls}"] = V[f"隊友 {cls}"]
    starts = [(False, i) for i in window_starts(d, False)] + \
             [(True, int(d.searchsorted(pd.Timestamp(f"{y}-10-26")))) for y in range(2013, 2026)]
    starts = [(c, i) for c, i in starts if d[i] >= pd.Timestamp(a.since)]
    rng = np.random.default_rng(0)
    rows = []
    for n_, (comp, s0) in enumerate(starts):
        uni = [x for x in data.pit_universe(m, d[s0]) if x in m.close]
        g = growth(m, uni, s0, s0 + N - 1)
        rnd = random_field(g, rng, 500)
        b = float(growth(m, ["0050"], s0, s0 + N - 1).iloc[0] - 1)
        res = {}
        for k, (mk, sp) in {**F, **V}.items():
            r = engine.run(m, mk(), d[s0], N, universe=uni, check_as=True, sp=sp)
            if r.strategy_errors:                    # 審查 #11：程式錯誤不可偽裝成「買進持有」績效
                raise RuntimeError(f"{k} @ {d[s0].date()}：{r.strategy_errors} 次策略例外 {[l for l in r.log if '例外' in l or 'rror' in l][:2]}")
            res[k] = (r.ret, r.warnings, bool(r.disqualified))
        smart = np.array([res[k][0] for k in F])
        for k in V:
            r, w, dq = res[k]
            row = dict(comp=comp, start=d[s0], v=k, ret=r, ex=r - b, warn=w, dq=dq,
                       pct_rand=float((rnd < r).mean()))
            for nt, sh, sg in [(120, 0.4, 0.015), (80, 0.4, 0.015), (160, 0.4, 0.015), (120, 0.2, 0.015),
                               (120, 0.7, 0.015), (120, 0.4, 0.03)]:
                row[f"p_{nt}_{sh}_{sg}"] = 0.0 if dq else p_top(r, smart, rnd, rng, nt, sh, sg)
            rows.append(row)
        if n_ % 20 == 0:
            print(f"{n_ + 1}/{len(starts)} {d[s0].date()}", flush=True)
    W = pd.DataFrame(rows)
    tag = "" if a.set == "base" else f"_{a.set}"
    W.to_csv(R / f"tail_windows{tag}.csv", index=False, encoding="utf-8-sig")
    pc = [c for c in W if c.startswith("p_")]
    out = {}
    for k, g in W.groupby("v", sort=False):
        mo, cs = g[~g.comp], g[g.comp]
        out[k] = dict(ex=float(mo.ex.mean()), ex_comp=float(cs.ex.mean()), warn_windows=int((g.warn > 0).sum()), dq=int(g.dq.sum()),
                      p_base_all=float(mo["p_120_0.4_0.015"].mean()), p_base_pre=float(mo[mo.start < SPLIT]["p_120_0.4_0.015"].mean()),
                      p_base_post=float(mo[mo.start >= SPLIT]["p_120_0.4_0.015"].mean()), p_base_comp=float(cs["p_120_0.4_0.015"].mean()),
                      sens={c: float(mo[c].mean()) for c in pc}, ex_sd=float(mo.ex.std()))
    (R / f"tail_eval{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    L = ["# 晉級機率實驗（前 6 名／120 隊，smart 40%，σ 1.5%）", "",
         "| 變體 | 月度窗超額 | 超額標準差 | P(前6) 全部 | 2013–22 | 2023+ | 比賽季 | 警告窗 |", "|---|---|---|---|---|---|---|---|"]
    for k, v in sorted(out.items(), key=lambda kv: -kv[1]["p_base_all"]):
        L.append(f"| {k} | {v['ex']:+.2%} | {v['ex_sd']:.2%} | {v['p_base_all']:.1%} | {v['p_base_pre']:.1%} | {v['p_base_post']:.1%} | "
                 f"{v['p_base_comp']:.1%} | {v['warn_windows']} |")
    L += ["", "## 敏感度（月度窗平均 P(前6)）", "", "| 變體 | " + " | ".join(pc) + " |", "|---" * (len(pc) + 1) + "|"]
    for k, v in out.items():
        L.append(f"| {k} | " + " | ".join(f"{v['sens'][c]:.1%}" for c in pc) + " |")
    (R / f"tail_summary{tag}.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
