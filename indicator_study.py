"""Historical effect of each extended indicator (rule: no indicator enters the default score before this test).
For every indicator: split the SAME simulated trades by the indicator's signal at issue time (supportive > +thr, against < -thr)
and compare expectancy. A positive lift is only a candidate: it must hold on Train AND on the untouched OOS segment, with >= min_n
trades on each side, before `recommend_in_score` turns True. Nothing here changes the default settings."""
import numpy as np
import pandas as pd
from . import indicators_ext as XI
from .metrics import compute_metrics


def _boot_diff(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]


def attach_ext(df, cands):
    """df from Backtester.run (has symbol, signal_ts) + candidates carrying c['ext']."""
    m = {(c["symbol"], c["signal_ms"]): c.get("ext", {}) for c in cands}
    out = df.copy()
    out["ext"] = [m.get((s, t), {}) for s, t in zip(out.symbol, out.signal_ts)]
    return out


def indicator_effect(df, thr=0.2, min_n=30, capital=1000.0):
    rows = {}
    e = df[df.entered & df.r_net.notna()] if len(df) else df
    for k in XI.REGISTRY:
        sig = pd.to_numeric(e.ext.map(lambda d: d.get(k)), errors="coerce") if len(e) else pd.Series(dtype=float)
        ok = sig.notna() if len(e) else sig
        sup, ag = e[ok & (sig > thr)] if len(e) else e, e[ok & (sig < -thr)] if len(e) else e
        row = {"n_support": int(len(sup)), "n_against": int(len(ag)), "n_neutral": int((ok & (sig.abs() <= thr)).sum()) if len(e) else 0,
               "exp_support": None, "exp_against": None, "lift_r": None, "lift_ci95": None}
        if len(sup):
            row["exp_support"] = round(float(sup.r_net.mean()), 3)
        if len(ag):
            row["exp_against"] = round(float(ag.r_net.mean()), 3)
        if len(sup) >= 5 and len(ag) >= 5:
            row["lift_r"] = round(row["exp_support"] - row["exp_against"], 3)
            row["lift_ci95"] = _boot_diff(sup.r_net.to_numpy(float), ag.r_net.to_numpy(float))
        row["reliable"] = len(sup) >= min_n and len(ag) >= min_n
        rows[k] = row
    return rows


def recommend(train_rows, oos_rows):
    """Candidate for in_score only if lift > 0 in BOTH segments with enough trades on both sides. Otherwise stays out."""
    out = {}
    for k in XI.REGISTRY:
        a, b = train_rows.get(k, {}), oos_rows.get(k, {})
        good = (a.get("reliable") and b.get("reliable") and (a.get("lift_r") or -1) > 0 and (b.get("lift_r") or -1) > 0
                and (b.get("lift_ci95") or [-1, 0])[0] > -0.05)
        out[k] = {"recommend_in_score": bool(good),
                  "reason": "ثابت في Train وOOS" if good else "عينة غير كافية أو غير ثابت/غير مفيد: يبقى خارج الـ Score"}
    return out


def indicator_correlation(h1, key="trend_pullback", reversal=False, step=6, start=260, cfg=None):
    """Correlation of indicator SIGNALS along one price history (sampled every `step` bars): shows which indicators carry the same
    information. Pairs with |rho| >= 0.7 should share a cluster (or one of them should stay out of the score)."""
    from .config import load_config
    cfg = cfg or load_config()
    recs = []
    for i in range(start, len(h1), step):
        ext = XI.compute_ext(h1.iloc[:i], key, reversal, cfg)
        recs.append({k: e["signal"] for k, e in ext.items()})
    df = pd.DataFrame(recs).astype(float)
    df = df.loc[:, df.std() > 0]
    c = df.corr()
    pairs = []
    ks = list(c.columns)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            r = c.loc[a, b]
            if np.isfinite(r) and abs(r) >= 0.7:
                pairs.append({"a": a, "b": b, "rho": round(float(r), 2), "same_cluster": XI.REGISTRY[a]["cluster"] == XI.REGISTRY[b]["cluster"]})
    return c, pairs
