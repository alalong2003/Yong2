"""Walk-forward + Train/Validation/OOS evaluation. Selection of a configuration happens ONLY on training/validation
data; the OOS segment is touched once, for reporting. Candidates are generated once (shadow pass); variants are
re-selections of those candidates, so every variant is judged on identical market data."""
import numpy as np
from .backtesting import split_bounds

# variants = post-hoc selections of the same candidate set (name -> kwargs for Backtester.run)
DEFAULT_VARIANTS = {
    "V5_equiv": dict(variant="v5_equiv"),
    "V7_gated": dict(variant="v7_gated"),
    "V7_score70": dict(variant="v5_equiv", min_score=70),
    "V7_score75": dict(variant="v5_equiv", min_score=75),
    "V7_score80": dict(variant="v5_equiv", min_score=80),
    "Confluence_only": dict(variant="v5_equiv", origin="confluence"),
    "V5_plus_Confluence": dict(variant="v5_equiv", origin="all"),
}


def slice_candidates(cands, lo, hi):
    return [c for c in cands if lo <= c["signal_ms"] < hi]


def split_report(bt, cands, start_ms, end_ms, variants=None, train=0.6, val=0.2):
    b = split_bounds(start_ms, end_ms, train, val)
    out = {"bounds": b, "variants": {}}
    for name, kw in (variants or DEFAULT_VARIANTS).items():
        out["variants"][name] = {}
        for seg, (lo, hi) in b.items():
            df, sk = bt.run(slice_candidates(cands, lo, hi), **kw)
            out["variants"][name][seg] = {"metrics": bt.metrics(df), "skipped": sk}
    return out


def walk_forward(bt, cands, start_ms, end_ms, train_days=90, test_days=30, variants=None, min_train_trades=30,
                 select_by="expectancy_r"):
    """Rolling: pick the best variant on [t, t+train) (needs >= min_train_trades AND positive expectancy), then apply it
    unchanged to the next test window. If nothing qualifies in training -> NO trade in that test window (reported)."""
    D = 86_400_000
    variants = variants or DEFAULT_VARIANTS
    folds, t = [], start_ms
    while t + (train_days + test_days) * D <= end_ms:
        tr = (t, t + train_days * D)
        te = (tr[1], tr[1] + test_days * D)
        scores = {}
        for name, kw in variants.items():
            df, _ = bt.run(slice_candidates(cands, *tr), **kw)
            m = bt.metrics(df)
            if m.get("trades", 0) >= min_train_trades and (m.get(select_by) or -9) > 0:
                scores[name] = m[select_by]
        pick = max(scores, key=scores.get) if scores else None
        fold = {"train": tr, "test": te, "selected": pick, "train_scores": scores}
        if pick:
            df, sk = bt.run(slice_candidates(cands, *te), **variants[pick])
            fold["test_metrics"] = bt.metrics(df)
            fold["test_df"] = df
        else:
            fold["test_metrics"] = {"trades": 0, "note": "لا إعداد اجتاز شروط التدريب: لا تداول في هذه النافذة"}
        folds.append(fold)
        t += test_days * D
    import pandas as pd
    dfs = [f["test_df"] for f in folds if "test_df" in f and len(f["test_df"])]
    allt = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    agg = bt.metrics(allt)
    for f in folds:
        f.pop("test_df", None)
    return {"folds": folds, "aggregate_oos": agg, "n_folds": len(folds),
            "folds_with_trades": sum(1 for f in folds if f["test_metrics"].get("trades", 0) > 0),
            "note": "كل نافذة اختبار تستخدم إعدادًا اختير من بيانات سابقة لها فقط."}


def calibration_data(bt, cands, lo, hi, variant="v5_equiv"):
    """(scores, successes) from a NON-training segment, success = TP1 reached before SL (entered trades only)."""
    df, _ = bt.run(slice_candidates(cands, lo, hi), variant=variant)
    if not len(df):
        return np.array([]), np.array([])
    e = df[df.entered & df.tp1_before_sl.notna()]
    return e.v7_score.to_numpy(float), e.tp1_before_sl.astype(bool).to_numpy()
