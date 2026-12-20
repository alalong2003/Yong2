"""Performance metrics shared by the backtester and the live/paper reports. Win rate is never used alone."""
import numpy as np
import pandas as pd

MIN_TRADES = 30


def _streak(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def compute_metrics(df, capital=1000.0, bar_hours=1.0, boot=1000, seed=0):
    """df: closed ENTERED trades + counts of non-entered ones (columns: entered, status, r_net, r_gross, pnl_usd,
    fees_usd, exit_ts, bars_held, tp1_before_sl). Returns a dict; `reliable` is False below MIN_TRADES."""
    n_sig = len(df)
    ent = df[df.entered.astype(bool) & df.r_net.notna()].sort_values("exit_ts") if n_sig else df
    n = len(ent)
    out = {"signals": int(n_sig), "trades": int(n),
           "unfilled": int((df.status == "unfilled").sum()) if n_sig else 0,
           "cancelled": int((df.status == "cancelled").sum()) if n_sig else 0,
           "reliable": bool(n >= MIN_TRADES)}
    if n == 0:
        return out
    r = ent.r_net.to_numpy(float)
    pnl = ent.pnl_usd.fillna(0.0).to_numpy(float)
    w, l = pnl[pnl > 0], pnl[pnl <= 0]
    rw, rl = r[r > 0], r[r <= 0]
    eq = capital + np.cumsum(pnl)
    peak = np.maximum.accumulate(np.r_[capital, eq])
    dd = peak[1:] - eq
    rng = np.random.default_rng(seed)
    bs = np.array([rng.choice(r, n).mean() for _ in range(boot)]) if n >= 10 else np.array([np.nan])
    gross = ent.get("gross_usd", pd.Series(pnl + ent.get("fees_usd", pd.Series(0.0, index=ent.index)).to_numpy(float), index=ent.index)).to_numpy(float)
    out.update({
        "win_rate_pct": round(100 * float((r > 0).mean()), 1),
        "profit_factor": round(float(w.sum() / -l.sum()), 2) if l.sum() < 0 else None,
        "net_pnl_usd": round(float(pnl.sum()), 2), "gross_pnl_usd": round(float(gross.sum()), 2),
        "fees_usd": round(float(ent.get("fees_usd", pd.Series(0.0, index=ent.index)).sum()), 2),
        "max_drawdown_usd": round(float(dd.max()), 2) if len(dd) else 0.0,
        "max_drawdown_pct": round(float((dd / peak[1:]).max() * 100), 2) if len(dd) else 0.0,
        "expectancy_r": round(float(r.mean()), 3), "avg_r": round(float(r.mean()), 3),
        "avg_win_r": round(float(rw.mean()), 3) if len(rw) else 0.0, "avg_loss_r": round(float(rl.mean()), 3) if len(rl) else 0.0,
        "avg_win_usd": round(float(w.mean()), 2) if len(w) else 0.0, "avg_loss_usd": round(float(l.mean()), 2) if len(l) else 0.0,
        "max_consec_wins": _streak(r > 0), "max_consec_losses": _streak(r <= 0),
        "avg_duration_hours": round(float(ent.bars_held.mean() * bar_hours), 1),
        "tp1_before_sl_pct": round(100 * float(ent.tp1_before_sl.astype(float).mean()), 1),
        "expectancy_ci95": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)] if n >= 10 else None,
        "sample_warning": None if n >= MIN_TRADES else f"عينة صغيرة ({n} < {MIN_TRADES}): النتائج غير موثوقة إحصائيًا"})
    return out


def breakdown(df, col, **kw):
    if df is None or len(df) == 0 or col not in df.columns:
        return {}
    return {str(k): compute_metrics(g, **kw) for k, g in df.groupby(col, dropna=False)}
