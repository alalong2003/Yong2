"""Data Quality Validation: signals must never be issued from incomplete or untrustworthy data."""
import numpy as np
import pandas as pd

INTERVAL_MS = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
COLS = ["t", "open", "high", "low", "close", "volume"]


def validate_klines(df, interval, now_ms=None, cfg=None):
    """df = CLOSED candles only (open time `t` in ms). Returns {"ok", "errors", "warnings"}."""
    cfg = cfg or {}
    min_bars, lookback = cfg.get("min_bars", 210), cfg.get("max_gap_lookback", 120)
    stale, max_range = cfg.get("max_staleness_bars", 2), cfg.get("max_range_pct", 50.0)
    errors, warnings = [], []
    if df is None or len(df) == 0:
        return {"ok": False, "errors": ["empty_data"], "warnings": []}
    if any(c not in df.columns for c in COLS):
        return {"ok": False, "errors": ["missing_columns"], "warnings": []}
    step = INTERVAL_MS[interval]
    if len(df) < min_bars:
        errors.append("too_few_bars")
    if df[COLS].isna().any().any():
        errors.append("nan_values")
    t = pd.to_numeric(df.t, errors="coerce")
    if t.isna().any():
        errors.append("bad_timestamps")
        return {"ok": False, "errors": errors, "warnings": warnings}
    t = t.astype("int64")
    if t.duplicated().any():
        errors.append("duplicate_candles")
    if not t.is_monotonic_increasing:
        errors.append("unordered_candles")
    d = t.diff().dropna().iloc[-lookback:]
    if (d > step * 1.5).any():
        errors.append("time_gaps")
    if ((d < step * 0.5) & (d > 0)).any():
        errors.append("irregular_timestamps")
    o, h, l, c, v = (df[x].astype(float) for x in COLS[1:])
    tol = 1e-9
    if (o <= 0).any() or (h <= 0).any() or (l <= 0).any() or (c <= 0).any():
        errors.append("non_positive_prices")
    if ((h < np.maximum(o, c) * (1 - tol)) | (l > np.minimum(o, c) * (1 + tol)) | (h < l)).any():
        errors.append("inconsistent_ohlc")
    if (((h - l) / c.replace(0, np.nan)) * 100 > max_range).iloc[-lookback:].any():
        errors.append("extreme_candle_range")
    if (v < 0).any():
        errors.append("negative_volume")
    if len(v) >= 20 and (v.iloc[-20:] == 0).all():
        errors.append("zero_volume")
    med = float(v.iloc[-61:-1].median()) if len(v) > 61 else 0.0
    if med > 0 and float(v.iloc[-1]) > 50 * med:
        warnings.append("abnormal_volume_spike")
    if now_ms is not None:
        close_of_last = int(t.iloc[-1]) + step
        if now_ms - close_of_last > stale * step:
            errors.append("stale_data")
        if close_of_last - now_ms > step:
            errors.append("clock_mismatch")
    return {"ok": not errors, "errors": errors, "warnings": warnings}
