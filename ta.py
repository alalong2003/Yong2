"""Self-contained technical helpers for V7 (no dependency on the project's indicators.py). All causal."""
import numpy as np
import pandas as pd


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def true_range(df):
    pc = df.close.shift()
    return pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    return true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50.0)


def macd_hist(close, fast=12, slow=26, sig=9):
    m = ema(close, fast) - ema(close, slow)
    return m - ema(m, sig)


def adx(df, n=14):
    up, dn = df.high.diff(), -df.low.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / a.replace(0, np.nan)
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / a.replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean().fillna(0.0)


def pct_rank(series, value=None, window=250):
    """Percentile (0-100) of `value` (default: last) within the trailing window, using ONLY past+current values."""
    s = series.dropna().iloc[-window:]
    if len(s) < 30:
        return None
    v = float(s.iloc[-1] if value is None else value)
    return float((s <= v).mean() * 100)


def slope_atr(series, atr_val, bars=6):
    """Change of `series` over `bars` bars, in ATR units (scale-free trend slope)."""
    if len(series) <= bars or not atr_val or not np.isfinite(atr_val):
        return 0.0
    return float((series.iloc[-1] - series.iloc[-1 - bars]) / atr_val)


def clip1(x):
    return float(max(-1.0, min(1.0, x)))


def resample_ohlcv(df, minutes, now_close_ms=None):
    """Aggregate lower-timeframe closed candles into COMPLETE higher-timeframe candles only.
    df needs t (open time ms). A bucket is emitted only when all its sub-candles are present and closed."""
    step = minutes * 60_000
    base = int(df.t.iloc[1] - df.t.iloc[0]) if len(df) > 1 else step
    need = step // base
    b = (df.t // step) * step
    g = df.assign(b=b).groupby("b", sort=True)
    out = g.agg(t=("b", "first"), open=("open", "first"), high=("high", "max"), low=("low", "min"),
                close=("close", "last"), volume=("volume", "sum"), n=("t", "count"))
    out = out[out.n == need].drop(columns="n")
    if now_close_ms is not None:
        out = out[out.t + step <= now_close_ms]
    return out.reset_index(drop=True)


def stoch_rsi(close, rsi_len=14, stoch_len=14, k=3, d=3):
    r = rsi(close, rsi_len)
    lo, hi = r.rolling(stoch_len).min(), r.rolling(stoch_len).max()
    st = ((r - lo) / (hi - lo).replace(0, np.nan)) * 100
    kk = st.rolling(k).mean()
    return kk, kk.rolling(d).mean()
