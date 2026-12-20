"""Bottom-fishing by INDICATOR AGREEMENT (Spot, long-only, recommendations only — no orders).
Seven independent evidence clusters (correlated indicators inside a cluster count as ONE vote), all on CLOSED candles:
 1 oversold      : >=2 of {RSI14<30, StochRSI<0.10, CCI20<-150, Williams%R<-90, MFI14<20} within the last 3 bars
 2 stretch       : close/low beyond the lower Bollinger(20,2) or Keltner(20,2xATR) band, or low >2.5 ATR below EMA20 (last 3 bars)
 3 capitulation  : volume >= 2x SMA20 within the last 3 bars on a down bar (selling climax)
 4 reversal bar  : last bar bullish, closes above the previous close and above its own midpoint (hammer / engulfing / thrust)  [REQUIRED]
 5 momentum turn : RSI rising AND MACD histogram rising (improving), or bullish RSI divergence over 30 bars
 6 money flow    : CMF20 rising and MFI rising (accumulation returning)
 7 structure     : a swing low (pivot k=3) within 1.5 ATR below/at the low, or a liquidity sweep (wick below swing low, close back above)
Signal when agreeing clusters >= min_votes AND the reversal bar is present. Stop: lowest low of last 5 bars - 0.3 ATR.
EVIDENCE: see docs/V7_REPORT.md (the plain RSI+BB+volume version lost on real data in 32/32 configs)."""
import numpy as np
import pandas as pd

DEFAULTS = {"mode": "live", "min_votes": 7, "tps": [1.0, 1.5, 2.0], "cooldown_h": 6, "min_quote_volume_usd": 1_000_000,
            "risk_pct": 0.25, "max_size_pct": 10.0, "max_per_cycle": 5}
BOUNCE_DEFAULTS = {"min_votes": 6, "require": ["structure"], "max_per_cycle": 5}   # support-bounce: reversal bar + support/sweep + >=6 of 7 clusters (stricter than the tested 5)
NAMES = ["oversold", "stretch", "capitulation", "reversal", "momentum_turn", "money_flow", "structure"]


def _rsi(c, n=14):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50)


def features(df):
    """Vectorised, causal (row i uses only rows <= i). Returns (votes DataFrame[bool x7], atr Series, details)."""
    o, h, l, c, v = (df[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    pc = c.shift(); atr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = _rsi(c); rmin, rmax = rsi.rolling(14).min(), rsi.rolling(14).max()
    stoch = ((rsi - rmin) / (rmax - rmin).replace(0, np.nan)).fillna(0.5)
    tp = (h + l + c) / 3; cci = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True))
    wr = -100 * (h.rolling(14).max() - c) / (h.rolling(14).max() - l.rolling(14).min()).replace(0, np.nan)
    mf = tp * v; pos = mf.where(tp > tp.shift(), 0).rolling(14).sum(); neg = mf.where(tp < tp.shift(), 0).rolling(14).sum(); mfi = 100 - 100 / (1 + pos / neg.replace(0, np.nan))
    ma, sd = c.rolling(20).mean(), c.rolling(20).std(); bbl = ma - 2 * sd
    ema20 = c.ewm(span=20, adjust=False).mean(); kel = ema20 - 2 * atr
    rng = (h - l).replace(0, np.nan); clv = ((c - l) - (h - c)) / rng; cmf = (clv * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    macd_h = (c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()); macd_h = macd_h - macd_h.ewm(span=9, adjust=False).mean()
    vma = v.rolling(20).mean()
    w3 = lambda s: s.rolling(3).max().fillna(0).astype(bool)
    oversold_n = ((rsi < 30).astype(int) + (stoch < 0.10).astype(int) + (cci < -150).astype(int) + (wr < -90).astype(int) + (mfi < 20).astype(int))
    v1 = oversold_n.rolling(3).max() >= 2
    v2 = w3((l <= bbl) | (l <= kel) | (l < ema20 - 2.5 * atr))
    v3 = w3((v >= 2 * vma) & (c < o))
    v4 = (c > o) & (c > pc) & (c > (h + l) / 2)
    div = pd.Series(False, index=df.index)
    ll = l.rolling(30).min().shift(3)                                   # lower low vs prior 30 bars, RSI higher low
    div = (l.rolling(3).min() <= ll) & (rsi > rsi.rolling(30).min().shift(3) + 2)
    v5 = ((rsi > rsi.shift()) & (macd_h > macd_h.shift())) | div
    v6 = (cmf > cmf.shift(3)) & (mfi > mfi.shift(3))
    # structure: swing low = low[i-3] is the minimum of low[i-6..i] (confirmed pivot, k=3), zones from the last 100 bars
    piv = (l.shift(3) == l.rolling(7).min()).fillna(False)
    pl = l.shift(3).where(piv)
    last_piv = pl.ffill().shift(1)                                       # strictly earlier pivots only
    near = (l <= last_piv + 0.3 * atr) & (l >= last_piv - 1.5 * atr)
    sweep = (l < last_piv) & (c > last_piv)
    v7 = (near | sweep).fillna(False)
    V = pd.DataFrame({"oversold": v1, "stretch": v2, "capitulation": v3, "reversal": v4, "momentum_turn": v5, "money_flow": v6, "structure": v7}).fillna(False).astype(bool)
    return V, atr, {"rsi": rsi}


def signal(df, p=None):
    p = {**DEFAULTS, **(p or {})}
    if df is None or len(df) < 80:
        return None
    V, atr, ex = features(df)
    row = V.iloc[-1]
    votes = int(row.sum())
    if not row["reversal"] or votes < p["min_votes"] or any(not row[n] for n in p.get("require", [])):
        return None
    l, c = df.low.astype(float), df.close.astype(float)
    e = float(c.iloc[-1]); stop = float(l.iloc[-5:].min() - 0.3 * atr.iloc[-1]); r = e - stop
    if not (0.008 <= r / e <= 0.12):
        return None
    t1, t2, t3 = (e + k * r for k in p["tps"])
    return {"entry": e, "stop": stop, "tp1": t1, "tp2": t2, "tp3": t3, "risk_pct_price": r / e * 100, "votes": votes,
            "agree": [n for n in NAMES if row[n]], "against": [n for n in NAMES if not row[n]], "rsi": float(ex["rsi"].iloc[-1]),
            "signal_ms": int(df.t.iloc[-1]), "quote_volume_24h": float((c * df.volume.astype(float)).iloc[-24:].sum())}


def size_usd(sig, capital, p=None):
    p = {**DEFAULTS, **(p or {})}
    return min(capital * p["risk_pct"] / 100 / (sig["risk_pct_price"] / 100), capital * p["max_size_pct"] / 100)
