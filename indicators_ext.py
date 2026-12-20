"""V7 extended indicator library. Every indicator here:
 * uses CLOSED candles only and is causal (value at bar i never depends on bars > i);
 * documents its formula and the conditions in which it may be used (REGISTRY[...]["formula"/"usage"]);
 * returns a bullish-positive signal in [-1, 1] (or None when it cannot be computed) -- a SUPPORTING piece of evidence,
   never a reason to issue a signal on its own (signals come from the six V5 strategies);
 * is toggled by cfg["indicators"][key] = {"enabled", "in_score", "weight"}. Default: computed and LOGGED, but NOT part of
   the Signal Score until a historical test justifies it (see indicator_effect in backtesting.py).
Clusters: indicators that measure the same information share a cluster name with existing evidence, so the score counts
them once (cluster average), e.g. CCI/Williams/ROC/Momentum/RSI -> "osc"; PSAR/Supertrend/Ichimoku -> "cloud"."""
import numpy as np
import pandas as pd
from . import ta
from .market_structure import swing_points
from .candles import detect_patterns_ext


def _c(x):
    return float(np.clip(x, -1.0, 1.0))


def _last(s):
    v = float(s.iloc[-1])
    return v if np.isfinite(v) else None


# ------------------------------------------------------------------ pure series (public, unit-tested)
def sma(s, n):
    return s.rolling(n).mean()


def dmi(df, n=14):
    up, dn = df.high.diff(), -df.low.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = ta.atr(df, n).replace(0, np.nan)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return pdi, mdi, dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def psar(df, step=0.02, max_step=0.2):
    """Wilder Parabolic SAR. Returns (sar, trend) where trend=+1 uptrend / -1 downtrend."""
    h, l = df.high.to_numpy(float), df.low.to_numpy(float)
    n = len(h)
    sar, tr = np.full(n, np.nan), np.zeros(n)
    if n < 3:
        return pd.Series(sar, index=df.index), pd.Series(tr, index=df.index)
    up = h[1] >= h[0]
    ep, af = (h[1], step) if up else (l[1], step)
    sar[1], tr[1] = (l[0] if up else h[0]), (1 if up else -1)
    for i in range(2, n):
        s = sar[i - 1] + af * (ep - sar[i - 1])
        if up:
            s = min(s, l[i - 1], l[i - 2])
            if l[i] < s:
                up, s, ep, af = False, ep, l[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, max_step)
        else:
            s = max(s, h[i - 1], h[i - 2])
            if h[i] > s:
                up, s, ep, af = True, ep, h[i], step
            elif l[i] < ep:
                ep, af = l[i], min(af + step, max_step)
        sar[i], tr[i] = s, (1 if up else -1)
    return pd.Series(sar, index=df.index), pd.Series(tr, index=df.index)


def aroon(df, n=25):
    w = n + 1
    up = df.high.rolling(w).apply(lambda x: 100.0 * (n - (len(x) - 1 - int(np.argmax(x)))) / n, raw=True)
    dn = df.low.rolling(w).apply(lambda x: 100.0 * (n - (len(x) - 1 - int(np.argmin(x)))) / n, raw=True)
    return up, dn


def cci(df, n=20):
    tp = (df.high + df.low + df.close) / 3
    ma = tp.rolling(n).mean()
    md = tp.rolling(n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


def williams_r(df, n=14):
    hh, ll = df.high.rolling(n).max(), df.low.rolling(n).min()
    return -100 * (hh - df.close) / (hh - ll).replace(0, np.nan)


def roc(close, n=12):
    return (close / close.shift(n) - 1) * 100


def momentum(close, n=10):
    return close - close.shift(n)


def trix(close, n=15, sig=9):
    t = ta.ema(ta.ema(ta.ema(close, n), n), n)
    line = t.pct_change() * 100
    return line, ta.ema(line, sig)


def ad_line(df):
    rng = (df.high - df.low).replace(0, np.nan)
    clv = ((df.close - df.low) - (df.high - df.close)) / rng
    return (clv.fillna(0) * df.volume).cumsum()


def bollinger(close, n=20, k=2.0):
    m, sd = close.rolling(n).mean(), close.rolling(n).std(ddof=0)
    up, lo = m + k * sd, m - k * sd
    return m, up, lo, (up - lo) / m, (close - lo) / (up - lo).replace(0, np.nan)


def keltner(df, n=20, mult=1.5):
    m = ta.ema(df.close, n)
    a = ta.atr(df, n)
    return m, m + mult * a, m - mult * a


def donchian(df, n=20):
    """Channel of the PREVIOUS n bars (shifted), so the current close can break it."""
    return df.high.rolling(n).max().shift(1), df.low.rolling(n).min().shift(1)


def hist_vol(close, n=20, per_year=24 * 365):
    return np.log(close / close.shift(1)).rolling(n).std(ddof=1) * np.sqrt(per_year) * 100


def choppiness(df, n=14):
    tr = ta.true_range(df)
    rng = df.high.rolling(n).max() - df.low.rolling(n).min()
    return 100 * np.log10(tr.rolling(n).sum() / rng.replace(0, np.nan)) / np.log10(n)


def vwap_daily(df):
    typ = (df.high + df.low + df.close) / 3
    day = pd.to_datetime(df.t, unit="ms", utc=True).dt.strftime("%Y%m%d")
    return (typ * df.volume).groupby(day).cumsum() / df.volume.groupby(day).cumsum().replace(0, np.nan)


def anchored_vwap(df, anchor_idx):
    typ = ((df.high + df.low + df.close) / 3).iloc[anchor_idx:]
    v = df.volume.iloc[anchor_idx:]
    return (typ * v).cumsum() / v.cumsum().replace(0, np.nan)


def volume_profile(df, lookback=120, bins=30, value_area=0.70):
    """Each bar's volume is spread uniformly over the bins its [low, high] range covers. POC = fullest bin; value area =
    smallest set of bins around POC holding `value_area` of the volume. Returns dict(poc, vah, val) or None."""
    d = df.iloc[-lookback:]
    lo, hi = float(d.low.min()), float(d.high.max())
    if not hi > lo or len(d) < 30:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    prof = np.zeros(bins)
    for l, h, v in zip(d.low.to_numpy(float), d.high.to_numpy(float), d.volume.to_numpy(float)):
        a, b = np.searchsorted(edges, l, side="right") - 1, np.searchsorted(edges, h, side="left") - 1
        a, b = max(a, 0), min(max(b, a), bins - 1)
        prof[a:b + 1] += v / (b - a + 1)
    p = int(np.argmax(prof))
    tot, got, i, j = prof.sum(), prof[p], p, p
    while got < value_area * tot and (i > 0 or j < bins - 1):
        up = prof[j + 1] if j < bins - 1 else -1
        dn = prof[i - 1] if i > 0 else -1
        if up >= dn:
            j += 1; got += prof[j]
        else:
            i -= 1; got += prof[i]
    mid = (edges[:-1] + edges[1:]) / 2
    return {"poc": float(mid[p]), "vah": float(edges[j + 1]), "val": float(edges[i])}


# ------------------------------------------------------------------ structure detectors (closed candles, confirmed pivots)
def sr_levels(df, atr_v, left=3, right=3, tol_atr=0.5, lookback=250):
    d = df.iloc[-lookback:].reset_index(drop=True)
    hi, lo = swing_points(d, left, right)
    pts = sorted([p for _, p in hi] + [p for _, p in lo])
    levels = []
    for p in pts:
        if levels and abs(p - levels[-1]["price"]) <= tol_atr * atr_v:
            L = levels[-1]
            L["price"] = (L["price"] * L["touches"] + p) / (L["touches"] + 1); L["touches"] += 1
        else:
            levels.append({"price": p, "touches": 1})
    return levels


def fair_value_gaps(df, lookback=60, min_gap_atr=0.1, atr_v=None):
    """Bullish FVG: low[i] > high[i-2]; bearish FVG: high[i] < low[i-2]. Active while no later CLOSE has filled it."""
    d = df.iloc[-lookback:].reset_index(drop=True)
    h, l, c = d.high.to_numpy(float), d.low.to_numpy(float), d.close.to_numpy(float)
    out = []
    for i in range(2, len(d)):
        if l[i] - h[i - 2] > min_gap_atr * (atr_v or 0):
            top, bot, kind = l[i], h[i - 2], "bull"
            if not (c[i + 1:] < bot).any():
                out.append({"kind": kind, "top": top, "bottom": bot, "age": len(d) - 1 - i})
        elif l[i - 2] - h[i] > min_gap_atr * (atr_v or 0):
            top, bot, kind = l[i - 2], h[i], "bear"
            if not (c[i + 1:] > top).any():
                out.append({"kind": kind, "top": top, "bottom": bot, "age": len(d) - 1 - i})
    return out


def supply_demand_zones(df, atr_v, lookback=120, impulse_atr=2.5, base_bars=3):
    """A base = up to `base_bars` small-range candles followed (next 3 bars) by a move >= impulse_atr*ATR. Demand if the
    move is up, supply if down. Active until a CLOSE goes through the zone."""
    d = df.iloc[-lookback:].reset_index(drop=True)
    h, l, c, o = (d[x].to_numpy(float) for x in ("high", "low", "close", "open"))
    zones, i = [], 1
    while i < len(d) - 4:
        j = i + base_bars
        base_h, base_l = h[i:j].max(), l[i:j].min()
        if base_h - base_l <= 1.2 * atr_v:
            fwd_up, fwd_dn = h[j:j + 3].max() - base_h, base_l - l[j:j + 3].min()
            if fwd_up >= impulse_atr * atr_v and c[j:j + 3].max() > base_h:
                if not (c[j + 3:] < base_l).any():
                    zones.append({"kind": "demand", "top": base_h, "bottom": base_l, "age": len(d) - 1 - j})
                i = j; continue
            if fwd_dn >= impulse_atr * atr_v and c[j:j + 3].min() < base_l:
                if not (c[j + 3:] > base_h).any():
                    zones.append({"kind": "supply", "top": base_h, "bottom": base_l, "age": len(d) - 1 - j})
                i = j; continue
        i += 1
    return zones


def order_blocks(df, atr_v, lookback=120, left=3, right=3):
    """Bullish OB = last bearish candle before an up-move whose close breaks the previous confirmed swing high (BOS), valid while no
    close is below its low. Bearish OB mirrors it. Only closed candles and confirmed pivots are used."""
    d = df.iloc[-lookback:].reset_index(drop=True)
    o, h, l, c = (d[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    hi, lo = swing_points(d, left, right)
    out = []
    for k, ph in hi:                                    # swing high at k is confirmed at k+right
        for i in range(k + right + 1, min(len(d), k + right + 20)):
            if c[i] > ph:                               # BOS up at i
                for j in range(i - 1, max(k, i - 8), -1):
                    if c[j] < o[j]:
                        if not (c[i + 1:] < l[j]).any():
                            out.append({"kind": "bull", "top": h[j], "bottom": l[j], "age": len(d) - 1 - j})
                        break
                break
    for k, pl in lo:
        for i in range(k + right + 1, min(len(d), k + right + 20)):
            if c[i] < pl:
                for j in range(i - 1, max(k, i - 8), -1):
                    if c[j] > o[j]:
                        if not (c[i + 1:] > h[j]).any():
                            out.append({"kind": "bear", "top": h[j], "bottom": l[j], "age": len(d) - 1 - j})
                        break
                break
    return out


def liquidity_sweep(df, left=3, right=3, within=3):
    """Within the last `within` closed bars: wick below a confirmed swing low that closed back above it (bullish sweep) or above a swing
    high that closed back below it (bearish sweep / false breakout)."""
    hi, lo = swing_points(df.iloc[:-1], left, right)
    n = len(df)
    for i in range(n - within, n):
        for k, p in reversed(lo[-6:]):
            if k < i - right and df.low.iloc[i] < p < df.close.iloc[i]:
                return {"kind": "bull", "level": p, "age": n - 1 - i}
        for k, p in reversed(hi[-6:]):
            if k < i - right and df.high.iloc[i] > p > df.close.iloc[i]:
                return {"kind": "bear", "level": p, "age": n - 1 - i}
    return None


# ------------------------------------------------------------------ evidence functions: ctx -> {"signal","text","raw"}
def _res(sig, text, **raw):
    return {"signal": None if sig is None else _c(sig), "text": text, "raw": raw}


def _osc(pos, rising, ctx, ob=0.8, os_=-0.8):
    """pos in [-1,1] (+1 = overbought). reversal strategies want oversold turning up; continuation wants strength without exhaustion."""
    if ctx["reversal"]:
        return (-pos if rising else -0.3 * pos) if pos < -0.3 else 0.0
    if pos > ob:
        return -0.2                                      # exhausted
    return 0.6 * pos if pos > 0 else (0.3 if (pos < -0.4 and rising) else 0.6 * pos)


def f_ema_stack(c):
    h = c["h1"]; px = float(h.close.iloc[-1])
    e = {n: ta.ema(h.close, n).iloc[-1] for n in (9, 20, 50, 100, 200)}
    pairs = [(9, 20), (20, 50), (50, 100), (100, 200)]
    s = np.mean([np.sign(e[a] - e[b]) for a, b in pairs if len(h) > b + 5] or [0.0])
    return _res(0.7 * s + 0.3 * np.sign(px - e[200]) if len(h) > 205 else 0.7 * s, "EMA 9/20/50/100/200 " + ("متراصة صعودًا" if s > 0.5 else "متراصة هبوطًا" if s < -0.5 else "متداخلة"), stack=float(s))


def f_vwap(c):
    h = c["h1"]; v = _last(vwap_daily(h)); a = c["atr"]
    return _res(None if v is None else (h.close.iloc[-1] - v) / (1.5 * a), "السعر فوق VWAP اليومي" if v is not None and h.close.iloc[-1] > v else "السعر تحت VWAP اليومي", vwap=v)


def f_avwap(c):
    h = c["h1"]; _, lo = swing_points(h, 3, 3)
    if not lo:
        return _res(None, "لا قاع مؤكد للتثبيت")
    v = _last(anchored_vwap(h, lo[-1][0])); a = c["atr"]
    s = (h.close.iloc[-1] - v) / (1.5 * a)
    if c["reversal"]:
        s = 0.5 if 0 <= s < 0.7 else -0.3 if s < 0 else 0.0     # reclaiming the VWAP from the last swing low
    return _res(s, f"Anchored VWAP من آخر قاع مؤكد = {v:.6g}", avwap=v)


def f_dmi(c):
    p, m, ad = dmi(c["h1"]); pv, mv, av = _last(p), _last(m), _last(ad)
    if None in (pv, mv, av):
        return _res(None, "DMI غير متاح")
    s = (pv - mv) / max(pv + mv, 1e-9) * min(1.0, av / 25)
    return _res(s if not c["reversal"] else 0.3 * s, f"DI+ {pv:.0f} / DI- {mv:.0f} / ADX {av:.0f}", di_plus=pv, di_minus=mv, adx=av)


def f_psar(c):
    s, t = psar(c["h1"]); tv = int(t.iloc[-1])
    flipped = len(t) > 4 and int(t.iloc[-4]) != tv
    if c["reversal"]:
        return _res(0.6 if tv == 1 and flipped else -0.3 if tv == -1 else 0.2, "PSAR " + ("انقلب صعودًا حديثًا" if tv == 1 and flipped else "صاعد" if tv == 1 else "هابط"), sar=_last(s))
    return _res(0.8 * tv, "PSAR " + ("صاعد" if tv == 1 else "هابط"), sar=_last(s))


def f_aroon(c):
    u, d = aroon(c["h1"], 25); uv, dv = _last(u), _last(d)
    if uv is None or dv is None:
        return _res(None, "Aroon غير متاح")
    s = (uv - dv) / 100
    return _res(s if not c["reversal"] else 0.3 * s, f"Aroon Up {uv:.0f} / Down {dv:.0f}", up=uv, down=dv)


def f_cci(c):
    s = cci(c["h1"], 20); v = _last(s)
    if v is None:
        return _res(None, "CCI غير متاح")
    return _res(_osc(np.clip(v / 150, -1, 1), s.iloc[-1] > s.iloc[-3], c), f"CCI {v:.0f}", cci=v)


def f_willr(c):
    s = williams_r(c["h1"], 14); v = _last(s)
    if v is None:
        return _res(None, "Williams %R غير متاح")
    return _res(_osc((v + 50) / 50, s.iloc[-1] > s.iloc[-3], c), f"Williams %R {v:.0f}", wr=v)


def f_roc(c):
    r = roc(c["h1"].close, 12); v = _last(r)
    sd = float(r.iloc[-150:].std())
    if v is None or not sd > 0:
        return _res(None, "ROC غير متاح")
    z = v / (2 * sd)
    return _res(_osc(z, r.iloc[-1] > r.iloc[-3], c, ob=0.95), f"ROC(12) {v:+.2f}%", roc=v)


def f_mom(c):
    m = momentum(c["h1"].close, 10); v = _last(m)
    if v is None:
        return _res(None, "Momentum غير متاح")
    z = v / (3 * c["atr"])
    return _res(_osc(np.clip(z, -1, 1), m.iloc[-1] > m.iloc[-3], c, ob=0.95), f"Momentum(10) {v:+.4g}", mom=v)


def f_trix(c):
    l, s = trix(c["h1"].close, 15, 9); lv, sv = _last(l), _last(s)
    if lv is None or sv is None:
        return _res(None, "TRIX غير متاح")
    v = 0.6 * np.sign(lv - sv) + 0.4 * np.sign(lv)
    return _res(v if not c["reversal"] else 0.4 * v, f"TRIX {lv:+.3f} {'>' if lv > sv else '<'} إشارة", trix=lv)


def f_ad(c):
    h = c["h1"]; a = ad_line(h); w = h.volume.iloc[-20:].sum()
    if not w > 0:
        return _res(None, "لا حجم")
    s = (a.iloc[-1] - a.iloc[-20]) / w * 2
    return _res(s, "خط التجميع/التوزيع (Money Flow) " + ("يرتفع" if s > 0 else "ينخفض"), slope=float(s))


def f_delta(c):
    h = c["h1"]
    if "taker_buy_base" not in h.columns:
        return _res(None, "Volume Delta غير متاح: لا بيانات taker-buy في الشموع")
    d = 2 * h.taker_buy_base - h.volume; w = h.volume.iloc[-6:].sum()
    return _res(d.iloc[-6:].sum() / w * 3 if w > 0 else None, "صافي حجم المشترين (Volume Delta) آخر 6 شموع", delta=float(d.iloc[-6:].sum()))


def f_vprofile(c):
    h = c["h1"]; vp = volume_profile(h); a = c["atr"]
    if not vp:
        return _res(None, "Volume Profile غير متاح")
    px = float(h.close.iloc[-1])
    if c["reversal"]:
        near = min(abs(px - vp["poc"]), abs(px - vp["val"])) <= 0.7 * a and px >= vp["val"] - 0.7 * a
        return _res(0.4 if near else 0.0, f"قرب POC/VAL ({vp['poc']:.6g}/{vp['val']:.6g})", **vp)
    s = 0.6 if px > vp["vah"] else 0.2 if px > vp["poc"] else -0.2 if px > vp["val"] else -0.6
    return _res(s, f"السعر {'فوق منطقة القيمة' if px > vp['vah'] else 'داخل منطقة القيمة' if px > vp['val'] else 'تحت منطقة القيمة'}", **vp)


def f_obi(c):
    b = c.get("book")
    if not b:
        return _res(None, "لا دفتر أوامر")
    bids, asks = b; mid = (bids[0][0] + asks[0][0]) / 2
    bv = sum(p * q for p, q in bids if p >= mid * 0.99); av = sum(p * q for p, q in asks if p <= mid * 1.01)
    return _res((bv - av) / (bv + av) if bv + av > 0 else None, "Order Book Imbalance ضمن ±1%", bids_usd=bv, asks_usd=av)


def f_bollinger(c):
    h = c["h1"]; m, up, lo, w, pb = bollinger(h.close); p = _last(pb)
    if p is None:
        return _res(None, "Bollinger غير متاح")
    if c["reversal"]:
        s = 0.5 if p < 0.15 and h.close.iloc[-1] > h.close.iloc[-2] else 0.0 if p < 0.15 else -0.2 if p > 0.9 else 0.1
    elif c["key"] in ("volatility_squeeze_breakout", "breakout_retest", "momentum_continuation"):
        s = 0.5 if (p > 0.8 and w.iloc[-1] > w.iloc[-4]) else -0.3 if p > 1.05 else 0.1
    else:
        s = 0.3 if 0.35 <= p <= 0.65 else 0.0 if p < 0.35 else -0.1
    return _res(s, f"Bollinger %B {p:.2f} ، عرض {float(w.iloc[-1]) * 100:.1f}%", pct_b=p)


def f_bbw(c):
    h = c["h1"]; w = bollinger(h.close)[3]; pr = float((w.iloc[-120:] <= w.iloc[-1]).mean() * 100)
    if c["key"] == "volatility_squeeze_breakout":
        return _res(0.6 if pr <= 20 else 0.0, f"عرض البولنجر في المئين {pr:.0f} (ضغط)", pct=pr)
    return _res(-0.3 if pr >= 95 else 0.1 if pr <= 60 else 0.0, f"عرض البولنجر في المئين {pr:.0f}", pct=pr)


def f_keltner(c):
    h = c["h1"]; m, up, lo = keltner(h); px = float(h.close.iloc[-1])
    if not np.isfinite(up.iloc[-1]):
        return _res(None, "Keltner غير متاح")
    s = 0.6 if px > up.iloc[-1] else 0.2 if px > m.iloc[-1] else -0.3 if px > lo.iloc[-1] else -0.6
    if c["reversal"]:
        s = 0.3 if px < lo.iloc[-1] and h.close.iloc[-1] > h.close.iloc[-2] else 0.0
    return _res(s, "السعر " + ("فوق قناة كيلتنر" if px > up.iloc[-1] else "داخل القناة"), mid=float(m.iloc[-1]))


def f_donchian(c):
    h = c["h1"]; hi, lo = donchian(h, 20); px = float(h.close.iloc[-1])
    if not np.isfinite(hi.iloc[-1]):
        return _res(None, "Donchian غير متاح")
    pos = (px - lo.iloc[-1]) / max(hi.iloc[-1] - lo.iloc[-1], 1e-12)
    s = 0.8 if px > hi.iloc[-1] else 0.3 if pos > 0.8 else -0.3 if pos < 0.2 else 0.0
    if c["reversal"]:
        s = 0.3 if pos < 0.15 else 0.0
    return _res(s, "كسر قناة دونشيان 20" if px > hi.iloc[-1] else f"موضع داخل القناة {pos:.2f}", pos=float(pos))


def f_hvol(c):
    h = c["h1"]; v = hist_vol(h.close); cur = _last(v)
    if cur is None:
        return _res(None, "التذبذب التاريخي غير متاح")
    pr = float((v.iloc[-250:] <= v.iloc[-1]).mean() * 100)
    s = -float(np.clip((pr - 70) / 30, 0, 1)) if pr > 70 else 0.1
    if c["key"] == "volatility_squeeze_breakout" and pr < 30:
        s = float(np.clip((30 - pr) / 30, 0, 1)) * 0.8
    return _res(s, f"التذبذب التاريخي {cur:.0f}% سنويًا (مئين {pr:.0f})", hv=cur, pct=pr)


def f_chop(c):
    v = _last(choppiness(c["h1"], 14))
    if v is None:
        return _res(None, "Choppiness غير متاح")
    if c["reversal"]:
        return _res(0.2 if v > 55 else 0.0, f"Choppiness {v:.0f}", chop=v)
    return _res(-0.6 if v > 61.8 else 0.5 if v < 38.2 else 0.0, f"Choppiness {v:.0f} ({'عرضي' if v > 61.8 else 'اتجاهي' if v < 38.2 else 'محايد'})", chop=v)


def f_sr(c):
    h = c["h1"]; a = c["atr"]; px = float(h.close.iloc[-1]); L = sr_levels(h, a)
    above = [x for x in L if x["price"] > px + 0.05 * a]; below = [x for x in L if x["price"] <= px]
    res_ = min(above, key=lambda x: x["price"]) if above else None; sup = max(below, key=lambda x: x["price"]) if below else None
    room = (res_["price"] - px) / a if res_ else 6.0
    s = float(np.clip((room - 1.5) / 3, -1, 1))
    if c["reversal"] and sup and (px - sup["price"]) <= 0.8 * a:
        s = max(s, 0.5)
    return _res(s, f"مقاومة تبعد {room:.1f} ATR" + (f" ؛ دعم {sup['price']:.6g} ({sup['touches']} لمسات)" if sup else ""), room_atr=float(room))


def f_zones(c):
    """Supply/Demand + FVG + Order Blocks share ONE cluster ('zones'): they are three names for the same idea (price reaction areas)."""
    h = c["h1"]; a = c["atr"]; px = float(h.close.iloc[-1]); lo_ = float(h.low.iloc[-1])
    sd = supply_demand_zones(h, a); fv = fair_value_gaps(h, atr_v=a); ob = order_blocks(h, a)
    sup_, res_ = 0.0, 0.0
    for z in sd:
        if z["kind"] == "demand" and z["bottom"] - 0.3 * a <= lo_ <= z["top"] + 0.3 * a:
            sup_ = max(sup_, 0.6)
        if z["kind"] == "supply" and 0 < z["bottom"] - px <= 1.0 * a:
            res_ = max(res_, 0.5)
    for z in fv:
        if z["kind"] == "bull" and z["bottom"] - 0.2 * a <= lo_ <= z["top"] + 0.2 * a:
            sup_ = max(sup_, 0.4)
        if z["kind"] == "bear" and 0 < z["bottom"] - px <= 1.5 * a:
            res_ = max(res_, 0.3)
    for z in ob:
        if z["kind"] == "bull" and z["bottom"] - 0.2 * a <= lo_ <= z["top"] + 0.2 * a:
            sup_ = max(sup_, 0.6)
        if z["kind"] == "bear" and 0 < z["bottom"] - px <= 1.0 * a:
            res_ = max(res_, 0.4)
    return _res(sup_ - res_, f"مناطق: طلب/FVG/OB داعمة {sup_:.1f} ، مقاومة علوية {res_:.1f}", n_sd=len(sd), n_fvg=len(fv), n_ob=len(ob))


def f_sweep(c):
    sw = liquidity_sweep(c["h1"])
    if not sw:
        return _res(0.0, "لا Liquidity Sweep حديث")
    if sw["kind"] == "bull":
        return _res(0.8 if c["reversal"] else 0.4, f"Sweep صاعد تحت {sw['level']:.6g} وإغلاق فوقه", **sw)
    return _res(-0.8 if not c["reversal"] else -0.2, f"Sweep هابط/اختراق كاذب فوق {sw['level']:.6g}", **sw)


def f_candles(c):
    p = detect_patterns_ext(c["h1"])
    for name, v in (("morning_star", 1.0), ("evening_star", -1.0)):
        if name in p:
            return _res(v, "نموذج " + name, patterns=p)
    return _res(0.0 if "doji" not in p else -0.1, "Doji (تردد)" if "doji" in p else "لا نموذج ممتد", patterns=p)


def f_retest(c):
    """Breakout + retest confirmation: a close above the prior 20-bar high within the last 12 bars, a later pullback to within 0.5 ATR of
    that level without a close below it, and the latest closed candle bullish and closing above the level."""
    h = c["h1"]; a = c["atr"]; hi, _ = donchian(h, 20); cl = h.close.to_numpy(float); n = len(h)
    for k in range(n - 12, n - 2):
        if cl[k] > hi.iloc[k]:
            lvl = float(hi.iloc[k])
            seg_low = h.low.iloc[k + 1:].min()
            if (cl[k + 1:] > lvl - 0.1 * a).all() and seg_low <= lvl + 0.5 * a and cl[-1] > lvl and cl[-1] > h.open.iloc[-1]:
                return _res(0.7, f"إعادة اختبار ناجحة لمستوى {lvl:.6g}", level=lvl)
            return _res(-0.1, "كسر بلا إعادة اختبار مؤكدة", level=lvl)
    return _res(None, "لا كسر حديث")


# ------------------------------------------------------------------ registry
ALL = None  # "all strategies"
TREND = {"trend_pullback", "momentum_continuation", "breakout_retest"}
REV = {"dip_reversal", "liquidity_sweep_reclaim"}
BRK = {"breakout_retest", "volatility_squeeze_breakout", "momentum_continuation"}


def R(key, ar, group, cluster, formula, usage, strategies, weight, fn):
    return {"key": key, "name_ar": ar, "group": group, "cluster": cluster, "formula": formula, "usage": usage,
            "strategies": strategies, "default_weight": weight, "fn": fn}


REGISTRY = {r["key"]: r for r in [
    R("ema_stack", "EMA 9/20/50/100/200", "trend_alignment", "ema", "EMA_n = EMA(close, n)؛ الإشارة = 0.7×متوسط sign للأزواج المتجاورة (9>20>50>100>200) + 0.3×sign(السعر−EMA200)", "استمرار الاتجاه فقط؛ لا يُستخدم في الارتداد (التراص الهابط متوقع هناك)", {"trend_pullback", "momentum_continuation", "breakout_retest"}, 1.0, f_ema_stack),
    R("vwap", "VWAP اليومي", "trend_alignment", "vwap", "VWAP = Σ(typical×volume)/Σvolume من بداية يوم UTC؛ typical=(H+L+C)/3؛ الإشارة=(السعر−VWAP)/(1.5×ATR)", "تأكيد موقع السعر مقابل متوسط الحجم؛ بلا معنى فوق 24س", {"trend_pullback", "breakout_retest", "momentum_continuation"}, 0.6, f_vwap),
    R("anchored_vwap", "Anchored VWAP", "trend_alignment", "vwap", "VWAP مثبّت عند آخر قاع تأرجح مؤكد (pivot 3/3)؛ في الارتداد: استعادة السعر للـAVWAP من الأسفل", "الارتداد وLiquidity Sweep؛ يحتاج قاعًا مؤكدًا", {"dip_reversal", "liquidity_sweep_reclaim", "trend_pullback"}, 0.8, f_avwap),
    R("dmi", "ADX مع DI+ / DI-", "momentum", "adx", "+DM/−DM من فروق High/Low، تُمهَّد بـ Wilder ÷ ATR → DI±؛ ADX = تمهيد |DI+−DI−|/(DI++DI−)؛ الإشارة=(DI+−DI−)/(DI++DI−)×min(1,ADX/25)", "فقط عندما يكون ADX كافيًا؛ وزنه ضعيف في الارتداد", TREND | {"volatility_squeeze_breakout"}, 1.0, f_dmi),
    R("psar", "Parabolic SAR", "trend_alignment", "cloud", "SAR_t = SAR_{t-1}+AF×(EP−SAR_{t-1})؛ AF من 0.02 حتى 0.2؛ الاتجاه ±1", "مرتبط بـ Supertrend/Ichimoku (نفس العنقود)؛ يُهمَل في سوق عرضي (Choppiness>61.8)", {"trend_pullback", "momentum_continuation", "dip_reversal"}, 0.6, f_psar),
    R("aroon", "Aroon (25)", "momentum", "adx", "Up=100×(25−الشموع منذ أعلى High)/25، Down مثله لأدنى Low؛ الإشارة=(Up−Down)/100", "اتجاه/نضج الاتجاه؛ نفس عنقود ADX", TREND, 0.6, f_aroon),
    R("cci", "CCI (20)", "momentum", "osc", "CCI=(TP−SMA(TP,20))/(0.015×MeanDev)؛ تُحوَّل لـ pos=CCI/150 ثم قاعدة الذبذبات", "ذبذبات تُحسب مرة واحدة مع RSI/StochRSI/Williams/ROC", {"trend_pullback", "dip_reversal", "liquidity_sweep_reclaim"}, 0.6, f_cci),
    R("williams_r", "Williams %R (14)", "momentum", "osc", "%R=−100×(HH14−C)/(HH14−LL14)؛ pos=(%R+50)/50", "ذبذبات: ارتداد من التشبع البيعي أو تجنب التشبع الشرائي", {"trend_pullback", "dip_reversal", "liquidity_sweep_reclaim"}, 0.6, f_willr),
    R("roc", "ROC (12)", "momentum", "osc", "ROC=(C/C₋₁₂−1)×100؛ z=ROC/(2×σ_ROC آخر 150)", "زخم السعر؛ الاستمرار والاختراق", BRK, 0.8, f_roc),
    R("momentum", "Momentum (10)", "momentum", "osc", "M=C−C₋₁₀؛ z=M/(3×ATR)", "زخم خام؛ نفس عنقود الذبذبات", BRK, 0.5, f_mom),
    R("trix", "TRIX (15,9)", "momentum", "macd", "TRIX=%تغير EMA(EMA(EMA(C,15),15),15)؛ إشارة=EMA(TRIX,9)؛ 0.6×sign(TRIX−إشارة)+0.4×sign(TRIX)", "زخم أملس؛ نفس عنقود MACD", BRK | {"trend_pullback"}, 0.6, f_trix),
    R("ad_line", "Money Flow (A/D)", "volume", "flow", "CLV=((C−L)−(H−C))/(H−L)؛ A/D=Σ(CLV×V)؛ الإشارة=2×(A/D−A/D₋₂₀)/ΣV₂₀", "تدفق سيولة؛ نفس عنقود CMF/OBV/MFI", ALL, 0.8, f_ad),
    R("volume_delta", "Volume Delta", "volume", "flow", "Delta=2×TakerBuyBase−Volume؛ الإشارة=3×ΣDelta₆/ΣV₆", "يتطلب عمود taker_buy_base (متوفر في ملفات Binance klines/الباك-تست، غير موجود في to_df الحي لـ V5): بدونه None", ALL, 0.8, f_delta),
    R("volume_profile", "Volume Profile", "volume", "vprofile", "توزيع حجم آخر 120 شمعة على 30 مستوى سعري؛ POC=الأعلى؛ VAH/VAL=منطقة 70% من الحجم", "الاختراق فوق VAH أو الارتداد عند POC/VAL", BRK | REV | {"trend_pullback"}, 0.8, f_vprofile),
    R("order_book_imbalance", "Order Book Imbalance", "liquidity", "book", "(قيمة Bids−قيمة Asks)/(مجموعهما) ضمن ±1% من منتصف السعر", "حي فقط (لا تاريخ دفتر أوامر)؛ لقطة واحدة قابلة للتلاعب فوزنه منخفض", ALL, 0.4, f_obi),
    R("bollinger", "Bollinger Bands (20,2)", "market_regime", "vol_state", "المنتصف SMA20 ± 2σ؛ %B=(C−Low)/(Up−Low)؛ العرض=(Up−Low)/Mid", "حسب الاستراتيجية: توسّع عند الاختراق، لمس الحد السفلي عند الارتداد", ALL, 0.6, f_bollinger),
    R("bb_width", "Bollinger Band Width", "market_regime", "vol_state", "المئين الحالي للعرض ضمن آخر 120 شمعة", "ضغط التذبذب (≤20) لاستراتيجية Squeeze؛ تحذير عند ≥95", {"volatility_squeeze_breakout", "breakout_retest", "momentum_continuation"}, 0.6, f_bbw),
    R("keltner", "Keltner Channels (20,1.5)", "market_regime", "vol_state", "EMA20 ± 1.5×ATR20", "تأكيد الخروج من الضغط (BB داخل KC ثم إغلاق فوق العلوي)", BRK | REV, 0.5, f_keltner),
    R("donchian", "Donchian Channels (20)", "market_structure", "breakout", "أعلى/أدنى 20 شمعة سابقة (مُزاحة شمعة)؛ كسر = إغلاق فوق الأعلى", "تأكيد كسر؛ نفس عنقود breakout", BRK, 0.8, f_donchian),
    R("hist_vol", "Historical Volatility", "market_regime", "vol_state", "σ(ln(C/C₋₁), 20)×√(24×365)×100؛ المئين ضمن 250 شمعة", "عقوبة عند تذبذب متطرف (>70)، ومكافأة للتذبذب المنخفض عند Squeeze", ALL, 0.5, f_hvol),
    R("choppiness", "Choppiness Index (14)", "market_regime", "chop", "100×log10(ΣTR₁₄/(HH₁₄−LL₁₄))/log10(14)", ">61.8 عرضي، <38.2 اتجاهي؛ يضر استراتيجيات الاتجاه ولا يضر الارتداد", ALL, 0.7, f_chop),
    R("support_resistance", "Support & Resistance", "market_structure", "sr", "قمم/قيعان مؤكدة (3/3) تُجمَّع ضمن 0.5×ATR؛ الإشارة من المسافة للمقاومة بوحدات ATR وقرب الدعم", "غرفة الحركة قبل المقاومة؛ دعم قريب للارتداد", ALL, 0.9, f_sr),
    R("zones", "Supply/Demand + FVG + Order Blocks", "market_structure", "zones", "طلب/عرض: قاعدة ≤3 شموع صغيرة ثم اندفاع ≥2.5 ATR؛ FVG: low[i]>high[i−2]؛ OB: آخر شمعة معاكسة قبل BOS؛ تُلغى عند إغلاق عبرها", "مناطق ردة فعل السعر؛ الثلاثة عنقود واحد حتى لا تُحتسب ثلاث مرات", ALL, 0.7, f_zones),
    R("liquidity_sweep", "Liquidity Sweep", "market_structure", "sweep", "ذيل يخترق قاعًا/قمة مؤكدة (pivot 3/3) ثم إغلاق ضمن آخر 3 شموع", "صاعد يدعم الارتداد؛ هابط = اختراق كاذب يخفض الاستمرار", ALL, 0.8, f_sweep),
    R("candles_ext", "Morning/Evening Star + Doji", "market_structure", "candle", "Morning Star: شمعة هابطة كبيرة ثم جسم صغير ثم صاعدة تغلق فوق منتصف الأولى؛ Evening معاكسها؛ Doji: جسم <10% من المدى", "تأكيد مساند فقط على شموع مغلقة؛ نفس عنقود الشموع الحالي", ALL, 0.5, f_candles),
    R("retest_confirmation", "Retest Confirmation", "market_structure", "retest", "إغلاق فوق أعلى 20 شمعة، ثم ارتداد إلى ≤0.5 ATR من المستوى دون إغلاق تحته، وشمعة أخيرة صاعدة فوقه", "لـ breakout_retest فقط", {"breakout_retest"}, 0.8, f_retest),
]}

# indicators that exist in V5 and are already wired into the score (documentation only)
EXISTING = {
    "EMA 20/50 (1h) و EMA50 (4h)": "ema", "Ichimoku": "cloud", "Supertrend": "cloud", "ADX": "adx", "RSI": "osc", "StochRSI": "osc",
    "MACD": "macd", "OBV": "flow", "CMF": "flow", "MFI": "flow", "RVOL": "rvol", "ATR": "—", "Choppiness (في V5)": "—",
    "Bollinger/Keltner Squeeze (في V5)": "—", "HH/HL/LH/LL/BOS/CHoCH": "structure1h", "شموع: Engulfing/Pin/Hammer/Shooting Star/Inside": "candle",
}


def resolve(cfg):
    """Effective per-indicator settings: registry defaults < cfg['indicators'][key]."""
    user = cfg.get("indicators", {}) or {}
    out = {}
    for k, r in REGISTRY.items():
        u = user.get(k, {})
        out[k] = {"enabled": bool(u.get("enabled", True)), "in_score": bool(u.get("in_score", False)),
                  "weight": float(u.get("weight", r["default_weight"]))}
    return out


def agreement(ext, thr=0.3):
    """(supporting clusters, opposing clusters, clusters) over indicators RELEVANT to the strategy; correlated indicators share a cluster = one vote."""
    cl = {}
    for e in (ext or {}).values():
        if e.get("relevant") and e.get("signal") is not None:
            cl.setdefault(e["cluster"], []).append(e["signal"])
    cv = {k: sum(v) / len(v) for k, v in cl.items()}
    return sum(1 for v in cv.values() if v > thr), sum(1 for v in cv.values() if v < -thr), len(cv)


def compute_ext(h1, key, reversal, cfg, book=None, atr_v=None):
    """Evaluate every enabled indicator that is relevant to strategy `key`. Returns {indicator: {...signal,text,raw,relevant,in_score,weight}}.
    Errors in one indicator never affect others (it is reported as signal None)."""
    st = resolve(cfg)
    a = atr_v if atr_v else float(ta.atr(h1).iloc[-1])
    ctx = {"h1": h1, "key": key, "reversal": reversal, "atr": a, "book": book}
    out = {}
    for k, r in REGISTRY.items():
        s = st[k]
        if not s["enabled"]:
            continue
        rel = r["strategies"] is None or key in r["strategies"] or key == "confluence"   # confluence uses every indicator
        try:
            res = r["fn"](ctx)
        except Exception as exc:
            res = {"signal": None, "text": f"خطأ حساب: {type(exc).__name__}", "raw": {}}
        res.update(relevant=rel, in_score=s["in_score"] and rel, weight=s["weight"], group=r["group"], cluster=r["cluster"])
        out[k] = res
    return out


def score_evidence(ext):
    """-> {group: [(cluster, value, text, weight)]} for indicators that are enabled, relevant AND opted in to the score."""
    ev = {}
    for k, e in ext.items():
        if e["in_score"] and e["signal"] is not None:
            ev.setdefault(e["group"], []).append((e["cluster"], e["signal"], f"{REGISTRY[k]['name_ar']}: {e['text']}", e["weight"]))
    return ev


def signal_vector(ext):
    return {k: e["signal"] for k, e in ext.items() if e["relevant"] and e["signal"] is not None}
