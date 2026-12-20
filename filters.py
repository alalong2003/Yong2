"""Professional V7 filters. Each returns {"value": [-1,1] or None, "reject": code|None, "text": str, ...}.
`value` feeds the score groups; `reject` is a SOFT rejection (applied only when gating == "on"). Closed candles only."""
import numpy as np
from . import ta
from .candles import candle_confirmation
from .market_structure import analyze_structure

BREAKOUT = {"breakout_retest", "volatility_squeeze_breakout", "momentum_continuation"}


def impact_pct(asks, size_usd):
    """Average buy price vs best ask when buying `size_usd` of the book (walk the asks). None = book too thin."""
    if not asks or size_usd <= 0:
        return None
    asks = sorted(asks)
    need, spent, qty = size_usd, 0.0, 0.0
    for p, q in asks:
        take = min(need, p * q)
        spent += take; qty += take / p; need -= take
        if need <= 1e-9:
            break
    if need > 1e-9:
        return None
    return (spent / qty / asks[0][0] - 1) * 100


def liquidity_filter(item, h1, cfg, book_levels, spread_pct, size_usd):
    L = cfg["liquidity"]
    qv = float(item.get("vol") or (h1.volume.iloc[-24:] * h1.close.iloc[-24:]).sum())      # backtests: 24h proxy
    min_qv = L["min_quote_volume_usd"].get(item["src"], 0)
    res = {"value": None, "reject": None, "text": "", "quote_volume_24h": qv, "impact_pct": None, "depth_1pct_usd": None}
    reasons, v = [], 0.0
    v += 0.4 if qv >= 3 * min_qv else 0.1 if qv >= min_qv else -1.0
    if qv < min_qv:
        res["reject"] = "low_liquidity"; reasons.append(f"حجم 24س {qv:,.0f}$ أقل من {min_qv:,.0f}$")
    if spread_pct is not None:
        if spread_pct > L["max_spread_pct"]:
            res["reject"] = res["reject"] or "high_spread"; reasons.append(f"سبريد {spread_pct:.2f}%")
        v += 0.4 if spread_pct <= L["max_spread_pct"] / 3 else 0.1 if spread_pct <= L["max_spread_pct"] else -0.8
    if book_levels:
        bids, asks = book_levels
        mid = (max(p for p, _ in bids) + min(p for p, _ in asks)) / 2
        depth = sum(p * q for p, q in bids if p >= mid * 0.99)
        res["depth_1pct_usd"] = depth
        imp = impact_pct(asks, size_usd)
        res["impact_pct"] = imp
        if depth < L["min_depth_usd_1pct"]:
            res["reject"] = res["reject"] or "thin_depth"; reasons.append(f"عمق ±1% {depth:,.0f}$")
            v -= 0.6
        if imp is None or imp > L["max_impact_pct"]:
            res["reject"] = res["reject"] or "high_impact"; reasons.append("أثر الحجم على السعر مرتفع/دفتر ضحل")
            v -= 0.6
        else:
            v += 0.3 if imp <= L["max_impact_pct"] / 3 else 0.0
    else:
        reasons.append("لا دفتر أوامر (السيولة من الحجم فقط)")
    res["value"] = ta.clip1(v)
    res["text"] = "، ".join(reasons) or "سيولة كافية"
    return res


def volume_confirmation(h1, keys, cfg):
    vcfg = cfg["volume"]
    v = h1.volume
    base = v.rolling(20).mean()
    rv = float((v.iloc[-3:].mean() / base.iloc[-4]) if base.iloc[-4] > 0 else 1.0)
    val = 1.0 if rv >= 2 else 0.7 if rv >= 1.5 else 0.2 if rv >= 1.0 else -0.3 if rv >= 0.7 else -1.0
    up = h1.close.iloc[-1] > h1.close.iloc[-6]
    fading = bool(up and v.iloc[-3:].mean() < vcfg["fading_ratio"] * v.iloc[-13:-3].mean())
    res = {"value": val, "rvol": rv, "weak_move": fading, "reject": None, "text": f"RVOL {rv:.2f}"}
    if fading:
        res["weak_value"] = -0.6
    if set(keys) & {"breakout_retest", "volatility_squeeze_breakout"} and rv < vcfg["min_rvol_breakout"]:
        res["reject"] = "weak_volume_breakout"
        res["text"] += f" أقل من {vcfg['min_rvol_breakout']} المطلوب للاختراق"
    return res


def volatility_filter(h1, cfg):
    atr_pct = ta.atr(h1) / h1.close * 100
    rank = ta.pct_rank(atr_pct)
    res = {"rank": rank, "value": None, "reject": None, "text": "", "atr_pct": float(atr_pct.iloc[-1])}
    if rank is None:
        return res
    res["value"] = 0.3 if 25 <= rank <= 75 else 0.0 if rank <= 90 else -0.5
    res["text"] = f"ATR% عند المئين {rank:.0f}"
    if rank >= cfg["volatility"]["max_atr_pct_rank"]:
        res["reject"] = "extreme_volatility"; res["value"] = -1.0
    return res


def breakout_quality(h1, lookback=20, window=12):
    """Latest breakout of the prior `lookback`-bar high within the last `window` closed bars: close location,
    volume, and whether the close is still holding above the broken level (fakeout detection)."""
    h, c, l, o, v = (h1[x].to_numpy(float) for x in ("high", "close", "low", "open", "volume"))
    n = len(c)
    base = pd_rolling_max(h, lookback)
    vol_avg = pd_rolling_mean(v, 20)
    found = None
    for k in range(n - window - 1, n - 1):
        if k > lookback and c[k] > base[k - 1]:
            found = k
    if found is None:
        return {"value": None, "found": False, "text": "لا اختراق حديث", "fakeout": False}
    k = found
    level = base[k - 1]
    rng = h[k] - l[k]
    loc = (c[k] - l[k]) / rng if rng > 0 else 0.5
    rv = v[k] / vol_avg[k - 1] if vol_avg[k - 1] > 0 else 1.0
    holding = c[-1] >= level
    fake = bool(c[-1] < level * 0.998 or (c[k] < o[k]))
    val = 0.35 * (1 if loc >= 0.6 else -0.5) + 0.35 * (1 if rv >= 1.5 else -0.4) + 0.3 * (1 if holding else -1)
    if fake:
        val = min(val, -0.6)
    return {"value": ta.clip1(val), "found": True, "fakeout": fake, "level": float(level), "close_location": float(loc),
            "rvol_at_break": float(rv), "holding": bool(holding),
            "text": f"اختراق {'مع احتمال وهمي' if fake else 'متماسك'}: موقع الإغلاق {loc:.2f}، RVOL {rv:.1f}"}


def pd_rolling_max(a, n):
    out = np.full(len(a), np.nan)
    for i in range(n - 1, len(a)):
        out[i] = a[i - n + 1:i + 1].max()
    return out


def pd_rolling_mean(a, n):
    out = np.full(len(a), np.nan)
    for i in range(n - 1, len(a)):
        out[i] = a[i - n + 1:i + 1].mean()
    return out


def momentum_confirmation(h1):
    """Clusters: 'osc' (RSI + StochRSI share oscillator information), 'macd', 'adx'. Volume lives in the volume group."""
    c = h1.close
    r = float(ta.rsi(c).iloc[-1])
    rsi_v = 0.8 if 50 <= r <= 68 else 0.3 if 45 <= r < 50 or 68 < r <= 74 else -0.6 if r > 78 else -0.4 if r < 38 else 0.0
    k, d = ta.stoch_rsi(c)
    kv, dv = float(k.iloc[-1]), float(d.iloc[-1])
    st = 0.0 if not np.isfinite([kv, dv]).all() else (0.6 if kv > dv and kv < 80 else -0.5 if kv > 90 else -0.2 if kv < dv else 0.1)
    mh = ta.macd_hist(c)
    a1 = float(ta.atr(h1).iloc[-1])
    mv = ta.clip1(float(mh.iloc[-1]) / (a1 * 0.15)) if a1 > 0 else 0.0
    if mh.iloc[-1] < mh.iloc[-2]:
        mv -= 0.3
    ad = float(ta.adx(h1).iloc[-1])
    av = 0.8 if ad >= 25 else 0.2 if ad >= 18 else -0.4
    return {"rsi": r, "adx": ad, "evidence": [("osc", rsi_v, f"RSI {r:.0f}"), ("osc", st, "StochRSI"),
                                               ("macd", ta.clip1(mv), "MACD"), ("adx", av, f"ADX {ad:.0f}")]}


def structure_and_candles(h1, h4, h15=None):
    s1, s4 = analyze_structure(h1), analyze_structure(h4, 2, 2)
    cd = candle_confirmation(h15 if h15 is not None and len(h15) > 8 else h1)
    return s1, s4, cd
