"""Market Regime Detection (7 classes) from several independent evidence groups -- never a single indicator.
Evidence: EMA structure/slope (trend), ADX (strength), ATR percentile (volatility), RSI (momentum),
price action (closes vs EMA50 and swing range), volume (RVOL trend). Uses CLOSED candles only."""
import numpy as np
from . import ta

LABELS_AR = {"strong_bullish": "صاعد قوي", "bullish": "صاعد", "sideways": "عرضي", "bearish": "هابط",
             "strong_bearish": "هابط قوي", "high_volatility": "تذبذب مرتفع", "low_volatility": "تذبذب منخفض"}


def classify_regime(h4, h1=None, cfg=None):
    """Returns {label, direction, strength, volatility_pct, evidence, risk}. `direction` keeps the underlying
    trend label even when volatility overrides the headline label."""
    cfg = cfg or {}
    hv_p, lv_p = cfg.get("high_vol_percentile", 90), cfg.get("low_vol_percentile", 15)
    if h4 is None or len(h4) < 60:
        return {"label": "sideways", "direction": "sideways", "strength": 0.0, "volatility_pct": None,
                "evidence": {}, "risk": "unknown", "ok": False, "reasons": ["بيانات 4س غير كافية"]}
    c = h4.close
    e20, e50 = ta.ema(c, 20), ta.ema(c, 50)
    e200 = ta.ema(c, 200) if len(c) >= 200 else None
    a = ta.atr(h4)
    av = float(a.iloc[-1])
    px = float(c.iloc[-1])
    ev = {}
    # trend (EMA structure + slope) -- one evidence group
    stack = (0.4 if px > e20.iloc[-1] > e50.iloc[-1] else -0.4 if px < e20.iloc[-1] < e50.iloc[-1] else 0.0)
    if e200 is not None:
        stack += 0.15 if e50.iloc[-1] > e200.iloc[-1] else -0.15
    slope = ta.clip1(ta.slope_atr(e50, av, 6) / 1.5)
    ev["trend"] = ta.clip1(stack + 0.35 * slope + (0.1 if px > e50.iloc[-1] else -0.1))
    # strength (ADX) -- independent of direction
    adx_v = float(ta.adx(h4).iloc[-1])
    ev["adx"] = adx_v
    # momentum (RSI) -- separate evidence
    rs = float(ta.rsi(c).iloc[-1])
    ev["rsi"] = rs
    # price action: net move over 12 bars relative to ATR and position in 30-bar range
    net = float((c.iloc[-1] - c.iloc[-13]) / av) if av > 0 and len(c) > 13 else 0.0
    rng_hi, rng_lo = float(h4.high.iloc[-30:].max()), float(h4.low.iloc[-30:].min())
    pos = (px - rng_lo) / (rng_hi - rng_lo) if rng_hi > rng_lo else 0.5
    ev["price_action"] = ta.clip1(0.6 * ta.clip1(net / 4) + 0.4 * (2 * pos - 1))
    # volume: relative volume of last 3 bars
    v = h4.volume
    rv = float(v.iloc[-3:].mean() / v.iloc[-23:-3].mean()) if len(v) > 24 and v.iloc[-23:-3].mean() > 0 else 1.0
    ev["rvol"] = rv
    # volatility: ATR% percentile of the trailing window (1h if available, else 4h)
    vol_src = h1 if (h1 is not None and len(h1) >= 120) else h4
    atr_pct = ta.atr(vol_src) / vol_src.close * 100
    vp = ta.pct_rank(atr_pct)
    ev["atr_pct_rank"] = vp

    # combine direction: trend dominates; price action & momentum must agree to reach "strong"
    mom = ta.clip1((rs - 50) / 20)
    direction_score = 0.55 * ev["trend"] + 0.25 * ev["price_action"] + 0.20 * mom
    strong = abs(direction_score) >= 0.6 and adx_v >= 25 and (rv >= 0.9)
    normal = abs(direction_score) >= 0.3 and adx_v >= 18
    if direction_score > 0:
        direction = "strong_bullish" if strong else "bullish" if normal else "sideways"
    elif direction_score < 0:
        direction = "strong_bearish" if strong else "bearish" if normal else "sideways"
    else:
        direction = "sideways"
    label = direction
    reasons = [f"اتجاه {ev['trend']:+.2f}", f"ADX {adx_v:.0f}", f"RSI {rs:.0f}", f"RVOL {rv:.2f}"]
    risk = "normal"
    if vp is not None and vp >= hv_p:
        label, risk = "high_volatility", "high"
        reasons.append(f"ATR عند المئين {vp:.0f}")
    elif vp is not None and vp <= lv_p and direction == "sideways":
        label = "low_volatility"
        reasons.append(f"ATR عند المئين {vp:.0f}")
    elif direction in ("strong_bearish",):
        risk = "elevated"
    return {"label": label, "direction": direction, "strength": float(abs(direction_score)),
            "direction_score": float(direction_score), "volatility_pct": vp, "evidence": ev, "risk": risk,
            "ok": True, "reasons": reasons}


def classify_btc(h1, h4, cfg=None):
    """BTC context for altcoins: regime + 24h return + sharp-drop flags."""
    r = classify_regime(h4, h1, cfg)
    ret24 = float((h1.close.iloc[-1] / h1.close.iloc[-25] - 1) * 100) if len(h1) > 25 else 0.0
    ch1 = float((h1.close.iloc[-1] / h1.close.iloc[-2] - 1) * 100)
    ch4 = float((h1.close.iloc[-1] / h1.close.iloc[-5] - 1) * 100)
    r.update({"ret24": ret24, "ch1": ch1, "ch4": ch4})
    return r
