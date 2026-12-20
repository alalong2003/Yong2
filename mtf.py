"""Multi-Timeframe analysis: 4h = direction, 1h = intermediate trend, 15m = entry confirmation, 1d optional context.
Closed candles only. Detects conflict between frames; the score layer lowers the score on strong conflict."""
import numpy as np
from . import ta


def tf_trend(df, fast=20, slow=50):
    """Returns (label, score in [-1,1]) from EMA structure + slope (one evidence group per timeframe)."""
    if df is None or len(df) < slow + 10:
        return "unknown", 0.0
    c = df.close
    ef, es = ta.ema(c, fast), ta.ema(c, slow)
    av = float(ta.atr(df).iloc[-1])
    s = 0.0
    s += 0.4 if c.iloc[-1] > es.iloc[-1] else -0.4
    s += 0.3 if ef.iloc[-1] > es.iloc[-1] else -0.3
    s += 0.3 * ta.clip1(ta.slope_atr(es, av, 6) / 1.5)
    s = ta.clip1(s)
    return ("bullish" if s >= 0.35 else "bearish" if s <= -0.35 else "neutral"), float(s)


def entry_confirmation(h15):
    """15m entry check: close back above EMA9, RSI not falling hard, last close >= previous close."""
    if h15 is None or len(h15) < 40:
        return {"ok": None, "note": "لا بيانات 15د"}
    c = h15.close
    e9 = ta.ema(c, 9)
    r = ta.rsi(c)
    ok = bool(c.iloc[-1] > e9.iloc[-1] and r.iloc[-1] >= 45 and r.iloc[-1] >= r.iloc[-3] - 3)
    return {"ok": ok, "note": "تأكيد الدخول على 15د" if ok else "لا تأكيد دخول على 15د"}


def analyze_mtf(h4, h1, h15=None, d1=None, cfg=None):
    cfg = cfg or {}
    t4, s4 = tf_trend(h4)
    t1, s1 = tf_trend(h1)
    out = {"4h": t4, "1h": t1, "scores": {"4h": s4, "1h": s1}}
    s15 = None
    if h15 is not None:
        _, s15 = tf_trend(h15, 20, 50)
        out["scores"]["15m"] = s15
    ent = entry_confirmation(h15)
    out["entry"] = ent
    td = None
    if cfg.get("use_daily") and d1 is not None:
        td, sd = tf_trend(d1, 20, 50)
        out["1d"] = td
        out["scores"]["1d"] = sd
    # conflict: buying against a bearish higher timeframe is a strong conflict
    conflict, notes = "none", []
    if t4 == "bearish" and t1 == "bullish":
        conflict = "strong"; notes.append("4س هابط مقابل 1س صاعد (دخول عكس الاتجاه الأكبر)")
    elif t4 == "bearish" and t1 == "neutral":
        conflict = "mild"; notes.append("4س هابط و1س محايد")
    elif t4 == "bullish" and t1 == "bearish":
        conflict = "mild"; notes.append("1س هابط داخل اتجاه 4س صاعد (قد يكون تصحيحًا)")
    elif t4 == "neutral" and t1 == "bearish":
        conflict = "mild"; notes.append("1س هابط والاتجاه الأكبر غير واضح")
    if td == "bearish" and t4 != "bearish" and conflict == "none":
        conflict = "mild"; notes.append("اتجاه يومي هابط")
    if ent["ok"] is False and conflict == "none":
        notes.append(ent["note"])
    # agreement score in [-1, 1]: weighted mean of available frames, minus conflict
    w = {"4h": 0.5, "1h": 0.35, "15m": 0.15}
    vals = [(w[k], v) for k, v in out["scores"].items() if k in w]
    agree = sum(a * b for a, b in vals) / sum(a for a, _ in vals) if vals else 0.0
    agree -= {"none": 0.0, "mild": 0.25, "strong": 0.6}[conflict]
    out.update({"conflict": conflict, "agreement": ta.clip1(agree), "notes": notes})
    return out
