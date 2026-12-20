"""regime.py — تصنيف حالة السوق على شموع 4س المغلقة: detect_regime, btc_state, LABEL_AR, UNCERTAIN.
الواجهة التي يتوقعها bot_optimized_v5.py:
  detect_regime(h4, btc_ctx=None) -> {"regime": BULLISH|BEARISH|SIDEWAYS|HIGH_VOLATILITY|UNCERTAIN, "confidence": 0-100, "metrics": {...}}
  btc_state(btc_h4) -> dict يُمرَّر لاحقًا كـ btc_ctx
القواعد (عتبات أولية غير مُعايَرة على بيانات حقيقية؛ V5 يستخدم هذه الحالة للتسجيل فقط ما دام REGIME_MODE=shadow):
  HIGH_VOLATILITY: ATR% في أعلى 10% من آخر 120 شمعة وأكبر من 1.5× الوسيط.
  BULLISH/BEARISH: 4 شروط اتجاه (السعر فوق/تحت EMA50، EMA20 فوق/تحت EMA50، ميل EMA50 على 10 شموع، السعر فوق/تحت EMA200) بعدد ≥3 مع ADX ≥ 18 ونسبة كفاءة Kaufman ≥ 0.2 على 30 شمعة (تمنع تسمية التذبذب الجانبي اتجاهًا).
  SIDEWAYS: ADX < 20 وتوازن الشروط (|النقاط| ≤ 1).  غير ذلك UNCERTAIN."""
import numpy as np
import pandas as pd
from indicators import ema, atr

UNCERTAIN = "UNCERTAIN"
LABEL_AR = {"BULLISH": "صاعد", "BEARISH": "هابط", "SIDEWAYS": "عرضي", "HIGH_VOLATILITY": "تذبذب عالٍ", "UNCERTAIN": "غير مؤكد"}


def _adx(df, n=14):
    up, dn = df.high.diff(), -df.low.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n).replace(0, np.nan)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0.0)


def _res(label, conf, metrics):
    return {"regime": label, "confidence": int(max(0, min(100, round(conf)))), "metrics": {k: (None if v is None else float(v)) for k, v in metrics.items()}}


def detect_regime(h4, btc_ctx=None):
    if h4 is None or len(h4) < 60:
        return _res(UNCERTAIN, 0, {})
    c = h4.close.astype(float)
    px = float(c.iloc[-1])
    e20, e50 = ema(c, 20), ema(c, 50)
    e200 = ema(c, 200) if len(c) >= 200 else None
    a = atr(h4)
    atr_pct = (a / c * 100)
    cur, med = float(atr_pct.iloc[-1]), float(atr_pct.iloc[-120:].median())
    pct = float((atr_pct.iloc[-120:] <= cur).mean() * 100)
    adx = float(_adx(h4).iloc[-1])
    slope = float((e50.iloc[-1] - e50.iloc[-11]) / max(float(a.iloc[-1]), 1e-12))
    pts = [1 if px > e50.iloc[-1] else -1, 1 if e20.iloc[-1] > e50.iloc[-1] else -1, 1 if slope > 0.3 else -1 if slope < -0.3 else 0]
    if e200 is not None:
        pts.append(1 if px > e200.iloc[-1] else -1)
    score = int(sum(pts))
    path = float(c.diff().abs().iloc[-30:].sum())
    er = float(abs(c.iloc[-1] - c.iloc[-31]) / path) if path > 0 else 0.0          # Kaufman efficiency ratio: 1 = straight line, 0 = pure chop
    metrics = {"efficiency_ratio": er, "adx": adx, "atr_pct": cur, "atr_pct_rank": pct, "ema50_slope_atr": slope, "score": score, "n_checks": len(pts)}
    need = 3 if e200 is not None else 2
    if pct >= 90 and cur > 1.5 * med:
        res = _res("HIGH_VOLATILITY", 50 + (pct - 90) * 4, metrics)
    elif score >= need and adx >= 18 and er >= 0.2:
        res = _res("BULLISH", 50 + 10 * (score - need) + min(30, (adx - 18) * 1.5), metrics)
    elif score <= -need and adx >= 18 and er >= 0.2:
        res = _res("BEARISH", 50 + 10 * (-score - need) + min(30, (adx - 18) * 1.5), metrics)
    elif adx < 20 and abs(score) <= 1:
        res = _res("SIDEWAYS", 50 + (20 - adx) * 2, metrics)
    else:
        res = _res(UNCERTAIN, 30, metrics)
    if btc_ctx and isinstance(btc_ctx, dict) and res["regime"] in ("BULLISH", "SIDEWAYS"):
        if btc_ctx.get("regime") == "BEARISH":                     # عملة صاعدة بينما BTC هابط: ثقة أقل
            res["confidence"] = max(0, res["confidence"] - 10)
            res["metrics"]["btc_penalty"] = 10.0
    return res


def btc_state(btc_h4):
    """سياق BTC لتمريره إلى detect_regime للعملات الأخرى."""
    r = detect_regime(btc_h4, None)
    ret24 = None
    if btc_h4 is not None and len(btc_h4) > 7:
        ret24 = float((btc_h4.close.iloc[-1] / btc_h4.close.iloc[-7] - 1) * 100)      # 6 شموع 4س = 24 ساعة
    return {"regime": r["regime"], "confidence": r["confidence"], "ret_24h": None if ret24 is None else round(ret24, 2)}
