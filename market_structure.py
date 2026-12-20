"""Market structure from CONFIRMED swings only (a pivot needs `right` later closed bars) -> no look-ahead."""
import numpy as np


def swing_points(df, left=3, right=3):
    h, l = df.high.to_numpy(float), df.low.to_numpy(float)
    highs, lows = [], []
    for i in range(left, len(df) - right):
        if h[i] >= h[i - left:i].max() and h[i] > h[i + 1:i + right + 1].max():
            highs.append((i, float(h[i])))
        if l[i] <= l[i - left:i].min() and l[i] < l[i + 1:i + right + 1].min():
            lows.append((i, float(l[i])))
    return highs, lows


def analyze_structure(df, left=3, right=3, recent=3):
    highs, lows = swing_points(df, left, right)
    out = {"trend": "range", "labels": [], "bos": None, "choch": None, "swing_high": highs[-1][1] if highs else None,
           "swing_low": lows[-1][1] if lows else None, "score": 0.0, "n_highs": len(highs), "n_lows": len(lows)}
    if len(highs) < 2 or len(lows) < 2:
        return out
    hh, hl = highs[-1][1] > highs[-2][1], lows[-1][1] > lows[-2][1]
    out["labels"] = ["HH" if hh else "LH", "HL" if hl else "LL"]
    out["trend"] = "up" if (hh and hl) else "down" if (not hh and not hl) else "range"
    c = df.close.iloc[-recent:]
    up_break, dn_break = bool((c > highs[-1][1]).any()), bool((c < lows[-1][1]).any())
    if out["trend"] == "up":
        out["bos"] = "bullish" if up_break else None
        out["choch"] = "bearish" if dn_break else None
    elif out["trend"] == "down":
        out["bos"] = "bearish" if dn_break else None
        out["choch"] = "bullish" if up_break else None
    s = {"up": 0.6, "down": -0.6, "range": 0.0}[out["trend"]]
    s += {"bullish": 0.3, "bearish": -0.3, None: 0.0}[out["bos"]]
    s += {"bullish": 0.4, "bearish": -0.5, None: 0.0}[out["choch"]]
    out["score"] = float(max(-1.0, min(1.0, s)))
    return out
