"""Candle patterns on CLOSED candles. Supportive evidence only: never sufficient on its own."""


def _parts(o, h, l, c):
    body, rng = abs(c - o), h - l
    return body, rng, h - max(o, c), min(o, c) - l


def detect_patterns(df):
    if len(df) < 8:
        return []
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    b1, r1, u1, w1 = _parts(o[-1], h[-1], l[-1], c[-1])
    b0 = abs(c[-2] - o[-2])
    found = []
    if c[-2] < o[-2] and c[-1] > o[-1] and o[-1] <= c[-2] and c[-1] >= o[-2] and b1 > b0:
        found.append("bullish_engulfing")
    if c[-2] > o[-2] and c[-1] < o[-1] and o[-1] >= c[-2] and c[-1] <= o[-2] and b1 > b0:
        found.append("bearish_engulfing")
    if r1 > 0:
        if w1 >= 2 * max(b1, 1e-12) and w1 >= 0.6 * r1 and u1 <= 0.25 * r1:
            found.append("bullish_pin_bar")
            if c[-1] < c[-6]:
                found.append("hammer")
        if u1 >= 2 * max(b1, 1e-12) and u1 >= 0.6 * r1 and w1 <= 0.25 * r1:
            found.append("bearish_pin_bar")
            if c[-1] > c[-6]:
                found.append("shooting_star")
    if h[-1] <= h[-2] and l[-1] >= l[-2]:
        found.append("inside_bar")
    return found


BULL_WEIGHT = {"bullish_engulfing": 1.0, "bullish_pin_bar": 0.8, "hammer": 0.8, "inside_bar": 0.2}
BEAR_WEIGHT = {"bearish_engulfing": 1.0, "bearish_pin_bar": 0.8, "shooting_star": 0.8}


def candle_confirmation(df):
    """score in [-1, 1]; max() not sum so a hammer that is also a pin bar is not counted twice."""
    pats = detect_patterns(df)
    bull = max([BULL_WEIGHT.get(p, 0) for p in pats] or [0.0])
    bear = max([BEAR_WEIGHT.get(p, 0) for p in pats] or [0.0])
    return {"patterns": pats, "score": float(max(-1.0, min(1.0, bull - bear))), "note": "تأكيد مساند فقط"}


def detect_patterns_ext(df):
    """Additional 3-candle/indecision patterns on CLOSED candles: morning_star, evening_star, doji (existing detect_patterns unchanged)."""
    if len(df) < 8:
        return []
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    found = []
    rng = h - l
    body = abs(c - o)
    if rng[-1] > 0 and body[-1] <= 0.1 * rng[-1]:
        found.append("doji")
    big0 = body[-3] >= 0.5 * max(rng[-3], 1e-12)
    small1 = body[-2] <= 0.4 * max(body[-3], 1e-12)
    if c[-3] < o[-3] and big0 and small1 and c[-1] > o[-1] and c[-1] > (o[-3] + c[-3]) / 2 and max(o[-2], c[-2]) < o[-3]:
        found.append("morning_star")
    if c[-3] > o[-3] and big0 and small1 and c[-1] < o[-1] and c[-1] < (o[-3] + c[-3]) / 2 and min(o[-2], c[-2]) > o[-3]:
        found.append("evening_star")
    return found
