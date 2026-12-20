"""V7 daily trend module (long-only Spot, recommendations/paper only). Closed DAILY candles only.
Entry signal: close > highest high of the prior N days AND close > EMA100 AND BTC daily close > EMA200.
Stop: close - atr_k * ATR14.  Exit: daily close below the prior M-day low, or stop touched.  No orders are ever placed.
Evidence status (see docs/V7_REPORT.md): positive on 2 years of real candles but NOT robust (PF<1 after removing the 3 best coins,
bootstrap CI includes 0, survivorship bias) -> ships in PAPER mode; promote to live only after out-of-sample paper evidence."""
import json, os
import numpy as np
import pandas as pd

DEFAULTS = {"mode": "paper", "N": 20, "M": 10, "atr_k": 3.0, "ema_trend": 100, "max_universe": 60, "max_risk_pct": 25.0,
            "fee_roundtrip_pct": 0.20, "slippage_pct": 0.05}


def _atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def btc_bull(btc_daily, ema_days=200):
    if btc_daily is None or len(btc_daily) < ema_days + 5:
        return False
    return bool(btc_daily.close.iloc[-1] > btc_daily.close.ewm(span=ema_days, adjust=False).mean().iloc[-1])


def entry_signal(df, bull, p=None):
    """df: CLOSED daily candles (last row = last closed day). Returns dict or None."""
    p = {**DEFAULTS, **(p or {})}
    if not bull or df is None or len(df) < max(p["N"], p["ema_trend"]) + 20:
        return None
    hi = float(df.high.iloc[-1 - p["N"]:-1].max())                # prior N days, excludes the signal day
    c = float(df.close.iloc[-1])
    if not (c > hi and c > float(df.close.ewm(span=p["ema_trend"], adjust=False).mean().iloc[-1])):
        return None
    stop = c - p["atr_k"] * float(_atr(df).iloc[-1])
    if stop <= 0 or (c - stop) / c * 100 > p["max_risk_pct"]:
        return None
    return {"entry_ref": c, "stop": stop, "risk_pct": (c - stop) / c * 100, "breakout_level": hi,
            "trail_low": float(df.low.iloc[-p["M"]:].min())}


def manage(pos, df, p=None):
    """Update one open position with CLOSED daily candles after pos['opened_day_ms']. Returns (pos, closed_record|None)."""
    p = {**DEFAULTS, **(p or {})}
    d = df[df.t > pos["opened_day_ms"]].reset_index(drop=True)
    for k in range(len(d)):
        row = d.iloc[k]
        if row.low <= pos["stop"]:
            return pos, _close(pos, min(pos["stop"], float(row.open)), int(row.t), "stop", p)
        hist = df[df.t < row.t]
        lo = float(hist.low.iloc[-p["M"]:].min())
        if row.close < lo:
            return pos, _close(pos, float(row.close), int(row.t), "trail_exit", p)
    return pos, None


def _close(pos, px, t, why, p):
    fill = pos["entry_ref"] * (1 + p["slippage_pct"] / 100)
    exit_px = px * (1 - p["slippage_pct"] / 100)
    risk = fill - pos["stop"]
    gross = exit_px - fill
    net = gross - fill * p["fee_roundtrip_pct"] / 100
    return {"symbol": pos["symbol"], "opened_day_ms": pos["opened_day_ms"], "closed_day_ms": t, "reason": why,
            "ret_pct": net / fill * 100, "r_net": net / risk if risk > 0 else None}


class TrendBook:
    """JSON state: open positions + closed trades + last processed day. Idempotent per day."""
    def __init__(self, data_dir):
        self.path = os.path.join(data_dir, "trend_book.json")
        self.s = {"open": {}, "closed": [], "last_day": None}
        try:
            with open(self.path, encoding="utf-8") as fh:
                self.s.update(json.load(fh))
        except Exception:
            pass

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(self.s, fh, ensure_ascii=False)
        os.replace(self.path + ".tmp", self.path)

    def summary(self):
        c = self.s["closed"]
        r = [x["r_net"] for x in c if x.get("r_net") is not None]
        return {"open": len(self.s["open"]), "closed": len(c), "expectancy_r": (sum(r) / len(r)) if r else None}
