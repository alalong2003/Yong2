"""Entry / SL / TP1-3 / position sizing / costs (Spot, long-only) + portfolio-level risk limits.
The suggested size is an ESTIMATE for a recommendation, never an order."""
import datetime as dt
import numpy as np


def validate_spot_levels(entry, stop, tps, price=None):
    """Spot long-only sanity: 0 < stop < entry < tp1 < tp2 (< tp3). Returns list of errors (empty = ok)."""
    errs = []
    vals = [entry, stop] + [t for t in tps if t is not None]
    if any((v is None) or (not np.isfinite(v)) or v <= 0 for v in vals):
        return ["non_positive_or_nan_price"]
    if not stop < entry:
        errs.append("stop_not_below_entry")
    seq = [entry] + [t for t in tps if t is not None]
    if any(b <= a for a, b in zip(seq, seq[1:])):
        errs.append("targets_not_increasing_above_entry")
    if price is not None and price > 0 and entry > price * 1.05:
        errs.append("entry_far_above_price")
    return errs


def build_levels(a, atr1, cfg, capital=None, risk_pct=None, spread_pct=None):
    """Takes the V5 plan (entry/stop/risk/tp1/tp2, resistance) and adds TP3, entry zone, invalidation, costs, size."""
    r = cfg["risk"]
    capital = float(capital if capital is not None else cfg["capital_usd"])
    rp = float(risk_pct if risk_pct is not None else r["risk_pct"])
    entry, stop, risk = float(a["entry"]), float(a["stop"]), float(a["risk"])
    tp1, tp2 = float(a["tp1"]), float(a["tp2"])
    resistance = a.get("resistance")
    tp3, tp3_note = None, None
    raw3 = entry + float(r["tp3_r"]) * risk
    if tp2 < entry + 3 * risk * 0.999:
        tp3_note = "لا هدف ثالث: الهدف الثاني محدود بمقاومة قريبة"
    else:
        cap = float(resistance) * 0.998 if resistance else None
        cand = min(raw3, cap) if cap else raw3
        if cand > tp2 * 1.002:
            tp3 = cand
        else:
            tp3_note = "لا هدف ثالث: المقاومة تلي الهدف الثاني مباشرة"
    etype = a.get("etype", "immediate")
    z = float(r["entry_zone_atr"]) * float(atr1)
    zone = (entry - z, entry) if etype != "immediate" else (entry, entry + 0.5 * z)
    spread = float(spread_pct if spread_pct is not None else a.get("cost_pct", r["fee_roundtrip_pct"]) - r["fee_roundtrip_pct"])
    spread = max(0.0, spread)
    fee, slip = float(r["fee_roundtrip_pct"]), float(r["slippage_pct"])
    cost_pct = fee + spread + slip                      # all-in round-trip estimate, in % of notional
    cost = entry * cost_pct / 100
    risk_net = risk + cost
    rr = {k: (t - entry - cost) / risk_net for k, t in (("tp1", tp1), ("tp2", tp2), ("tp3", tp3)) if t is not None}
    risk_usd = capital * rp / 100
    size_usd = risk_usd / (risk_net / entry)
    cap_usd = capital * float(r["max_position_pct_of_capital"]) / 100
    capped = size_usd > cap_usd
    size_usd = min(size_usd, cap_usd)
    risk_usd_actual = size_usd * risk_net / entry
    cancel = (f"تُلغى الفكرة إذا أُغلقت شمعة 1س تحت {stop:.8g}" +
              ("، أو بلغ السعر الهدف الأول قبل تفعيل الدخول" if etype != "immediate" else "") +
              f"، أو لم يتفعّل الدخول خلال {cfg['tracker']['pending_expiry_bars']} ساعة" if etype != "immediate" else
              f"تُلغى الفكرة إذا أُغلقت شمعة 1س تحت {stop:.8g}")
    return {"entry": entry, "entry_zone": zone, "stop": stop, "tp1": tp1, "tp2": tp2, "tp3": tp3, "tp3_note": tp3_note,
            "risk_per_unit": risk, "rr": rr, "cost_pct": cost_pct, "fee_pct": fee, "spread_pct": spread,
            "slippage_pct": slip, "est_fees_usd": size_usd * fee / 100, "est_slippage_usd": size_usd * slip / 100,
            "risk_pct": rp, "risk_usd": risk_usd_actual, "size_usd": size_usd, "size_capped": capped,
            "size_pct_of_capital": size_usd / capital * 100, "etype": etype,
            "entry_mode": "فوري" if etype == "immediate" else "بعد تحقق شرط (أمر معلّق/إعادة اختبار)",
            "invalidation": cancel, "errors": validate_spot_levels(entry, stop, [tp1, tp2, tp3], a.get("price")),
            "note": "حجم المركز المقترح تقدير للمخاطرة وليس أمر شراء"}


def strategy_risk_pct(cfg, strategy_key):
    return float(cfg["risk"].get("per_strategy_risk_pct", {}).get(strategy_key, cfg["risk"]["risk_pct"]))


class PortfolioManager:
    """Limits across recommendations. `open_recs`: active (pending/filled) records with risk_usd and symbol.
    `closed_recs`: closed records with pnl_usd and exit_ts (ms). corr(symbolA, symbolB) -> correlation or None."""
    def __init__(self, cfg):
        self.cfg = cfg

    @staticmethod
    def _day_start(ms):
        d = dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc)
        return dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp() * 1000

    @staticmethod
    def _week_start(ms):
        d = dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc)
        d0 = dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc) - dt.timedelta(days=d.weekday())
        return d0.timestamp() * 1000

    def realized(self, closed_recs, now_ms):
        day, week = self._day_start(now_ms), self._week_start(now_ms)
        d = sum(x["pnl_usd"] for x in closed_recs if x.get("exit_ts") and x["exit_ts"] >= day and x.get("pnl_usd") is not None)
        w = sum(x["pnl_usd"] for x in closed_recs if x.get("exit_ts") and x["exit_ts"] >= week and x.get("pnl_usd") is not None)
        return d, w

    def halted(self, closed_recs, now_ms):
        r, cap = self.cfg["risk"], float(self.cfg["capital_usd"])
        d, w = self.realized(closed_recs, now_ms)
        if d <= -cap * r["daily_loss_limit_pct"] / 100:
            return True, f"حد الخسارة اليومي ({r['daily_loss_limit_pct']}%) تجاوز: {d:.2f}$"
        if w <= -cap * r["weekly_loss_limit_pct"] / 100:
            return True, f"حد الخسارة الأسبوعي ({r['weekly_loss_limit_pct']}%) تجاوز: {w:.2f}$"
        return False, ""

    def check(self, cand, open_recs, closed_recs, now_ms, corr=None):
        """cand: dict(symbol, risk_usd). Returns (ok, reasons)."""
        r, cap = self.cfg["risk"], float(self.cfg["capital_usd"])
        reasons = []
        h, why = self.halted(closed_recs, now_ms)
        if h:
            reasons.append("risk_halt: " + why)
        if len(open_recs) >= r["max_open_signals"]:
            reasons.append(f"max_open_signals ({r['max_open_signals']})")
        open_risk = sum(x.get("risk_usd", 0.0) for x in open_recs) + cand.get("risk_usd", 0.0)
        if open_risk > cap * r["max_total_open_risk_pct"] / 100:
            reasons.append(f"max_total_open_risk ({r['max_total_open_risk_pct']}%): {open_risk / cap * 100:.1f}%")
        if any(x["symbol"] == cand["symbol"] for x in open_recs):
            reasons.append("duplicate_symbol_active")
        if corr is not None:
            n_corr = 0
            for x in open_recs:
                c = corr(cand["symbol"], x["symbol"])
                if c is not None and c >= r["corr_threshold"]:
                    n_corr += 1
            if n_corr >= r["max_correlated_positions"]:
                reasons.append(f"correlated_exposure: {n_corr} مفتوحة مترابطة ≥ {r['corr_threshold']}")
        return (not reasons), reasons


def return_correlation(close_a, close_b, bars=72):
    """Correlation of 1h returns over the last `bars` closed bars (None if insufficient/degenerate)."""
    a, b = np.asarray(close_a, float), np.asarray(close_b, float)
    n = min(len(a), len(b), bars + 1)
    if n < 30:
        return None
    ra, rb = np.diff(a[-n:]) / a[-n:-1], np.diff(b[-n:]) / b[-n:-1]
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])
