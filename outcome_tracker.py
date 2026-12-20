"""Outcome tracking. ONE simulation function (`simulate_signal`) is shared by the live tracker, paper trading and the
backtester, so execution rules are identical everywhere. Rules (conservative):
 * pending entry needs a FILL; no TP credit on the fill bar; fill+stop in one bar => stop.
 * SL checked before TPs inside any bar whose order is unknown.
 * unfilled (never touched) / cancelled (stop broken or TP1 reached before fill) / expired (max hold, closed at market)
   are never counted as wins; only filled trades have PnL.
 * stops and expiry exits pay slippage; limit entries and take-profits do not. Fees/spread via cost_pct."""
import hashlib, json, os, time
import numpy as np

TERMINAL = {"tp3_hit", "stop_hit", "cancelled", "expired", "unfilled"}
SOURCES = ("live", "paper", "backtest")


def _fracs(cfg, has_tp3):
    f = list(cfg["tracker"]["tp_fractions"])
    if not has_tp3:
        f = f[:2]
    s = sum(f)
    return [x / s for x in f]


def simulate_signal(sig, bars, cfg):
    """sig: entry, stop, tp1, tp2, tp3(None ok), etype, price, cost_pct (fees+spread %), [size_usd].
    bars: CLOSED candles strictly after the signal (cols t, open, high, low, close), ascending.
    Returns dict with status/events/prices/R. Pure function: same inputs -> same outputs."""
    tr, r = cfg["tracker"], cfg["risk"]
    slip = float(r["slippage_pct"]) / 100
    entry, stop = float(sig["entry"]), float(sig["stop"])
    tps = [float(sig["tp1"]), float(sig["tp2"])] + ([float(sig["tp3"])] if sig.get("tp3") else [])
    fr = _fracs(cfg, len(tps) == 3)
    pending = sig.get("etype", "immediate") != "immediate"
    sig_px = float(sig.get("price", entry))
    cost_pct = float(sig.get("cost_pct", r["fee_roundtrip_pct"]))
    t, o, h, l, c = (bars[k].to_numpy(float) for k in ("t", "open", "high", "low", "close")) if len(bars) else (None,) * 5
    n = 0 if t is None else len(t)
    events, fill, fill_i = [], None, None
    out = {"status": "pending" if pending else "filled", "events": events, "fill_price": None, "fill_ts": None,
           "exit_price": None, "exit_ts": None, "exit_reason": None, "tp_hits": [], "bars_held": 0,
           "r_net": None, "r_gross": None, "pnl_pct": None, "entered": False, "tp1_before_sl": None,
           "cancel_reason": None}
    if not pending:
        fill = entry * (1 + slip)                           # immediate = market-like: pays slippage
        fill_i = -1
        out.update(fill_price=fill, entered=True)
        events.append((int(sig.get("signal_close_ms", 0)), "filled", fill))
    realized, remaining, hits = [], 1.0, []                  # realized: (fraction, exit price)
    stop_px = stop
    i = 0
    waited = 0
    while i < n:
        if fill is None:                                     # ---- pending
            waited += 1
            touched = (l[i] <= entry) if entry <= sig_px else (h[i] >= entry)
            if touched:
                fill = entry if entry <= sig_px else max(entry, o[i]) * (1 + slip)
                fill_i = i
                out.update(fill_price=fill, fill_ts=int(t[i]), entered=True, status="filled")
                events.append((int(t[i]), "filled", fill))
                if l[i] <= stop_px:                          # fill and stop in the same bar -> stop (conservative)
                    ex = stop_px * (1 - slip)
                    realized.append((remaining, ex)); remaining = 0.0
                    out.update(exit_price=ex, exit_ts=int(t[i]), exit_reason="stop_same_bar", status="stop_hit")
                    events.append((int(t[i]), "stop", ex)); i += 1; break
                i += 1
                continue
            if l[i] <= stop_px:
                out.update(status="cancelled", cancel_reason="stop_breached_before_fill", exit_ts=int(t[i]))
                events.append((int(t[i]), "cancelled", "stop_breached_before_fill")); break
            if h[i] >= tps[0]:
                out.update(status="cancelled", cancel_reason="tp1_reached_before_fill", exit_ts=int(t[i]))
                events.append((int(t[i]), "cancelled", "tp1_reached_before_fill")); break
            if waited >= int(tr["pending_expiry_bars"]):
                out.update(status="unfilled", exit_ts=int(t[i]))
                events.append((int(t[i]), "unfilled", "entry_not_triggered")); break
            i += 1
            continue
        # ---- filled
        if l[i] <= stop_px:
            ex = stop_px * (1 - slip)
            realized.append((remaining, ex)); remaining = 0.0
            out.update(exit_price=ex, exit_ts=int(t[i]), exit_reason="stop" if not hits else "stop_after_partial", status="stop_hit")
            events.append((int(t[i]), "stop", ex)); i += 1; break
        while len(hits) < len(tps) and h[i] >= tps[len(hits)]:
            k = len(hits)
            hits.append(tps[k]); realized.append((fr[k], tps[k])); remaining -= fr[k]
            events.append((int(t[i]), f"tp{k + 1}", tps[k]))
            out["status"] = f"tp{k + 1}_hit"
            if k == 0 and tr.get("move_stop_to_be_after_tp1"):
                stop_px = max(stop_px, fill)
        if len(hits) == len(tps):
            remaining = 0.0
            out.update(exit_price=hits[-1], exit_ts=int(t[i]), exit_reason="all_targets", status="tp3_hit" if len(tps) == 3 else "tp2_hit")
            if len(tps) == 2:
                out["status"] = "tp3_hit"                    # final target reached (TP3 absent for this signal)
            i += 1; break
        if (i - fill_i) >= int(tr["max_hold_bars"]):
            ex = c[i] * (1 - slip)
            realized.append((remaining, ex)); remaining = 0.0
            out.update(exit_price=ex, exit_ts=int(t[i]), exit_reason="max_hold", status="expired")
            events.append((int(t[i]), "expired", ex)); i += 1; break
        i += 1
    if fill is not None:
        out["bars_held"] = max(0, (i - 1) - fill_i) if fill_i >= 0 else max(0, i)
        out["tp_hits"] = [f"tp{k + 1}" for k in range(len(hits))]
        out["tp1_before_sl"] = bool(hits)
        risk_unit = fill - stop
        if risk_unit > 0 and realized:
            gross = sum(f * (px - fill) for f, px in realized)
            # unrealized remainder is valued at nothing here: status stays open until closed
            closed = remaining <= 1e-9
            cost = fill * cost_pct / 100
            if closed:
                out["r_gross"] = gross / risk_unit
                out["r_net"] = (gross - cost) / risk_unit
                out["pnl_pct"] = (gross - cost) / fill * 100
            else:
                out["partial_r_gross"] = gross / risk_unit
        out["open_fraction"] = max(0.0, remaining)
    if out["status"] in TERMINAL and fill is None:
        out["entered"] = False
    out["terminal"] = out["status"] in TERMINAL
    return out


def pnl_usd(result, size_usd):
    if size_usd and result.get("pnl_pct") is not None:
        return size_usd * result["pnl_pct"] / 100
    return None


class LiveTracker:
    """Persistent tracker for live/paper signals: re-simulates each active signal from its candles on every update
    (stateless => idempotent) and reports NEW events exactly once."""
    def __init__(self, data_dir, cfg, source="live"):
        assert source in SOURCES
        self.dir, self.cfg, self.source = data_dir, cfg, source
        os.makedirs(data_dir, exist_ok=True)
        self.path = os.path.join(data_dir, f"tracker_{source}.json")
        self.log = os.path.join(data_dir, f"outcomes_{source}.jsonl")
        self.state = self._load()

    def _load(self):
        try:
            return json.load(open(self.path, encoding="utf-8"))
        except Exception:
            return {"signals": {}}

    def _save(self):
        tmp = self.path + ".tmp"
        json.dump(self.state, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
        os.replace(tmp, self.path)

    def register(self, item, sig, signal_close_ms, meta=None):
        sid = f"{item['src']}:{item['symbol']}:{int(signal_close_ms)}"
        if sid in self.state["signals"]:
            return sid
        keep = {k: sig.get(k) for k in ("entry", "stop", "tp1", "tp2", "tp3", "etype", "price", "cost_pct", "size_usd",
                                        "risk_usd", "strategy", "strategy_key", "market_regime", "mode", "score")}
        keep.update({"signal_close_ms": int(signal_close_ms), "symbol": item["symbol"], "src": item["src"],
                     "source": self.source, "meta": meta or {}, "status": "pending" if sig.get("etype") != "immediate" else "filled",
                     "notified": [], "created": int(time.time())})
        self.state["signals"][sid] = keep
        self._save()
        return sid

    def active(self):
        return {k: v for k, v in self.state["signals"].items() if v["status"] not in TERMINAL}

    def closed(self):
        out = []
        for v in self.state["signals"].values():
            if v["status"] in TERMINAL and v.get("final"):
                out.append(v["final"])
        return out

    def update(self, fetch_bars):
        """fetch_bars(item_dict, since_ms) -> DataFrame of closed candles (t=open ms) or None. Returns new events:
        list of (signal_id, event_type, ts, price_or_reason, record)."""
        new = []
        for sid, rec in list(self.active().items()):
            try:
                bars = fetch_bars({"src": rec["src"], "symbol": rec["symbol"]}, rec["signal_close_ms"])
                if bars is None:
                    continue
                bars = bars[bars.t >= rec["signal_close_ms"]].reset_index(drop=True)
                res = simulate_signal(rec, bars, self.cfg)
            except Exception:
                continue
            for ts, typ, val in res["events"]:
                key = typ if typ not in ("cancelled",) else "cancelled"
                if key not in rec["notified"] and not (typ == "filled" and rec["etype"] == "immediate"):
                    rec["notified"].append(key)
                    new.append((sid, typ, ts, val, rec))
            rec["status"] = res["status"]
            if res["terminal"]:
                rec["final"] = self._final(sid, rec, res)
                with open(self.log, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec["final"], ensure_ascii=False) + "\n")
        self._save()
        return new

    def _final(self, sid, rec, res):
        return {"signal_id": sid, "source": self.source, "symbol": rec["symbol"], "src": rec["src"],
                "strategy": rec.get("strategy"), "market_regime": rec.get("market_regime"), "mode": rec.get("mode"),
                "score": rec.get("score"), "status": res["status"], "entered": res["entered"], "tp_hits": res["tp_hits"],
                "tp1_before_sl": res["tp1_before_sl"], "r_net": res["r_net"], "r_gross": res["r_gross"],
                "pnl_pct": res["pnl_pct"], "pnl_usd": pnl_usd(res, rec.get("size_usd")), "risk_usd": rec.get("risk_usd"),
                "size_usd": rec.get("size_usd"), "fill_price": res["fill_price"], "fill_ts": res["fill_ts"],
                "exit_price": res["exit_price"], "exit_ts": res["exit_ts"], "exit_reason": res["exit_reason"] or res["cancel_reason"],
                "bars_held": res["bars_held"], "signal_ts": rec["signal_close_ms"]}

    def active_for_portfolio(self):
        return [{"symbol": v["symbol"], "risk_usd": v.get("risk_usd") or 0.0} for v in self.active().values()]


def export_csv(records, path):
    import csv
    if not records:
        open(path, "w", encoding="utf-8").close(); return path
    keys = sorted({k for r in records for k in r})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in records:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    return path
