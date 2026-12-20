"""Independent V7 backtest engine (offline, read-only). Replays CLOSED candles bar by bar:
 decision at time T sees only candles whose close time <= T (no look-ahead); outcomes come from the SAME
 `simulate_signal` used by the live tracker (SL-before-TP in one candle, fill+stop same bar -> stop, fees+slippage).
 One generation pass runs V7 in shadow mode and stores `would_reject` codes, so "V5-equivalent" (everything V5 issues),
 "V7 gated" (only signals with no soft rejection) and per-filter attribution come from the SAME candidates."""
import hashlib, json, os, time
import numpy as np
import pandas as pd
from . import ta
from . import indicators_ext as XI
from .config import config_hash
from .engine_loader import load_engine, engine_path
from .market_regime import classify_btc
from .metrics import compute_metrics, breakdown
from .outcome_tracker import simulate_signal, pnl_usd
from .risk_manager import PortfolioManager, return_correlation
from .signal_engine import SignalEngine

H = 3_600_000
COLS = ["t", "open", "high", "low", "close", "volume"]


# ------------------------------------------------------------------ data
def load_candles_csv(path):
    """Binance kline CSV (with or without header). Returns closed candles: t(open ms), open, high, low, close, volume."""
    raw = pd.read_csv(path, header=None, encoding="utf-8")
    if not str(raw.iloc[0, 0]).replace(".", "").isdigit():
        raw = pd.read_csv(path, encoding="utf-8")
        raw.columns = [str(c).lower() for c in raw.columns]
        if "open_time" in raw.columns:
            raw = raw.rename(columns={"open_time": "t"})
        elif "timestamp" in raw.columns:
            raw = raw.rename(columns={"timestamp": "t"})
        df = raw[COLS].copy()
        for name in ("taker_buy_base", "taker_buy_base_asset_volume"):
            if name in raw.columns:
                df["taker_buy_base"] = raw[name]
    else:
        df = raw.iloc[:, :6].copy(); df.columns = COLS
        if raw.shape[1] >= 10:
            df["taker_buy_base"] = raw.iloc[:, 9]                    # Binance kline field 9: taker buy base asset volume
    for c in COLS + (["taker_buy_base"] if "taker_buy_base" in df.columns else []):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    t = df.t
    if t.max() > 1e15:
        df["t"] = (t // 1000)                         # microseconds (new Binance dumps) -> ms
    return df.dropna(subset=COLS).drop_duplicates("t").sort_values("t").reset_index(drop=True)


def fingerprint(data):
    h = hashlib.sha256()
    for sym in sorted(data):
        for tf in sorted(k for k in data[sym] if isinstance(data[sym][k], pd.DataFrame)):
            d = data[sym][tf]
            h.update(f"{sym}|{tf}|{len(d)}|{int(d.t.iloc[0])}|{int(d.t.iloc[-1])}".encode())
            h.update(np.ascontiguousarray(d.close.to_numpy(float)).tobytes())
    return h.hexdigest()


def split_bounds(start_ms, end_ms, train=0.6, val=0.2):
    """Chronological, non-overlapping Train / Validation / OOS."""
    span = end_ms - start_ms
    a, b = start_ms + int(span * train), start_ms + int(span * (train + val))
    return {"train": (start_ms, a), "validation": (a, b), "oos": (b, end_ms)}


# ------------------------------------------------------------------ engine
class Backtester:
    def __init__(self, cfg, data, btc="BTCUSDT", engine=None, window=250, calibrator=None):
        """data: {symbol: {"src": "spot"|"alpha", "1h": df, "15m": df|None}} (closed candles only)."""
        self.cfg, self.data, self.btc, self.window = cfg, data, btc, window
        e = cfg["engine"]
        self.E = engine or load_engine(e.get("filter_mode"), e.get("opt_preset"))
        self.sig = SignalEngine(cfg, self.E, calibrator)
        self.h4 = {s: ta.resample_ohlcv(d["1h"], 240) for s, d in data.items()}
        self._t1 = {s: d["1h"].t.to_numpy() for s, d in data.items()}
        self._t4 = {s: v.t.to_numpy() for s, v in self.h4.items()}
        self._t15 = {s: d["15m"].t.to_numpy() for s, d in data.items() if d.get("15m") is not None}

    # ---- causal slices: only candles CLOSED at or before T
    def view(self, sym, T):
        d = self.data[sym]
        n1 = int(np.searchsorted(self._t1[sym], T - H, side="right"))          # open time <= T-1h  <=> closes <= T
        h1 = d["1h"].iloc[max(0, n1 - self.window):n1].reset_index(drop=True)
        n4 = int(np.searchsorted(self._t4[sym], T - 4 * H, side="right"))
        h4 = self.h4[sym].iloc[max(0, n4 - self.window):n4].reset_index(drop=True)
        h15 = None
        if sym in self._t15:
            n15 = int(np.searchsorted(self._t15[sym], T - 15 * 60_000, side="right"))
            h15 = d["15m"].iloc[max(0, n15 - self.window):n15].reset_index(drop=True)
        return h1, h4, h15

    def btc_ctx(self, T):
        if self.btc not in self.data:
            return None, None
        h1, h4, _ = self.view(self.btc, T)
        if len(h1) < 60 or len(h4) < 60:
            return None, None
        c = h1.close
        ch1, ch4 = (c.iloc[-1] / c.iloc[-2] - 1) * 100, (c.iloc[-1] / c.iloc[-5] - 1) * 100
        E = self.E
        level = ("crash" if ch1 <= E.BTC_CRASH_1H or ch4 <= E.BTC_CRASH_4H else
                 "drop" if ch1 <= E.BTC_DROP_1H or ch4 <= E.BTC_DROP_4H else "ok")
        v5 = {"level": level, "ch1": float(ch1), "ch4": float(ch4)}
        if E.FILTER_MODE != "baseline":
            try:
                v5.update(E.btc_regime(h1, h4))
            except Exception:
                pass
        return v5, classify_btc(h1, h4, self.cfg["regime"])

    # ---- phase 1: candidate generation (shadow pass, no portfolio state)
    def generate(self, symbols=None, start_ms=None, end_ms=None, step_bars=1, progress=None):
        out, stats = [], {"evaluated": 0, "none": 0, "reject": 0, "issue": 0, "reject_reasons": {}}
        for sym in (symbols or list(self.data)):
            d = self.data[sym]
            ts = d["1h"].t.to_numpy()
            warm = (self.cfg['data_quality']['min_bars'] * 4 + 8) * H          # 4h history must satisfy data-quality min_bars
            lo = (start_ms if start_ms is not None else int(ts[0]) + warm)
            hi = end_ms if end_ms is not None else int(ts[-1]) + H
            Ts = [int(t) + H for t in ts if lo <= int(t) + H <= hi][::step_bars]
            item = {"symbol": sym, "src": d.get("src", "spot")}
            prof = self.E.PROFILES[item["src"]]
            for T in Ts:
                h1, h4, h15 = self.view(sym, T)
                if len(h1) < 60 or len(h4) < 60:
                    continue
                v5, b6 = self.btc_ctx(T)
                if v5 and v5["level"] == "crash":                      # V5's BTC crash guard stays
                    continue
                stats["evaluated"] += 1
                try:
                    D = self.sig.evaluate(item, h1, h4, h15, None, v5, b6, None, None, prof, None, T, (), (), None, False, "shadow")
                except Exception as exc:
                    stats["reject_reasons"][f"error:{type(exc).__name__}"] = stats["reject_reasons"].get(f"error:{type(exc).__name__}", 0) + 1
                    continue
                stats[D["status"]] += 1
                if D["status"] == "reject":
                    code = D["reasons"][0][0] if D["reasons"] else "?"
                    stats["reject_reasons"][code] = stats["reject_reasons"].get(code, 0) + 1
                origin = "v5"
                if D["status"] != "issue" and self.cfg["confluence"]["mode"] != "off":
                    D2 = self.sig.evaluate_confluence(item, h1, h4, h15, v5, b6, None, None, T, (), (), None, False, "shadow")
                    stats["confluence_" + D2["status"]] = stats.get("confluence_" + D2["status"], 0) + 1
                    if D2["status"] == "issue":
                        D, origin = D2, "confluence"
                if D["status"] != "issue":
                    continue
                s = D["signal"]
                out.append({"symbol": sym, "src": item["src"], "signal_ms": T, "sig": s, "cooldown_h": prof["cooldown_h"], "origin": origin,
                            "would_reject": [c for c, _ in D["would_reject"]], "v5_score": D["v5"]["score"],
                            "v7_score": s["v7_score"], "strategy": s.get("strategy"), "strategy_key": s["strategy_key"],
                            "regime": s.get("market_regime"), "mode": s.get("mode"),
                            "ext": XI.signal_vector({k: dict(v, relevant=v["relevant"]) for k, v in D["v7"]["ext"].items()}) if D["v7"].get("ext") else {}})
            if progress:
                progress(sym)
        self.gen_stats = stats
        return out

    # ---- outcome of one candidate
    def outcome(self, c):
        d = self.data[c["symbol"]]["1h"]
        i = int(np.searchsorted(self._t1[c["symbol"]], c["signal_ms"], side="left"))
        horizon = self.cfg["tracker"]["pending_expiry_bars"] + self.cfg["tracker"]["max_hold_bars"] + 5
        bars = d.iloc[i:i + horizon].reset_index(drop=True)             # bars opening at/after the signal close
        s = dict(c["sig"], signal_ms=c["signal_ms"], signal_close_ms=c["signal_ms"])
        res = simulate_signal(s, bars, self.cfg)
        res["bars_available"] = len(bars)
        res["complete"] = bool(res["terminal"])
        return res

    # ---- phase 2: portfolio pass + metrics
    def run(self, candidates, apply_portfolio=None, variant="v5_equiv", min_score=None, exclude_codes=(), origin="v5"):
        """variant: v5_equiv = every issued signal | v7_gated = only signals with no soft rejection (V7 policy ON)."""
        apply_portfolio = (self.cfg["gating"] == "on") if apply_portfolio is None else apply_portfolio
        pm, cfg = PortfolioManager(self.cfg), self.cfg
        sel = []
        for c in sorted(candidates, key=lambda c: (c["signal_ms"], -c["v7_score"])):
            if origin != "all" and c.get("origin", "v5") != origin:
                continue
            codes = [x for x in c["would_reject"] if x not in exclude_codes]
            if variant == "v7_gated" and codes:
                continue
            if min_score is not None and c["v7_score"] < min_score:
                continue
            sel.append(c)
        accepted, closed, skipped = [], [], {}
        last_issue, cache = {}, {}

        def corr(a, b, T):
            try:
                ha, hb = self.view(a, T)[0].close, self.view(b, T)[0].close
                return return_correlation(ha.to_numpy(), hb.to_numpy())
            except Exception:
                return None
        for c in sel:
            T, sym = c["signal_ms"], c["symbol"]
            if T - last_issue.get(sym, -1e18) < c["cooldown_h"] * H:
                skipped["cooldown"] = skipped.get("cooldown", 0) + 1; continue
            open_recs = [a for a in accepted if a["end_ts"] > T]
            if any(a["symbol"] == sym for a in open_recs):
                skipped["duplicate_symbol_active"] = skipped.get("duplicate_symbol_active", 0) + 1; continue
            if apply_portfolio:
                ok, why = pm.check({"symbol": sym, "risk_usd": c["sig"]["risk_usd"]},
                                   [{"symbol": a["symbol"], "risk_usd": a["risk_usd"]} for a in open_recs],
                                   [a for a in accepted if a["end_ts"] <= T], T, lambda x, y: corr(x, y, T))
                if not ok:
                    k = why[0].split(" ")[0].split(":")[0]
                    skipped[k] = skipped.get(k, 0) + 1; continue
            res = self.outcome(c)
            if not res["complete"]:
                skipped["incomplete_at_data_end"] = skipped.get("incomplete_at_data_end", 0) + 1; continue
            size = c["sig"].get("size_usd") or 0.0
            last_ts = res["events"][-1][0] if res["events"] else T
            end_ts = int(res["exit_ts"] or last_ts or T)
            p = pnl_usd(res, size)
            cost = float(c["sig"].get("cost_pct", 0.0))
            rec = {"symbol": sym, "src": c["src"], "signal_ts": T, "strategy": c["strategy"], "strategy_key": c["strategy_key"],
                   "regime": c["regime"], "mode": c["mode"], "status": res["status"], "entered": bool(res["entered"]),
                   "r_net": res["r_net"], "r_gross": res["r_gross"], "pnl_usd": p, "risk_usd": c["sig"]["risk_usd"],
                   "size_usd": size, "fees_usd": (size * cost / 100) if res["entered"] else 0.0,
                   "exit_ts": res["exit_ts"], "end_ts": end_ts, "bars_held": res["bars_held"],
                   "tp1_before_sl": res["tp1_before_sl"], "tp_hits": len(res["tp_hits"]), "exit_reason": res["exit_reason"] or res["cancel_reason"],
                   "v5_score": c["v5_score"], "v7_score": c["v7_score"], "origin": c.get("origin", "v5"), "would_reject": ",".join(c["would_reject"]),
                   "period": c.get("period")}
            accepted.append(rec)
            last_issue[sym] = T
        df = pd.DataFrame(accepted)
        if len(df):
            df["gross_usd"] = df.pnl_usd.fillna(0) + df.fees_usd
            df["month"] = pd.to_datetime(df.signal_ts, unit="ms", utc=True).dt.strftime("%Y-%m")
        return df, skipped

    # ---- reporting
    def metrics(self, df):
        return compute_metrics(df, capital=self.cfg["capital_usd"]) if len(df) else {"signals": 0, "trades": 0, "reliable": False}


def attribute_filters(bt, candidates, codes=None):
    """For each V7 soft filter code: what happens to the trades it WOULD remove (are they mostly losers or winners?)
    and what V7-gated equals without that filter. Removing signals is NOT a merit by itself: compare expectancy/PF."""
    base_df, _ = bt.run(candidates, apply_portfolio=False, variant="v5_equiv")
    allcodes = codes or sorted({x for c in candidates for x in c["would_reject"]})
    rows = {}
    for code in allcodes:
        hit = [c for c in candidates if code in c["would_reject"]]
        d_removed, _ = bt.run(hit, apply_portfolio=False, variant="v5_equiv")
        m_rem, m_all = bt.metrics(d_removed), bt.metrics(base_df)
        rows[code] = {"signals_affected": len(hit), "removed_trades": m_rem.get("trades", 0),
                      "removed_expectancy_r": m_rem.get("expectancy_r"), "removed_pf": m_rem.get("profit_factor"),
                      "removed_win_rate_pct": m_rem.get("win_rate_pct"), "all_expectancy_r": m_all.get("expectancy_r"),
                      "verdict": _verdict(m_rem, m_all)}
    return rows


def _verdict(rem, allm):
    n = rem.get("trades", 0)
    if n < 30:
        return "عينة غير كافية (<30): لا حكم"
    if rem.get("expectancy_r", 0) < min(0.0, allm.get("expectancy_r", 0)):
        return "يبدو مفيدًا: الصفقات المحذوفة أسوأ (يحتاج تأكيدًا خارج العينة)"
    if rem.get("expectancy_r", 0) > allm.get("expectancy_r", 0):
        return "يحذف صفقات أفضل من المتوسط: يقلل الفرص دون فائدة ظاهرة"
    return "أثر محايد"


# ------------------------------------------------------------------ saved, reproducible runs
def save_run(out_dir, name, cfg, data, bt, params, results, trades_df=None):
    os.makedirs(out_dir, exist_ok=True)
    meta = {"name": name, "created_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "config_hash": config_hash(cfg),
            "data_fingerprint": fingerprint(data), "engine_sha256": hashlib.sha256(open(engine_path(), "rb").read()).hexdigest(),
            "v7_version": cfg.get("version"), "params": params, "gen_stats": getattr(bt, "gen_stats", None),
            "disclaimer": "نتائج محاكاة على بيانات تاريخية بعد الرسوم والانزلاق؛ لا تضمن أداءً مستقبليًا."}
    path = os.path.join(out_dir, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": results}, f, ensure_ascii=False, indent=1, default=str)
    if trades_df is not None and len(trades_df):
        trades_df.to_csv(os.path.join(out_dir, f"{name}_trades.csv"), index=False, encoding="utf-8")
    return path
