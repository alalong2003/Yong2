"""Strategy 7 — INDICATOR CONFLUENCE. A long signal is produced when many INDEPENDENT indicator clusters agree, across several families.
Rules (all must hold; none is a single indicator):
  1. trend gate: 1h and 4h closes above their EMA50 (Spot long-only, trend-following);
  2. votes: every indicator is mapped to a cluster (same-information indicators = ONE vote, weighted mean inside the cluster);
     bullish clusters >= min_bull_clusters, bearish clusters <= max_bear_clusters;
  3. families: at least one bullish cluster in EACH required group (trend, momentum, volume) — agreement inside one family is not enough;
  4. Signal Score >= min_score (the usual weighted score over all groups) and regime/MTF/liquidity/volatility/fakeout/BTC gates;
  5. last CLOSED 1h candle bullish; a valid Spot plan (stop 0.8-3.5 ATR, room to resistance >= min_room_r) with costs.
Untested on real data: default mode is `paper` (tracked, not sent). Switch to `live` only after a real backtest/paper record supports it."""
import numpy as np
from . import ta, scoring, indicators_ext as XI
from .data_quality import validate_klines
from .filters import (liquidity_filter, volume_confirmation, volatility_filter, breakout_quality,
                      momentum_confirmation, structure_and_candles)
from .market_regime import classify_regime, LABELS_AR
from .mtf import analyze_mtf
from .risk_manager import build_levels, strategy_risk_pct, PortfolioManager

H1_MS = 3_600_000
LABEL = "توافق المؤشرات (Confluence)"


def cluster_votes(evid, cfg_c):
    """evid: {group: [(cluster, value, text[, weight])]} -> list of {group, cluster, value, text} (one per cluster)."""
    votes = []
    for g, items in evid.items():
        by = {}
        for it in items:
            if it[1] is None or not np.isfinite(it[1]):
                continue
            by.setdefault(it[0], []).append(it)
        for cl, its in by.items():
            ws = [float(i[3]) if len(i) > 3 else 1.0 for i in its]
            val = float(np.average([i[1] for i in its], weights=ws))
            best = max(its, key=lambda i: abs(i[1]))
            votes.append({"group": g, "cluster": cl, "value": val, "text": best[2]})
    return votes


def decide(votes, cfg_c):
    """Pure decision rule on cluster votes. Returns (ok, reasons, summary)."""
    bull = [v for v in votes if v["value"] >= cfg_c["bull_threshold"]]
    bear = [v for v in votes if v["value"] <= cfg_c["bear_threshold"]]
    groups_bull = {v["group"] for v in bull}
    missing = [g for g in cfg_c["required_groups"] if g not in groups_bull]
    why = []
    if len(bull) < cfg_c["min_bull_clusters"]:
        why.append(f"عناقيد صاعدة {len(bull)} < {cfg_c['min_bull_clusters']}")
    if len(bear) > cfg_c["max_bear_clusters"]:
        why.append(f"عناقيد معارضة {len(bear)} > {cfg_c['max_bear_clusters']}")
    if missing:
        why.append("لا توافق في عائلات: " + ",".join(missing))
    return (not why), why, {"n_clusters": len(votes), "bull": len(bull), "bear": len(bear), "groups_bull": sorted(groups_bull),
                            "bull_items": sorted(bull, key=lambda v: -v["value"]), "bear_items": sorted(bear, key=lambda v: v["value"])}


def evaluate(se, item, h1, h4, h15=None, btc_v5=None, btc6=None, book_levels=None, prof=None, now_ms=None,
             closed_recs=(), open_recs=(), corr=None, feed_fault=False, gating=None):
    cfg, E = se.cfg, se.E
    cc = cfg["confluence"]
    gating = gating or cfg["gating"]
    prof = prof or E.PROFILES[item["src"]]
    sig_close = int(h1.t.iloc[-1]) + H1_MS if len(h1) else 0
    D = {"symbol": item["symbol"], "src": item["src"], "status": "none", "stage": None, "reasons": [], "would_reject": [],
         "signal_close_ms": sig_close, "gating": gating, "origin": "confluence"}

    def reject(stage, code, text):
        D.update(status="reject", stage=stage); D["reasons"].append((code, text)); return D
    if cc["mode"] == "off":
        return D
    if feed_fault:
        return reject("system", "data_fault", "عطل في جلب البيانات من Binance")
    for name, df, iv in (("1h", h1, "1h"), ("4h", h4, "4h")):
        v = validate_klines(df, iv, now_ms, cfg["data_quality"])
        if not v["ok"]:
            return reject("data_quality", "data_quality", f"بيانات {name} غير موثوقة: {','.join(v['errors'])}")
    h15 = h15 if (h15 is not None and validate_klines(h15, "15m", now_ms, dict(cfg["data_quality"], min_bars=60))["ok"]) else None
    pm = PortfolioManager(cfg)
    halted, why = pm.halted(list(closed_recs), now_ms if now_ms is not None else sig_close)
    if halted:
        return reject("portfolio", "risk_halt", why)
    if (btc_v5 or {}).get("level") == "crash":
        return D

    px = float(h1.close.iloc[-1]); atr1 = float(ta.atr(h1).iloc[-1])
    # 1. trend gate + closed-candle confirmation (cheap, before any heavy computation)
    if not (px > ta.ema(h1.close, 50).iloc[-1] and h4.close.iloc[-1] > ta.ema(h4.close, 50).iloc[-1]):
        return D
    if not h1.close.iloc[-1] > h1.open.iloc[-1]:
        return D
    regime = classify_regime(h4, h1, cfg["regime"])
    if regime["label"] in cc["forbidden_regimes"]:
        return D
    mtf = analyze_mtf(h4, h1, h15, None, cfg["mtf"])
    if mtf["conflict"] == "strong":
        return D
    s1, s4, cand = structure_and_candles(h1, h4, h15)
    mom = momentum_confirmation(h1)
    vol = volume_confirmation(h1, ["momentum_continuation"], cfg)
    vty = volatility_filter(h1, cfg)
    bq = breakout_quality(h1)
    if vty.get("reject") or vol.get("reject") or (bq and bq.get("fakeout")):
        return D
    ext = XI.compute_ext(h1, "confluence", False, cfg, book_levels, atr1)

    # 2-4. evidence -> cluster votes -> agreement rule
    evid = {g: [] for g in scoring.GROUPS}
    evid["momentum"] = list(mom["evidence"])
    evid["trend_alignment"] = se._ev_trend(h1, h4, {}, False, s1, s4)
    evid["volume"] = [("rvol", vol["value"], vol["text"])] + se._ev_flow(h1)
    evid["market_structure"] = [("structure1h", s1["score"], "بنية 1س"), ("structure4h", 0.5 * s4["score"], "بنية 4س"), ("candle", 0.5 * cand["score"], "شموع")]
    if bq and bq.get("value") is not None:
        evid["market_structure"].append(("breakout", bq["value"], bq["text"]))
    evid["mtf_agreement"] = [("mtf", mtf["agreement"], "توافق الأطر")]
    evid["market_regime"] = [("regime", {"strong_bullish": 0.8, "bullish": 0.5}.get(regime["label"], 0.0), LABELS_AR[regime["label"]])]
    if btc6:
        evid["btc_context"] = [("btc", {"strong_bullish": 0.6, "bullish": 0.4, "strong_bearish": -0.6, "bearish": -0.4}.get(btc6["label"], 0.0), "BTC")]
    for g, items in XI.score_evidence({k: dict(e, in_score=e["relevant"]) for k, e in ext.items()}).items():
        evid[g] = list(evid.get(g, [])) + items
    votes = cluster_votes(evid, cc)
    ok, why_not, summ = decide(votes, cc)
    if not ok:
        D["agreement"] = summ
        return D
    sc = scoring.score_signal(evid, cfg["weights"])
    if sc["signal_score"] < cc["min_score"]:
        return D

    # 5. plan (Spot long): stop below the last confirmed swing low, bounded in ATR; resistance gives the room
    sw = s1.get("swing_low")
    raw_stop = (sw - 0.2 * atr1) if (sw and sw < px) else px - 2.0 * atr1
    risk = px - raw_stop
    if risk > cc["stop_atr_max"] * atr1:
        return reject("plan", "stop_wide", f"الوقف أبعد من {cc['stop_atr_max']} ATR")
    stop = px - max(risk, cc["stop_atr_min"] * atr1)
    risk = px - stop
    levels_sr = XI.sr_levels(h1, atr1)
    above = [x["price"] for x in levels_sr if x["price"] > px + 0.05 * atr1]
    res_ = min(above) if above else None
    if res_ and (res_ - px) < cc["min_room_r"] * risk:
        return reject("plan", "near_resistance", "مقاومة قريبة تحد من الهدف")
    tp1, tp2 = px + cc["tp1_r"] * risk, px + cc["tp2_r"] * risk
    if res_:
        tp2 = min(tp2, res_ * 0.998)
    if not tp2 > tp1 * 1.001:
        return reject("plan", "near_resistance", "لا مسافة كافية بين الهدفين")
    spread = cc["est_spread_pct"]
    plan = {"entry": px, "stop": stop, "risk": risk, "tp1": tp1, "tp2": tp2, "resistance": res_, "etype": "immediate",
            "cost_pct": prof["fee_rt_pct"] + spread}
    levels = build_levels(plan, atr1, cfg, risk_pct=strategy_risk_pct(cfg, "confluence"), spread_pct=spread)
    if levels["errors"]:
        return reject("levels", "invalid_levels", ",".join(levels["errors"]))
    if levels["rr"]["tp2"] < cfg["min_rr"]:
        return reject("plan", "min_rr", f"R:R بعد التكاليف {levels['rr']['tp2']:.2f}")
    liq = liquidity_filter(item, h1, cfg, book_levels, None, levels["size_usd"])
    if liq.get("reject"):
        return reject("liquidity", liq["reject"], liq["text"])

    soft = []
    cand_rec = {"symbol": item["symbol"], "risk_usd": levels["risk_usd"]}
    ok_p, why_p = pm.check(cand_rec, list(open_recs), list(closed_recs), now_ms if now_ms is not None else sig_close, corr)
    soft += [("portfolio_limit", w) for w in why_p if not w.startswith("risk_halt")]
    conf = se.calibrator.describe(sc["signal_score"]) if se.calibrator else "الثقة غير معايرة (لا ملف معايرة)"
    reasons = [f"توافق {summ['bull']} من {summ['n_clusters']} عنقودًا مستقلًا (معارض: {summ['bear']}) عبر: {', '.join(summ['groups_bull'])}"] + \
              [f"{v['cluster']}: {v['text']}" for v in summ["bull_items"][:3]]
    D["would_reject"] = soft
    D["v7"] = {"regime": regime, "mtf": mtf, "structure": {"1h": s1, "4h": s4}, "candles": cand, "liquidity": liq, "volume": vol,
               "volatility": vty, "breakout_quality": bq, "score": sc, "confidence_text": conf, "levels": levels, "agreement": summ,
               "ext": {k: {"signal": e["signal"], "text": e["text"], "relevant": e["relevant"], "in_score": True} for k, e in ext.items()}}
    if soft and gating == "on":
        D.update(status="reject", stage="v7_policy"); D["reasons"] = list(soft)
        return D
    signal = dict(plan)
    signal.update({"tp3": levels["tp3"], "levels": levels, "risk_usd": levels["risk_usd"], "size_usd": levels["size_usd"], "cost_pct": levels["cost_pct"],
                   "price": px, "key": "confluence", "strategy_key": "confluence", "strategy": LABEL, "strategies": [LABEL],
                   "strategy_keys": ["confluence"], "reasons": reasons, "score": int(round(sc["signal_score"])), "v7_score": sc["signal_score"],
                   "agreement_count": summ["bull"], "agreement_mode": "confluence", "mode": cfg["engine"]["filter_mode"],
                   "market_regime": regime["label"], "rr1": levels["rr"]["tp1"], "rr2": levels["rr"]["tp2"]})
    D.update(status="issue", stage="issued", signal=signal, v5={"score": None, "strategy_keys": ["confluence"], "agreement_mode": "confluence"})
    return D
