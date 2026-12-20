"""V7 signal engine = V5 engine (unchanged) + V7 layers.
Hard gates (every mode): data quality, invalid Spot levels, system fault, daily/weekly loss halt.
Soft gates (V7 policies, untested): applied only when gating == "on"; in "shadow" they are recorded in `would_reject`
and the signal is issued exactly as V5 would issue it."""
import numpy as np
from . import ta, scoring
from .config import STRATEGIES, REVERSAL, BREAKOUT_FAMILY
from .data_quality import validate_klines
from .engine_loader import load_engine
from .filters import (liquidity_filter, volume_confirmation, volatility_filter, breakout_quality,
                      momentum_confirmation, structure_and_candles, BREAKOUT)
from . import indicators_ext as XI
from .market_regime import classify_regime, classify_btc, LABELS_AR
from .mtf import analyze_mtf
from .risk_manager import build_levels, strategy_risk_pct, PortfolioManager, return_correlation

H1_MS = 3_600_000
REGIME_BASE = {"strong_bullish": 0.8, "bullish": 0.5, "sideways": 0.0, "bearish": -0.5, "strong_bearish": -0.8,
               "high_volatility": -0.3, "low_volatility": 0.0}
REVERSAL_REGIME = {"strong_bullish": 0.0, "bullish": 0.0, "sideways": 0.3, "bearish": 0.2, "strong_bearish": 0.0,
                   "high_volatility": -0.2, "low_volatility": 0.2}   # untested prior: reversals fit weak/range markets


class SignalEngine:
    def __init__(self, cfg, engine=None, calibrator=None):
        self.cfg = cfg
        e = cfg["engine"]
        self.E = engine or load_engine(e.get("filter_mode"), e.get("opt_preset"))
        self.pm = PortfolioManager(cfg)
        self.calibrator = calibrator

    # ---------------------------------------------------------------- helpers
    def enabled_strategies(self):
        return {k for k in STRATEGIES if self.cfg["strategies"].get(k, True)}

    def _flt(self, name):
        return bool(self.cfg["filters"].get(name, True))

    def _ev_trend(self, h1, h4, a, reversal, s1, s4):
        E = self.E
        ev = []
        if reversal:      # bottom-fishing: alignment with the trend is not required; structure change matters
            v = 0.6 if (s1["choch"] == "bullish" or s1["bos"] == "bullish") else 0.0 if s1["trend"] == "range" else -0.4
            ev.append(("structure_reversal", v, "تغير بنية صاعد" if v > 0 else "لا تغير بنية بعد" if v == 0 else "بنية هابطة"))
            return ev
        e20, e50 = ta.ema(h1.close, 20), ta.ema(h1.close, 50)
        px = float(h1.close.iloc[-1])
        ev.append(("ema", 0.8 if px > e20.iloc[-1] > e50.iloc[-1] else -0.8 if px < e20.iloc[-1] < e50.iloc[-1] else 0.0, "EMA 1س"))
        c4 = ta.ema(h4.close, 50)
        ev.append(("ema", 0.8 if h4.close.iloc[-1] > c4.iloc[-1] else -0.8, "EMA 4س"))
        try:
            t, k, sa, sb = (float(x.iloc[-1]) for x in E.ichimoku_lines(h1))
            if np.isfinite([t, k, sa, sb]).all():
                pos = 1 if px > max(sa, sb) else -1 if px < min(sa, sb) else 0
                ev.append(("cloud", ta.clip1(0.6 * pos + 0.4 * (1 if t > k else -1)), "Ichimoku"))
            st = int(E.supertrend(h1, 10, 3.0).iloc[-1])
            if st:
                ev.append(("cloud", float(st), "Supertrend"))      # same trend information as Ichimoku -> same cluster
        except Exception:
            pass
        try:
            vw = float(a.get("anchored_vwap") or a.get("vwap") or 0)
            if vw > 0:
                ev.append(("vwap", 0.5 if px > vw else -0.5, "VWAP"))
        except Exception:
            pass
        return ev

    def _ev_flow(self, h1):
        E, ev = self.E, []
        try:
            cmf = float(E.cmf_series(h1, 20).iloc[-1])
            ev.append(("flow", ta.clip1(cmf / 0.15) if np.isfinite(cmf) else None, f"CMF {cmf:+.2f}"))
            o = E.obv_series(h1)
            w = o.iloc[-20:]
            rng = float(w.max() - w.min())
            if rng > 0:
                ev.append(("flow", ta.clip1(0.6 * (2 * (o.iloc[-1] - w.min()) / rng - 1) + 0.4 * (1 if o.iloc[-1] > o.iloc[-11] else -1)), "OBV"))
            m = E.mfi_index(h1, 14)
            mv = float(m.iloc[-1])
            if np.isfinite(mv):
                ev.append(("flow", -0.6 if mv > 85 else 0.8 if (mv < 25 and mv > m.iloc[-3]) else 0.3 if mv >= 50 else 0.0, f"MFI {mv:.0f}"))
        except Exception:
            pass
        return ev

    def evaluate_confluence(self, *a, **k):
        from . import confluence
        return confluence.evaluate(self, *a, **k)

    # ---------------------------------------------------------------- main
    def evaluate(self, item, h1, h4, h15=None, d1=None, btc_v5=None, btc6=None, book=None, book_levels=None,
                 prof=None, reg=None, now_ms=None, closed_recs=(), open_recs=(), corr=None, feed_fault=False, gating=None):
        E, cfg = self.E, self.cfg
        gating = gating or cfg["gating"]
        prof = prof or E.PROFILES[item["src"]]
        sig_close = int(h1.t.iloc[-1]) + H1_MS if len(h1) else 0
        now_ms = now_ms if now_ms is not None else None
        D = {"symbol": item["symbol"], "src": item["src"], "status": "none", "stage": None, "reasons": [], "would_reject": [],
             "signal_close_ms": sig_close, "gating": gating}

        def reject(stage, code, text, hard=True):
            D.update(status="reject", stage=stage); D["reasons"].append((code, text)); return D

        # ---- hard: system / data
        if feed_fault:
            return reject("system", "data_fault", "عطل في جلب البيانات من Binance: لا توصيات في هذه الدورة")
        if self._flt("data_quality"):
            dq = cfg["data_quality"]
            for name, df, iv in (("1h", h1, "1h"), ("4h", h4, "4h")):
                v = validate_klines(df, iv, now_ms, dq)
                if not v["ok"]:
                    return reject("data_quality", "data_quality", f"بيانات {name} غير موثوقة: {','.join(v['errors'])}")
            if h15 is not None:
                v15 = validate_klines(h15, "15m", now_ms, dict(dq, min_bars=60))
                if not v15["ok"]:
                    D.setdefault("warnings", []).append("15m مُهملة: " + ",".join(v15["errors"]))
                    h15 = None
        halted, why = self.pm.halted(list(closed_recs), now_ms if now_ms is not None else sig_close)
        if halted:
            return reject("portfolio", "risk_halt", why)

        # ---- V5 engine (unchanged logic)
        only = self.enabled_strategies()
        if not only:
            return reject("config", "no_strategy_enabled", "كل الاستراتيجيات معطّلة في الإعدادات")
        a = E.analyze(h1, h4, btc_v5, prof, reg, only=only if only != set(STRATEGIES) else None, h15=h15)
        if not a:
            return D
        if a.get("reject"):
            D["v5_reject"] = a["reject"]
            return reject("v5_plan", a["reject"], a.get("reason", ""))
        ok, code, why = E.finalize(a, book, prof)
        if not ok:
            return reject("v5_finalize", code, why)
        D["v5"] = {"score": a["score"], "strategy_keys": a["strategy_keys"], "agreement_mode": a["agreement_mode"]}

        keys = a["strategy_keys"]
        main = a["key"]
        reversal = main in REVERSAL
        atr1 = float(ta.atr(h1).iloc[-1])
        px = float(h1.close.iloc[-1])
        soft = []                                            # (code, text)

        # ---- V7 layers
        regime = classify_regime(h4, h1, cfg["regime"]) if self._flt("regime") else None
        mtf = analyze_mtf(h4, h1, h15, d1, cfg["mtf"]) if self._flt("mtf") else None
        s1, s4, cand = structure_and_candles(h1, h4, h15) if (self._flt("structure") or self._flt("candles")) else (None, None, None)
        levels = build_levels(a, atr1, cfg, risk_pct=strategy_risk_pct(cfg, main), spread_pct=a.get("cost_pct", 0) - prof["fee_rt_pct"])
        if levels["errors"]:
            return reject("levels", "invalid_levels", "مستويات غير منطقية لـ Spot: " + ",".join(levels["errors"]))
        liq = liquidity_filter(item, h1, cfg, book_levels, (a.get("cost_pct", 0) - prof["fee_rt_pct"]) if a.get("spread_estimated") is False else None, levels["size_usd"]) if self._flt("liquidity") else None
        vol = volume_confirmation(h1, keys, cfg) if self._flt("volume") else None
        vty = volatility_filter(h1, cfg) if self._flt("volatility") else None
        bq = breakout_quality(h1) if (self._flt("breakout_quality") and set(keys) & BREAKOUT) else None
        mom = momentum_confirmation(h1) if self._flt("momentum") else None
        ext = XI.compute_ext(h1, main, reversal, cfg, book_levels, atr1) if cfg["filters"].get("indicators_ext", True) else {}

        # soft rejections (policy)
        if regime and self.cfg["regime_policy"].get(regime["label"], {}).get("allow") is not None:
            if main not in self.cfg["regime_policy"][regime["label"]]["allow"]:
                soft.append(("regime_blocked", f"حالة السوق {LABELS_AR[regime['label']]} لا تسمح بـ {E.STRAT_LABEL[main]}"))
        if mtf and mtf["conflict"] == "strong" and not reversal and cfg["gating_policy"]["mtf_strong_conflict_blocks"]:
            soft.append(("mtf_strong_conflict", "تعارض قوي بين الأطر الزمنية"))
        for f in (liq, vol, vty):
            if f and f.get("reject"):
                soft.append((f["reject"], f["text"]))
        if bq and bq.get("fakeout") and not reversal:
            soft.append(("fakeout_risk", bq["text"]))
        btc_mode = cfg["btc"]["mode"]
        if self._flt("btc") and btc6 and not reversal:
            bad = btc6["label"] in ("strong_bearish",) or (btc_v5 or {}).get("level") == "drop"
            if bad and (btc_mode == "block" or (btc6["label"] == "strong_bearish" and cfg["btc"]["block_on_strong_bearish"])):
                soft.append(("btc_guard", "BTC في هبوط حاد: حماية العملات البديلة"))

        # ---- evidence -> score
        evid = {g: [] for g in scoring.GROUPS}
        if mom:
            evid["momentum"] = list(mom["evidence"]) if not reversal else [("osc", 0.6 if mom["rsi"] < 38 and float(ta.rsi(h1.close).iloc[-1]) > float(ta.rsi(h1.close).iloc[-3]) else 0.0, f"RSI {mom['rsi']:.0f}")] + [mom["evidence"][2]]
        evid["trend_alignment"] = self._ev_trend(h1, h4, a, reversal, s1 or {"choch": None, "bos": None, "trend": "range"}, s4)
        evid["volume"] = ([("rvol", vol["value"], vol["text"])] if vol else []) + self._ev_flow(h1)
        if vol and vol.get("weak_move"):
            evid["volume"].append(("weakness", vol["weak_value"], "ارتفاع السعر مع تراجع الحجم"))
        if s1:
            evid["market_structure"] += [("structure1h", s1["score"], f"بنية 1س {'/'.join(s1['labels']) or s1['trend']}"),
                                         ("structure4h", 0.5 * s4["score"], "بنية 4س")]
        if cand:
            evid["market_structure"].append(("candle", 0.5 * cand["score"], "شموع: " + (",".join(cand["patterns"]) or "لا نموذج")))
        if bq and bq["value"] is not None:
            evid["market_structure"].append(("breakout", bq["value"], bq["text"]))
        if liq:
            evid["liquidity"] = [("liq", liq["value"], liq["text"])]
        if mtf:
            evid["mtf_agreement"] = [("mtf", mtf["agreement"], f"4س {mtf['4h']} / 1س {mtf['1h']} / تعارض {mtf['conflict']}")]
        evid["strategy_quality"] = [("v5score", ta.clip1((a["score"] - 70) / 30), f"درجة V5 {a['score']}"),
                                    ("confluence", min(1.0, 0.5 * (a["agreement_count"] - 1)), f"{a['agreement_count']} مجموعة مستقلة")]
        if regime:
            base = (REVERSAL_REGIME if reversal else REGIME_BASE)[regime["label"]]
            pol = cfg["regime_policy"].get(regime["label"], {})
            adj = pol.get("score_add", 0.0) - (pol.get("penalty", 0.0) if main in pol.get("penalize", []) else 0.0)
            evid["market_regime"] = [("regime", ta.clip1(base + adj / 20), f"حالة السوق: {LABELS_AR[regime['label']]}")]
        rr2 = levels["rr"]["tp2"]
        evid["risk_reward"] = [("rr", ta.clip1((rr2 - 1.0) / 2), f"R:R الهدف 2 بعد التكاليف {rr2:.2f}")]
        if a.get("headroom_r") is not None:
            evid["risk_reward"].append(("room", ta.clip1((a["headroom_r"] - 1.1) / 2), f"مسافة للمقاومة {a['headroom_r']:.1f}R"))
        if btc6 and self._flt("btc"):
            evid["btc_context"] = [("btc", REGIME_BASE[btc6["label"]] * 0.8, f"BTC {LABELS_AR[btc6['label']]}")]
            ret24 = float((h1.close.iloc[-1] / h1.close.iloc[-25] - 1) * 100) if len(h1) > 25 else 0.0
            rs = ret24 - btc6.get("ret24", 0.0)
            evid["btc_context"].append(("rs", ta.clip1(rs / 4), f"قوة نسبية {rs:+.1f}% مقابل BTC"))
        for g, items in XI.score_evidence(ext).items():          # opted-in extended indicators only (default: none)
            evid[g] = list(evid.get(g, [])) + items
        sc = scoring.score_signal(evid, cfg["weights"])
        n_groups_ok = sum(1 for d in sc["groups"].values() if d["value"] is not None and d["value"] >= 0.3)
        if cfg["filters"].get("retest_confirmation") and main == "breakout_retest":
            rt = ext.get("retest_confirmation") or XI.REGISTRY["retest_confirmation"]["fn"]({"h1": h1, "atr": atr1, "key": main, "reversal": False})
            if rt.get("signal") is None or rt["signal"] < 0.3:
                soft.append(("no_retest_confirmation", "لا إعادة اختبار مؤكدة للمستوى المخترق"))
        if cfg["filters"].get("trend_alignment") and not reversal and mtf and (mtf["4h"] != "bullish" or mtf["1h"] != "bullish"):
            soft.append(("trend_misaligned", "اتجاه 4س/1س غير صاعد معًا"))
        if cfg["filters"].get("strategy_agreement") and ext:
            # per-strategy indicator agreement: only indicators RELEVANT to this strategy vote; correlated ones share a cluster (one vote)
            cl = {}
            for e in ext.values():
                if e.get("relevant") and e.get("signal") is not None:
                    cl.setdefault(e["cluster"], []).append(e["signal"])
            cv = {k: sum(v) / len(v) for k, v in cl.items()}
            n_cl = len(cv); sup = sum(1 for v in cv.values() if v > 0.3); ag = sum(1 for v in cv.values() if v < -0.3)
            if n_cl >= 4 and (sup / n_cl < cfg.get("agreement_min_frac", 0.5) or ag > cfg.get("agreement_max_against", 1)):
                soft.append(("strategy_agreement", f"توافق مؤشرات الاستراتيجية ضعيف: {sup}/{n_cl} داعم، {ag} معارض"))
        if cfg["filters"].get("ext_confirmation"):
            bad = {e["cluster"] for e in ext.values() if e["in_score"] and e["signal"] is not None and e["signal"] <= -0.3}
            if len(bad) >= cfg.get("ext_contradiction_clusters", 2):
                soft.append(("ext_contradiction", f"{len(bad)} عناقيد مؤشرات مستقلة تعارض الدخول"))
        if cfg.get("min_independent_groups", 0) and n_groups_ok < cfg["min_independent_groups"]:
            soft.append(("too_few_independent_confirmations", f"{n_groups_ok} مجموعات داعمة فقط (< {cfg['min_independent_groups']})"))
        if self._flt("score_floor") and sc["signal_score"] < cfg["min_signal_score"]:
            soft.append(("low_signal_score", f"Signal Score {sc['signal_score']} < {cfg['min_signal_score']}"))
        if rr2 < cfg["min_rr"]:
            soft.append(("min_rr", f"R:R {rr2:.2f} < {cfg['min_rr']}"))

        # ---- portfolio (soft: V5 had no such caps; V7 default limits are untested policy)
        cand_rec = {"symbol": item["symbol"], "risk_usd": levels["risk_usd"]}
        ok_p, why_p = self.pm.check(cand_rec, list(open_recs), list(closed_recs), now_ms if now_ms is not None else sig_close, corr)
        for w in why_p:
            if not w.startswith("risk_halt"):
                soft.append(("portfolio_limit", w))

        conf = self.calibrator.describe(sc["signal_score"]) if self.calibrator else "الثقة غير معايرة (لا ملف معايرة)"
        cal = self.calibrator.lookup(sc["signal_score"]) if self.calibrator else None
        D["would_reject"] = soft
        D["v7"] = {"regime": regime, "mtf": mtf, "structure": {"1h": s1, "4h": s4}, "candles": cand, "liquidity": liq,
                   "volume": vol, "volatility": vty, "breakout_quality": bq, "momentum": mom and {k: v for k, v in mom.items() if k != "evidence"},
                   "score": sc, "independent_groups_supporting": n_groups_ok,
                   "ext": {k: {"signal": e["signal"], "text": e["text"], "relevant": e["relevant"], "in_score": e["in_score"]} for k, e in ext.items()},
                   "confidence_text": conf, "confidence": cal, "levels": levels}
        if soft and gating == "on":
            D.update(status="reject", stage="v7_policy")
            D["reasons"] = list(soft)
            return D
        signal = dict(a)
        signal.update({"tp3": levels["tp3"], "levels": levels, "risk_usd": levels["risk_usd"], "size_usd": levels["size_usd"],
                       "cost_pct": levels["cost_pct"], "v7_score": sc["signal_score"], "mode": cfg["engine"]["filter_mode"],
                       "market_regime": regime["label"] if regime else None, "strategy_key": main})
        D.update(status="issue", stage="issued", signal=signal)
        return D
