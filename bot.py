"""Binance Spot + Alpha analysis bot V7 — RECOMMENDATIONS ONLY. No orders; no futures/leverage/short selling.
Run:  V7_MODE=shadow python bot.py      (off = plain V5 | shadow = V7 layers recorded, V5 decides | on = V7 policies gate)
Secrets only via env: TELEGRAM_TOKEN, TELEGRAM_CHAT_ID. Public market-data endpoints only (no Binance API key needed)."""
import collections, datetime as dt, json, os, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# رفع GitHub من الجوال لا يقبل المجلدات: إن لم يوجد مجلد v7 نفكّه من v7.zip (نفس المحتوى) قبل الاستيراد
if not os.path.isdir(os.path.join(ROOT, "v7")) and os.path.isfile(os.path.join(ROOT, "v7.zip")):
    import zipfile
    with zipfile.ZipFile(os.path.join(ROOT, "v7.zip")) as _zf:
        _zf.extractall(ROOT)

from v7 import safety
from v7.config import load_config, config_hash, redact
from v7.engine_loader import load_engine
from v7.market_data import DataFeed
from v7.market_regime import classify_btc
from v7.metrics import compute_metrics
from v7.outcome_tracker import LiveTracker
from v7.risk_manager import return_correlation
from v7.scoring import Calibrator
from v7.signal_engine import SignalEngine
from v7.telegram_notifier import Notifier, format_signal, format_event, format_daily_report, format_risk_alert
from v7 import reporting

MODE = os.getenv("V7_MODE", os.getenv("V6_MODE", "on")).strip().lower()          # off | shadow | on
if MODE not in ("off", "shadow", "on"):
    raise SystemExit("V7_MODE must be off|shadow|on")
RUN_ONCE = os.getenv("RUN_ONCE", "1").strip().lower() in {"1", "true", "yes", "on"}
WORKERS = max(1, min(16, int(os.getenv("SCAN_WORKERS", "8"))))


def _utc_now():
    return dt.datetime.now(dt.timezone.utc)


def build(cfg_overrides=None):
    cfg = load_config(overrides=cfg_overrides)
    if MODE in ("shadow", "on"):
        cfg["gating"] = MODE
    E = load_engine(cfg["engine"]["filter_mode"], cfg["engine"]["opt_preset"])
    data_dir = os.path.join(ROOT, cfg["data_dir"])
    os.makedirs(data_dir, exist_ok=True)
    cal = None
    cpath = os.path.join(data_dir, cfg["calibration_file"])
    if os.path.exists(cpath):
        try:
            cal = Calibrator.from_json(json.load(open(cpath, encoding="utf-8")))
        except Exception as exc:
            print("calibration file ignored:", redact(str(exc)))
    return cfg, E, data_dir, cal


def _log(data_dir, name, rec):
    rec["ts"] = int(time.time())
    try:
        with open(os.path.join(data_dir, name), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except Exception as exc:
        print("log error:", redact(str(exc)))



def trend_step(cfg, feed, universe, btc_daily, notifier, data_dir, now, scan_new=True):
    """V7 daily trend module (paper by default). Runs once per closed UTC day."""
    from v7 import trend_daily as TD
    tc = {**TD.DEFAULTS, **cfg.get("trend", {})}
    if tc["mode"] == "off":
        return {}
    day = int(now // 86400)
    book = TD.TrendBook(data_dir)
    if book.s.get("last_day") == day:
        return {}
    bull = TD.btc_bull(btc_daily, cfg.get("macro_gate", {}).get("ema_days", 200))
    new, closed_now = [], []
    for sym, pos in list(book.s["open"].items()):
        df, _ = feed.klines({"src": "spot", "symbol": sym}, "1d", limit=260)
        if df is None:
            continue
        pos2, rec = TD.manage(pos, df, tc)
        if rec:
            book.s["closed"].append(rec); del book.s["open"][sym]; closed_now.append(rec)
    if scan_new and bull:
        items = [i for i in universe if i["src"] == "spot" and i["symbol"] not in ("BTCUSDT",) and i["symbol"] not in book.s["open"]]
        items = sorted(items, key=lambda i: -(i.get("vol") or 0))[:int(tc["max_universe"])]
        for it in items:
            df, _ = feed.klines(it, "1d", limit=260)
            sig = TD.entry_signal(df, bull, tc) if df is not None else None
            if sig:
                sig.update(symbol=it["symbol"], opened_day_ms=int(df.t.iloc[-1]))
                book.s["open"][it["symbol"]] = sig; new.append(sig)
    book.s["last_day"] = day
    book.save()
    if tc["mode"] == "live" and (new or closed_now):
        for s_ in new:
            notifier.send(f"📈 اتجاه يومي (توصية فقط): {s_['symbol']}\nسعر الإشارة {s_['entry_ref']:.6g} | وقف {s_['stop']:.6g} ({s_['risk_pct']:.1f}%)\nالخروج: إغلاق يومي تحت أدنى {tc['M']} أيام أو الوقف.", key=f"trend:{s_['symbol']}:{day}")
        for r_ in closed_now:
            notifier.send(f"📉 إغلاق اتجاه يومي: {r_['symbol']} ({r_['reason']}) {r_['ret_pct']:+.1f}%", key=f"trendx:{r_['symbol']}:{day}")
    print(f"V7 trend[{tc['mode']}] bull={bull} new={[x['symbol'] for x in new]} closed={[x['symbol'] for x in closed_now]} | {book.summary()}")
    return {"trend_new": len(new), "trend_closed": len(closed_now)}



TITLES = {"bottom": "🎣 صيد قاع", "bounce": "🧱 ارتداد من دعم"}
BOTTOM_EVIDENCE = "اختباري: توافق المؤشرات على بيانات تاريخية حقيقية لم يربح بعد التكاليف (PF≈0.83)."

EVIDENCE = {"bottom": BOTTOM_EVIDENCE, "bounce": "تجريبية: الاختبار التاريخي لارتداد الدعم خاسر بوضوح (PF≈0.6 على آلاف الصفقات)."}


def _agreement_step(kind, cfg, fetched, fault, notifier, data_dir, now):
    """Indicator-agreement recommendations (recommendation only): kind = bottom | bounce.
    One message per symbol per cooldown; at most `max_per_cycle` per scan (strongest agreement first) to avoid spam."""
    from v7 import bottom_fishing as BF
    bc = {**BF.DEFAULTS, **(BF.BOUNCE_DEFAULTS if kind == "bounce" else {}), **cfg.get(kind, {})}
    if bc["mode"] == "off" or fault:
        return 0
    sp = os.path.join(data_dir, f"{kind}_state.json")
    try:
        with open(sp, encoding="utf-8") as fh:
            st = json.load(fh)
    except Exception:
        st = {}
    found = []
    for item, h1, h4, h15, err in fetched:
        if h1 is None or item["src"] != "spot":
            continue
        key = item["symbol"]
        if now - st.get(key, 0) < bc["cooldown_h"] * 3600:
            continue
        try:
            sig = BF.signal(h1, bc)
        except Exception:
            continue
        if sig and sig["quote_volume_24h"] >= bc["min_quote_volume_usd"]:
            found.append((key, sig))
    found.sort(key=lambda x: (-x[1]["votes"], -x[1]["quote_volume_24h"]))
    sent = 0
    px = lambda x: f"{x:.6g}"
    AR = {"oversold": "تشبع بيع (RSI/StochRSI/CCI/Williams/MFI)", "stretch": "امتداد خارج البولينجر/كلتنر", "capitulation": "حجم ذروة بيع",
          "reversal": "شمعة ارتداد مغلقة", "momentum_turn": "انعكاس الزخم (RSI+MACD أو دايفرجنس)", "money_flow": "عودة تدفق الأموال (CMF/MFI)", "structure": "دعم/اقتناص سيولة"}
    for key, sig in found[:int(bc.get("max_per_cycle", 5))]:
        sz = BF.size_usd(sig, cfg["capital_usd"], bc)
        txt = (f"{TITLES[kind]} — {key.replace('USDT', '/USDT')} (شراء Spot فقط)\n"
               f"توافق المؤشرات: {sig['votes']}/7\n" + "\n".join(f"✅ {AR[n]}" for n in sig["agree"]) +
               ("\n" + "\n".join(f"▫️ لم يتحقق: {AR[n]}" for n in sig["against"]) if sig["against"] else "") + "\n"
               f"دخول تقريبي: {px(sig['entry'])}\nوقف الخسارة: {px(sig['stop'])} ({sig['risk_pct_price']:.1f}%)\n"
               f"TP1 {px(sig['tp1'])} | TP2 {px(sig['tp2'])} | TP3 {px(sig['tp3'])}\n"
               f"حجم تقديري: {sz:,.0f}$ (مخاطرة {bc['risk_pct']}% من {cfg['capital_usd']:,.0f}$)\n"
               f"⚠️ {EVIDENCE[kind]} توصية وليست أمر تنفيذ؛ التزم بالوقف.")
        notifier.send(txt, key=f"{kind}:{key}:{sig['signal_ms']}")
        st[key] = now; sent += 1
        _log(data_dir, f"{kind}_signals.jsonl", {"symbol": key, "signal_ms": sig["signal_ms"], **{k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "tp3")}})
    try:
        os.makedirs(data_dir, exist_ok=True)
        with open(sp, "w", encoding="utf-8") as fh:
            json.dump(st, fh)
    except Exception:
        pass
    return sent


def bottom_step(cfg, fetched, fault, notifier, data_dir, now):
    return _agreement_step("bottom", cfg, fetched, fault, notifier, data_dir, now)


def bounce_step(cfg, fetched, fault, notifier, data_dir, now):
    return _agreement_step("bounce", cfg, fetched, fault, notifier, data_dir, now)


def scan_v7(cfg, E, data_dir, cal, notifier=None, universe=None, feed=None, now=None):
    t0 = time.time()
    now = now or time.time()
    feed = feed or DataFeed(E, max_fail_ratio=cfg["data_quality"]["max_fail_ratio"], min_requests=cfg["data_quality"]["min_requests"])
    feed.new_cycle()
    notifier = notifier or Notifier(os.getenv("TELEGRAM_TOKEN", ""), os.getenv("TELEGRAM_CHAT_ID", ""), data_dir, cfg)
    tracker = LiveTracker(data_dir, cfg, source="live")
    paper = LiveTracker(data_dir, cfg, source="paper")           # untested strategies (confluence in `paper` mode) are only tracked here
    sig_engine = SignalEngine(cfg, E, cal)
    state = E.load_state()
    stats = collections.Counter()
    hour_key = _utc_now().strftime("%Y%m%d%H")

    # ---- outcome updates first (events are sent once)
    def fetch_bars(item, since_ms):
        df, _ = feed.klines(item, "1h")
        return df
    for sid, typ, ts, val, rec in tracker.update(fetch_bars):
        if notifier.event_enabled(typ):
            notifier.send(format_event(typ, rec, val), key=f"{sid}:{typ}")

    paper.update(fetch_bars)                                     # paper outcomes are recorded, never sent

    # ---- BTC context
    btc_item = {"src": "spot", "symbol": "BTCUSDT"}
    b1, e1 = feed.klines(btc_item, "1h")
    b4, e4 = feed.klines(btc_item, "4h")
    btc_v5 = btc6 = None
    if b1 is not None and b4 is not None:
        c = b1.close
        ch1, ch4 = float((c.iloc[-1] / c.iloc[-2] - 1) * 100), float((c.iloc[-1] / c.iloc[-5] - 1) * 100)
        level = ("crash" if ch1 <= E.BTC_CRASH_1H or ch4 <= E.BTC_CRASH_4H else
                 "drop" if ch1 <= E.BTC_DROP_1H or ch4 <= E.BTC_DROP_4H else "ok")
        btc_v5 = {"level": level, "ch1": ch1, "ch4": ch4}
        if E.FILTER_MODE != "baseline":
            try:
                btc_v5.update(E.btc_regime(b1, b4))
            except Exception:
                pass
        btc6 = classify_btc(b1, b4, cfg["regime"])
        if level != "ok" and cfg["telegram"]["risk_alert"]:
            notifier.send(format_risk_alert("BTC", f"BTC {ch1:+.2f}% (1س) / {ch4:+.2f}% (4س) — الحالة: {level}. "
                                            + ("إيقاف كل التوصيات في هذه الدورة." if level == "crash" else "حذر في العملات البديلة.")),
                          key=f"btc:{level}:{hour_key}")
        if level == "crash":
            print("BTC crash: no recommendations this cycle")
            return {"scanned": 0, "issued": 0, "halt": "btc_crash"}
    else:
        print("BTC data unavailable:", e1 or e4)

    # ---- macro gate (real-data finding: the long-only strategies lost in every bear phase; standing aside is the only config near break-even)
    mg = cfg.get("macro_gate", {})
    bd = None
    if MODE != "off" and (mg.get("enabled") or cfg.get("trend", {}).get("mode", "paper") != "off"):
        bd, ed = feed.klines(btc_item, "1d", limit=int(mg.get("ema_days", 200)) + 60)
    if MODE == "on" and mg.get("enabled"):
        if bd is not None and len(bd) >= int(mg.get("ema_days", 200)) + 5:
            ema_d = bd.close.ewm(span=int(mg.get("ema_days", 200)), adjust=False).mean()
            if float(bd.close.iloc[-1]) < float(ema_d.iloc[-1]):
                notifier.send(format_risk_alert("السوق", f"BTC تحت المتوسط EMA{mg.get('ema_days', 200)} اليومي — وضع الانتظار: لا توصيات شراء جديدة حتى يعود فوقه."),
                              key=f"macro:{int(now // 86400)}")
                print("macro gate: BTC below daily EMA -> no new recommendations")
                try:
                    trend_step(cfg, feed, [], bd, notifier, data_dir, now, scan_new=False)
                except Exception as exc:
                    print("trend step error:", redact(type(exc).__name__))
                return {"scanned": 0, "issued": 0, "halt": "macro_bear"}
        else:
            print("macro gate: daily BTC data unavailable -> gate skipped:", ed)

    universe = universe if universe is not None else _universe(E)
    if MODE != "off":
        try:
            trend_step(cfg, feed, universe, bd, notifier, data_dir, now)
        except Exception as exc:
            print("trend step error:", redact(type(exc).__name__))
    ready = []
    for item in universe:
        key = f"{item['src']}:{item['symbol']}"
        prof = E.PROFILES[item["src"]]
        if now - state.get(key, 0) >= prof["cooldown_h"] * 3600 and not E._has_active_signal(item["src"], item["symbol"]):
            ready.append(item)

    def fetch(item):
        h1, e = feed.klines(item, "1h")
        h4, e2 = feed.klines(item, "4h")
        h15, _ = feed.klines(item, "15m")
        return item, h1, h4, h15, (e or e2)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        fetched = list(pool.map(fetch, ready))

    fault = feed.fault()
    if fault:
        stats["feed_fault"] += 1
        if cfg["telegram"]["risk_alert"]:
            notifier.send(format_risk_alert("عطل بيانات", "فشل جلب بيانات Binance بنسبة مرتفعة: أُوقفت التوصيات في هذه الدورة (لا توصية أفضل من توصية ببيانات معطوبة)."),
                          key=f"fault:{hour_key}")

    closed, open_recs = tracker.closed(), tracker.active_for_portfolio()
    decisions = []
    for item, h1, h4, h15, err in fetched:
        if h1 is None or h4 is None:
            stats["no_data"] += 1
            continue
        prof = E.PROFILES[item["src"]]
        try:
            book = E.depth_stats(item)
            levels = feed.depth_levels(item)
            D = sig_engine.evaluate(item, h1, h4, h15, None, btc_v5, btc6, book, levels, prof, None, int(now * 1000),
                                    closed, open_recs, None, fault, cfg["gating"])
        except Exception as exc:
            stats["engine_error"] += 1
            print(f"{item['symbol']}: {redact(type(exc).__name__ + ': ' + str(exc))}")
            continue
        if D["status"] != "issue" and cfg["confluence"]["mode"] != "off":
            try:
                D2 = sig_engine.evaluate_confluence(item, h1, h4, h15, btc_v5, btc6, levels, prof, int(now * 1000), closed, open_recs, None, fault, cfg["gating"])
            except Exception as exc:
                stats["confluence_error"] += 1
                print(f"{item['symbol']} confluence: {redact(type(exc).__name__ + ': ' + str(exc))}")
                D2 = None
            if D2 and D2["status"] == "issue":
                if cfg["confluence"]["mode"] == "live":
                    D = D2
                elif not any(v["symbol"] == item["symbol"] for v in paper.active().values()):
                    sid_p = paper.register(item, D2["signal"], D2["signal_close_ms"], meta={"v7_score": D2["signal"]["v7_score"]})
                    _log(data_dir, "paper_issued.jsonl", {"id": sid_p, "strategy": "confluence", "v7_score": D2["signal"]["v7_score"]})
                    stats["confluence_paper"] += 1
        D["item"] = item
        D["_h1"] = h1
        if D["status"] == "reject":
            stats[D["reasons"][0][0] if D["reasons"] else "reject"] += 1
        if D["status"] == "issue":
            decisions.append(D)
        _log(data_dir, "decisions.jsonl", {"symbol": item["symbol"], "src": item["src"], "status": D["status"], "stage": D["stage"],
                                           "reasons": [r[0] for r in D["reasons"]], "would_reject": [c for c, _ in D["would_reject"]],
                                           "v5_score": (D.get("v5") or {}).get("score"),
                                           "v7_score": (D.get("v7") or {}).get("score", {}).get("signal_score"), "gating": D["gating"]})

    decisions.sort(key=lambda d: -d["signal"]["v7_score"])        # strongest first (correlation guard keeps the best)
    accepted = []
    sent = 0
    for D in decisions:
        item, s = D["item"], D["signal"]
        pol = "send" if s.get("strategy_key") == "confluence" else cfg["notify"].get(s.get("strategy_key"), cfg.get("notify_default", "paper"))   # confluence has its own mode (paper by default)
        promoted = None
        pr = cfg.get("notify_promote", {})
        if pol == "paper" and pr.get("enabled"):            # a tracked-only strategy is sent when its relevant indicator clusters strongly agree
            from v7 import indicators_ext as _XI
            sup, ag, ncl = _XI.agreement((D.get("v7") or {}).get("ext"))
            if ncl >= 4 and sup / ncl >= pr.get("min_frac", 0.7) and ag <= pr.get("max_against", 0):
                pol, promoted = "send", f"{sup}/{ncl} عنقود مؤشرات يدعم، 0 يعارض"
        if pol != "send":                                   # reviewed policy: weak strategies are tracked silently or disabled
            stats[f"notify_{pol}"] += 1
            if pol == "paper" and not any(v["symbol"] == item["symbol"] for v in paper.active().values()):
                sid_p = paper.register(item, s, D["signal_close_ms"], meta={"v7_score": s["v7_score"], "strategy": s.get("strategy_key")})
                _log(data_dir, "paper_issued.jsonl", {"id": sid_p, "strategy": s.get("strategy_key"), "v7_score": s["v7_score"]})
            continue
        ret = D["_h1"].close.pct_change().tail(72).to_numpy()
        if any((lambda c: c is not None and c >= cfg["risk"]["corr_threshold"])(return_correlation(
                np.cumprod(1 + np.nan_to_num(a)), np.cumprod(1 + np.nan_to_num(ret)))) for a in accepted):
            stats["correlated_in_scan"] += 1
            continue
        sid_ms = D["signal_close_ms"]
        text = format_signal(item, D, cfg)
        ev = cfg.get("strategy_evidence", {}).get(s.get("strategy_key"))
        if promoted:
            text += f"\n\n🔔 رُقّيت للإرسال بسبب توافق المؤشرات: {promoted}."
        if ev:
            text += f"\n\n⚠️ تجريبية: {ev}. التزم بالوقف ولا تتجاوز المخاطرة المقترحة."
        sid = f"{item['src']}:{item['symbol']}:{sid_ms}"
        if cfg["telegram"]["send_new"]:
            notifier.send(text, key=f"new:{sid}")
        tracker.register(item, s, sid_ms, meta={"v7_score": s["v7_score"], "would_reject": [c for c, _ in D["would_reject"]]})
        try:
            E._register_outcome(item, s, now)                 # keep V5's own tracker/report working
        except Exception:
            pass
        state[f"{item['src']}:{item['symbol']}"] = now
        E.save_state(state)
        accepted.append(ret)
        sent += 1
        _log(data_dir, "issued.jsonl", {"id": sid, "mode": MODE, "config_hash": config_hash(cfg), "v7_score": s["v7_score"],
                                         "would_reject": [c for c, _ in D["would_reject"]], "strategy": s.get("strategy")})

    # ---- daily report (once per UTC day, after the configured hour)
    u = _utc_now()
    if u.hour >= cfg["telegram"]["daily_report_hour_utc"]:
        df = _closed_df(tracker.closed())
        dfp = _closed_df(paper.closed())
        notifier.send(format_daily_report({"live": compute_metrics(df, cfg["capital_usd"]) if len(df) else None,
                                           "paper (confluence)": compute_metrics(dfp, cfg["capital_usd"]) if len(dfp) else None}, u.strftime("%Y-%m-%d")),
                      key=f"daily:{u.strftime('%Y-%m-%d')}")
    hb = cfg["telegram"].get("heartbeat_hours", 0)
    if hb:
        top = ", ".join(f"{k}:{v}" for k, v in collections.Counter(stats).most_common(3)) or "لا شيء"
        notifier.send(f"✅ البوت يعمل (V7 / {MODE}) — {_utc_now().strftime('%Y-%m-%d %H:%M')} UTC\nفُحصت {len(ready)} من {len(universe)} عملة | توصيات هذه الدورة: {sent}"
                      f"\nأكثر أسباب الرفض: {top}\n(لا توصية = لا فرصة تجتاز الشروط الآن؛ هذه رسالة حالة وليست إشارة شراء)",
                      key=f"hb:{int(now // (hb * 3600))}")
    try:
        reporting.write_status(data_dir, cfg, MODE, dict(stats), len(universe), len(ready), sent, tracker)
    except Exception as exc:
        print("status write failed:", redact(str(exc)))
    try:
        bsent = (bottom_step(cfg, fetched, fault, notifier, data_dir, now) + bounce_step(cfg, fetched, fault, notifier, data_dir, now)) if MODE != "off" else 0
    except Exception as exc:
        bsent = 0; print("bottom step error:", redact(type(exc).__name__))
    print(f"V7[{MODE}] bottom_sent={bsent} scanned {len(ready)}/{len(universe)} | issued {sent} | {dict(stats)} | {time.time() - t0:.0f}s")
    return {"scanned": len(ready), "issued": sent, "stats": dict(stats)}


def _closed_df(closed):
    import pandas as pd
    rows = [dict(x, exit_ts=x.get("exit_ts"), fees_usd=0.0) for x in closed]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _universe(E):
    out = []
    if E.SCAN_SPOT:
        try:
            out += E.spot_universe()
        except Exception as exc:
            print("spot universe error:", redact(str(exc)))
    if E.SCAN_ALPHA:
        try:
            out += E.alpha_universe()
        except Exception as exc:
            print("alpha universe error:", redact(str(exc)))
    return out


def clean_secrets():
    """ينظّف TELEGRAM_TOKEN / TELEGRAM_CHAT_ID من الفراغات والمحارف الخفية (لصق من كيبورد عربي) وبادئة bot."""
    import re
    notes = []
    raw = os.getenv("TELEGRAM_TOKEN", "")
    tok = "".join(ch for ch in raw.strip().strip("\"'") if ch.isascii() and ch.isprintable() and not ch.isspace())
    if tok.lower().startswith("bot") and ":" in tok:
        tok = tok[3:]
    if tok != raw:
        notes.append(f"نُظّف التوكن (حُذف {len(raw) - len(tok)} محرف فراغ/خفي/زائد)")
    cid_raw = os.getenv("TELEGRAM_CHAT_ID", "")
    cid = "".join(ch for ch in cid_raw if ch.isascii() and (ch.isdigit() or ch in "-@" or ch.isalpha() or ch == "_"))
    if cid != cid_raw:
        notes.append("نُظّف CHAT_ID")
    if tok:
        os.environ["TELEGRAM_TOKEN"] = tok
    if cid:
        os.environ["TELEGRAM_CHAT_ID"] = cid
    ok_fmt = bool(re.fullmatch(r"\d{6,12}:[A-Za-z0-9_-]{30,50}", tok))
    return tok, cid, ok_fmt, notes


def telegram_selfcheck():
    """يفحص التوكن عبر getMe (قراءة فقط) ويطبع سبب الفشل بدون كشف التوكن."""
    tok, cid, ok_fmt, notes = clean_secrets()
    for n in notes:
        print("تنبيه:", n)
    if not tok:
        return False
    if not ok_fmt:
        print(f"تيليجرام: شكل التوكن غير صحيح (طوله {len(tok)}؛ المتوقع مثل 1234567890:AA... بلا فراغات). انسخه من BotFather نسخاً لا كتابة.")
        return False
    try:
        import requests
        r = requests.get(f"https://api.telegram.org/bot{tok}/getMe", timeout=15)
        if r.status_code == 200:
            print("تيليجرام: التوكن صحيح — البوت @" + str(r.json().get("result", {}).get("username")))
            return True
        why = {401: "التوكن ملغى أو خاطئ (Revoke)", 404: "التوكن غير موجود/خاطئ الحروف"}.get(r.status_code, f"HTTP {r.status_code}")
        print("تيليجرام: فشل فحص التوكن —", why)
    except Exception as e:
        print("تيليجرام: تعذّر الفحص:", type(e).__name__)
    return False


def main():
    safety.install_http_guard()                          # no non-GET / signed / trading request can leave this process
    import importlib.util
    missing = [m for m in ("indicators", "regime") if importlib.util.find_spec(m) is None]
    if missing:
        raise SystemExit("ملفات مشروعك الأصلية مفقودة بجانب البوت: " + ", ".join(m + ".py" for m in missing) + " (يستوردها bot_optimized_v5.py)")
    clean_secrets()                                      # قبل تحميل المحرك الذي يقرأ التوكن
    telegram_selfcheck()
    if not os.getenv("TELEGRAM_TOKEN") or not os.getenv("TELEGRAM_CHAT_ID"):
        print("تحذير: TELEGRAM_TOKEN/TELEGRAM_CHAT_ID غير مضبوطين — تشغيل تجريبي بلا إرسال")
    if MODE == "off":                                    # plain V5, untouched
        E = load_engine(os.getenv("FILTER_MODE"), os.getenv("OPT_PRESET"))
        return E.scan_once()
    cfg, E, data_dir, cal = build()
    every = cfg["scan_every_min"] * 60
    while True:
        t = time.time()
        try:
            scan_v7(cfg, E, data_dir, cal)
        except Exception:
            traceback.print_exc()
        if RUN_ONCE:
            return
        time.sleep(max(30, every - (time.time() - t)))


if __name__ == "__main__":
    main()
