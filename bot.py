"""Binance Spot + Alpha analysis bot V7 — RECOMMENDATIONS ONLY. No orders; no futures/leverage/short selling.
Run:  V7_MODE=shadow python bot.py      (off = plain V5 | shadow = V7 layers recorded, V5 decides | on = V7 policies gate)
Secrets only via env: TELEGRAM_TOKEN, TELEGRAM_CHAT_ID. Public market-data endpoints only (no Binance API key needed)."""
import collections, datetime as dt, json, os, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
import numpy as np

os.environ["MIN_VOL_SPOT"] = "300000"      # مراقبة العملات الأقل سيولة قبل انفجارها (كان 1,000,000)؛ الحد الفعلي للتوصية يبقى في البوابة
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# رفع GitHub من الجوال لا يقبل المجلدات: نفكّ v7.zip فوق أي مجلد v7 قديم كلما تغيّر الأرشيف (بصمة SHA256)، فلا تبقى ملفات قديمة بدل الجديدة
_ZIP = os.path.join(ROOT, "v7.zip")
if os.path.isfile(_ZIP):
    import hashlib, zipfile
    with open(_ZIP, "rb") as _fz:
        _sha = hashlib.sha256(_fz.read()).hexdigest()
    _mark = os.path.join(ROOT, "v7", ".zip_sha")
    try:
        with open(_mark, encoding="utf-8") as _fm:
            _old = _fm.read().strip()
    except Exception:
        _old = ""
    if _old != _sha:
        with zipfile.ZipFile(_ZIP) as _zf:
            _names = {_n.split("/", 1)[1] for _n in _zf.namelist() if _n.startswith("v7/") and _n.endswith(".py")}
            _vd = os.path.join(ROOT, "v7")
            if os.path.isdir(_vd):
                for _f in os.listdir(_vd):                       # ملف .py قديم لم يعد في الأرشيف (مثل وحدات محذوفة) يُزال فلا يبقى كوداً ميتاً
                    if _f.endswith(".py") and _f not in _names:
                        try:
                            os.remove(os.path.join(_vd, _f))
                        except OSError:
                            pass
            _zf.extractall(ROOT)
        try:
            with open(_mark, "w", encoding="utf-8") as _fm:
                _fm.write(_sha)
        except Exception:
            pass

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
from v7 import ops_report as OPS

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
    """وحدة الاتجاه اليومي (paper افتراضياً). تعمل مرة لكل يوم UTC مكتمل، على شموع يومية مغلقة فقط.
    * فشل البيانات الأساسية (BTC اليومي أو نسبة عالية من الرموز) لا يُسجَّل اليوم كمُعالَج: تُعاد المحاولة في الدورة التالية.
    * وقت آخر فحص (last_check_ts) منفصل عن آخر يوم مكتمل تم تحليله (last_closed_day_done).
    * في وضع live: كل توصية جديدة تمر عبر بوابة القرار الموحّدة (_analysis → DEC.decide) وتُرسل بتصريحها فقط."""
    from v7 import trend_daily as TD
    tc = {**TD.DEFAULTS, **cfg.get("trend", {})}
    if tc["mode"] == "off":
        return {}
    day = int(now // 86400)
    last_closed_ms = (day - 1) * 86_400_000                     # open time لآخر شمعة يومية مغلقة
    book = TD.TrendBook(data_dir)
    book.s["last_check_ts"] = int(now)
    if book.s.get("last_closed_day_done") == last_closed_ms:
        book.save()
        return {}
    ema_days = 200                                               # مدة بيانات BTC اليومي المطلوبة فقط (ليست بوابة)
    btc_ok = btc_daily is not None and len(btc_daily) >= ema_days + 5 and int(btc_daily.t.iloc[-1]) == last_closed_ms
    fails, total = 0, 0
    new, closed_now = [], []
    for sym, pos in list(book.s["open"].items()):
        total += 1
        df, _ = feed.klines({"src": "spot", "symbol": sym}, "1d", limit=260)
        if df is None or not len(df) or int(df.t.iloc[-1]) != last_closed_ms:
            fails += 1                                           # بيانات غائبة/قديمة: لا نحكم على المركز اليوم
            continue
        pos2, rec = TD.manage(pos, df, tc)
        if rec:
            book.s["closed"].append(rec); del book.s["open"][sym]; closed_now.append(dict(rec, _sent=bool(pos.get("sent"))))
        else:
            book.s["open"][sym] = pos2                           # حفظ المركز المحدَّث (كان pos2 يُهمَل)
    bull = True                                              # شرط «BTC اليومي فوق EMA200» محذوف نهائياً بطلب المستخدم
    gate_rejected = 0
    if scan_new and btc_ok and bull:
        items = [i for i in universe if i["src"] == "spot" and i["symbol"] not in ("BTCUSDT",) and i["symbol"] not in book.s["open"]]
        items = sorted(items, key=lambda i: -(i.get("vol") or 0))[:int(tc["max_universe"])]
        for it in items:
            total += 1
            df, _ = feed.klines(it, "1d", limit=260)
            if df is None or not len(df) or int(df.t.iloc[-1]) != last_closed_ms:
                fails += 1
                continue
            sig = TD.entry_signal(df, bull, tc)
            if not sig:
                continue
            sig.update(symbol=it["symbol"], opened_day_ms=int(df.t.iloc[-1]), last_checked_ms=int(df.t.iloc[-1]))
            if tc["mode"] == "live":
                okg, text, sg = _trend_gate(cfg, data_dir, feed, it, sig, tc, now)
                if not okg:
                    gate_rejected += 1
                    continue                                     # مرفوضة من البوابة: لا تُرسل ولا تُفتح كتوصية حية
                sig["sent"] = True
                send_signal(notifier, sg, text, f"trend:{it['symbol']}:{day}", it["symbol"])
            book.s["open"][it["symbol"]] = sig; new.append(sig)
    complete = btc_ok and (total == 0 or fails / total <= float(tc.get("max_fail_ratio", 0.2))) and not (scan_new and not btc_ok)
    if complete:
        book.s["last_closed_day_done"] = last_closed_ms
        book.s["last_day"] = day
    book.save()
    if tc["mode"] == "live":
        for r_ in closed_now:
            if r_.get("_sent"):                                  # أحداث متابعة لتوصية أُرسلت فعلاً فقط
                notifier.send(f"📉 إغلاق اتجاه يومي: {r_['symbol']} ({r_['reason']}) {r_['ret_pct']:+.1f}%", key=f"trendx:{r_['symbol']}:{day}", kind="event")
    status = "ok" if complete else ("btc_daily_unavailable" if not btc_ok else "partial_data_retry")
    print(f"V7 trend[{tc['mode']}] status={status} bull={bull} new={[x['symbol'] for x in new]} closed={[x['symbol'] for x in closed_now]} gate_rejected={gate_rejected} fails={fails}/{total} | {book.summary()}")
    return {"trend_new": len(new), "trend_closed": len(closed_now), "trend_status": status}


def _trend_gate(cfg, data_dir, feed, it, sig, tc, now):
    """توصية الاتجاه اليومي → بوابة القرار الموحّدة. الأهداف مرجعية لقياس R/R فقط؛ الخروج الفعلي بقاعدة الأدنى اليومي أو الوقف."""
    h1, _ = feed.klines(it, "1h")
    if h1 is None:
        return False, "", {}
    risk = sig["entry_ref"] - sig["stop"]
    close_ms = (int(now // 86400)) * 86_400_000
    sg = {"entry": sig["entry_ref"], "stop": sig["stop"], "tp1": sig["entry_ref"] + 2 * risk, "tp2": sig["entry_ref"] + 3 * risk, "tp3": sig["entry_ref"] + 5 * risk,
          "signal_ms": close_ms - 86_400_000, "close_ms": close_ms, "max_age_min": 360, "no_book": False}
    okA, nt = _analysis(cfg, data_dir, h1, sg, "trend_daily", it["symbol"], now)
    if not okA:
        return False, "", sg
    text = _msg(cfg, it["symbol"], "اتجاه يومي (Trend Daily)", sg, [f"إغلاق يومي فوق أعلى {tc['N']} يوماً وفوق EMA{tc['ema_trend']}", "إغلاق يومي قوي"],
                "", f"الخروج: إغلاق يومي تحت أدنى {tc['M']} أيام أو الوقف. (الأهداف المعروضة مرجعية فقط)" + nt)
    return True, text, sg


TITLES = {"bottom": "🎣 صيد قاع"}
DISCLAIMER = "⚠️ توصية احتمالية ولا تضمن الربح، وليست أمر تنفيذ؛ التزم بالوقف ولا تتجاوز المخاطرة المقترحة."
# (أرقام الاختبار التاريخي محفوظة في التوثيق والتقارير فقط، ولا تظهر في رسائل Telegram بطلب المستخدم)
BOTTOM_EVIDENCE = "اختباري: توافق المؤشرات على بيانات تاريخية حقيقية لم يربح بعد التكاليف (PF≈0.83)."

EVIDENCE = {"bottom": BOTTOM_EVIDENCE}


def _msg(cfg, sym, strat_ar, sig, reasons, sz_line, extra=""):
    """الرسالة الموحّدة لكل الاستراتيجيات (v7/decision.compose). المحرك يملأ sig['_dec']؛ عند غيابه (اختبارات) تظهر الحقول غير المحسوبة «غير متاح»."""
    from v7 import decision as DEC
    return DEC.compose(cfg, sym, strat_ar, sig, sig.get("_dec") or {}, reasons, extra, sz_line)


def _agreement_step(kind, cfg, fetched, fault, notifier, data_dir, now):
    """Indicator-agreement recommendations (recommendation only): kind = bottom.
    One message per symbol per cooldown; at most `max_per_cycle` per scan (strongest agreement first) to avoid spam."""
    from v7 import bottom_fishing as BF
    bc = {**BF.DEFAULTS, **cfg.get(kind, {})}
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
            okA, ntA = _analysis(cfg, data_dir, h1, sig, kind, key, now)
            if not okA:
                continue
            sig["analysis_txt"] = ntA
            found.append((key, sig, h1))
    found.sort(key=lambda x: (-x[1]["votes"], -x[1]["quote_volume_24h"]))
    rec_d, left_d = _day_budget(st, f"{kind}_day", bc.get("max_per_day", 3), now)
    found = found[:max(0, left_d)]
    sent = 0
    px = lambda x: f"{x:.6g}"
    AR = {"oversold": "تشبع بيع (RSI/StochRSI/CCI/Williams/MFI)", "stretch": "امتداد خارج البولينجر/كلتنر", "capitulation": "حجم ذروة بيع",
          "reversal": "شمعة ارتداد مغلقة", "momentum_turn": "انعكاس الزخم (RSI+MACD أو دايفرجنس)", "money_flow": "عودة تدفق الأموال (CMF/MFI)", "structure": "دعم/اقتناص سيولة"}
    for key, sig, h1_ in found[:int(bc.get("max_per_cycle", 5))]:
        if not _global_allow(cfg, data_dir, key, now, kind):
            continue
        sz = BF.size_usd(sig, cfg["capital_usd"], bc) * float(sig.get("size_factor", 1.0))
        txt = _msg(cfg, key, TITLES[kind], sig, [f"{AR[n]}" for n in sig["agree"]][:3],
                   f"حجم تقديري: {sz:,.0f}$ (مخاطرة {bc['risk_pct']}% من {cfg['capital_usd']:,.0f}$)",
                   "توافق المؤشرات: " + f"{sig['votes']}/7" + ("\n" + "\n".join(f"▫️ لم يتحقق: {AR[n]}" for n in sig["against"]) if sig["against"] else "") + sig.get("analysis_txt", ""))
        send_signal(notifier, sig, txt, f"{kind}:{key}:{sig['signal_ms']}", key)
        if cfg.get("charts", {}).get("on_signals", True):
            send_chart(notifier, data_dir, key, h1_, f"chart:{kind}:{key}:{sig['signal_ms']}",
                       levels={k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "tp3")}, sig=sig)
        st[key] = now; sent += 1; rec_d["n"] += 1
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


def _day_budget(st, key, limit, now):
    """سقف يومي لعدد رسائل الإرسال الجديدة لكل مجموعة (يمنع إغراق المحادثة)."""
    day = dt.datetime.fromtimestamp(now, dt.timezone.utc).strftime("%Y-%m-%d")
    rec = st.setdefault("_sent", {}).setdefault(key, {"day": day, "n": 0})
    if rec["day"] != day:
        rec["day"], rec["n"] = day, 0
    return rec, max(0, int(limit) - rec["n"])


def _global_allow(cfg, data_dir, sym, now, strategy=""):
    """حدود عامة عبر كل الاستراتيجيات: رمز واحد لا يُرسَل أكثر من مرة كل N ساعة مهما تعددت الاستراتيجيات، وسقف لكل دورة ولكل يوم."""
    if not cfg.get("spot_send", True) and not str(sym).startswith("ALPHA_"):
        return False                      # قرار المستخدم 27/12: إرسال Alpha فقط؛ Spot تسجيل فقط (spot_send=True يعيده)
    g = {"per_symbol_h": 8, "per_cycle": 6, "per_day": 20, **cfg.get("global_limits", {})}
    sp = os.path.join(data_dir, "global_state.json")
    try:
        with open(sp, encoding="utf-8") as fh:
            st = json.load(fh)
    except Exception:
        st = {}
    syms = st.setdefault("sym", {})
    if now - syms.get(sym, 0) < g["per_symbol_h"] * 3600:
        return False
    cyc = st.get("cycle") or {}
    if cyc.get("t") != now:
        cyc = {"t": now, "n": 0}
    rec, left = _day_budget(st, "global", g["per_day"], now)
    if cyc["n"] >= int(g["per_cycle"]) or left <= 0:
        st["cycle"] = cyc
        return False
    cyc["n"] += 1; rec["n"] += 1; syms[sym] = now; st["cycle"] = cyc
    try:
        os.makedirs(data_dir, exist_ok=True)
        with open(sp, "w", encoding="utf-8") as fh:
            json.dump(st, fh)
    except Exception:
        pass
    return True


def _global_peek(cfg, data_dir, sym, now):
    """قراءة فقط (لا تستهلك حصة): هل ما زالت العملة في فترة التهدئة العامة أو بلغ السقف اليومي؟ -> (مسموح؟، نص)."""
    g = {"per_symbol_h": 8, "per_cycle": 6, "per_day": 20, **cfg.get("global_limits", {})}
    try:
        with open(os.path.join(data_dir, "global_state.json"), encoding="utf-8") as fh:
            st = json.load(fh)
    except Exception:
        return True, None
    last = (st.get("sym") or {}).get(sym, 0)
    if now - last < g["per_symbol_h"] * 3600:
        return False, f"فترة تهدئة: أُرسلت توصية لهذه العملة قبل {(now - last) / 3600:.1f} ساعة (الحد {g['per_symbol_h']}س)"
    day = dt.datetime.fromtimestamp(now, dt.timezone.utc).strftime("%Y-%m-%d")
    rec = (st.get("_sent") or {}).get("global") or {}
    if rec.get("day") == day and rec.get("n", 0) >= int(g["per_day"]):
        return False, "بلغ السقف اليومي للتوصيات"
    return True, None


_BOOK = {"fetch": None}          # يُضبط في scan_v7: دالة تجلب دفتر أوامر Spot العام (بيانات فقط، بلا مفاتيح)


def _book_check(cfg, fg, sig, sym, risk_frac):
    """دفتر الأوامر: سبريد/عمق/جدران بيع/انزلاق. إن تعذّر الجلب: لا حجب (إلا إذا require_orderbook) مع تنبيه في الرسالة."""
    from v7 import sr_liquidity as SR
    fetch = _BOOK["fetch"]
    if sig.get("no_book"):
        # سياسة مصدر Binance Alpha: لا يوجد دفتر أوامر عام موثوق؛ لا ندّعي فحص السبريد/العمق. الحماية الوحيدة المطبّقة هنا حد السيولة 24س + الدعم/المقاومة.
        sig["_book_policy"] = "alpha_no_orderbook"
        return True, ["📖 Alpha: لا يتوفر دفتر أوامر من هذا المصدر — لم يُفحص السبريد/العمق (اكتُفي بحد السيولة 24س)"], []
    if fetch is None:
        sig["_book_policy"] = "spot_fetch_unavailable"
        if fg.get("require_orderbook", True):
            return False, [], ["دفتر الأوامر غير متاح (مصدر الجلب غير مهيأ) — لا توصية بلا فحص السيولة والعمق"]
        return True, ["📖 دفتر الأوامر غير متاح الآن (لم يُفحص)"], []
    bp = {**SR.BOOK_DEFAULTS, **{k: fg[k] for k in SR.BOOK_DEFAULTS if k in fg}}
    tier, size_k = sig.get("book_tier"), 1.0
    if tier in ("deep", "weak"):                                   # استثناءات دفتر الأوامر (ref فقط): السبريد فقط يتغير؛ الانزلاق/العمق×الحجم/ميل الشراء/الجدران كما هي
        from v7 import ref_strategies as _R
        rcfg = {**_R.DEFAULTS, **cfg.get("ref", {})}
        bp["max_spread_bps"] = max(bp["max_spread_bps"], float(rcfg["deep_spread_pct" if tier == "deep" else "weak_book_max_spread_pct"]) * 100.0)
        if tier == "weak":
            size_k = float(rcfg["weak_book_size_factor"])
    try:
        bk = fetch(sym)
        size = min(cfg["capital_usd"] * 0.0025 / max(risk_frac, 1e-6), cfg["capital_usd"] * 0.10) * size_k
        tp1 = float(sig.get("tp1") or sig["entry"] * (1 + risk_frac))
        ev = SR.evaluate_book(bk, float(sig["entry"]), tp1, size, bp)
        sig["_book"] = ev.get("metrics")
        return ev["ok"], ev["notes"], ev["fails"]
    except Exception as exc:
        print("orderbook error:", type(exc).__name__, redact(str(exc))[:80])
        if bp["require_orderbook"]:
            return False, [], ["دفتر الأوامر غير متاح"]
        return True, ["📖 دفتر الأوامر غير متاح الآن (لم يُحجب القرار بسببه)"], []


_CTX = {"ctx": None, "tracker": None}             # سياق الدورة للمحرك الموحّد (إطارات الأسواق، القوة النسبية، المقبول في الدورة)


def _risk_check(cfg, sym, sig, now):
    """حدود مخاطر المحفظة لكل الاستراتيجيات (v7/portfolio_risk.py) -> (ok|None, نص). None = تعذّر الفحص (يُعامل كفشل)."""
    from v7 import portfolio_risk as PR
    tr = _CTX.get("tracker")
    if tr is None:
        from v7 import send_gate as SG
        return (True, "فحص المحفظة غير مفعّل خارج دورة المسح (اختبار)") if SG.non_production() else (None, "متتبّع التوصيات غير متاح")
    entry, stop = float(sig["entry"]), float(sig["stop"])
    cap, r = float(cfg["capital_usd"]), cfg["risk"]
    risk_usd = float(sig.get("risk_usd") or cap * float(r["risk_pct"]) / 100)
    frac = max((entry - stop) / entry, 1e-6) + float(r["fee_roundtrip_pct"]) / 100
    size_usd = float(sig.get("size_usd") or min(risk_usd / frac, cap * float(r["max_position_pct_of_capital"]) / 100))
    frames = (_CTX.get("ctx") or {}).get("frames", {})

    def corr(a, b):
        try:
            fa, fb = frames.get(a), frames.get(b)
            return None if fa is None or fb is None else return_correlation(fa[0].close, fb[0].close)
        except Exception:
            return None
    return PR.check(cfg, sym, {"risk_usd": risk_usd, "size_usd": size_usd}, tr.active_for_portfolio(), tr.closed(), int(now * 1000), corr)


def _analysis(cfg, data_dir, h1, sig, name, sym, now=None):
    """بوابة القرار الموحّدة (v7/decision.py): كل استراتيجية تمر من هنا قبل الإرسال. -> (مقبول؟، نص التحليل). النتيجة الكاملة في sig['_dec'].
    المرفوض يُسجَّل في analysis_rejected.jsonl وفي ذاكرة الصفقات (للقياس)."""
    from v7 import decision as DEC, sr_liquidity as SR
    d = DEC.dcfg(cfg)
    fg = {**SR.DEFAULTS, **cfg.get("final_gate", {})}
    if not d.get("enabled", True) or os.getenv("V7_FINAL_GATE", "on").lower() == "off":
        from v7 import send_gate as SG
        if not SG.non_production():                        # الإنتاج: تعطيل البوابة لا يمرّر أي توصية (والتشغيل أصلاً يتوقف في assert_production_ready)
            print("decision gate disabled in production -> recommendation rejected")
            return False, ""
        sig["_dec"] = {"permit": SG.issue(sym, name), "test_bypass": True}                    # بيئة اختبار منفصلة فقط (V7_ENV=test|lab)
        return True, ""
    try:
        res = DEC.decide(cfg, data_dir, _CTX["ctx"], sig, name, sym, h1, now=now or time.time(),
                         book_check=lambda s, sy, rf, w: _book_check(cfg, fg, w, sy, rf),
                         dup_check=lambda sy: _global_peek(cfg, data_dir, sy, now or time.time()),
                         risk_check=lambda sy, w: _risk_check(cfg, sy, w, now or time.time()))
    except Exception as exc:
        print("decision error:", type(exc).__name__, redact(str(exc))[:80])
        if _CTX["ctx"] is not None:
            _CTX["ctx"]["engine_errors"] += 1
        return False, ""                                   # فشل المحرك = لا توصية (الأمان أولاً)
    sig["_dec"] = res
    if not res["ok"]:
        return False, ""
    return True, res["text"]


def _permit(sig):
    return ((sig or {}).get("_dec") or {}).get("permit")


def idem_key(sym, sig):
    """مفتاح ثابت للتوصية: (عملة، شمعة الإشارة، اتجاه). مستقل عن اسم الاستراتيجية فلا تتكرر الحركة نفسها باسم مختلف."""
    import hashlib
    return hashlib.sha1(f"{sym}|{sig.get('signal_ms') or sig.get('close_ms')}|BUY".encode()).hexdigest()[:20]


def send_signal(notifier, sig, text, key, sym):
    """المسار الوحيد لإرسال توصية: يحمل تصريح DEC.decide؛ البوابة المركزية في Notifier تحجب كل ما بلا تصريح (وكل شيء في shadow)."""
    idem = "idem:" + idem_key(sym, sig)
    if idem in getattr(notifier, "sent", ()):
        sig["_idem_dup"] = True
    return notifier.send(text, key=key, kind="signal", permit=_permit(sig), symbol=sym, idem=idem)


def send_chart(notifier, data_dir, sym, df, key, tf="1h", levels=None, head=None, p=None, sig=None, kind="signal", name=None):
    """يرسم شارت 1h و4h (v7/ref_strategies.render_chart_png) ويرسله كصورة؛ فشل الرسم لا يوقف البوت. الصورة تحمل تصريح التوصية نفسه."""
    if (sig or {}).get("_idem_dup"):
        return False
    try:
        from v7 import ref_strategies as R
        now_ms = int(time.time() * 1000)
        c1h = R.df_to_candles(df, "1h", now_ms)
        c4h = R.resample_candles(c1h, 4)
        if len(c1h) < 60 or len(c4h) < 30:
            return False
        tf1h, tf4h = R.analyze_timeframe(c1h[-240:], "1h"), R.analyze_timeframe(c4h[-240:], "4h")
        plan = None
        if levels:
            tps = [levels[k] for k in ("tp1", "tp2", "tp3") if levels.get(k)]
            plan = {"reference_entry": levels["entry"], "stop_loss": levels["stop"], "targets": tps}
        info = {"score": int(round((sig or {}).get("ref_score", 0))), "quality_label": "إرشادي", "setup_type": (sig or {}).get("ref_setup", "")}
        path = R.render_chart_png(sym, (sig or {}).get("src", "spot").capitalize(), info, tf4h, tf1h, plan, out_dir=os.path.join(data_dir, "charts"))
        cap = (head + "\n" if head else "") + R.describe(tf1h, tf4h, sym)
        return notifier.send_photo(str(path), cap[:1000], key=key, kind=kind, permit=_permit(sig), symbol=sym)
    except Exception as exc:
        print("chart error:", type(exc).__name__, redact(str(exc)))
        return False


def movers_radar(fetched, now, top_n=6):
    """رادار الصاعدين (قراءة فقط، ليس توصية): أعلى الصاعدين 24س من بيانات الدورة نفسها + السبب الرئيسي لعدم التوصية. لا يغيّر أي قرار."""
    from v7 import diagnostics as DG
    rows = []
    for item, h1, h4, h15, err in fetched:
        try:
            if h1 is None or item["src"] != "spot" or len(h1) < 26:
                continue
            chg = (float(h1["close"].iloc[-1]) / float(h1["close"].iloc[-25]) - 1.0) * 100.0
            rows.append((chg, item["symbol"]))
        except Exception:
            continue
    rows.sort(reverse=True)
    recs = {}
    for r in DG.records():
        recs[r["symbol"]] = r                                   # آخر سبب مسجّل للعملة
    out = []
    for chg, sym in rows[:top_n]:
        if chg < 3.0:
            break
        r = recs.get(sym)
        if not r:
            why = "لا يوجد إعداد فني مكتمل (لا نمط دخول الآن)"
        else:
            k = r["kind"]
            if k == "ref_no_depth":
                why = "دفتر الأوامر ضعيف (فارق سعر/عمق أقل من الحد)"
            elif k == "ref_gate_rejected":
                why = "إعداد موجود لكن البوابة الأخيرة رفضته: " + "؛".join(str(x)[:50] for x in (r.get("reasons") or [])[:2])
            elif k == "ref_short_history":
                why = "تاريخ العملة قصير (إدراج حديث)"
            elif k in ("data_quality", "no_data"):
                why = "بيانات غير كافية للفحص"
            else:
                why = "لا يوجد إعداد فني مكتمل"
        out.append(f"• {sym.replace('USDT', '')} {chg:+.1f}% — {why}")
    if not out:
        return None
    return "📡 رادار الصاعدين (معلومة فقط، ليس توصية)\n" + "\n".join(out)


def kbreak_step(cfg, fetched, fault, notifier, data_dir, now):
    """اختراق Keltner على 4h بحجم عالٍ + فلتر نظام BTC (v7/kbreak.py): القاعدة المختبرة تاريخياً ثم البوابة الموحدة كاملة. Spot فقط، توصية بلا تنفيذ."""
    from v7 import kbreak as KB
    kc = {**KB.DEFAULTS, **cfg.get("kbreak", {})}
    if kc["mode"] == "off" or fault:
        return 0
    btc4 = None                                                   # فلتر BTC محذوف نهائياً
    sp = os.path.join(data_dir, "kbreak_state.json")
    try:
        with open(sp, encoding="utf-8") as fh:
            st = json.load(fh)
    except Exception:
        st = {}
    found = []
    for item, h1, h4, h15, err in fetched:
        if h1 is None or h4 is None or item["src"] != "spot" or now - st.get(item["symbol"], 0) < kc["cooldown_h"] * 3600:
            continue
        try:
            sig = KB.signal(h4, btc4, kc)
        except Exception:
            continue
        if not sig:
            continue
        try:
            qv1h = float((h1["close"] * h1["volume"]).iloc[-24:].sum())
        except Exception:
            continue
        if qv1h < kc["min_quote_volume_usd"]:
            continue
        sig["quote_volume_24h"] = qv1h
        okA, ntA = _analysis(cfg, data_dir, h1, sig, "kbreak", item["symbol"], now)
        if not okA:
            continue
        sig["analysis_txt"] = ntA
        found.append((item["symbol"], sig, h1))
    found.sort(key=lambda x: -x[1]["rvol"])
    rec_day, left = _day_budget(st, "kbreak", kc["max_per_day"], now)
    sent = 0
    for key, sig, h1 in found[:int(kc["max_per_cycle"])]:
        _log(data_dir, "kbreak_signals.jsonl", {"symbol": key, "mode": kc["mode"], "signal_ms": sig["signal_ms"], "rvol": sig["rvol"],
                                                **{k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "tp3", "atr")}})
        if kc["mode"] != "live":
            st[key] = now                                         # تجريبي: يُسجَّل مرة واحدة فقط
            continue
        if left <= 0 or not _global_allow(cfg, data_dir, key, now, "kbreak"):
            continue                                              # حُجبت بسقف عام/يومي أو عملة أُرسلت لها توصية أخرى: لا تُستهلك فترة التهدئة (تُعاد المحاولة لاحقاً)
        st[key] = now
        left -= 1; rec_day["n"] += 1
        sz = KB.size_usd(sig, cfg["capital_usd"], kc) * float(sig.get("size_factor", 1.0))
        txt = _msg(cfg, key, "اختراق Keltner على 4h", sig,
                   [f"إغلاق 4h فوق قناة Keltner العليا بحجم {sig['rvol']:.1f}× المعتاد", "فوق EMA200 (4h)", f"RSI {sig['rsi']:.0f}"],
                   f"حجم تقديري: {sz:,.0f}$ (مخاطرة {kc['risk_pct']}% من {cfg['capital_usd']:,.0f}$)",
                   KB.exit_text(kc) + "\nنتيجته التاريخية ضعيفة الهامش (نسبة الربح ~40%) ولا تضمن الربح." + sig.get("analysis_txt", ""))
        send_signal(notifier, sig, txt, f"kbreak:{key}:{sig['signal_ms']}", key)
        if cfg.get("charts", {}).get("on_signals", True):
            send_chart(notifier, data_dir, key, h1, f"chart:kbreak:{key}:{sig['signal_ms']}",
                       levels={k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "tp3")}, sig=sig)
        sent += 1
    try:
        os.makedirs(data_dir, exist_ok=True)
        with open(sp, "w", encoding="utf-8") as fh:
            json.dump(st, fh)
    except Exception:
        pass
    return sent


def classic_step(cfg, fetched, fault, notifier, data_dir, now):
    """12 استراتيجية كلاسيكية (v7/classics.py): كل واحدة بقاعدتها ومؤشراتها، ثم البوابة الموحدة كاملة. Spot فقط، توصية بلا تنفيذ. mode لكل استراتيجية: live|paper|off."""
    from v7 import classics as CL
    cc = {**CL.DEFAULTS, **cfg.get("classics", {})}
    modes = cc.get("modes", {})
    active = [k for k in CL.DEFS if modes.get(k, "paper") != "off"]
    if not active or fault:
        return 0
    btc4 = None                                                   # فلتر BTC محذوف نهائياً
    sp = os.path.join(data_dir, "classics_state.json")
    try:
        with open(sp, encoding="utf-8") as fh:
            st = json.load(fh)
    except Exception:
        st = {}
    found = []
    for item, h1, h4, h15, err in fetched:
        if h1 is None or h4 is None or item["src"] != "spot":
            continue
        for k in active:
            skey = f"{k}:{item['symbol']}"
            if now - st.get(skey, 0) < cc["cooldown_h"] * 3600:
                continue
            try:
                sig = CL.signal(k, h4 if CL.DEFS[k][1] == "4h" else h1, btc4, cc)
            except Exception:
                continue
            if not sig:
                continue
            try:
                qv1h = float((h1["close"] * h1["volume"]).iloc[-24:].sum())
            except Exception:
                continue
            if qv1h < cc["min_quote_volume_usd"]:
                continue
            sig["quote_volume_24h"] = qv1h
            okA, ntA = _analysis(cfg, data_dir, h1, sig, k, item["symbol"], now)
            if not okA:
                continue
            sig["analysis_txt"] = ntA
            found.append((item["symbol"], k, sig, h1))
    found.sort(key=lambda x: -x[2]["rvol"])
    rec_day, left = _day_budget(st, "classics", cc["max_per_day"], now)
    sent = 0; n_cycle = 0
    for sym, k, sig, h1 in found:
        if n_cycle >= int(cc["max_per_cycle"]):
            break
        skey = f"{k}:{sym}"
        _log(data_dir, "classic_signals.jsonl", {"symbol": sym, "strategy": k, "mode": modes.get(k, "paper"), "signal_ms": sig["signal_ms"],
                                                 **{x: sig[x] for x in ("entry", "stop", "tp1", "tp2", "tp3", "atr")}})
        if modes.get(k, "paper") != "live":
            st[skey] = now                                        # تجريبي: يُسجَّل مرة واحدة فقط (وقد يُرسل عبر notify_promote إن اتفقت المؤشرات)
            continue
        if left <= 0 or not _global_allow(cfg, data_dir, sym, now, k):
            continue
        st[skey] = now
        left -= 1; rec_day["n"] += 1; n_cycle += 1
        sz = CL.size_usd(sig, cfg["capital_usd"], cc) * float(sig.get("size_factor", 1.0))
        name_ar, _tf, need_btc, _h, _w, _fn, _fam, why = CL.DEFS[k]
        reasons = [why] + []
        txt = _msg(cfg, sym, name_ar + " (كلاسيكية)", sig, reasons,
                   f"حجم تقديري: {sz:,.0f}$ (مخاطرة {cc['risk_pct']}% من {cfg['capital_usd']:,.0f}$)",
                   CL.exit_text(k) + "\nاجتازت اختبار الـ100 تاريخياً بهامش صغير ولا تضمن الربح." + sig.get("analysis_txt", ""))
        send_signal(notifier, sig, txt, f"{k}:{sym}:{sig['signal_ms']}", sym)
        if cfg.get("charts", {}).get("on_signals", True):
            send_chart(notifier, data_dir, sym, h1, f"chart:{k}:{sym}:{sig['signal_ms']}",
                       levels={x: sig[x] for x in ("entry", "stop", "tp1", "tp2", "tp3")}, sig=sig)
        sent += 1
    try:
        os.makedirs(data_dir, exist_ok=True)
        with open(sp, "w", encoding="utf-8") as fh:
            json.dump(st, fh)
    except Exception:
        pass
    return sent


def tbreak_step(cfg, fetched, fault, notifier, data_dir, now):
    """اختراق اتجاهي بحجم عالٍ + وقف متحرك (v7/tbreak.py): القاعدة المختبرة تاريخياً ثم البوابة الموحدة كاملة. Spot فقط، توصية بلا تنفيذ."""
    from v7 import tbreak as TB
    tc = {**TB.DEFAULTS, **cfg.get("tbreak", {})}
    if tc["mode"] == "off" or fault:
        return 0
    sp = os.path.join(data_dir, "tbreak_state.json")
    try:
        with open(sp, encoding="utf-8") as fh:
            st = json.load(fh)
    except Exception:
        st = {}
    found = []
    for item, h1, h4, h15, err in fetched:
        if h1 is None or item["src"] != "spot" or now - st.get(item["symbol"], 0) < tc["cooldown_h"] * 3600:
            continue
        try:
            sig = TB.signal(h1, tc)
        except Exception:
            continue
        if sig and sig["quote_volume_24h"] >= tc["min_quote_volume_usd"]:
            okA, ntA = _analysis(cfg, data_dir, h1, sig, "tbreak", item["symbol"], now)
            if not okA:
                continue
            sig["analysis_txt"] = ntA
            found.append((item["symbol"], sig, h1))
    found.sort(key=lambda x: -x[1]["rvol"])
    rec_day, left = _day_budget(st, "tbreak", tc["max_per_day"], now)
    sent = 0
    for key, sig, h1 in found[:int(tc["max_per_cycle"])]:
        _log(data_dir, "tbreak_signals.jsonl", {"symbol": key, "mode": tc["mode"], "signal_ms": sig["signal_ms"], "rvol": sig["rvol"],
                                                **{k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "tp3", "atr")}})
        if tc["mode"] != "live":
            st[key] = now                                         # تجريبي: يُسجَّل مرة واحدة فقط
            continue
        if left <= 0 or not _global_allow(cfg, data_dir, key, now, "tbreak"):
            continue                                              # حُجبت بسقف عام/يومي أو عملة أُرسلت لها توصية أخرى: لا تُستهلك فترة التهدئة (تُعاد المحاولة لاحقاً)
        st[key] = now
        left -= 1; rec_day["n"] += 1
        sz = TB.size_usd(sig, cfg["capital_usd"], tc) * float(sig.get("size_factor", 1.0))
        txt = _msg(cfg, key, "اختراق اتجاهي بوقف متحرك", sig,
                   [f"إغلاق فوق أعلى {int(tc['lookback'])} ساعة بحجم {sig['rvol']:.1f}× المعتاد", f"فوق EMA200 | RSI {sig['rsi']:.0f}", f"تغيّر 24س {sig['chg24']:+.1f}%"],
                   f"حجم تقديري: {sz:,.0f}$ (مخاطرة {tc['risk_pct']}% من {cfg['capital_usd']:,.0f}$)",
                   TB.trail_text(sig) + "\nنمط ربحه من قلة صفقات كبيرة: نسبة الربح التاريخية ~37% وأغلب الصفقات تُغلق بخسارة صغيرة؛ نتيجته التاريخية ضعيفة الهامش ولا تضمن الربح."
                   + sig.get("analysis_txt", ""))
        send_signal(notifier, sig, txt, f"tbreak:{key}:{sig['signal_ms']}", key)
        if cfg.get("charts", {}).get("on_signals", True):
            send_chart(notifier, data_dir, key, h1, f"chart:tbreak:{key}:{sig['signal_ms']}",
                       levels={k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "tp3")}, sig=sig)
        sent += 1
    try:
        os.makedirs(data_dir, exist_ok=True)
        with open(sp, "w", encoding="utf-8") as fh:
            json.dump(st, fh)
    except Exception:
        pass
    return sent


def mrashid_step(cfg, E, fetched, fault, notifier, data_dir, now):
    """استراتيجية «محمد الرشيد» (v7/mrashid.py): سحب سيولة 15m ← اتجاه أكبر ← iFVG صاعد 1m ← CISD صاعد 1m ← فلاتر، ثم البوابة الموحدة كاملة.
    Spot فقط، شراء فقط، توصية بلا تنفيذ. تجلب 1m للمرشحين فقط (حدّ أقصى max_fetch_1m). كل مرشح يُسجَّل بأسباب القبول/الرفض في التشخيص وmrashid_log.jsonl."""
    from v7 import mrashid as MR
    from v7 import diagnostics as DG
    mc = {**MR.DEFAULTS, **cfg.get("mrashid", {})}
    mode = mc.get("mode", "paper")
    if mode == "off" or fault:
        return 0
    sp = os.path.join(data_dir, "mrashid_state.json")
    try:
        with open(sp, encoding="utf-8") as fh:
            st = json.load(fh)
    except Exception:
        st = {}
    cands = []
    for item, h1, h4, h15, err in fetched:
        if h1 is None or h15 is None or item["src"] != "spot" or now - st.get(item["symbol"], 0) < mc["cooldown_h"] * 3600:
            continue
        try:
            qv = float((h1["close"] * h1["volume"]).iloc[-24:].sum())
            if qv < mc["min_quote_volume_usd"]:
                continue
            sw, why = MR.prefilter(h15, h1, h4, mc)
        except Exception:
            continue
        if sw:
            cands.append((qv, item, h1, h4, h15))
    cands.sort(key=lambda x: -x[0])
    found, n_eval = [], 0
    for qv, item, h1, h4, h15 in cands[:int(mc["max_fetch_1m"])]:
        sym = item["symbol"]
        try:
            rows = E.get(f"{E.SPOT}/api/v3/klines", {"symbol": sym, "interval": "1m", "limit": int(mc["bars_1m"]) + 1})
            import pandas as _pd
            d1 = _pd.DataFrame([[r[0], r[1], r[2], r[3], r[4], r[5], r[7], r[8], r[10]] for r in rows[:-1]],
                               columns=["t", "open", "high", "low", "close", "volume", "qv", "trades", "tbq"]).astype(float)
            d1["t"] = d1["t"].astype("int64")
        except Exception as exc:
            DG.add("mrashid", sym, item["src"], stage=1, text="فشل جلب 1m: " + type(exc).__name__)
            continue
        n_eval += 1
        try:
            res = MR.evaluate(sym, d1, h15, h1, h4, qv, mc)
        except Exception as exc:
            DG.add("mrashid", sym, item["src"], stage=1, text="خطأ تقييم: " + type(exc).__name__)
            continue
        txt = MR.reasons_text(res)
        DG.add("mrashid", sym, item["src"], stage=res["stage"], text=txt)
        _log(data_dir, "mrashid_log.jsonl", {"symbol": sym, "stage": res["stage"], "text": txt, "ok": bool(res["sig"]), "qv24": qv})
        sig = res["sig"]
        if not sig:
            continue
        okA, ntA = _analysis(cfg, data_dir, h1, sig, MR.KEY, sym, now)
        if not okA:
            continue
        sig["analysis_txt"] = ntA
        found.append((sym, sig, h1))
    rec_day, left = _day_budget(st, "mrashid", mc["max_per_day"], now)
    sent = 0
    for sym, sig, h1 in found[:int(mc["max_per_cycle"])]:
        _log(data_dir, "mrashid_signals.jsonl", {"symbol": sym, "mode": mode, "signal_ms": sig["signal_ms"], **{x: sig[x] for x in ("entry", "stop", "tp1", "tp2", "tp3", "atr")}})
        if mode != "live":
            st[sym] = now                                         # تجريبي: مرة واحدة؛ الحي يبدأ التهدئة عند الإرسال الفعلي فقط
            continue
        if left <= 0 or not _global_allow(cfg, data_dir, sym, now, MR.KEY):
            continue
        st[sym] = now
        left -= 1; rec_day["n"] += 1
        sz = MR.size_usd(sig, cfg["capital_usd"], mc) * float(sig.get("size_factor", 1.0))
        txt = _msg(cfg, sym, MR.NAME_AR + " (سحب سيولة + iFVG + CISD)", sig, MR.reason_lines(sig),
                   f"حجم تقديري: {sz:,.0f}$ (مخاطرة {mc['risk_pct']}% من {cfg['capital_usd']:,.0f}$)", MR.exit_text() + sig.get("analysis_txt", ""))
        send_signal(notifier, sig, txt, f"{MR.KEY}:{sym}:{sig['signal_ms']}", sym)
        if cfg.get("charts", {}).get("on_signals", True):
            send_chart(notifier, data_dir, sym, h1, f"chart:{MR.KEY}:{sym}:{sig['signal_ms']}", levels={x: sig[x] for x in ("entry", "stop", "tp1", "tp2", "tp3")}, sig=sig)
        sent += 1
    try:
        os.makedirs(data_dir, exist_ok=True)
        with open(sp, "w", encoding="utf-8") as fh:
            json.dump(st, fh)
    except Exception:
        pass
    return sent


def gainers_step(cfg, fetched, fault, notifier, data_dir, now):
    """اصطياد الصاعدين مبكراً: اختراق 48 ساعة + حجم ≥3× + تغيّر 24س بين +5% و+30% (قبل أن تتأخر). شراء Spot فقط."""
    from v7 import gainers as GN
    gc = {**GN.DEFAULTS, **cfg.get("gainers", {})}
    if gc["mode"] == "off" or fault:
        return 0
    sp = os.path.join(data_dir, "gainers_state.json")
    try:
        with open(sp, encoding="utf-8") as fh:
            st = json.load(fh)
    except Exception:
        st = {}
    found = []
    for item, h1, h4, h15, err in fetched:
        if h1 is None or item["src"] != "spot" or now - st.get(item["symbol"], 0) < gc["cooldown_h"] * 3600:
            continue
        try:
            sig = GN.signal(h1, gc)
        except Exception:
            continue
        if sig and sig["quote_volume_24h"] >= gc["min_quote_volume_usd"]:
            okA, ntA = _analysis(cfg, data_dir, h1, sig, "gainers", item["symbol"], now)
            if not okA:
                continue
            sig["analysis_txt"] = ntA
            found.append((item["symbol"], sig, h1))
    found.sort(key=lambda x: -x[1]["rvol"])
    rec_day, left = _day_budget(st, "gainers", gc["max_per_day"], now)
    sent = 0
    px = lambda x: f"{x:.6g}"
    for key, sig, h1 in found[:int(gc["max_per_cycle"])]:
        if gc["mode"] != "live":
            st[key] = now                                         # تجريبي: مرة واحدة؛ الحي يبدأ تهدئة الـ12 ساعة عند الإرسال الفعلي فقط
        _log(data_dir, "gainers_signals.jsonl", {"symbol": key, "mode": gc["mode"], "signal_ms": sig["signal_ms"], "chg24": sig["chg24"],
                                                 **{k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "tp3")}})
        if gc["mode"] != "live" or left <= 0:
            continue
        if not _global_allow(cfg, data_dir, key, now, "gainers"):
            continue
        st[key] = now
        left -= 1; rec_day["n"] += 1
        sz = GN.size_usd(sig, cfg["capital_usd"], gc) * float(sig.get("size_factor", 1.0))
        txt = _msg(cfg, key, "اصطياد الصاعدين مبكراً", sig,
                   [f"اختراق أعلى 48 ساعة بحجم {sig['rvol']:.1f}× المعتاد", f"تغيّر 24س {sig['chg24']:+.1f}% (لم يتأخر بعد)", f"RSI {sig['rsi']:.0f}"],
                   f"حجم تقديري: {sz:,.0f}$ (مخاطرة {gc['risk_pct']}% من {cfg['capital_usd']:,.0f}$)", sig.get("analysis_txt", ""))
        send_signal(notifier, sig, txt, f"gainers:{key}:{sig['signal_ms']}", key)
        if cfg.get("charts", {}).get("on_signals", True):
            send_chart(notifier, data_dir, key, h1, f"chart:gainers:{key}:{sig['signal_ms']}",
                       levels={k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "tp3")}, sig=sig)
        sent += 1
    try:
        os.makedirs(data_dir, exist_ok=True)
        with open(sp, "w", encoding="utf-8") as fh:
            json.dump(st, fh)
    except Exception:
        pass
    return sent


def chart_step(cfg, E, notifier, data_dir, now):
    """شارت تحليل (1h/4h): يومياً للرموز في charts.daily_symbols، وعند الطلب عبر CHART_SYMBOLS (مثال BTCUSDT,ETHUSDT). تقرير وليس توصية."""
    cc = cfg.get("charts", {})
    u = _utc_now()
    wanted = []
    if u.hour >= cfg["telegram"]["daily_report_hour_utc"]:
        wanted += [(s_, f"chartday:{s_}:{u.strftime('%Y-%m-%d')}") for s_ in cc.get("daily_symbols", [])]
    for s_ in [x.strip().upper() for x in os.getenv("CHART_SYMBOLS", "").replace("،", ",").split(",") if x.strip()]:
        wanted.append((s_ if s_.endswith("USDT") else s_ + "USDT", f"chartreq:{s_}:{int(now)}"))
    n = 0
    for sym, key in wanted:
        try:
            df = E.klines({"src": "spot", "symbol": sym}, "1h", 420)
        except Exception as exc:
            print(f"chart {sym}: تعذّر جلب الشموع:", redact(str(exc))[:80])
            continue
        n += bool(send_chart(notifier, data_dir, sym, df, key, kind="report"))      # تحليل عند الطلب (ليس توصية): بلا مستويات دخول/وقف
    return n


PACK_EVIDENCE = {
    "breakout": "اختبارها على 34 عملة حقيقية لم يربح (PF 0.62–0.73 بعد التكاليف).",
    "trend_following": "اختبارها لم يربح في التدريب والتحقق (PF 0.75–0.88)، وPF≈1.13 في الفترة الأخيرة فقط.",
    "vwap_pullback": "اختبارها لم يربح (PF 0.70–0.78 بعد التكاليف).",
    "liquidity_sweep": "اختبارها لم يربح (PF 0.59–0.78 بعد التكاليف).",
    "mean_reversion": "اختبارها الأسوأ (PF 0.50–0.68 بعد التكاليف) حتى في السوق العرضي.",
}


def pack_step(cfg, fetched, fault, notifier, data_dir, now, paper=None):
    """حزمة الاستراتيجيات الخمس + موجّه نظام السوق. الوضع الافتراضي paper: تُسجَّل وتُتتبَّع نتائجها ولا تُرسل."""
    from v7 import strategy_pack as SP
    from v7.market_regime import LABELS_AR
    pc = SP.merged(cfg.get("pack", {}))
    if fault or all(pc[n]["mode"] == "off" for n in SP.NAMES):
        return 0
    sp = os.path.join(data_dir, "pack_state.json")
    try:
        with open(sp, encoding="utf-8") as fh:
            st = json.load(fh)
    except Exception:
        st = {}
    found = []
    for item, h1, h4, h15, err in fetched:
        if h1 is None or item["src"] != "spot":
            continue
        try:
            reg = SP.regime4(h4) if h4 is not None and len(h4) >= 60 else "sideways"
            names = SP.allowed(reg, pc)
        except Exception:
            continue
        for name in names:
            k = f"{item['symbol']}:{name}"
            if now - st.get(k, 0) < pc["cooldown_h"] * 3600:
                continue
            try:
                sig = SP.signal(h1, name, pc, regime=reg)
            except Exception as exc:
                print("pack error:", name, type(exc).__name__)
                continue
            if sig and sig["quote_volume_24h"] >= pc["min_quote_volume_usd"]:
                okA, ntA = _analysis(cfg, data_dir, h1, sig, name, item["symbol"], now)
                if not okA:
                    continue
                sig["analysis_txt"] = ntA
                found.append((item, name, sig, h1))
    found.sort(key=lambda x: -x[2]["quote_volume_24h"])
    sent = 0
    px = lambda x: f"{x:.6g}"
    live_n = 0
    rec_day, left = _day_budget(st, "pack", pc["max_per_day"], now)
    for item, name, sig, h1 in found:
        mode = pc[name]["mode"]
        sym = item["symbol"]
        rec = {"symbol": sym, "strategy": name, "mode": mode, "regime": sig["regime"], "signal_ms": sig["signal_ms"],
               "clusters": sig["clusters"], "reasons": sig["reasons"], **{k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "tp3")}}
        _log(data_dir, "pack_signals.jsonl", rec)
        if mode != "live":
            st[f"{sym}:{name}"] = now                                   # تجريبي: مرة واحدة؛ الحي يبدأ تهدئته عند الإرسال الفعلي فقط
        if paper is not None:                                           # نتائج افتراضية تُتتبَّع تلقائياً وتظهر في التقرير اليومي
            try:
                paper.register(item, {**{k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "tp3")}, "etype": "immediate", "price": sig["entry"],
                                      "cost_pct": float(cfg["risk"]["fee_roundtrip_pct"]) + 0.05, "strategy": SP.AR[name],
                                      "strategy_key": f"pack_{name}", "market_regime": sig["regime"], "mode": mode},
                               sig["signal_ms"], meta={"pack": name})
            except Exception as exc:
                print("pack paper register failed:", type(exc).__name__)
        if mode != "live" or live_n >= int(pc["max_per_cycle"]) or left <= 0:
            continue
        if not _global_allow(cfg, data_dir, sym, now, name):
            continue
        st[f"{sym}:{name}"] = now
        left -= 1; rec_day["n"] += 1
        sz = SP.size_usd(sig, cfg["capital_usd"], pc) * float(sig.get("size_factor", 1.0))
        txt = _msg(cfg, sym, f"{SP.AR[name]} ({name})", sig, list(sig["reasons"])[:3],
                   f"حجم تقديري: {sz:,.0f}$ (مخاطرة {pc['risk_pct']}% من {cfg['capital_usd']:,.0f}$)",
                   f"✅ تأكيد المؤشرات: {sig['confirmations']} مجموعات مستقلة ({'، '.join(sig['confirm_list'])})" + sig.get("analysis_txt", ""))
        send_signal(notifier, sig, txt, f"pack:{sym}:{name}:{sig['signal_ms']}", sym)
        if cfg.get("charts", {}).get("on_signals", True):
            send_chart(notifier, data_dir, sym, h1, f"chart:pack:{sym}:{name}:{sig['signal_ms']}",
                       levels={k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "tp3")}, head=f"📊 {SP.AR[name]}", sig=sig)
        live_n += 1; sent += 1
    try:
        os.makedirs(data_dir, exist_ok=True)
        with open(sp, "w", encoding="utf-8") as fh:
            json.dump(st, fh)
    except Exception:
        pass
    return sent


REF_EVIDENCE = "منطق منقول من سكربت مرجعي ولم يثبت ربحه باختبار مستقل؛ درجة التوافق الفنية إرشادية وليست احتمال ربح."


def _ref_eval(R, rc, feed, item, h1, h4, h15, btc_c, now_ms, dg=None):
    """تقييم الاستراتيجيات المرجعية لعملة واحدة (شموع مغلقة فقط). -> (مرشحات، سبب_تخطي). لا يرسل شيئاً ولا يلمس الحالة."""
    sym = item["symbol"]
    c1h = R.df_to_candles(h1, "1h", now_ms)
    c4h = R.df_to_candles(h4, "4h", now_ms) if h4 is not None and len(h4) >= 60 else []
    if len(c4h) < 50:
        c4h = R.resample_candles(c1h, 4)
    if len(c1h) < 100 or len(c4h) < 30:
        if dg is not None:
            dg["rec"] = ("ref_short_history", {"n1h": len(c1h), "n4h": len(c4h), "req1h": 100, "req4h": 30})
        return [], "ref_short_history"
    tf1h, tf4h = R.analyze_timeframe(c1h[-240:], "1h"), R.analyze_timeframe(c4h[-240:], "4h")
    lv = feed.depth_levels(item)
    depth = R.book_metrics({"bids": lv[0], "asks": lv[1]}) if lv else None
    if depth is None and item["src"] == "spot" and lv:
        depth = R.book_weak({"bids": lv[0], "asks": lv[1]})      # دفتر ضعيف: يُفحص النمط ثم توصية بحجم مخفّض وتنبيه (الحد الأدنى للعمق/السبريد ثابت)
    if depth is None and item["src"] == "spot":
        if dg is not None:
            from v7 import diagnostics as DG
            dg["rec"] = ("ref_no_depth", {"book": DG.book_diag(lv[0], lv[1], R.MIN_ORDERBOOK_DEPTH_USD, R.MAX_SPREAD_PCT) if lv else None,
                                           "fetch_error": None if lv else getattr(feed, "depth_errors", {}).get(sym, "no_book")})
        return [], "ref_no_depth"                       # Spot: فشل السبريد/العمق أو غياب الدفتر = لا إشارة (لا نتجاوز الفحص)
    ask = min(a[0] for a in lv[1]) if lv else None      # Alpha بلا دفتر: لا نزعم فحصاً لم يُنجَز (البوابة الموحدة تسجّل سياسة Alpha)
    memo = {}

    def load_confirm():
        if "v" not in memo:
            c15 = R.df_to_candles(h15, "15m", now_ms) if h15 is not None else []
            d, _ = feed.klines(item, "1d", limit=120)
            memo["v"] = (c15, R.df_to_candles(d, "1d", now_ms))
        return memo["v"]

    out, why = [], "ref_evaluated"
    for name in rc["strategies"]:
        if name not in R.NAMES:
            continue
        if btc_c is not None and not R.market_filter(name, btc_c, c1h):
            if dg is not None:
                dg.setdefault("strat", {})[name] = "market_filter"           # السبب لكل استراتيجية على حدة (بدل سبب واحد مضلّل)
            continue
        res = R.evaluate_strategy(name, tf4h, tf1h, depth, load_confirm)
        if dg is not None:
            dg.setdefault("strat", {})[name] = "signal" if res else "no_setup_or_confirm_failed"
        if res:
            info, plan = res
            out.append({"name": name, "info": info, "plan": plan, "depth": depth, "ask": ask, "tf1h": tf1h, "tf4h": tf4h, "c1h": c1h, "item": item, "h1": h1})
    return out, why


def ref_step(cfg, fetched, fault, notifier, data_dir, now, paper=None):
    """استراتيجيات السكربت المرجعي (trend / bottom / breakout / retest): منطقها المستقل + market_filter + تأكيد الأطر، ثم نفس البوابة الموحدة
    (_analysis → DEC.decide) وحدود المخاطرة/التهدئة/منع الملاحقة وسجل signals.json، ثم الإرسال بتصريح القرار فقط. شراء Spot/Alpha للتوصية فقط."""
    from v7 import ref_strategies as R
    from pathlib import Path
    rc = R.configure(cfg.get("ref", {}))
    if rc["mode"] == "off" or fault:
        return 0
    feed = _CTX.get("feed")
    if feed is None:
        return 0
    R.ACCOUNT_SIZE = float(cfg.get("ref", {}).get("account_size", cfg["capital_usd"]))
    R.JOURNAL_FILE = Path(os.path.join(data_dir, rc["journal_file"]))
    now_ms = int(now * 1000)
    try:
        journal = R.load_journal()
    except Exception as exc:                                        # سجل تالف: خطأ صريح، لا إرسال (حدود الحماية تعتمد عليه)
        print("ref journal unreadable -> ref step stopped:", type(exc).__name__)
        return 0
    R.update_journal(journal, lambda m, sy, iv, n: R.df_to_candles(feed.klines({"src": m.lower(), "symbol": sy}, iv, n)[0], iv, now_ms), now_ms)
    brake = R.risk_brake(journal)
    sp = os.path.join(data_dir, "ref_state.json")
    try:
        with open(sp, encoding="utf-8") as fh:
            st = json.load(fh)
    except Exception:
        st = {}
    bdf, _ = feed.klines({"src": "spot", "symbol": "BTCUSDT"}, "1h")
    btc_c = R.df_to_candles(bdf, "1h", now_ms) or None
    stats = collections.Counter()
    items = [x for x in fetched if x[1] is not None and not R.is_excluded(x[0]["symbol"], rc["skip_symbols"])]

    def work(x):
        item, h1, h4, h15, err = x
        dg = {}
        try:
            out_, why_ = _ref_eval(R, rc, feed, item, h1, h4, h15, btc_c, now_ms, dg)
        except Exception as exc:
            out_, why_ = [], "ref_error:" + type(exc).__name__
        return out_, why_, dg
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        results = list(ex.map(work, items))
    cands = []
    from v7 import diagnostics as DG
    for (out, why, dg), x in zip(results, items):
        if not out and why != "ref_evaluated":
            stats[why] += 1
            DG.primary(x[0]["symbol"], why)
        for nm_, r_ in (dg.get("strat") or {}).items():
            stats[f"ref_{nm_}_{r_}"] += 1                            # عدّاد لكل استراتيجية (market_filter / no_setup_or_confirm_failed / signal)
        if dg.get("rec"):
            DG.add(dg["rec"][0], x[0]["symbol"], x[0]["src"], **dg["rec"][1])
        cands += out
    handled = set()                                                 # عملة واحدة = توصية واحدة، لكن تُجرَّب كل استراتيجياتها بترتيب الدرجة حتى تمر واحدة البوابة (لا يحجب الأعلى درجةً الأقل منه إن رُفض)
    n_syms = len({c["item"]["symbol"] for c in cands})
    sent = 0
    live_n = 0
    weak_n = 0
    rec_day, left = _day_budget(st, "ref", rc["max_per_day"], now)
    for c in sorted(cands, key=lambda z: -z["info"]["score"]):
        item, name, info, plan = c["item"], c["name"], c["info"], c["plan"]
        sym = item["symbol"]
        if sym in handled:
            continue
        skey = f"{item['src']}:{sym}"
        if R.should_suppress_alert(st, skey, info["setup_type"], plan["reference_entry"]):
            stats["ref_cooldown"] += 1
            continue
        if c["ask"] is not None and not R.chase_ok(c["ask"], plan):
            stats["ref_chase"] += 1
            continue
        c1h = c["c1h"]
        sig = {"entry": plan["reference_entry"], "stop": plan["stop_loss"], "tp1": plan["targets"][0], "tp2": plan["targets"][1],
               "tp3": plan["targets"][2] if len(plan["targets"]) > 2 else plan["targets"][1],
               "risk_pct_price": plan["risk_pct"], "signal_ms": int(c1h[-1]["open_time"]), "src": item["src"],
               "quote_volume_24h": float(sum(x["quote_volume"] for x in c1h[-24:])), "ref_score": info["score"], "ref_setup": info["setup_type"],
               "rr": plan["rr_ratios"]}
        tier = (c.get("depth") or {}).get("tier")
        sig["book_tier"] = tier
        if tier == "weak" and weak_n >= int(rc["weak_book_max_per_cycle"]):
            stats["ref_weak_cap"] += 1
            continue
        okA, ntA = _analysis(cfg, data_dir, c["h1"], sig, "ref_" + name, sym, now)
        if not okA:
            stats["ref_gate_rejected"] += 1
            DG.primary(sym, "ref_gate_rejected")
            DG.add("ref_gate_rejected", sym, item["src"], strategy=name, score=info["score"], reasons=list((sig.get("_dec") or {}).get("reasons") or []))
            continue
        handled.add(sym)                                            # مرّت البوابة: لا تُجرَّب استراتيجية أخرى لنفس العملة
        sig["analysis_txt"] = ntA
        mode = rc["mode"]
        _log(data_dir, "ref_signals.jsonl", {"symbol": sym, "market": item["src"], "strategy": name, "mode": mode, "score": info["score"], "signal_ms": sig["signal_ms"],
                                           **{k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "tp3")}})
        will_send = mode == "live" and live_n < int(rc["max_per_cycle"]) and left > 0 and brake is None
        if will_send and not _global_allow(cfg, data_dir, sym, now, "ref_" + name):
            will_send = False
        if will_send:                                               # تهدئة الـ180 دقيقة تبدأ عند الإرسال الفعلي فقط؛ توصية مكتومة/محجوبة بسقف لا تحجب إعادة المحاولة في الدورة التالية
            st[skey] = {"timestamp": now, "price": plan["reference_entry"], "setup_type": info["setup_type"]}
        cand = {"state_key": f"{skey}:{name}:{sig['signal_ms']}", "market": item["src"].capitalize(), "symbol": sym, "price": plan["reference_entry"],
                "score_info": {**info, "strategy": name}, "risk_plan": plan}
        try:
            R.journal_add(journal, cand, will_send, info["setup_type"])
        except Exception as exc:
            print("ref journal add failed:", type(exc).__name__)
        if paper is not None:
            try:
                paper.register(item, {**{k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "tp3")}, "etype": "immediate", "price": sig["entry"],
                                      "cost_pct": float(cfg["risk"]["fee_roundtrip_pct"]) + 0.05, "strategy": R.STRATEGY_LABELS[name],
                                      "strategy_key": f"ref_{name}", "mode": mode}, sig["signal_ms"], meta={"ref": name})
            except Exception as exc:
                print("ref paper register failed:", type(exc).__name__)
        if not will_send:
            stats["ref_not_sent_" + ("brake" if brake else "paper_or_limit")] += 1
            continue
        left -= 1; rec_day["n"] += 1; live_n += 1
        sz = R.position_size(plan["risk_pct"]) * (R.BREAKOUT_SIZE_FACTOR if name in ("breakout", "retest") else 1.0) * float(sig.get("size_factor", 1.0))
        weak_line = ""
        if tier == "weak":
            weak_n += 1
            sz *= float(rc["weak_book_size_factor"])
            weak_line = "\n📖 دفتر الأوامر ضعيف: الحجم مخفّض إلى %d%% — استخدم أمراً محدداً (Limit) ولا تستخدم أمر سوق" % round(float(rc["weak_book_size_factor"]) * 100)
        txt = _msg(cfg, sym, f"{R.STRATEGY_LABELS[name]} (مرجعي/{item['src']})", sig, list(info["top_factors"])[:3],
                   f"حجم تقديري: {sz:,.0f}$ (مخاطرة {R.RISK_PER_TRADE_PCT}% من {R.ACCOUNT_SIZE:,.0f}$)",
                   f"🧮 توافق فني إرشادي {info['score']}/100 ({info['quality_label']}) — ليس احتمال ربح\n{REF_EVIDENCE}" + weak_line + sig.get("analysis_txt", ""))
        send_signal(notifier, sig, txt, f"ref:{sym}:{name}:{sig['signal_ms']}", sym)
        if cfg.get("charts", {}).get("on_signals", True):
            send_chart(notifier, data_dir, sym, c["h1"], f"chart:ref:{sym}:{name}:{sig['signal_ms']}",
                       levels={k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "tp3")}, head=f"📊 {R.STRATEGY_LABELS[name]}", sig=sig)
        sent += 1
    try:
        R.save_journal(journal)
        os.makedirs(data_dir, exist_ok=True)
        with open(sp, "w", encoding="utf-8") as fh:
            json.dump(st, fh)
    except Exception as exc:
        print("ref state save failed:", type(exc).__name__)
    print(f"V7 ref[{rc['mode']}] candidates={n_syms} sent={sent} brake={brake} | {dict(stats)}")
    return sent


GATED_KEYS = {"volatility_squeeze_breakout", "liquidity_sweep_reclaim", "momentum_continuation"}


def _post_cycle(cfg, data_dir, ctx, notifier, now, n_ready, n_universe, stats, fault, sent_total):
    """نهاية الدورة: حلّ نتائج ذاكرة الصفقات، تقرير «لا صفقات»، التقرير الأسبوعي، والتنظيف التلقائي."""
    from v7 import decision as DEC, trade_memory as TM, strategy_performance as SPF, no_trade as NT, housekeeping as HK
    d = DEC.dcfg(cfg)
    if ctx is not None and DEC.mode(d, "trade_memory") != "off":
        fr = ctx["frames"]
        n = TM.resolve(data_dir, cfg, lambda sym, src: (fr.get(sym) or (None,))[0], now)
        if n:
            print(f"trade memory: resolved {n}")
    if ctx is not None and DEC.mode(d, "no_trade_report") != "off":
        NT.log_cycle(data_dir, now, n_ready, n_universe, ctx["candidates"], ctx["accepted_n"], ctx["reasons"], fault, stats.get("no_data", 0), ctx["engine_errors"], ctx.get("detail"))
        hrs = int(d["no_trade_report_hours"])
        slot = int(now // (hrs * 3600))
        if ctx["accepted_n"] == 0 and sent_total == 0:
            sm = NT.summarize(data_dir, hrs, now)
            txt = NT.report_text(sm, hrs)
            if txt:
                notifier.send(txt, key=f"notrade:{slot}", kind="report")
    u = dt.datetime.fromtimestamp(now, dt.timezone.utc)
    if DEC.mode(d, "strategy_performance") != "off" and u.weekday() == int(d["weekly_report_dow"]) and u.hour >= 8:
        txt = SPF.weekly_report(data_dir, d["strategy_performance"])
        notifier.send(txt, key=f"weekly:{u.strftime('%G-%V')}", kind="report")
    if ctx is not None and DEC.mode(d, "decision_intel") != "off" and (ctx.get("accepted_rows") or ctx.get("rejected_rows")):
        from v7 import decision_intel as DI
        rej = sorted(ctx.get("rejected_rows", []), key=lambda r: -(r.get("score") or 0))
        _log(data_dir, "decision_log.jsonl", {"ts": int(now), "accepted": ctx.get("accepted_rows", []), "rejected_top": DI.rejected_summary(rej, 10),
                                              "n_rejected": len(rej)})
    HK.run(data_dir, d.get("housekeeping"), now)
    feed = _CTX.get("feed")
    ee = int((ctx or {}).get("engine_errors", 0))
    OPS.record_cycle(data_dir, {"ts": int(now), "mode": MODE, "universe": n_universe, "scanned": n_ready, "candidates": (ctx or {}).get("candidates", 0),
                                "accepted": (ctx or {}).get("accepted_n", 0), "rejected": len((ctx or {}).get("rejected_rows", [])),
                                "reasons": dict(collections.Counter(r["cat"] for r in (ctx or {}).get("rejected_rows", []))),
                                "data_errors": getattr(feed, "failures", 0), "skipped": int(stats.get("no_data", 0)) + getattr(feed, "skipped", 0),
                                "rate_limited": getattr(feed, "rate_limited", 0), "pressure": getattr(feed, "pressure", False), "engine_errors": ee,
                                "fault": bool(fault), "engines": OPS.engine_status(d, (ctx or {}).get("feature_errors"), (ctx or {}).get("deriv_dead", False))})
    if ee and cfg["telegram"]["risk_alert"]:
        bad = ", ".join(f"{k}×{v}" for k, v in ((ctx or {}).get("feature_errors") or {}).items()) or "غير محدد"
        notifier.send(format_risk_alert("محرك", f"أخطاء داخلية في المحرك هذه الدورة ({bad}). القرارات المتأثرة اتُّخذت بأمان (عامل غير متاح لا يُحتسب نجاحاً)."), key=f"engerr:{int(now // 3600)}", kind="risk")


def _patch_tb(E):
    """يُبقي عمود taker-buy-base (فهرس 9 في شموع Spot) لحساب CVD دون تعديل ملف المحرك V5 المثبّت بالبصمة."""
    import pandas as pd
    if getattr(E, "_tb_patched", False) or not hasattr(E, "to_df"):
        return
    orig = E.to_df

    def to_df_tb(rows):
        df = orig(rows)
        try:
            tb = pd.to_numeric(pd.Series([r[9] if len(r) > 9 else None for r in rows[:-1]]), errors="coerce")
            if len(tb) == len(df):
                df["tb"] = tb.to_numpy(float)
        except Exception:
            pass
        return df
    E.to_df = to_df_tb
    E._tb_patched = True


def scan_v7(cfg, E, data_dir, cal, notifier=None, universe=None, feed=None, now=None):
    from v7 import send_gate as SG
    SG.configure(MODE)                                           # يُفعِّل حجب shadow وقاعدة «لا توصية بلا تصريح» في طبقة الإشعارات
    SG.assert_production_ready(cfg, MODE)                        # الإنتاج لا يعطّل مرحلة إلزامية (وإلا SystemExit)
    t0 = time.time()
    now = now or time.time()
    dq_ = cfg["data_quality"]
    feed = feed or DataFeed(E, max_fail_ratio=dq_["max_fail_ratio"], min_requests=dq_["min_requests"], retries=int(dq_.get("api_retries", 1)),
                            backoff_s=float(dq_.get("api_backoff_s", 1.0)), pressure_hits=int(dq_.get("api_pressure_hits", 3)))
    _patch_tb(E)
    feed.new_cycle()
    notifier = notifier or Notifier(os.getenv("TELEGRAM_TOKEN", ""), os.getenv("TELEGRAM_CHAT_ID", ""), data_dir, cfg)
    try:                                                         # تنبيه توقف المحرك/الجدولة: لا دورات مسجّلة منذ مدة طويلة
        wd = OPS.watchdog(data_dir, now, int(cfg.get("ops", {}).get("max_gap_min", 120)))
        if wd:
            notifier.send(format_risk_alert("توقف المحرك", wd), key=f"watchdog:{int(now // 3600)}", kind="risk")
    except Exception as exc:
        print("watchdog error:", redact(type(exc).__name__))
    _CTX["feed"] = feed
    tracker = LiveTracker(data_dir, cfg, source="live")
    paper = LiveTracker(data_dir, cfg, source="paper")           # untested strategies (confluence in `paper` mode) are only tracked here
    sig_engine = SignalEngine(cfg, E, cal)
    try:
        _BOOK["fetch"] = lambda sym: E.get(f"{E.SPOT}/api/v3/depth", {"symbol": sym, "limit": 100})
    except Exception:
        _BOOK["fetch"] = None
    state = E.load_state()
    stats = collections.Counter()
    hour_key = _utc_now().strftime("%Y%m%d%H")

    # ---- outcome updates first (events are sent once)
    def fetch_bars(item, since_ms):
        df, _ = feed.klines(item, "1h")
        return df
    for sid, typ, ts, val, rec in tracker.update(fetch_bars):
        if notifier.event_enabled(typ):
            notifier.send(format_event(typ, rec, val), key=f"{sid}:{typ}", kind="event")

    paper.update(fetch_bars)                                     # paper outcomes are recorded, never sent

    # ---- BTC context
    btc_item = {"src": "spot", "symbol": "BTCUSDT"}
    b1, e1 = feed.klines(btc_item, "1h")
    b4, e4 = feed.klines(btc_item, "4h")
    btc_v5 = btc6 = None
    # ---- BTC Market Safety: سياق السوق غير المكتمل أو القديم = لا توصيات جديدة (ويُميَّز عطل المصدر عن عدم تحقق شرط السوق)
    now_ms = int(now * 1000)
    for tf_, df_, err_, step_ in (("1h", b1, e1, 3_600_000), ("4h", b4, e4, 14_400_000)):
        why_ = None
        if df_ is None or len(df_) < 6:
            why_ = f"بيانات BTC {tf_} غير متاحة" + (f" ({err_})" if err_ else "")
        elif now_ms - (int(df_.t.iloc[-1]) + step_) > 2 * step_:
            why_ = f"بيانات BTC {tf_} قديمة (آخر شمعة مغلقة قبل {(now_ms - int(df_.t.iloc[-1]) - step_) / 60000:.0f} دقيقة)"
        if why_:
            print("BTC safety halt:", why_)
            _log(data_dir, "halts.jsonl", {"kind": "btc_data_failure", "reason": why_})
            OPS.record_cycle(data_dir, {"ts": int(now), "halt": "btc_data_failure", "mode": MODE, "data_errors": feed.failures, "reason": why_})
            if cfg["telegram"]["risk_alert"]:
                notifier.send(format_risk_alert("عطل مصدر البيانات", f"{why_}: أُوقفت التوصيات الجديدة في هذه الدورة (عطل في مصدر البيانات وليس شرط سوق غير متحقق؛ لا نعتمد على سياق ناقص أو قديم)."),
                              key=f"btcdata:{hour_key}", kind="risk")
            return {"scanned": 0, "issued": 0, "halt": "btc_data_failure", "reason": why_}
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
                          key=f"btc:{level}:{hour_key}", kind="risk")
        if level == "crash":
            print("BTC crash: no recommendations this cycle")
            OPS.record_cycle(data_dir, {"ts": int(now), "halt": "btc_crash", "mode": MODE, "data_errors": feed.failures})
            return {"scanned": 0, "issued": 0, "halt": "btc_crash"}
    else:
        print("BTC data unavailable:", e1 or e4)

    # بوابة BTC تحت EMA200 اليومي (macro_gate) محذوفة نهائياً بطلب المستخدم؛ نجلب اليومي فقط لوحدة الاتجاه اليومي
    bd = None
    if MODE != "off" and cfg.get("trend", {}).get("mode", "paper") != "off":
        bd, _ed = feed.klines(btc_item, "1d", limit=260)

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

    fetch_errs = {}                                                # تشخيص فقط: نص خطأ الجلب لكل فريم

    def fetch(item):
        h1, e = feed.klines(item, "1h")
        h4, e2 = feed.klines(item, "4h")
        h15, e3 = feed.klines(item, "15m")
        fetch_errs[item["symbol"]] = {"1h": e, "4h": e2, "15m": e3}
        return item, h1, h4, h15, (e or e2)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        fetched = list(pool.map(fetch, ready))

    fault = feed.fault()
    if fault:
        stats["feed_fault"] += 1
        if cfg["telegram"]["risk_alert"]:
            notifier.send(format_risk_alert("عطل بيانات", "فشل جلب بيانات Binance بنسبة مرتفعة: أُوقفت التوصيات في هذه الدورة (لا توصية أفضل من توصية ببيانات معطوبة)."),
                          key=f"fault:{hour_key}", kind="risk")

    # ---- محرك القرار الموحّد: سياق الدورة (إطارات كل العملات، القوة النسبية مقابل BTC، صحة الاستراتيجيات)
    ctx = None
    try:
        from v7 import decision as DEC, strategy_performance as SPF, trade_memory as TM
        dcf = DEC.dcfg(cfg)
        if dcf["enabled"] and MODE != "off":
            frames = {it["symbol"]: (h1_, h4_, h15_, it["src"]) for it, h1_, h4_, h15_, _e in fetched if h1_ is not None}
            b15, _ = feed.klines(btc_item, "15m")
            health = SPF.evaluate_health(data_dir, dcf["strategy_performance"], now) if DEC.mode(dcf, "strategy_performance") != "off" else {}
            dget = (lambda url, params: E.get(url, params, tries=1)) if DEC.mode(dcf, "oi_funding") != "off" else None
            ctx = DEC.new_ctx(now, frames, b1, b15, dget, health)
            if DEC.mode(dcf, "relative_strength") != "off":
                DEC.build_rs(ctx, dcf["relative_strength"])
    except Exception as exc:
        ctx = None
        print("decision ctx error:", redact(type(exc).__name__), redact(str(exc))[:100])
    _CTX["ctx"] = ctx
    _CTX["tracker"] = tracker

    closed, open_recs = tracker.closed(), tracker.active_for_portfolio()
    from v7 import diagnostics as DG
    DG.reset()
    decisions = []
    for item, h1, h4, h15, err in fetched:
        if h1 is None or h4 is None:
            stats["no_data"] += 1
            DG.primary(item["symbol"], "no_data")
            DG.add("no_data", item["symbol"], item["src"], missing=[n for n, d_ in (("1h", h1), ("4h", h4)) if d_ is None], errors=fetch_errs.get(item["symbol"]))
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
            DG.primary(item["symbol"], D["reasons"][0][0] if D["reasons"] else "reject")
            if D["reasons"] and D["reasons"][0][0] == "data_quality":
                try:
                    DG.add("data_quality", item["symbol"], item["src"], text=D["reasons"][0][1], detail=DG.dq_detail(h1, h4, int(now * 1000), cfg["data_quality"]))
                except Exception:
                    pass
        if D["status"] == "issue":
            decisions.append(D)
        _log(data_dir, "decisions.jsonl", {"symbol": item["symbol"], "src": item["src"], "status": D["status"], "stage": D["stage"],
                                           "reasons": [r[0] for r in D["reasons"]], "would_reject": [c for c, _ in D["would_reject"]],
                                           "v5_score": (D.get("__unknown__") or {}).get("score"),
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
        if pol == "send" and s.get("strategy_key") in GATED_KEYS:      # شروط مؤشرات صارمة لهذه الاستراتيجية، وإلا تُتتبَّع بصمت
            try:
                from v7 import gates as _G, strategy_pack as _SP
                okg, ro, co = _G.check(s["strategy_key"], _SP.features(D["_h1"].tail(420)))
            except Exception:
                okg = False
            if not okg:
                pol = "paper"; stats["gate_blocked"] += 1
        if pol != "send":                                   # reviewed policy: weak strategies are tracked silently or disabled
            stats[f"notify_{pol}"] += 1
            if pol == "paper" and not any(v["symbol"] == item["symbol"] for v in paper.active().values()):
                sid_p = paper.register(item, s, D["signal_close_ms"], meta={"v7_score": s["v7_score"], "strategy": s.get("strategy_key")})
                _log(data_dir, "paper_issued.jsonl", {"id": sid_p, "strategy": s.get("strategy_key"), "v7_score": s["v7_score"]})
            continue
        sg = {"entry": s.get("entry"), "stop": s.get("stop"), "tp1": s.get("tp1"), "tp2": s.get("tp2"), "tp3": s.get("tp3"), "no_book": item["src"] != "spot",
              "signal_ms": D.get("signal_close_ms"), "close_ms": D.get("signal_close_ms")}
        okA, ntA = _analysis(cfg, data_dir, D["_h1"], sg, s.get("strategy_key") or "__unknown__", item["symbol"], now)
        if not okA:
            stats["analysis_rejected"] += 1
            continue
        for k_ in ("stop", "tp1", "tp2", "tp3"):                # وقف تكيّفي (إن فُعِّل) يعدّل الأرقام التي تُرسل وتُتتبَّع
            if sg.get(k_) is not None and s.get(k_) is not None and sg[k_] != s[k_]:
                s[k_] = sg[k_]
        ret = D["_h1"].close.pct_change().tail(72).to_numpy()
        if any((lambda c: c is not None and c >= cfg["risk"]["corr_threshold"])(return_correlation(
                np.cumprod(1 + np.nan_to_num(a)), np.cumprod(1 + np.nan_to_num(ret)))) for a in accepted):
            stats["correlated_in_scan"] += 1
            continue
        if not _global_allow(cfg, data_dir, item["symbol"], now, s.get("strategy_key") or "__unknown__"):
            stats["global_limit"] += 1
            continue
        sid_ms = D["signal_close_ms"]
        Lv = (D.get("v7") or {}).get("levels") or {}
        dec_ = sg.get("_dec") or {}
        if Lv.get("entry_zone"):
            dec_["entry_zone"] = tuple(Lv["entry_zone"])
        if dec_.get("score") is None and (D.get("v7") or {}).get("score", {}).get("signal_score") is not None:
            dec_["score"] = float(D["v7"]["score"]["signal_score"])      # عند غياب درجة المحرك (مثلاً مُعطَّل) تُعرض درجة V7 الحالية
        sg["_dec"] = dec_
        if s.get("etype", "immediate") != "immediate" and dec_.get("support"):
            s["cancel_below"] = float(dec_["support"])        # تُلغى التوصية المعلّقة إذا أُغلقت شمعة تحت دعم الإبطال قبل تفعيل الدخول
        sg.update(entry=s.get("entry") or sg["entry"], stop=s["stop"])
        text = _msg(cfg, item["symbol"], " + ".join(s.get("strategies", [s.get("strategy", "V5")])), sg, list(s.get("reasons", []))[:3],
                    (f"حجم تقديري: {Lv['size_usd']:,.0f}$ (مخاطرة {Lv['risk_pct']}% من {cfg['capital_usd']:,.0f}$)" if Lv.get("size_usd") else ""),
                    (f"شرط إلغاء التوصية: {Lv['invalidation']}" if Lv.get("invalidation") else "") + ntA)
        text = text.replace("— Spot —", "— Alpha —") if item["src"] == "alpha" else text
        ev = cfg.get("strategy_evidence", {}).get(s.get("strategy_key"))
        if promoted:
            text += f"\n\n🔔 رُقّيت للإرسال بسبب توافق المؤشرات: {promoted}."
        if ev and "احتمالية" not in text:
            text += "\n\n" + DISCLAIMER
        sid = f"{item['src']}:{item['symbol']}:{sid_ms}"
        if cfg["telegram"]["send_new"]:
            send_signal(notifier, sg, text, f"new:{sid}", item["symbol"])
            if cfg.get("charts", {}).get("on_signals", True):
                send_chart(notifier, data_dir, item["symbol"], D["_h1"], f"chart:{sid}",
                           levels={k: s[k] for k in ("entry", "stop", "tp1", "tp2", "tp3") if isinstance(s.get(k), (int, float))}, sig=sg)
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
        by_src = {"live": compute_metrics(df, cfg["capital_usd"]) if len(df) else None,
                  "paper (الكل)": compute_metrics(dfp, cfg["capital_usd"]) if len(dfp) else None}
        if len(dfp) and "strategy_key" in dfp.columns:                       # أداء افتراضي لكل استراتيجية على حدة
            for sk_, g_ in dfp.groupby("strategy_key"):
                by_src[f"paper:{sk_}"] = compute_metrics(g_.reset_index(drop=True), cfg["capital_usd"])
        notifier.send(format_daily_report(by_src, u.strftime("%Y-%m-%d")),
                      key=f"daily:{u.strftime('%Y-%m-%d')}", kind="report")
        try:
            from v7 import decision as _DEC, trade_memory as _TM, strategy_performance as _SPF
            day_s = u.strftime("%Y-%m-%d")
            rows_ = [r for r in _TM.joined(data_dir) if r.get("decision") in _SPF.COUNTED]
            d0_ = dt.datetime(u.year, u.month, u.day, tzinfo=dt.timezone.utc).timestamp() * 1000
            closed_today = sum(1 for x in tracker.closed() if (x.get("exit_ts") or 0) >= d0_)
            last_c = (OPS.load(data_dir, now - 7200) or [{}])[-1]
            notifier.send(OPS.daily_text(data_dir, day_s, now, by_src.get("live"), _SPF.state_report(rows_) if rows_ else None, len(tracker.active()), closed_today,
                                         last_c.get("engines")), key=f"opsdaily:{day_s}", kind="report")
        except Exception as exc:
            print("ops daily report error:", redact(type(exc).__name__), redact(str(exc))[:80])
        try:
            from v7 import log_export as LX
            lp, inc_, skip_ = LX.build(data_dir, extra_dirs=(".",), secrets=(os.getenv("TELEGRAM_TOKEN", ""),),
                                       out_path=os.path.join(data_dir, "logs_export.zip"), now_label=u.strftime("%Y-%m-%d"))
            if lp:
                notifier.send_document(lp, f"🗂 سجلات {u.strftime('%Y-%m-%d')} ({len(inc_)} ملف) — أرسلها لـClaude لمراجعة النتائج وتعديل البوت", key=f"logs2:{u.strftime('%Y-%m-%d')}", kind="report")
            elif skip_:
                print("log export skipped:", skip_[:4])
        except Exception as exc:
            print("log export error:", redact(type(exc).__name__), redact(str(exc))[:80])
    hb = cfg["telegram"].get("heartbeat_hours", 0)
    if hb:
        top = ", ".join(f"{k}:{v}" for k, v in collections.Counter(stats).most_common(3)) or "لا شيء"
        notifier.send(f"✅ البوت يعمل (V7 / {MODE}) — {_utc_now().strftime('%Y-%m-%d %H:%M')} UTC\nفُحصت {len(ready)} من {len(universe)} عملة | توصيات هذه الدورة: {sent}"
                      f"\nأكثر أسباب الرفض: {top}\n(لا توصية = لا فرصة تجتاز الشروط الآن؛ هذه رسالة حالة وليست إشارة شراء)",
                      key=f"hb:{int(now // (hb * 3600))}", kind="system")
    try:
        reporting.write_status(data_dir, cfg, MODE, dict(stats), len(universe), len(ready), sent, tracker)
    except Exception as exc:
        print("status write failed:", redact(str(exc)))
    try:
        bsent = bottom_step(cfg, fetched, fault, notifier, data_dir, now) if MODE != "off" else 0
    except Exception as exc:
        bsent = 0; print("bottom step error:", redact(type(exc).__name__))
    csent = 0
    try:
        if MODE != "off":
            csent = ref_step(cfg, fetched, fault, notifier, data_dir, now, paper)
            csent += pack_step(cfg, fetched, fault, notifier, data_dir, now, paper)
            csent += kbreak_step(cfg, fetched, fault, notifier, data_dir, now)
            csent += tbreak_step(cfg, fetched, fault, notifier, data_dir, now)
            csent += classic_step(cfg, fetched, fault, notifier, data_dir, now)
            try:
                csent += mrashid_step(cfg, E, fetched, fault, notifier, data_dir, now)      # معزولة: خطؤها لا يوقف باقي الاستراتيجيات
            except Exception as exc:
                print("mrashid step error:", type(exc).__name__, redact(str(exc))[:80])
            csent += gainers_step(cfg, fetched, fault, notifier, data_dir, now)
            _hb = cfg["telegram"].get("heartbeat_hours", 0)
            if _hb:
                try:
                    _rd = movers_radar(fetched, now)
                    if _rd:
                        notifier.send(_rd, key=f"radar:{int(now // (_hb * 3600))}", kind="system")
                except Exception as exc:
                    print("radar error:", type(exc).__name__)
            chart_step(cfg, E, notifier, data_dir, now)
    except Exception as exc:
        print("extra strategies step error:", redact(type(exc).__name__), redact(str(exc))[:120])
    try:
        _post_cycle(cfg, data_dir, ctx, notifier, now, len(ready), len(universe), stats, fault, sent + bsent + csent)
    except Exception as exc:
        print("post-cycle error:", redact(type(exc).__name__), redact(str(exc))[:100])
    _CTX["ctx"] = None
    try:
        DG.flush(data_dir, now)                                      # تشخيص: السبب ← العملات (قراءة فقط)
    except Exception as exc:
        print("diagnostics error:", type(exc).__name__)
    print(f"V7[{MODE}] bottom_sent={bsent} ref+pack_sent={csent} scanned {len(ready)}/{len(universe)} | issued {sent} | {dict(stats)} | {time.time() - t0:.0f}s")
    return {"scanned": len(ready), "issued": sent, "stats": dict(stats)}


def _closed_df(closed):
    import pandas as pd
    rows = [dict(x, exit_ts=x.get("exit_ts"), fees_usd=(x.get("fees_usd") or 0.0)) for x in closed]      # الرسوم الفعلية من المتتبّع (لا صفر ثابت)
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
    from v7 import send_gate as SG
    SG.configure(MODE)
    if MODE == "off":                                    # plain V5: يتجاوز بوابة القرار الموحّدة -> ممنوع في الإنتاج
        if not SG.non_production():
            raise SystemExit("⛔ V7_MODE=off غير مسموح في الإنتاج: يتجاوز بوابة القرار الموحّدة. استخدم shadow (تحليل بلا إرسال) أو on.")
        E = load_engine(os.getenv("FILTER_MODE"), os.getenv("OPT_PRESET"))
        return E.scan_once()
    cfg, E, data_dir, cal = build()
    SG.assert_production_ready(cfg, MODE)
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
