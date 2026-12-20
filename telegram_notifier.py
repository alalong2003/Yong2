"""Telegram alerts (plain text). New signal / entry activated / target / stop / cancelled / expired / daily report /
market-risk alert. Each event is sent once (dedupe persisted). Tokens never appear in logs."""
import json, os, time
import requests
from .config import redact

DISCLAIMER = "⚠️ Signal Score تقييم لجودة الإشارة وفق القواعد وليس نسبة نجاح. تحليل فقط — لا تنفيذ تلقائي. حجم المركز تقدير وليس أمر شراء."
CANCEL_AR = {"stop_breached_before_fill": "كُسر الوقف قبل تفعيل الدخول", "tp1_reached_before_fill": "بلغ السعر الهدف الأول دون تفعيل الدخول (فاتت الفرصة)",
             "entry_not_triggered": "لم يتحقق شرط الدخول خلال المدة"}
LABEL = {"4h": "4H", "1h": "1H", "15m": "15M"}
TF_AR = {"bullish": "Bullish", "bearish": "Bearish", "neutral": "Neutral", "unknown": "—"}


def _mask(self_token, text):
    text = redact(text)
    return text.replace(self_token, "***") if self_token else text


def _px(x):
    return f"{x:.8g}" if x is not None else "—"


def pair(symbol):
    return f"{symbol[:-4]}/USDT" if symbol.endswith("USDT") else symbol


def format_signal(item, d, cfg):
    s, v = d["signal"], d["v7"]
    L, sc, reg, mtf = v["levels"], v["score"], v.get("regime"), v.get("mtf")
    z = L["entry_zone"]
    rr = L["rr"]
    reasons = list(s.get("reasons", []))[:3] + sc["strengths"][:3]
    risks = sc["weaknesses"][:3] + [t for _, t in d.get("would_reject", [])][:3]
    liq, vol = v.get("liquidity"), v.get("volume")
    lines = ["📊 BINANCE SPOT SIGNAL — V7", "",
             f"العملة: {pair(item['symbol'])}" + (" (Alpha)" if item["src"] == "alpha" else ""),
             "الاتجاه: BUY (شراء Spot فقط)", f"الاستراتيجية: {' + '.join(s.get('strategies', [s['strategy']]))}",
             f"حالة السوق: {reg['label'] if reg else '—'}", "", "الإطار الزمني:"]
    if mtf:
        lines += [f"- 4H: {TF_AR[mtf['4h']]}", f"- 1H: {TF_AR[mtf['1h']]}",
                  f"- 15M: {mtf['entry']['note']}"]
    lines += ["", f"منطقة الدخول: {_px(z[0])} – {_px(z[1])}  ({L['entry_mode']})", f"وقف الخسارة: {_px(L['stop'])}", "",
              "الأهداف:", f"- TP1: {_px(L['tp1'])}  (R:R {rr['tp1']:.2f})", f"- TP2: {_px(L['tp2'])}  (R:R {rr['tp2']:.2f})",
              f"- TP3: {_px(L['tp3'])}  (R:R {rr['tp3']:.2f})" if L["tp3"] else f"- TP3: — ({L['tp3_note']})", "",
              f"Risk/Reward (TP2 بعد الرسوم والانزلاق): {rr['tp2']:.2f}",
              f"Signal Score: {sc['signal_score']:.0f}/100 (ليس احتمال نجاح)", f"مستوى التقييم: {sc['tier']}",
              f"الثقة: {v['confidence_text']}",
              f"حالة السيولة: {liq['text'] if liq else '—'}",
              f"حجم التداول 24س: {liq['quote_volume_24h']:,.0f}$ | {vol['text'] if vol else ''}" if liq else "حجم التداول: —",
              f"توافق الأطر الزمنية: {mtf['conflict'] if mtf else '—'} ({mtf['agreement']:+.2f})" if mtf else "توافق الأطر الزمنية: —",
              "", "أسباب إصدار التوصية:"] + [f"- {r}" for r in reasons] + ["", "المخاطر:"] + ([f"- {r}" for r in risks] or ["- لا تحذيرات بارزة"])
    lines += ["", f"شرط إلغاء التوصية: {L['invalidation']}", "",
              f"المخاطرة المقترحة: {L['risk_pct']}% من رأس مال {cfg['capital_usd']:,.0f}$ → حجم تقديري {L['size_usd']:,.0f}$"
              + (" (مقيّد بسقف الحجم)" if L["size_capped"] else "") + f" | رسوم+انزلاق تقديرية {L['est_fees_usd'] + L['est_slippage_usd']:.2f}$",
              f"وضع الفلاتر: {cfg['engine']['filter_mode']} | بوابات V7: {d['gating']}"
              + (" (طبقات V7 للمعلومة فقط؛ القرار كما V5)" if d["gating"] == "shadow" else ""),
              f"وقت الإصدار: {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(d['signal_close_ms'] / 1000))}", "", DISCLAIMER]
    return "\n".join(lines)


def format_event(typ, rec, val):
    sym = pair(rec["symbol"])
    if typ == "filled":
        return f"✅ تفعيل الدخول — {sym}\nسعر التفعيل: {_px(val)}\nالوقف: {_px(rec['stop'])} | الهدف 1: {_px(rec['tp1'])}"
    if typ in ("tp1", "tp2", "tp3"):
        return f"🎯 {sym}: بلغ الهدف {typ[2:]} عند {_px(val)}"
    if typ == "stop":
        return f"🛑 {sym}: ضُرب وقف الخسارة عند {_px(val)}"
    if typ == "cancelled":
        return f"⚪ إلغاء التوصية — {sym}\nالسبب: {CANCEL_AR.get(val, val)}"
    if typ == "unfilled":
        return f"⌛ انتهت صلاحية انتظار الدخول — {sym} (لم يُفعَّل الدخول؛ لا تُحتسب صفقة)"
    if typ == "expired":
        return f"⏱ انتهت مدة التوصية — {sym}: أُغلقت افتراضيًا عند {_px(val)}"
    return f"{sym}: {typ}"


def format_daily_report(by_source, day_label):
    lines = [f"📈 تقرير الأداء اليومي — {day_label}", "(كل مصدر منفصل؛ لا خلط بين live وpaper وbacktest)"]
    for src, m in by_source.items():
        if not m or not m.get("trades"):
            lines.append(f"- {src}: لا صفقات مغلقة")
            continue
        lines.append(f"- {src}: {m['trades']} صفقة | صافي {m['net_pnl_usd']:+.2f}$ | PF {m.get('profit_factor')} | Expectancy {m['expectancy_r']:+.2f}R"
                     + (f" | ⚠️ {m['sample_warning']}" if m.get("sample_warning") else ""))
    lines.append("النتائج الافتراضية بعد الرسوم والانزلاق ولا تضمن أداءً مستقبليًا.")
    return "\n".join(lines)


def format_risk_alert(kind, text):
    return f"🚨 تنبيه مخاطر السوق ({kind})\n{text}"


class Notifier:
    def __init__(self, token, chat_id, data_dir, cfg, post=None):
        self.token, self.chat, self.cfg = token, chat_id, cfg["telegram"]
        self.post = post or requests.post
        self.path = os.path.join(data_dir, "notified.json")
        os.makedirs(data_dir, exist_ok=True)
        self.sent = set(self._load())
        self.outbox = []                                       # kept when no token (dry run) -> tests/inspection

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return []

    def _save(self):
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(sorted(self.sent)[-5000:], fh)

    def send(self, text, key=None):
        if key and key in self.sent:
            return False
        if not self.token or not self.chat:
            self.outbox.append(text)
            if key:
                self.sent.add(key); self._save()
            return False
        for attempt in range(2):
            try:
                r = self.post(f"https://api.telegram.org/bot{self.token}/sendMessage",
                              json={"chat_id": self.chat, "text": text, "disable_web_page_preview": True}, timeout=15)
                if r.status_code == 429 and attempt == 0:
                    time.sleep(min(int(r.json().get("parameters", {}).get("retry_after", 3)), 60)); continue
                if r.ok and r.json().get("ok"):
                    if key:
                        self.sent.add(key); self._save()
                    return True
                print("telegram error:", r.status_code, _mask(self.token, r.text[:160]))
                return False
            except Exception as exc:
                print("telegram send failed:", _mask(self.token, f"{type(exc).__name__}: {exc}"))
                return False
        return False

    def event_enabled(self, typ):
        t = self.cfg
        return {"filled": t["send_fills"], "tp1": t["send_targets"], "tp2": t["send_targets"], "tp3": t["send_targets"],
                "stop": t["send_stop"], "cancelled": t["send_cancel"], "unfilled": t["send_expired"], "expired": t["send_expired"]}.get(typ, True)
