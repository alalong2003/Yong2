# Binance Spot Bot V7 — توصيات وتحليل فقط (لا تنفيذ أوامر)

## الهيكل (مجلد عادي، بدون تضمين مضغوط)
```
bot.py                 نقطة التشغيل
bot_optimized_v5.py    محرك V5 الأساسي (مُحتفَظ به كما هو، مع تحديد ترميز UTF-8 فقط)
indicators.py regime.py   ملفان يستوردهما محرك V5
v7/                    كل وحدات V7 (إعدادات، إشارات، مخاطر، تتبّع، صيد القاع، اتجاه يومي ...)
requirements.txt  .env.example  .gitignore
.github/workflows/bot.yml   تشغيل تلقائي كل 30 دقيقة
tests/  run_backtest.py  download_candles.py  tools/  docs/   (للتطوير والاختبار)
```
## التشغيل على GitHub
1. مستودع **خاص**؛ ارفع كل الملفات أعلاه مع المجلدات.
2. Settings → Secrets → Actions: `TELEGRAM_TOKEN` و`TELEGRAM_CHAT_ID` (لا تضعهما في الكود).
3. Actions → binance-bot-v7 → Run workflow.

## سياسة الإرسال لكل استراتيجية (راجعتها على بيانات Binance حقيقية، سنتان، بعد التكاليف)
| الاستراتيجية | الأداء التاريخي | الافتراضي |
|---|---|---|
| trend_pullback | PF 0.80، −0.09R (69 صفقة) | **send** (مخاطرة 0.5%) |
| breakout_retest | PF 0.69، −0.26R (414) | paper |
| momentum_continuation | PF 0.56 (19) | paper |
| liquidity_sweep_reclaim | PF 0.41 (13) — ضعيفة، فُعّلت بطلب المستخدم | **send** (مخاطرة 0.5%) |
| dip_reversal | لا بيانات كافية | paper |
| volatility_squeeze_breakout | PF 0.11، −1.0R (66) | **off** |
| صيد القاع (توافق 7/7) | PF≈0.83 | send (بطلب المستخدم، مع تحذير) |
| ارتداد من دعم (توافق 6 من 7 + شمعة ارتداد + دعم) | PF 0.58–0.78 على آلاف الصفقات — **الأسوأ** | send بطلب المستخدم (حد أقصى 5 رسائل/دورة) |
| اتجاه يومي / Confluence | غير حاسم | paper |

**ترقية تلقائية:** أي استراتيجية في وضع paper تُرسل إذا اتفقت ≥70% من عناقيد مؤشراتها ولم يعارض أي عنقود (`notify_promote`). الاختبار التاريخي: هذا الشرط لا يحسّن الأداء.

`paper` = تُسجَّل ولا تُرسل. لتغيير أي استراتيجية: `V7_OVERRIDES='{"notify":{"breakout_retest":"send"}}'`.
**لا توجد أفضلية ربحية مثبتة لأي استراتيجية.** استخدم البوت للمراقبة، وبمخاطرة صغيرة إن نفّذت.
