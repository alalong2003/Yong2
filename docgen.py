"""Generates docs/INDICATORS_REFERENCE.md from the live registry, so the documentation can never drift from the code."""
from . import indicators_ext as XI

REQUESTED = [  # (indicator as requested, where it lives)
    ("EMA 9 / 20 / 50 / 100 / 200", "ext: ema_stack (20/50/200 كانت في V5)"), ("VWAP", "ext: vwap (V5: vwap_series)"), ("Anchored VWAP", "ext: anchored_vwap (V5: anchored_vwap)"),
    ("Supertrend", "V5 → Score (عنقود cloud)"), ("Ichimoku Cloud", "V5 → Score (عنقود cloud)"), ("ADX / DI+ / DI-", "V5: ADX في الزخم؛ ext: dmi"),
    ("Parabolic SAR", "ext: psar"), ("Aroon", "ext: aroon"), ("RSI", "V5 → Score (osc)"), ("MACD", "V5 → Score (macd)"), ("Stochastic RSI", "V5/V7 → Score (osc)"),
    ("CCI", "ext: cci"), ("Williams %R", "ext: williams_r"), ("ROC", "ext: roc"), ("Momentum", "ext: momentum"), ("TRIX", "ext: trix"),
    ("OBV / CMF / MFI", "V5 → Score (عنقود flow)"), ("RVOL", "V5 → Score"), ("Volume Profile", "ext: volume_profile"), ("Money Flow", "ext: ad_line (+MFI/CMF في V5)"),
    ("Volume Delta", "ext: volume_delta (يتطلب taker_buy_base؛ None بدونه)"), ("Order Book Imbalance", "ext: order_book_imbalance (حي فقط) + نسبة العمق في V5"),
    ("Bid/Ask Spread", "V5 finalize + فلتر liquidity في V7"), ("Liquidity Depth", "V7 filters.liquidity (عمق ±1% وأثر السعر)"),
    ("ATR", "V5/V7 (أساس الوقف والأهداف)"), ("Bollinger Bands / Width", "ext: bollinger, bb_width (V5: squeeze)"), ("Keltner Channels", "ext: keltner (V5: squeeze)"),
    ("Donchian Channels", "ext: donchian"), ("Historical Volatility", "ext: hist_vol"), ("Choppiness Index", "V5 (فلاتر) + ext: choppiness"),
    ("HH/HL/LH/LL، BOS، CHoCH، Swing", "V7 market_structure → Score"), ("Support & Resistance", "ext: support_resistance"), ("Supply & Demand / FVG / Order Blocks", "ext: zones"),
    ("Liquidity Sweeps", "V5 (استراتيجية reclaim) + ext: liquidity_sweep"),
    ("Engulfing / Hammer / Shooting Star / Pin Bar / Inside Bar", "V7 candles → Score"), ("Morning Star / Evening Star / Doji", "ext: candles_ext"),
]
FILTERS = [
    ("Multi-Timeframe Confirmation", "filters.mtf (تعارض قوي = رفض ناعم في gating=on)", "ON"),
    ("Trend Alignment Filter", "filters.trend_alignment (4س و1س صاعدان)", "OFF"),
    ("Volume Confirmation", "filters.volume", "ON"), ("Momentum Confirmation", "filters.momentum (دليل في Score)", "ON"),
    ("Breakout Confirmation", "filters.breakout_quality", "ON"), ("False Breakout Filter", "breakout_quality.fakeout + ext: liquidity_sweep", "ON"),
    ("Retest Confirmation", "filters.retest_confirmation (breakout_retest فقط)", "OFF"),
    ("Candle Pattern Confirmation", "filters.candles", "ON"), ("BTC Market Condition", "filters.btc + btc.mode", "ON"),
    ("Market Regime", "filters.regime + regime_policy", "ON"), ("Correlation", "filters.correlation + risk.corr_threshold", "ON"),
    ("Liquidity", "filters.liquidity", "ON"), ("Spread", "liquidity.max_spread_pct", "ON"), ("Volatility", "filters.volatility", "ON"),
    ("Risk/Reward", "min_rr", "ON"), ("تعارض المؤشرات الممتدة", "filters.ext_confirmation (عنقودان مستقلان معارضان)", "OFF"),
    ("حد أدنى للتأكيدات المستقلة", "min_independent_groups (0 = معطّل)", "OFF"),
]


def build():
    L = ["# مرجع المؤشرات والفلاتر V7", "",
         "> كل المؤشرات هنا **داعمة** فقط: لا توصية تصدر إلا من إحدى استراتيجيات V5 الست بعد شروطها الإلزامية. المؤشرات الجديدة **تُحسب وتُسجَّل افتراضيًا ولا تدخل Signal Score** (`in_score=false`) حتى يثبت اختبار تاريخي فائدتها.", "",
         "## كيف تفعّل/تعطّل/توزن مؤشرًا",
         "```json\nV7_OVERRIDES={\"indicators\": {\"cci\": {\"enabled\": true, \"in_score\": true, \"weight\": 0.6}, \"aroon\": {\"enabled\": false}}}\n```",
         "- `enabled`: يُحسب ويُسجَّل في `decisions`/الباك-تست. `in_score`: يدخل Score (فقط إن كان مناسبًا لاستراتيجية الإشارة). `weight`: وزنه داخل عنقوده.",
         "- العنقود (cluster): مؤشرات تقيس المعلومة نفسها تُحتسب **مرة واحدة** (متوسط موزون داخل العنقود، ثم متوسط بين العناقيد بوزن أقوى عضو). مثال: CCI + Williams + ROC + Momentum + RSI + StochRSI = عنقود `osc` = صوت واحد.",
         "- قرار الإدخال: `python run_backtest.py` يطبع جدول تأثير كل مؤشر (Train وOOS). يُنصح بالإدخال فقط إذا lift>0 في الاثنين مع ≥30 صفقة في كل جانب.", "",
         "## خريطة ما طلبته", "| المؤشر | أين |", "|---|---|"]
    L += [f"| {a} | {b} |" for a, b in REQUESTED]
    L += ["", "## الفلاتر", "| الفلتر | الإعداد | الافتراضي |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in FILTERS]
    L += ["", "لم يُرفع عدد الفلاتر الفعّالة افتراضيًا: الفلاتر الجديدة كلها **OFF**، وفي `gating=shadow` لا يرفض أي فلتر ناعم شيئًا أصلًا (يُسجَّل `would_reject` فقط).", "",
          "## المؤشرات الجديدة بالتفصيل (من الكود مباشرة)", "| المفتاح | الاسم | المجموعة / العنقود | الوزن | طريقة الحساب | شروط الاستخدام | الاستراتيجيات |", "|---|---|---|---|---|---|---|"]
    for k, r in XI.REGISTRY.items():
        st = "الكل" if r["strategies"] is None else "، ".join(sorted(r["strategies"]))
        L.append(f"| `{k}` | {r['name_ar']} | {r['group']} / {r['cluster']} | {r['default_weight']} | {r['formula']} | {r['usage']} | {st} |")
    L += ["", "## الموجود أصلًا في V5 (لم يُحذف)", "| المؤشر | العنقود في Score |", "|---|---|"] + [f"| {a} | {b} |" for a, b in XI.EXISTING.items()]
    L += ["", "## قواعد الاستخدام العامة", "- شموع **مغلقة** فقط؛ pivots تحتاج 3 شموع تأكيد؛ Donchian يستثني الشمعة الحالية.",
          "- إشارات المؤشر في [-1, +1] بميل صاعد (Spot Long فقط)؛ المؤشر الذي لا يمكن حسابه (مثل Volume Delta بلا taker-buy) يُهمَل ولا يُعوَّض بصفر.",
          "- ارتباط الإشارات: يُحسب في التقرير؛ أزواج |ρ|≥0.7 في عناقيد مختلفة (مثل EMA/DMI/Aroon) تعني أن تفعيلها معًا في Score يكرر المعلومة: فعّل واحدًا منها.",
          "- اختُبرت على سنتين من بيانات Binance حقيقية (34 عملة): لم يثبت lift موجب ثابت في التدريب وخارج العينة لأي مؤشر؛ لذلك كلها خارج Score افتراضيًا."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "INDICATORS_REFERENCE.md")
    open(path, "w", encoding="utf-8").write(build())
    print("written", path)
