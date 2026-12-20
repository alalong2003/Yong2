"""indicators.py — المؤشرات الأساسية التي يستوردها bot_optimized_v5.py:  ema, rsi, macd_hist, atr, pivots.
تعريفات قياسية (Wilder للـ RSI وATR). كلها تُحسب من الشموع المغلقة ولا تستخدم أي بيانات مستقبلية،
عدا pivots التي تعيد قممًا/قيعانًا مؤكدة فقط (تحتاج k شمعة بعدها) فلا يظهر pivot في آخر k شموع.
ملاحظة: كُتب هذا الملف ليطابق واجهة V5؛ إن كان لديك نسخة أصلية بتعريفات مختلفة قليلًا فقد تختلف الأرقام (لا المنطق)."""
import numpy as np
import pandas as pd


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    out = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    out = out.where(dn != 0, 100.0)            # لا خسائر إطلاقًا -> RSI = 100
    return out.where(~(up.eq(0) & dn.eq(0)), 50.0).fillna(50.0)


def macd_hist(s, fast=12, slow=26, sig=9):
    m = ema(s, fast) - ema(s, slow)
    return m - ema(m, sig)


def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def pivots(df, k=3):
    """(highs, lows): قوائم (index, price) لقمم/قيعان مؤكدة: أعلى/أدنى سعر ضمن k شموع على كل جانب."""
    hi, lo = [], []
    h, l = df.high.to_numpy(float), df.low.to_numpy(float)
    for i in range(k, len(df) - k):
        if h[i] == h[i - k:i + k + 1].max():
            hi.append((i, float(h[i])))
        if l[i] == l[i - k:i + k + 1].min():
            lo.append((i, float(l[i])))
    return hi, lo
