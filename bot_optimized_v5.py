"""
bot_optimized_v5.py — v4 + smart filter layer (FILTER_MODE=baseline|balanced|strict). baseline == v4 baseline. bot.py/indicators.py/regime.py stay untouched.

What changed vs v2 (details and rationale in CHANGELOG_V3.md). NONE of these changes has been
validated on historical data yet: they are hypotheses behind flags, to be A/B tested one by one.
  1. breakout_retest: removed v2's current-bar volume filter (it tested the retest bar, not the breakout
     bar); added an optional close-location filter on the breakout bar (close vs wick).
  2. volatility_squeeze_breakout: compression is now measured on the PRE-breakout window (v2 measured it
     over the last 7 bars, which contain the breakout itself); removed a no-op volume flag.
  3. trend_pullback: removed a dead over-extension guard; added two optional trend-quality guards (OFF).
  4. momentum_continuation: the RSI cap flag now actually takes effect (v2 clamped it with min()).
  5. Outcome tracker: pending-entry signals (retest/reclaim) need a FILL before TP/SL count;
     otherwise they expire as UNFILLED and are reported separately.
v4 adds OPT_PRESET=strict: fewer, higher-conviction signals (hard gates, see CHANGELOG_V4.md). Stricter != more profitable:
untested on history. Set OPT_PRESET=baseline to neutralise all new filters (v2 logic with its four flags disabled).
"""

import os, time, json, traceback, collections, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import numpy as np
import pandas as pd
from indicators import ema, rsi, macd_hist, atr, pivots
from regime import detect_regime, btc_state, LABEL_AR, UNCERTAIN


def _env_float(name, default=0.0):
    try:
        return float(os.getenv(name, default) or default)
    except ValueError:
        return default


# ---------------- الإعدادات ----------------
TOKEN = os.getenv("TELEGRAM_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
SCAN_EVERY = int(float(os.getenv("SCAN_EVERY_MIN", "30")) * 60)   # كل 30 دقيقة افتراضيًا (متغير SCAN_EVERY_MIN)
OVERRUN_COOLDOWN = 60
SCAN_SPOT, SCAN_ALPHA = True, True
SPOT_TOP_N = None               # None = كل عملات السبوت التي تجتاز حد السيولة
MIN_VOL_SPOT = int(os.getenv("MIN_VOL_SPOT", "1000000"))    # حد أدنى لحجم 24 ساعة (USDT) لعملات Spot؛ 0 = كل العملات
MIN_VOL_ALPHA = int(os.getenv("MIN_VOL_ALPHA", "500000"))   # حد أدنى لحجم 24 ساعة (USDT) لعملات Alpha؛ 0 = كل العملات
GOOD_BOOK_RATIO = 1.3
BTC_DROP_1H, BTC_DROP_4H = -1.5, -3.0
BTC_CRASH_1H, BTC_CRASH_4H = -3.0, -5.0
STATE_FILE = "sent.json"
REQUIRE_BOOK = False
SCORE_FLOOR = 80
PERFORMANCE_REPORT = "performance_report.json"
REGIME_MODE = os.getenv("REGIME_MODE", "shadow")
REGIME_MIN_CONF = 50
REGIME_LOG = "regime_log.jsonl"
DECISION_LOG = "decisions.jsonl"
CHART_ALERTS = os.getenv("CHART_ALERTS", "0").strip().lower() in {"1", "true", "yes", "on"}
SCAN_WORKERS = max(1, min(16, int(os.getenv("SCAN_WORKERS", "8"))))
RUN_ONCE = os.getenv("RUN_ONCE", "1").strip().lower() in {"1", "true", "yes", "on"}
OUTCOME_STATE_FILE = "signal_outcomes.json"
OUTCOME_LOG = "signal_outcomes.jsonl"
TREND_PIVOT_K = 3
TREND_MIN_SEPARATION = 6
TREND_MAX_SEPARATION = 120
TREND_TOUCH_TOL_ATR = 0.35
TREND_MAX_SLOPE_ATR_BAR = 0.20
_THREAD_LOCAL = threading.local()

# المخاطرة (استرشادية فقط)
RISK_PCT = 1.0
PORTFOLIO_USD = _env_float("PORTFOLIO_USD", 0.0)
MIN_RISK_ATR, MAX_RISK_ATR = 0.8, 3.5
RES_USE_1H = True
HEADROOM_MIN_R = 1.1
RES_MARGIN_ATR = 0.25
MIN_REAL_RR = 1.0


# ---- experiment flags: each one can be switched off to A/B test it alone ----
_BASELINE_FLAGS = {
    "breakout_min_close_location": None,   # (close-low)/(high-low) of the breakout bar; None = off
    "squeeze_bbw_ratio_max": None,         # mean BBW(pre-breakout) / median BBW(reference); None = off
    "squeeze_min_vol_ratio": 1.6,          # same value the strategy used before v2
    "pullback_require_rising_ema20": False,
    "pullback_min_adx4": None,
    "momentum_max_rsi": 74.0,
    "momentum_near_atr": 1.5,
    # strict gates (all neutral in baseline/candidate)
    "strict_min_adx4": None,             # trend strategies need 4h ADX >= this
    "btc_drop_mode": "penalty",          # "penalty" (x0.85, no bottom-fishing) | "block" | "off"
    "trendline_strict": False,           # professional-grade trendline validation (see _trend_line)
    # extra indicators: None = off | "penalty" (score x ind_penalty_mult) | "gate" (reject). Bottom-fishing strategies are exempt.
    "ind_supertrend": None,              # 1h Supertrend must be up
    "ind_mfi": None,                     # 1h MFI between ind_mfi_min and ind_mfi_max
    "ind_rvol": None,                    # mean relative volume of last 3 closed 1h bars >= ind_rvol_min
    "ind_chop": None,                    # 1h Choppiness <= ind_chop_max (breakout_retest and momentum_continuation only)
    "ind_penalty_mult": 0.9, "ind_supertrend_period": 10, "ind_supertrend_mult": 3.0,
    "ind_mfi_min": 50.0, "ind_mfi_max": 85.0, "ind_rvol_min": 1.0, "ind_chop_max": 61.8,
    "strict_allow_single": True,         # False = always require >=2 independent strategy groups
    "strict_min_rr": None,               # minimum real R:R (TP2, after costs)
    "strict_require_book": False,        # reject when no order book (no estimated spread)
    "strict_score_floor": None,          # extra floor on final score
}
_CANDIDATE_FLAGS = dict(_BASELINE_FLAGS, breakout_min_close_location=0.6, squeeze_bbw_ratio_max=0.85)
_STRICT_FLAGS = dict(_CANDIDATE_FLAGS, pullback_require_rising_ema20=True, pullback_min_adx4=20,
                     momentum_max_rsi=70.0, momentum_near_atr=1.0, strict_min_adx4=20,
                     btc_drop_mode="block", strict_allow_single=False, strict_min_rr=1.3,
                     strict_require_book=True, strict_score_floor=85)
_PLUS_FLAGS = dict(_BASELINE_FLAGS, ind_supertrend="gate", ind_chop="gate", ind_mfi="penalty", ind_rvol="penalty")
OPT_PRESET = os.getenv("OPT_PRESET", "baseline").strip().lower()   # strict is NOT default until validated
OPTIMIZED_FLAGS = dict({"baseline": _BASELINE_FLAGS, "candidate": _CANDIDATE_FLAGS, "strict": _STRICT_FLAGS, "plus": _PLUS_FLAGS}.get(OPT_PRESET, _BASELINE_FLAGS))
# one-off sweeps without editing code, e.g. OPT_OVERRIDES='{"strict_score_floor":75,"btc_drop_mode":"off"}'
try:
    OPTIMIZED_FLAGS.update(json.loads(os.getenv("OPT_OVERRIDES", "{}") or "{}"))
except ValueError:
    print("OPT_OVERRIDES is not valid JSON; ignored")


def _floor(prof):
    f = max(SCORE_FLOOR, int(prof.get("min_score", SCORE_FLOOR)))
    sf = OPTIMIZED_FLAGS.get("strict_score_floor")
    return max(f, int(sf)) if sf else f
ENTRY_MAX_WAIT_BARS = int(os.getenv("ENTRY_MAX_WAIT_BARS", "12"))   # assumption: 12 x 1h bars


def bollinger_bandwidth(close, period=20, num_std=2.0):
    mid = close.rolling(period, min_periods=period).mean()
    std = close.rolling(period, min_periods=period).std(ddof=0)   # same ddof as bb_kc_squeeze
    upper = mid + num_std * std
    lower = mid - num_std * std
    bw = (upper - lower) / mid.replace(0, float("nan"))
    return bw.fillna(0.0)


def relative_volume(volume, period=20):
    avg = volume.rolling(period, min_periods=period).mean()
    return (volume / avg.replace(0, float("nan"))).fillna(1.0)


def supertrend(df, period=10, mult=3.0):
    """Classic Supertrend. Returns a Series: +1 = uptrend (price above the line), -1 = downtrend."""
    h, l, c = df.high.to_numpy(float), df.low.to_numpy(float), df.close.to_numpy(float)
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    atr = pd.Series(tr).ewm(alpha=1 / period, adjust=False, min_periods=period).mean().to_numpy()
    hl2 = (h + l) / 2
    ub, lb = hl2 + mult * atr, hl2 - mult * atr
    n = len(c); dirn = np.zeros(n, dtype=int)
    start = int(np.argmax(~np.isnan(atr))) if (~np.isnan(atr)).any() else n
    if start >= n:
        return pd.Series(dirn, index=df.index)
    fub, flb = ub.copy(), lb.copy(); d = 1 if c[start] >= hl2[start] else -1; dirn[start] = d
    for i in range(start + 1, n):
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or c[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or c[i - 1] < flb[i - 1]) else flb[i - 1]
        if d == -1 and c[i] > fub[i]:
            d = 1
        elif d == 1 and c[i] < flb[i]:
            d = -1
        dirn[i] = d
    return pd.Series(dirn, index=df.index)


def mfi_index(df, period=14):
    """Money Flow Index (0-100): price x volume flow."""
    tp = (df.high + df.low + df.close) / 3
    rmf = tp * df.volume
    pos = rmf.where(tp > tp.shift(), 0.0).rolling(period, min_periods=period).sum()
    neg = rmf.where(tp < tp.shift(), 0.0).rolling(period, min_periods=period).sum()
    out = 100 - 100 / (1 + pos / neg.replace(0, np.nan))
    return out.where(~((neg == 0) & (pos > 0)), 100.0)


def chop_index(df, period=14):
    """Choppiness Index (0-100): high = sideways/choppy, low = trending."""
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    rng = df.high.rolling(period).max() - df.low.rolling(period).min()
    return 100 * np.log10(tr.rolling(period).sum() / rng.replace(0, np.nan)) / np.log10(period)


# ===================== v5: smart filter layer (Baseline / Balanced / Strict) =====================
# Design rules: (1) the layer only adds/subtracts score points; it never bypasses a strategy's Must conditions
# (cd["missing"] is checked before it runs). (2) indicators measuring the same thing are grouped and AVERAGED
# inside the group, so they never count as several independent proofs. (3) one conflicting indicator never rejects
# a signal; strict mode rejects only when several independent groups conflict or too few agree.
FILTER_MODE = os.getenv("FILTER_MODE", "baseline").strip().lower()      # baseline | balanced | strict
FILTER_STATS = collections.Counter()
MARKET_24H_MEDIAN = None        # filled from the Spot 24h tickers each scan (market-relative strength)
REVERSAL_KEYS = {"dip_reversal", "liquidity_sweep_reclaim"}

FILTER_DEFAULTS = {
    "indicators": {
        "ichimoku":   {"enabled": True, "group": "trend",     "desc": "اتجاه عام: موقع السعر من السحابة + تينكان/كيجون + لون السحابة (بلا Chikou لتفادي التسريب)"},
        "supertrend": {"enabled": True, "group": "trend",     "desc": "تأكيد الاتجاه وتصفية الدخول عكسه (1س)"},
        "obv":        {"enabled": True, "group": "flow",      "desc": "تراكم السيولة وتباعد السعر/الحجم"},
        "cmf":        {"enabled": True, "group": "flow",      "desc": "ضغط الشراء/البيع داخل الشموع (20)"},
        "mfi":        {"enabled": True, "group": "flow",      "desc": "ضغط سيولة بالسعر والحجم وكشف التشبع (14)"},
        "rvol":       {"enabled": True, "group": "intensity", "desc": "الحجم الحالي مقارنة بالمعتاد (متوسط آخر 3 شموع)"},
        "stochrsi":   {"enabled": True, "group": "timing",    "desc": "توقيت الدخول من التشبع (14,14,3,3)"},
        "chop":       {"enabled": True, "group": "regime",    "desc": "اتجاهي مقابل عرضي (Choppiness 14؛ 6 لانضغاط التذبذب)"},
    },
    # per-strategy filters and weights (set a weight to 0 or remove a filter to disable it for that strategy only)
    "strategies": {
        "dip_reversal":                {"obv": 1.2, "cmf": 1.0, "mfi": 0.8, "stochrsi": 1.0},
        "trend_pullback":              {"ichimoku": 1.0, "supertrend": 1.0, "stochrsi": 1.0, "obv": 0.8},
        "breakout_retest":             {"rvol": 1.2, "cmf": 1.0, "chop": 1.0, "obv": 0.8},
        "liquidity_sweep_reclaim":     {"obv": 1.0, "cmf": 1.0, "stochrsi": 1.0, "mfi": 0.8},
        "volatility_squeeze_breakout": {"rvol": 1.2, "chop": 1.0, "ichimoku": 1.0, "cmf": 1.0},
        "momentum_continuation":       {"ichimoku": 1.0, "supertrend": 1.0, "obv": 0.8, "rvol": 1.0},
    },
    "strategy_overrides": {},      # e.g. {"breakout_retest": {"min_agree_groups": 2, "points_per_weight": 4.0}}
    "modes": {
        "balanced": {"points_per_weight": 3.0, "cap_pos": 8.0, "cap_neg": 12.0, "min_agree_groups": 0, "max_conflict_groups": 99,
                     "btc_bearish_penalty": 5.0, "btc_sideways_breakout_penalty": 6.0, "btc_high_vol": "penalty", "btc_high_vol_penalty": 5.0,
                     "rs_points": 3.0, "corr_max": 0.92, "max_per_scan": 8},
        "strict":   {"points_per_weight": 4.0, "cap_pos": 8.0, "cap_neg": 20.0, "min_agree_groups": 2, "max_conflict_groups": 1,
                     "btc_bearish_penalty": 8.0, "btc_sideways_breakout_penalty": 10.0, "btc_high_vol": "block", "btc_high_vol_penalty": 0.0,
                     "rs_points": 4.0, "corr_max": 0.85, "max_per_scan": 4},
    },
    "params": {"supertrend_period": 10, "supertrend_mult": 3.0, "cmf_period": 20, "mfi_period": 14, "chop_period": 14,
               "chop_period_squeeze": 6, "rvol_bars": 3, "btc_high_vol_atr_pct": 1.2, "rs_bars": 24,
               "rs_outperform_pct": 1.0, "rs_underperform_pct": -2.0},
}


def _deep_merge(a, b):
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _deep_merge(a[k], v)
        else:
            a[k] = v
    return a


def _load_filter_cfg():
    import copy
    cfg = copy.deepcopy(FILTER_DEFAULTS)
    path = os.getenv("FILTER_SETTINGS_FILE", "")
    try:
        if path and os.path.exists(path):
            _deep_merge(cfg, json.load(open(path, encoding="utf-8")))
        _deep_merge(cfg, json.loads(os.getenv("FILTER_OVERRIDES", "{}") or "{}"))
    except ValueError as exc:
        print("FILTER settings invalid JSON; defaults used:", exc)
    return cfg


FILTER_CFG = _load_filter_cfg()


def _mode_cfg():
    return FILTER_CFG["modes"].get(FILTER_MODE)      # None for baseline (layer off)


def _clip1(x):
    return float(max(-1.0, min(1.0, x)))


def ichimoku_lines(df, tenkan=9, kijun=26, senkou_b=52):
    """Cloud values AT each bar (spans shifted forward by `kijun`, so they only use past data)."""
    hi, lo = df.high, df.low
    t = (hi.rolling(tenkan).max() + lo.rolling(tenkan).min()) / 2
    k = (hi.rolling(kijun).max() + lo.rolling(kijun).min()) / 2
    a = ((t + k) / 2).shift(kijun)
    b = ((hi.rolling(senkou_b).max() + lo.rolling(senkou_b).min()) / 2).shift(kijun)
    return t, k, a, b


def obv_series(df):
    return (np.sign(df.close.diff()).fillna(0) * df.volume).cumsum()


def cmf_series(df, period=20):
    rng = (df.high - df.low).replace(0, np.nan)
    mfv = (((df.close - df.low) - (df.high - df.close)) / rng).fillna(0) * df.volume
    return mfv.rolling(period).sum() / df.volume.rolling(period).sum().replace(0, np.nan)


def _rsi_wilder(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def stoch_rsi(close, rsi_len=14, stoch_len=14, k=3, d=3):
    r = _rsi_wilder(close, rsi_len)
    lo, hi = r.rolling(stoch_len).min(), r.rolling(stoch_len).max()
    st = ((r - lo) / (hi - lo).replace(0, np.nan)) * 100
    kk = st.rolling(k).mean()
    return kk, kk.rolling(d).mean()


class _FilterScores:
    """Lazily computes each indicator once per analyze() call and converts it to a score in [-1, +1]."""
    def __init__(self, h1, volr, price):
        self.h1, self.volr, self.price, self.cache = h1, volr, float(price), {}
        self.P = FILTER_CFG["params"]

    def _c(self, name, fn):
        if name not in self.cache:
            try:
                self.cache[name] = fn()
            except Exception:
                self.cache[name] = None
        return self.cache[name]

    def score(self, name, key):
        reversal = key in REVERSAL_KEYS
        fn = getattr(self, "_s_" + name, None)
        if fn is None:
            return None
        try:
            out = fn(key, reversal)
        except Exception:
            return None
        return out

    # --- trend group
    def _s_ichimoku(self, key, rev):
        t, k, a, b = self._c("ichi", lambda: ichimoku_lines(self.h1))
        t, k, a, b = (float(x.iloc[-1]) for x in (t, k, a, b))
        if not all(np.isfinite([t, k, a, b])):
            return None
        pos = 1 if self.price > max(a, b) else (-1 if self.price < min(a, b) else 0)
        s = 0.5 * pos + 0.25 * (1 if t > k else -1) + 0.25 * (1 if a > b else -1)
        return _clip1(s), ("فوق السحابة" if pos > 0 else "تحت السحابة" if pos < 0 else "داخل السحابة")

    def _s_supertrend(self, key, rev):
        st = self._c("st", lambda: supertrend(self.h1, int(self.P["supertrend_period"]), float(self.P["supertrend_mult"])))
        d = int(st.iloc[-1])
        return (float(d), "صاعد" if d > 0 else "هابط") if d != 0 else None

    # --- liquidity-flow group
    def _obv_trend(self):
        o = self._c("obv", lambda: obv_series(self.h1))
        w = o.iloc[-20:]
        rng = float(w.max() - w.min())
        if rng <= 0:
            return 0.0
        rank = float((o.iloc[-1] - w.min()) / rng)
        return _clip1(0.6 * (2 * rank - 1) + 0.4 * (1 if o.iloc[-1] > o.iloc[-11] else -1))

    def _s_obv(self, key, rev):
        base = self._obv_trend()
        if rev:
            o, lo = self._c("obv", lambda: obv_series(self.h1)), self.h1.low
            p_r, p_p = float(lo.iloc[-10:].min()), float(lo.iloc[-30:-10].min())
            o_r, o_p = float(o.iloc[-10:].min()), float(o.iloc[-30:-10].min())
            if p_r < p_p * 0.998 and o_r > o_p:
                return 1.0, "تباعد صاعد (سعر أدنى وOBV أعلى)"
            if p_r < p_p and o_r < o_p:
                return -0.7, "هبوط مؤكد بالحجم"
            return 0.5 * base, "تراكم" if base > 0 else "توزيع"
        return base, "تراكم" if base > 0 else "توزيع"

    def _s_cmf(self, key, rev):
        v = float(self._c("cmf", lambda: cmf_series(self.h1, int(self.P["cmf_period"]))).iloc[-1])
        return (_clip1(v / 0.15), f"CMF {v:+.2f}") if np.isfinite(v) else None

    def _s_mfi(self, key, rev):
        m = self._c("mfi", lambda: mfi_index(self.h1, int(self.P["mfi_period"])))
        v, v2 = float(m.iloc[-1]), float(m.iloc[-3])
        if not np.isfinite(v):
            return None
        if v < 25:
            return (1.0, f"MFI {v:.0f} تشبع بيع يرتد") if v > v2 else (-0.5, f"MFI {v:.0f} ما زال يهبط")
        if v > 85:
            return -0.7, f"MFI {v:.0f} تشبع شراء"
        return (0.3, f"MFI {v:.0f}") if v >= 50 else (0.0, f"MFI {v:.0f}")

    # --- intensity / timing / regime
    def _s_rvol(self, key, rev):
        r = float(self.volr.iloc[-int(self.P["rvol_bars"]):].mean())
        s = 1.0 if r >= 2 else 0.7 if r >= 1.5 else 0.2 if r >= 1.0 else -0.3 if r >= 0.7 else -1.0
        return s, f"RVOL {r:.2f}"

    def _s_stochrsi(self, key, rev):
        k, d = self._c("srsi", lambda: stoch_rsi(self.h1.close))
        kv, dv = float(k.iloc[-1]), float(d.iloc[-1])
        if not np.isfinite([kv, dv]).all():
            return None
        turned_up = bool(k.iloc[-1] > d.iloc[-1] and (k.iloc[-3:-1] <= d.iloc[-3:-1] + 1e-9).any())
        was_os = bool(k.iloc[-6:].min() < 25)
        if turned_up and was_os:
            return 1.0, "تشبع بيع ثم تقاطع صاعد"
        if kv > 85:
            return -0.5, "تشبع شراء"
        if kv < dv and kv < 15:
            return -1.0, "ما زال في هبوط التشبع"
        if kv > dv and kv < 60:
            return 0.5, "تقاطع صاعد"
        return 0.0, f"K={kv:.0f}"

    def _s_chop(self, key, rev):
        per = int(self.P["chop_period_squeeze"] if key == "volatility_squeeze_breakout" else self.P["chop_period"])
        v = float(self._c(f"chop{per}", lambda: chop_index(self.h1, per)).iloc[-1])
        if not np.isfinite(v):
            return None
        s = 1.0 if v <= 38.2 else 0.3 if v <= 50 else -0.3 if v <= 61.8 else -1.0
        return s, f"Chop {v:.0f}"


def filter_layer(key, fs, mode):
    """Strategy-specific, group-aware score adjustment. Returns dict(delta, notes, reject, groups)."""
    inds, W = FILTER_CFG["indicators"], FILTER_CFG["strategies"].get(key, {})
    ov = FILTER_CFG.get("strategy_overrides", {}).get(key, {})
    ppw = float(ov.get("points_per_weight") or mode["points_per_weight"])
    min_agree = int(ov.get("min_agree_groups") if ov.get("min_agree_groups") is not None else mode["min_agree_groups"])
    groups, detail = {}, []
    for name, w in W.items():
        if w and w > 0 and inds.get(name, {}).get("enabled"):
            res = fs.score(name, key)
            if res is None:
                continue                      # missing data: indicator is simply not counted
            groups.setdefault(inds[name]["group"], []).append((name, float(w), res[0]))
            detail.append(f"{name} {res[0]:+.1f} ({res[1]})")
    delta, agree, conflict, parts = 0.0, 0, 0, []
    for g, mem in groups.items():
        wsum = sum(w for _, w, _ in mem)
        s = sum(w * v for _, w, v in mem) / wsum          # same-information indicators are averaged
        delta += max(w for _, w, _ in mem) * s * ppw      # group weight = its strongest member, not the sum
        agree += s >= 0.3
        conflict += s <= -0.5
        parts.append(f"{g}:{s:+.2f}")
    delta = max(-float(mode["cap_neg"]), min(float(mode["cap_pos"]), delta))
    reject = None
    if groups and (conflict > int(mode["max_conflict_groups"])):
        reject = "filters_conflict"
    elif groups and agree < min_agree:
        reject = "filters_low_agreement"
    note = f"فلاتر {FILTER_MODE} {delta:+.1f}: " + " | ".join(parts) if parts else ""
    return {"delta": delta, "reject": reject, "groups": parts, "detail": detail, "agree": agree,
            "conflict": conflict, "notes": [note] if note else []}


def btc_regime(h1, h4):
    """Bullish / Bearish / Sideways / High-volatility classification of BTC from COMPLETED candles."""
    c4 = h4.close
    e20, e50 = c4.ewm(span=20, adjust=False).mean(), c4.ewm(span=50, adjust=False).mean()
    pc = h1.close.shift()
    tr = pd.concat([h1.high - h1.low, (h1.high - pc).abs(), (h1.low - pc).abs()], axis=1).max(axis=1)
    atr_pct = float(tr.rolling(14).mean().iloc[-1] / h1.close.iloc[-1] * 100)
    up = bool(c4.iloc[-1] > e50.iloc[-1] and e20.iloc[-1] > e50.iloc[-1] and e50.iloc[-1] > e50.iloc[-6])
    dn = bool(c4.iloc[-1] < e50.iloc[-1] and e20.iloc[-1] < e50.iloc[-1] and e50.iloc[-1] < e50.iloc[-6])
    if np.isfinite(atr_pct) and atr_pct >= float(FILTER_CFG["params"]["btc_high_vol_atr_pct"]):
        reg = "high_vol"
    else:
        reg = "bullish" if up else "bearish" if dn else "sideways"
    rb = int(FILTER_CFG["params"]["rs_bars"])
    return {"regime": reg, "atr_pct": atr_pct, "ret24": float((h1.close.iloc[-1] / h1.close.iloc[-1 - rb] - 1) * 100)}


def market_adjust(key, btc, coin_ret24, mode):
    """BTC-regime and relative-strength adjustments. Returns (block, delta, notes)."""
    reg = (btc or {}).get("regime")
    if reg is None:
        return False, 0.0, []
    delta, notes = 0.0, []
    if reg == "high_vol":
        if mode["btc_high_vol"] == "block":
            return True, 0.0, ["تذبذب BTC مرتفع: إيقاف الدخول"]
        delta -= float(mode["btc_high_vol_penalty"]); notes.append(f"تذبذب BTC مرتفع {-mode['btc_high_vol_penalty']:+.0f} (خفّض حجم المركز يدويًا)")
    elif reg == "bearish":
        delta -= float(mode["btc_bearish_penalty"]); notes.append(f"BTC هابط {-mode['btc_bearish_penalty']:+.0f}")
    elif reg == "sideways" and key in ("breakout_retest", "volatility_squeeze_breakout"):
        delta -= float(mode["btc_sideways_breakout_penalty"]); notes.append(f"BTC عرضي: اختراق ضعيف {-mode['btc_sideways_breakout_penalty']:+.0f}")
    P = FILTER_CFG["params"]
    rs_btc = coin_ret24 - float(btc.get("ret24", 0.0))
    rs_mkt = None if MARKET_24H_MEDIAN is None else coin_ret24 - float(MARKET_24H_MEDIAN)
    if reg == "bullish":
        if rs_btc >= float(P["rs_outperform_pct"]) and (rs_mkt is None or rs_mkt > 0):
            delta += float(mode["rs_points"]); notes.append(f"قوة نسبية: يتفوق على BTC {rs_btc:+.1f}% (+{mode['rs_points']:.0f})")
        elif rs_btc <= float(P["rs_underperform_pct"]):
            delta -= float(mode["rs_points"]); notes.append(f"قوة نسبية ضعيفة {rs_btc:+.1f}% عن BTC (-{mode['rs_points']:.0f})")
    return False, delta, notes


def breakout_bar_mask(c, hi, lo, volr, lvl, flags=None):
    """Bars -12..-2 that closed beyond `lvl` on strong volume (and, optionally, with the close in the
    upper part of their own range, so a long upper wick does not count as a real breakout)."""
    flags = OPTIMIZED_FLAGS if flags is None else flags
    sl = slice(-12, -1)
    mask = (c.iloc[sl] > lvl * 1.005) & (volr.iloc[sl] > 1.5)
    min_loc = flags.get("breakout_min_close_location")
    if min_loc:
        rng = (hi.iloc[sl] - lo.iloc[sl]).replace(0, np.nan)
        loc = ((c.iloc[sl] - lo.iloc[sl]) / rng).fillna(0.0)
        mask = mask & (loc >= float(min_loc))
    return mask


def squeeze_compression_ok(bbw, flags=None):
    """Bandwidth of the base window (-32:-8, same window as atr_base) must be compressed relative to the
    reference window (-132:-32, same window as atr_ref). Measured BEFORE the breakout bars."""
    flags = OPTIMIZED_FLAGS if flags is None else flags
    ratio_max = flags.get("squeeze_bbw_ratio_max")
    if not ratio_max:
        return True
    if len(bbw) < 133:
        return False
    base = float(bbw.iloc[-32:-8].mean())
    ref = float(bbw.iloc[-132:-32].median())
    return bool(ref > 0 and base <= float(ratio_max) * ref)


PROFILES = {
    "spot":  dict(min_score=80, max_spread=0.30, cooldown_h=6, min_book_ratio=0.8, fee_rt_pct=0.20, max_pos_pct=25),
    "alpha": dict(min_score=85, max_spread=0.50, cooldown_h=8, min_book_ratio=1.0, fee_rt_pct=0.20, max_pos_pct=10),
}

STRAT_LABEL = {
    "dip_reversal": "صيد القاع",
    "trend_pullback": "ارتداد في ترند صاعد",
    "breakout_retest": "اختراق وإعادة اختبار",
    "liquidity_sweep_reclaim": "اقتناص سيولة واستعادة الهيكل",
    "volatility_squeeze_breakout": "انفجار الانضغاط",
    "momentum_continuation": "استمرارية الزخم",
}
BOTTOM_FISHING = {"dip_reversal", "liquidity_sweep_reclaim"}
STRATEGY_GROUP = {
    "dip_reversal": "reversal", "liquidity_sweep_reclaim": "reversal",
    "trend_pullback": "trend", "momentum_continuation": "trend",
    "breakout_retest": "structure", "volatility_squeeze_breakout": "volatility",
}

REGIME_POLICY = {
    "BULLISH": {"trend_pullback": 1.0, "breakout_retest": 1.0, "volatility_squeeze_breakout": 1.0,
                "momentum_continuation": 1.0, "liquidity_sweep_reclaim": 0.9, "dip_reversal": 0.9},
    "BEARISH": {"trend_pullback": 0, "breakout_retest": 0, "volatility_squeeze_breakout": 0,
                "momentum_continuation": 0, "liquidity_sweep_reclaim": 0.9, "dip_reversal": 0.85},
    "SIDEWAYS": {"trend_pullback": 0.85, "breakout_retest": 0.9, "volatility_squeeze_breakout": 1.0,
                 "momentum_continuation": 0, "liquidity_sweep_reclaim": 1.0, "dip_reversal": 1.0},
    "HIGH_VOLATILITY": {"trend_pullback": 0.85, "breakout_retest": 0.8, "volatility_squeeze_breakout": 0.8,
                        "momentum_continuation": 0, "liquidity_sweep_reclaim": 0.9, "dip_reversal": 0.85},
    "UNCERTAIN": {"trend_pullback": 0.9, "breakout_retest": 0.9, "volatility_squeeze_breakout": 0.9,
                  "momentum_continuation": 0.8, "liquidity_sweep_reclaim": 0.9, "dip_reversal": 0.9},
}

# GitHub Actions يعمل من خوادم أمريكية وapi.binance.com يرد عليها بـ451؛ نقطة data-api.binance.vision
# مخصصة لبيانات السوق العامة فقط (قراءة فقط) وتعمل من هناك. يمكن تغييرها بالمتغير BINANCE_SPOT_BASE.
SPOT_BASES = [b for b in [os.getenv("BINANCE_SPOT_BASE", "").rstrip("/"),
                          "https://data-api.binance.vision", "https://api.binance.com"] if b]
SPOT = SPOT_BASES[0]
ALPHA = "https://www.binance.com/bapi/defi/v1/public"
STABLES = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "EUR", "AEUR", "USDE", "XUSD", "BFUSD"}
BAD_SUFFIX = ("UP", "DOWN", "BULL", "BEAR")

S = requests.Session()


def get(url, params=None, tries=4):
    global SPOT
    if url.startswith(tuple(SPOT_BASES)) and not url.startswith(SPOT):
        url = SPOT + url[len(next(b for b in SPOT_BASES if url.startswith(b))):]
    for i in range(tries):
        try:
            session = getattr(_THREAD_LOCAL, "session", None)
            if session is None:
                session = requests.Session()
                _THREAD_LOCAL.session = session
            r = session.get(url, params=params, timeout=15)
            if r.status_code in (418, 429):
                try:
                    wait = float(r.headers.get("Retry-After", 2 ** (i + 2)))
                except ValueError:
                    wait = 2 ** (i + 2)
                print(f"حد المعدل {r.status_code}: انتظار {wait:.0f}ث")
                time.sleep(min(wait, 120))
                continue
            if r.status_code >= 500:
                time.sleep(2 ** i)
                continue
            if r.status_code in (451, 403) and url.startswith(SPOT) and len(SPOT_BASES) > 1:
                alt = [b for b in SPOT_BASES if b != SPOT]
                print(f"{r.status_code} من {SPOT} — التبديل إلى {alt[0]}")
                url = alt[0] + url[len(SPOT):]
                SPOT = alt[0]
                SPOT_BASES.remove(SPOT); SPOT_BASES.insert(0, SPOT)
                continue
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.Timeout):
            if i == tries - 1:
                raise
            time.sleep(2 ** i)
    raise RuntimeError(f"فشل الطلب بعد {tries} محاولات: {url}")


def to_df(rows):
    df = pd.DataFrame([r[:6] for r in rows], columns=["t", "open", "high", "low", "close", "volume"])
    df["t"] = pd.to_numeric(df["t"]).astype("int64")   # Alpha يرجع الوقت نصاً
    df = df.astype({"open": float, "high": float, "low": float, "close": float, "volume": float})
    return df.iloc[:-1].reset_index(drop=True)


def klines(item, interval, limit=250):
    if item["src"] == "spot":
        rows = get(f"{SPOT}/api/v3/klines", {"symbol": item["symbol"], "interval": interval, "limit": limit})
    else:
        rows = get(f"{ALPHA}/alpha-trade/klines", {"symbol": item["symbol"], "interval": interval, "limit": limit})["data"]
    return to_df(rows)


def depth_stats(item, pct=0.01):
    try:
        if item["src"] == "spot":
            d = get(f"{SPOT}/api/v3/depth", {"symbol": item["symbol"], "limit": 100})
        else:
            d = get(f"{ALPHA}/alpha-trade/depth", {"symbol": item["symbol"], "limit": 100})["data"]
        bids = [(float(p), float(q)) for p, q in (d.get("bids") or [])]
        asks = [(float(p), float(q)) for p, q in (d.get("asks") or [])]
        bids = [(p, q) for p, q in bids if p > 0 and q > 0]
        asks = [(p, q) for p, q in asks if p > 0 and q > 0]
        if not bids or not asks:
            return None
        best_bid, best_ask = max(p for p, _ in bids), min(p for p, _ in asks)
        if best_bid >= best_ask:
            return None
        mid = (best_bid + best_ask) / 2
        bv = sum(p * q for p, q in bids if p >= mid * (1 - pct))
        av = sum(p * q for p, q in asks if p <= mid * (1 + pct))
        if av <= 0:
            return None
        return bv / av, (best_ask - best_bid) / mid * 100
    except Exception:
        return None


def spot_universe():
    info = get(f"{SPOT}/api/v3/exchangeInfo", {"permissions": "SPOT"})
    ok = {s["symbol"] for s in info["symbols"]
          if s["status"] == "TRADING" and s["quoteAsset"] == "USDT"
          and s["baseAsset"] not in STABLES and not s["baseAsset"].endswith(BAD_SUFFIX)}
    tick = [t for t in get(f"{SPOT}/api/v3/ticker/24hr") if t["symbol"] in ok]
    global MARKET_24H_MEDIAN
    try:
        MARKET_24H_MEDIAN = float(np.median([float(t["priceChangePercent"]) for t in tick])) if tick else None
    except Exception:
        MARKET_24H_MEDIAN = None
    tick = [t for t in tick if float(t["quoteVolume"]) >= MIN_VOL_SPOT]
    tick.sort(key=lambda t: float(t["quoteVolume"]), reverse=True)
    return [{"src": "spot", "symbol": t["symbol"], "name": t["symbol"][:-4],
             "vol": float(t["quoteVolume"])} for t in tick[:SPOT_TOP_N]]


def alpha_universe():
    data = get(f"{ALPHA}/wallet-direct/buw/wallet/cex/alpha/all/token/list")["data"]
    out = []
    for t in data:
        vol = float(t.get("volume24h") or 0)
        if vol >= MIN_VOL_ALPHA and t.get("alphaId"):
            out.append({"src": "alpha", "symbol": t["alphaId"] + "USDT",
                        "name": f'{t.get("symbol", t["alphaId"])} (Alpha)', "vol": vol})
    out.sort(key=lambda x: x["vol"], reverse=True)
    return out


def btc_context():
    c = klines({"src": "spot", "symbol": "BTCUSDT"}, "1h", 10).close
    ch1 = (c.iloc[-1] / c.iloc[-2] - 1) * 100
    ch4 = (c.iloc[-1] / c.iloc[-5] - 1) * 100
    if ch1 <= BTC_CRASH_1H or ch4 <= BTC_CRASH_4H:
        level = "crash"
    elif ch1 <= BTC_DROP_1H or ch4 <= BTC_DROP_4H:
        level = "drop"
    else:
        level = "ok"
    ctx = {"level": level, "ch1": float(ch1), "ch4": float(ch4)}
    if FILTER_MODE != "baseline":
        try:
            b = {"src": "spot", "symbol": "BTCUSDT"}
            ctx.update(btc_regime(klines(b, "1h", 250), klines(b, "4h", 250)))
        except Exception as exc:
            print("btc regime error (adjustments skipped):", exc)
    return ctx


def adx_series(df, period=14):
    up = df.high.diff()
    down = -df.low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat([df.high - df.low, (df.high - df.close.shift()).abs(),
                    (df.low - df.close.shift()).abs()], axis=1).max(axis=1)
    atr_w = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr_w.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr_w.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean().fillna(0)


def vwap_series(df):
    typical = (df.high + df.low + df.close) / 3
    dates = pd.to_datetime(df.t, unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    pv = typical * df.volume
    return pv.groupby(dates).cumsum() / df.volume.groupby(dates).cumsum().replace(0, np.nan)


def bb_kc_squeeze(df, period=20, bb_mult=2.0, kc_mult=1.5):
    close = df.close
    mid = close.rolling(period).mean()
    sd = close.rolling(period).std(ddof=0)
    tr = pd.concat([df.high - df.low, (df.high - close.shift()).abs(),
                    (df.low - close.shift()).abs()], axis=1).max(axis=1)
    atrv = tr.rolling(period).mean()
    bb_u, bb_l = mid + bb_mult * sd, mid - bb_mult * sd
    kc_u, kc_l = mid + kc_mult * atrv, mid - kc_mult * atrv
    return (bb_u < kc_u) & (bb_l > kc_l)


def volume_pressure(df, period=20):
    signed = np.sign(df.close.diff()).fillna(0) * df.volume
    return signed.rolling(period).sum() / df.volume.rolling(period).sum().replace(0, np.nan)


def anchored_vwap(df, pivot_index):
    typical = (df.high + df.low + df.close) / 3
    vol = df.volume
    den = vol.iloc[pivot_index:].sum()
    return float((typical.iloc[pivot_index:] * vol.iloc[pivot_index:]).sum() / den) if den > 0 else float(df.close.iloc[-1])


def _confirmed_pivots(df, kind, k=TREND_PIVOT_K):
    atrv = atr(df).bfill().fillna(0).to_numpy()
    vals = df.high.to_numpy() if kind == "high" else df.low.to_numpy()
    opens, closes = df.open.to_numpy(), df.close.to_numpy()
    out = []
    for i in range(k, len(df) - k):
        window = vals[i - k:i + k + 1]
        is_pivot = vals[i] == (np.max(window) if kind == "high" else np.min(window))
        if not is_pivot:
            continue
        wick_gap = abs(vals[i] - closes[i])
        av = atrv[i]
        if av > 0 and wick_gap > 2.8 * av and abs(closes[i] - opens[i]) < 0.25 * av:
            continue
        out.append((i, float(vals[i])))
    return out


def _trend_line(df, points, kind, av):
    n = len(df)
    if len(points) < 2 or av <= 0:
        return None
    best = None
    recent = points[-18:]
    for left in range(len(recent) - 1):
        i1, p1 = recent[left]
        for i2, p2 in recent[left + 1:]:
            gap = i2 - i1
            if gap < TREND_MIN_SEPARATION or gap > TREND_MAX_SEPARATION:
                continue
            slope = (p2 - p1) / gap
            slope_atr = slope / av
            if abs(slope_atr) > TREND_MAX_SLOPE_ATR_BAR:
                continue
            if (kind == "low" and slope <= 0) or (kind == "high" and slope >= 0):
                continue
            hits = []
            for ix, px in points:
                if i1 <= ix <= min(n - 1, i2 + TREND_MAX_SEPARATION):
                    expected = p1 + slope * (ix - i1)
                    if abs(px - expected) <= max(TREND_TOUCH_TOL_ATR * av, expected * 0.0012):
                        hits.append(ix)
            if len(hits) < 2:
                continue
            if OPTIMIZED_FLAGS.get("trendline_strict"):
                # 3+ touches, recent last touch, and no close breaking the line after its anchor
                if len(hits) < 3 or (n - 1 - max(hits)) > 60:
                    continue
                tol_b = max(TREND_TOUCH_TOL_ATR * av, p1 * 0.0012)
                cl = df.close.to_numpy()
                idx = np.arange(i1, n)
                line_vals = p1 + slope * (idx - i1)
                broken = (cl[i1:] < line_vals - tol_b) if kind == "low" else (cl[i1:] > line_vals + tol_b)
                if bool(broken.any()):
                    continue
            value = p1 + slope * (n - 1 - i1)
            score = (len(hits), i2, -abs(slope_atr))
            if best is None or score > best[0]:
                best = (score, {"kind": kind, "value": float(value), "slope": float(slope),
                                "slope_atr": float(slope_atr), "touches": len(hits), "last_pivot": int(i2),
                                "anchor_index": int(i1), "anchor_value": float(p1)})
    return best[1] if best else None


def trendline_analysis(df, av):
    highs = _confirmed_pivots(df, "high")
    lows = _confirmed_pivots(df, "low")
    sup = _trend_line(df, lows, "low", av)
    res = _trend_line(df, highs, "high", av)
    c = df.close.to_numpy()
    lo = df.low.to_numpy()
    n = len(df)
    out = {"support": sup, "resistance": res, "signal": None}
    for name, line in (("support", sup), ("resistance", res)):
        if line is None or n < 3:
            continue
        vals = np.array([line["value"] - line["slope"] * (n - 1 - j) for j in range(n)])
        tol = max(TREND_TOUCH_TOL_ATR * av, vals[-1] * 0.0012)
        crossed = any(c[j - 1] <= vals[j - 1] and c[j] > vals[j] for j in range(max(1, n - 5), n - 1))
        retest = (float(np.min(lo[-3:])) <= vals[-1] + tol and c[-1] >= vals[-1])
        if name == "resistance" and crossed and retest:
            out["signal"] = "bull_break_retest"
            out["signal_line"] = line
            break
        touched = float(np.min(lo[-3:])) <= vals[-1] + tol
        if name == "support" and touched and c[-1] >= vals[-1] and c[-1] >= c[-2]:
            out["signal"] = "support_bounce"
            out["signal_line"] = line
    return out


def reversal_candle(df):
    o, h, l, c = (df[x].iloc[-1] for x in ("open", "high", "low", "close"))
    po, pc = df.open.iloc[-2], df.close.iloc[-2]
    body = abs(c - o)
    lower = min(o, c) - l
    hammer = c > o and lower >= 2 * max(body, 1e-12) and (h - max(o, c)) <= body
    engulf = pc < po and c > o and c > po and o <= pc
    return bool(hammer or engulf)


def plan_entry(price, level, a1, near=0.8, far=2.0, offset=0.25):
    ext = price - level
    if ext <= near * a1:
        return price, "immediate"
    if ext <= far * a1:
        return level + offset * a1, "wait_retest"
    return None, None


def apply_15m_entry_timing(candidate, mtf15, price):
    cd = dict(candidate)
    if not mtf15.get("available") or mtf15.get("entry_state") == "ready":
        return cd
    level = mtf15.get("ema9")
    if level is None or not np.isfinite(level) or level <= 0:
        return cd
    cd["entry"] = float(level)
    cd["etype"] = "wait_15m_retest" if price > level else "wait_15m_reclaim"
    return cd


def build_plan(cd, a1, resistance):
    entry = cd["entry"]
    stop = min(cd["stop"], entry - MIN_RISK_ATR * a1)
    risk = entry - stop
    if risk <= 0 or risk > MAX_RISK_ATR * a1:
        return None, ("stop_wide", f"الوقف بعيد ({risk / a1:.1f} ATR)")
    headroom_r = None
    cap = None
    if resistance is not None:
        headroom_r = (resistance - entry) / risk
        if headroom_r < HEADROOM_MIN_R:
            return None, ("near_resistance", f"مقاومة قريبة: المسافة {headroom_r:.2f}R")
        cap = resistance - RES_MARGIN_ATR * a1
    tp2 = entry + 3 * risk
    if cap is not None:
        tp2 = min(tp2, cap)
    if tp2 <= entry:
        return None, ("near_resistance", "لا مساحة للهدف تحت المقاومة")
    tp1 = min(entry + 1.5 * risk, entry + 0.6 * (tp2 - entry))
    return {"entry": entry, "stop": stop, "risk": risk, "tp1": tp1, "tp2": tp2, "headroom_r": headroom_r}, None


def analyze(h1, h4, btc=None, prof=None, regime=None, only=None, dbg=None, h15=None):
    prof = prof or PROFILES["spot"]
    if isinstance(btc, bool):
        btc = {"level": "ok" if btc else "drop"}
    level = (btc or {}).get("level", "ok")
    if len(h1) < 210 or len(h4) < 210 or level == "crash":
        return None

    c, o_, hi_, lo_ = h1.close, h1.open, h1.high, h1.low
    price = float(c.iloc[-1])
    atr_s = atr(h1)
    a1, a4 = float(atr_s.iloc[-1]), float(atr(h4).iloc[-1])
    if not (a1 > 0 and a4 > 0):
        return None
    r = rsi(c)
    hist = macd_hist(c)
    e9, e20, e50 = ema(c, 9), ema(c, 20), ema(c, 50)
    volr = h1.volume / h1.volume.rolling(20).mean()
    c4 = h4.close
    e50_4, e200_4 = ema(c4, 50), ema(c4, 200)
    trend4_up = bool(e50_4.iloc[-1] > e200_4.iloc[-1] and c4.iloc[-1] > e200_4.iloc[-1])
    above50_4 = bool(c4.iloc[-1] > e50_4.iloc[-1])
    hi4, lo4 = pivots(h4)
    hi1, lo1 = pivots(h1)
    _, lo1_fast = pivots(h1, 2)
    n1 = len(h1)
    tl1, tl4 = trendline_analysis(h1, a1), trendline_analysis(h4, a4)
    vwap1 = float(vwap_series(h1).iloc[-1])
    _low_pivots_1h = _confirmed_pivots(h1, "low")
    avwap1 = anchored_vwap(h1, _low_pivots_1h[-1][0]) if _low_pivots_1h else vwap1
    adx1, adx4 = float(adx_series(h1).iloc[-1]), float(adx_series(h4).iloc[-1])
    squeeze_on = bool(bb_kc_squeeze(h1).iloc[-1])
    _vp = volume_pressure(h1).iloc[-1]
    vol_pressure = float(_vp) if pd.notna(_vp) else 0.0
    line_bounce = tl1.get("signal") == "support_bounce" or tl4.get("signal") == "support_bounce"
    line_break_retest = tl1.get("signal") == "bull_break_retest" or tl4.get("signal") == "bull_break_retest"

    mtf15 = {"available": False, "entry_state": "unavailable"}
    if h15 is not None and len(h15) >= 30:
        c15 = h15.close
        e9_15, e20_15 = ema(c15, 9), ema(c15, 20)
        r15, mh15 = rsi(c15), macd_hist(c15)
        entry_ready = bool(c15.iloc[-1] > e9_15.iloc[-1] > e20_15.iloc[-1] and
                           (mh15.iloc[-1] > mh15.iloc[-2] or r15.iloc[-1] > r15.iloc[-2]))
        entry_state = ("ready" if entry_ready else
                       "wait_pullback" if c15.iloc[-1] > e9_15.iloc[-1] else "wait_reclaim")
        mtf15 = {"available": True, "entry_state": entry_state,
                 "ema9": float(e9_15.iloc[-1]), "ema20": float(e20_15.iloc[-1])}

    sup = [p for _, p in lo4 if p < price]
    if tl1.get("support") and tl1["support"]["value"] < price:
        sup.append(tl1["support"]["value"])
    if tl4.get("support") and tl4["support"]["value"] < price:
        sup.append(tl4["support"]["value"])
    for tl in (tl1, tl4):
        if tl.get("signal") == "bull_break_retest" and tl.get("signal_line"):
            lvl_val = tl["signal_line"]["value"]
            if lvl_val < price:
                sup.append(lvl_val)
    support = max(sup) if sup else None
    res = [p for _, p in hi4 if p > price * 1.002] + ([p for i, p in hi1 if p > price * 1.002 and n1 - i <= 150] if RES_USE_1H else [])
    for tl in (tl1, tl4):
        if tl.get("resistance") and tl["resistance"]["value"] > price * 1.002:
            res.append(tl["resistance"]["value"])
    resistance = min(res) if res else None
    near_support = support is not None and (price - support) <= 1.5 * a4
    macd_up = bool(hist.iloc[-1] > hist.iloc[-2] > hist.iloc[-3])
    rev = reversal_candle(h1)
    above_e9 = bool(price > e9.iloc[-1])

    cands = []

    def add(key, conds, must, stop, entry=None, etype="immediate", min_book=None):
        cands.append({"key": key, "score": min(100, sum(w for ok, w, _ in conds if ok)),
                      "reasons": [t for ok, _, t in conds if ok],
                      "missing": [t for ok, t in must if not ok],
                      "stop": float(stop), "entry": float(entry if entry is not None else price),
                      "etype": etype, "min_book": min_book})

    div = False
    if len(lo1) >= 2:
        (i1, p1), (i2, p2) = lo1[-2], lo1[-1]
        div = bool(p2 < p1 and r.iloc[i2] > r.iloc[i1] and n1 - i2 <= 15)
    rsi_low = bool(r.iloc[-6:].min() < 32)
    add("dip_reversal",
        [(rsi_low, 20, "RSI تشبع بيعي"), (div, 20, "دايفرجنس إيجابي"),
         (volr.iloc[-3:].max() > 1.8, 15, "حجم استثنائي عند القاع"), (rev, 15, "شمعة انعكاس"),
         (near_support, 15, "قرب دعم فريم 4 ساعات"), (macd_up, 10, "تحسن MACD"), (above_e9, 5, "إغلاق فوق EMA9")],
        [(rsi_low, "لا تشبع بيعي"), (div or rev, "لا دايفرجنس ولا شمعة انعكاس"),
         (near_support, "بعيد عن دعم 4 ساعات"), (above_e9, "لم يستعد EMA9")],
        stop=float(lo_.iloc[-6:].min()) - 0.3 * a1)

    near_ma = bool(min(abs(price - e20.iloc[-1]), abs(price - e50.iloc[-1])) <= 0.8 * a1)
    pb_ok = True
    if OPTIMIZED_FLAGS.get("pullback_require_rising_ema20"):
        pb_ok = bool(e20.iloc[-1] > e20.iloc[-6])
    if OPTIMIZED_FLAGS.get("pullback_min_adx4"):
        pb_ok = bool(pb_ok and adx4 >= float(OPTIMIZED_FLAGS["pullback_min_adx4"]))
    add("trend_pullback",
        [(trend4_up, 25, "اتجاه 4 ساعات صاعد (EMA50>EMA200)"), (near_ma, 20, "السعر عند EMA20/50 على 1 ساعة"),
         (40 <= r.iloc[-1] <= 58 and r.iloc[-1] > r.iloc[-2], 15, "RSI يعود للصعود"),
         (macd_up, 15, "تحسن MACD"), (rev, 10, "شمعة انعكاس"), (above_e9, 10, "إغلاق فوق EMA9"),
         (volr.iloc[-1] >= 0.8, 5, "حجم مقبول"), (line_bounce, 10, "ارتداد من خط دعم اتجاه مؤكد"),
         (price >= vwap1 and price >= avwap1, 5, "فوق VWAP وAnchored VWAP"),
         (adx4 >= 18, 5, "قوة اتجاه 4س (ADX)")],
        [(trend4_up, "اتجاه 4 ساعات ليس صاعداً"), (near_ma, "بعيد عن EMA20/50"),
         (rev or above_e9, "لا تأكيد ارتداد"),
         (pb_ok, "جودة الاتجاه ضعيفة (EMA20 غير صاعد أو ADX 4س منخفض)")],
        stop=float(lo_.iloc[-8:].min()) - 0.3 * a1)

    lvl = next((p for _, p in sorted(hi4, key=lambda x: -x[1]) if p < price), None)
    if lvl is not None:
        brk_mask = breakout_bar_mask(c, hi_, lo_, volr, lvl)
        brk = bool(brk_mask.any() and c.iloc[-30:-12].min() < lvl)
        hold = bool(lo_.iloc[-2:].min() >= lvl * 0.996 and lo_.iloc[-3:].min() <= lvl + 0.3 * a1 and price >= lvl * 1.002)
        # مسافة أمان أدق للمقاومة التالية
        far_res = bool(resistance is None or (resistance - price) >= 2.2 * a1)
        add("breakout_retest",
            [(brk, 30, "اختراق مقاومة بحجم قوي في نفس الشمعة"), (hold, 30, "إعادة اختبار ناجحة دون كسر عميق"),
             (above50_4, 15, "السعر فوق EMA50 على 4 ساعات"), (hist.iloc[-1] > 0, 10, "MACD موجب"),
             (50 <= r.iloc[-1] <= 70, 10, "RSI في منطقة قوة"), (price > e20.iloc[-1], 5, "فوق EMA20"),
             (line_break_retest, 15, "كسر خط اتجاه وإعادة اختبار مؤكدة"),
             (price >= vwap1, 5, "السعر فوق VWAP"), (vol_pressure > 0.20, 5, "ضغط حجم إيجابي قوي"),
             (adx4 >= 20, 5, "قوة اتجاه 4س (ADX>=20)"), (far_res, 5, "مسافة أمان جيدة للمقاومة")],
            [(brk, "لا اختراق مؤكد بحجم في نفس الشمعة"), (hold, "لا إعادة اختبار ناجحة"),
             (above50_4, "السعر ليس فوق EMA50 على 4 ساعات"), (far_res, "مقاومة قريبة جداً")],
            stop=min(lvl, float(lo_.iloc[-3:].min())) - max(0.5 * a1, 0.004 * price))

    base_low = float(lo_.iloc[-45:-5].min())
    for s in (-2, -3, -4):
        body = abs(float(c.iloc[s]) - float(o_.iloc[s]))
        wick = min(float(c.iloc[s]), float(o_.iloc[s])) - float(lo_.iloc[s])
        if (float(lo_.iloc[s]) < base_low - 0.1 * a1 and float(c.iloc[s]) > base_low
                and wick >= max(0.3 * a1, 0.8 * body)):
            sw_low = float(lo_.iloc[s])
            minor_high = float(hi_.iloc[s:-1].max())
            confirm = bool(price > minor_high or (c.iloc[-1] > o_.iloc[-1] and c.iloc[-1] > c.iloc[s]))
            vol_ok = bool(volr.iloc[s:].max() >= 1.5)
            ctx_sup = any(abs(base_low - p) <= 1.0 * a4 for _, p in lo4[-6:])
            add("liquidity_sweep_reclaim",
                [(True, 25, "اقتناص قاع سابق بظل واضح وإغلاق داخل النطاق"),
                 (confirm, 20, "شمعة تأكيد صاعدة أو كسر قمة فرعية على 1h"),
                 (vol_ok, 15, "حجم مؤكد عند الاقتناص/التأكيد"), (ctx_sup, 10, "القاع عند دعم 4 ساعات"),
                 (bool(r.iloc[-8:].min() < 38 and r.iloc[-1] > r.iloc[-2]), 10, "RSI يتعافى من منطقة ضعف"),
                 (above_e9, 10, "إغلاق فوق EMA9"), (macd_up, 10, "تحسن MACD")],
                [(confirm, "لا تأكيد بعد الاقتناص"), (vol_ok, "الحجم غير مؤكد")],
                stop=sw_low - 0.25 * a1)
            break

    rng_high, rng_low = float(hi_.iloc[-32:-8].max()), float(lo_.iloc[-32:-8].min())
    atr_base, atr_ref = float(atr_s.iloc[-32:-8].mean()), float(atr_s.iloc[-132:-32].median())
    bbw_ok = squeeze_compression_ok(bollinger_bandwidth(c))
    squeeze = bool(atr_ref > 0 and atr_base <= 0.7 * atr_ref and (rng_high - rng_low) <= 5 * atr_base and bbw_ok)
    fresh = bool(price > rng_high + 0.1 * a1 and c.iloc[-3] <= rng_high * 1.001)
    broke_prev = bool((c.iloc[-8:-1] > rng_high * 1.001).any())
    retest = bool(broke_prev and lo_.iloc[-3:].min() <= rng_high + 0.3 * a1 and price >= rng_high)
    if retest:
        sq_entry, sq_type = price, "immediate"
    elif fresh or broke_prev:
        sq_entry, sq_type = plan_entry(price, rng_high, a1, far=3.0)
    else:
        sq_entry, sq_type = None, None
    min_sq_vol = float(OPTIMIZED_FLAGS.get("squeeze_min_vol_ratio", 1.6))
    brk_vol = bool(volr.iloc[-8:].max() >= min_sq_vol)
    if squeeze:
        add("volatility_squeeze_breakout",
            [(True, 25, "انضغاط واضح في ATR والنطاق"), (fresh or retest or broke_prev, 25, "اختراق بإغلاق خارج النطاق"),
             (brk_vol, 20, "حجم اختراق مرتفع"),
             (bool(hist.iloc[-1] > 0 and 55 <= r.iloc[-1] <= 76), 10, "زخم MACD/RSI داعم"),
             (retest, 10, "إعادة اختبار ناجحة"), (above50_4, 10, "فوق EMA50 على 4 ساعات"),
             (squeeze_on, 10, "BB/KC Squeeze مؤكد"), (line_break_retest, 10, "إعادة اختبار خط اتجاه صاعد")],
            [(fresh or retest or broke_prev, "لا اختراق"), (brk_vol, "حجم الاختراق ضعيف"),
             (sq_entry is not None, "الاختراق ممتد (مطاردة)")],
            stop=rng_high - 0.8 * a1, entry=sq_entry, etype=sq_type or "immediate")

    zone_high = float(c.iloc[-60:-20].max())
    holding = bool(price > zone_high and lo_.iloc[-20:].min() > zone_high - 0.5 * a1)
    lows, last_i = [], -99
    for i, p in lo1_fast:
        if n1 - i <= 36 and i - last_i >= 3:
            lows.append(p)
            last_i = i
    lows = lows[-3:]
    asc = len(lows) >= 3 and lows[-1] > lows[-2] > lows[-3]
    shallow = bool((hi_.iloc[-20:].cummax() - lo_.iloc[-20:]).max() <= 3.5 * a1)
    stack = bool(price > e20.iloc[-1] > e50.iloc[-1] and above50_4)
    max_rsi = float(OPTIMIZED_FLAGS.get("momentum_max_rsi", 74.0))
    calm_rsi = bool(52 <= r.iloc[-1] <= max_rsi)
    last10 = h1.iloc[-10:]
    upvol = bool(last10.volume[last10.close > last10.open].sum() > last10.volume[last10.close <= last10.open].sum())
    m_entry, m_type = plan_entry(price, float(e20.iloc[-1]), a1, near=float(OPTIMIZED_FLAGS.get("momentum_near_atr", 1.5)), far=3.0, offset=0.3)
    add("momentum_continuation",
        [(holding, 20, "بقاء فوق منطقة التجميع السابقة"), (asc, 20, "قيعان صاعدة متدرجة"),
         (shallow, 15, "تصحيحات ضحلة (عملة قوية)"), (stack, 15, "ترتيب EMA صاعد وفوق EMA50 على 4 ساعات"),
         (bool(hist.iloc[-1] > 0 and calm_rsi), 10, "زخم صحي غير مشبع"), (upvol, 10, "حجم الصعود يتفوق على الهبوط"),
         (m_type == "immediate", 10, "غير ممتد عن EMA20")],
        [(holding, "السعر ليس فوق منطقة التجميع"), (asc, "لا قيعان صاعدة"), (stack, "ترتيب EMA غير صاعد"),
         (calm_rsi, "RSI خارج النطاق الصحي"), (m_entry is not None, "السعر ممتد (مطاردة)")],
        stop=((lows[-1] if asc else float(e50.iloc[-1])) - 0.3 * a1),
        entry=m_entry, etype=m_type or "immediate", min_book=GOOD_BOOK_RATIO)

    if dbg is not None:
        dbg.extend(cands)
    eff_regime = None
    if regime is not None and REGIME_MODE == "on":
        eff_regime = regime["regime"] if regime.get("confidence", 0) >= REGIME_MIN_CONF else UNCERTAIN
    market_state = ("bullish" if trend4_up and price >= e50.iloc[-1] else
                    "bearish" if c4.iloc[-1] < e200_4.iloc[-1] and e50_4.iloc[-1] < e200_4.iloc[-1] else
                    "sideways")
    eligible = []
    min_score = _floor(prof)
    F = OPTIMIZED_FLAGS
    mode_cfg = _mode_cfg()
    fscores, coin_ret24 = None, 0.0
    if mode_cfg is not None:
        fscores = _FilterScores(h1, volr, price)
        rb_ = int(FILTER_CFG["params"]["rs_bars"])
        coin_ret24 = float((c.iloc[-1] / c.iloc[-1 - rb_] - 1) * 100) if len(c) > rb_ else 0.0
    ind_checks = []          # (flag, label, passed, applies_to_keys or None)
    _ok = lambda v, lo_v, hi_v: (not np.isfinite(v)) or (lo_v <= v <= hi_v)     # cannot evaluate -> do not block
    if F.get("ind_supertrend"):
        st = supertrend(h1, int(F["ind_supertrend_period"]), float(F["ind_supertrend_mult"]))
        ind_checks.append(("ind_supertrend", "Supertrend 1س هابط", bool(st.iloc[-1] >= 0), None))
    if F.get("ind_mfi"):
        mv = float(mfi_index(h1).iloc[-1])
        ind_checks.append(("ind_mfi", f"MFI {mv:.0f} خارج النطاق", _ok(mv, float(F["ind_mfi_min"]), float(F["ind_mfi_max"])), None))
    if F.get("ind_rvol"):
        rv = float(volr.iloc[-3:].mean())
        ind_checks.append(("ind_rvol", f"RVOL {rv:.2f} ضعيف", rv >= float(F["ind_rvol_min"]), None))
    if F.get("ind_chop"):
        cv = float(chop_index(h1).iloc[-1])
        ind_checks.append(("ind_chop", f"Choppiness {cv:.0f} (سوق عرضي)", _ok(cv, 0.0, float(F["ind_chop_max"])),
                           {"breakout_retest", "momentum_continuation"}))
    for cd in cands:
        if cd["missing"] or (only and cd["key"] not in only):
            continue
        mult, notes = 1.0, []
        if (OPTIMIZED_FLAGS.get("strict_min_adx4") and cd["key"] not in BOTTOM_FISHING
                and adx4 < float(OPTIMIZED_FLAGS["strict_min_adx4"])):
            continue
        if level == "drop" and OPTIMIZED_FLAGS.get("btc_drop_mode") == "block":
            continue
        if level == "drop" and OPTIMIZED_FLAGS.get("btc_drop_mode", "penalty") == "penalty":
            if cd["key"] in BOTTOM_FISHING:
                continue
            mult *= 0.85
            notes.append("هبوط BTC ×0.85")
        if eff_regime:
            m = REGIME_POLICY[eff_regime][cd["key"]]
            if m == 0:
                continue
            if m != 1.0:
                mult *= m
                notes.append(f"{LABEL_AR[eff_regime]} ×{m}")
        for flag, label, passed, keys in ind_checks:
            if passed or cd["key"] in BOTTOM_FISHING or (keys is not None and cd["key"] not in keys):
                continue
            if F.get(flag) == "gate":
                mult = 0.0
                break
            mult *= float(F.get("ind_penalty_mult", 0.9))
            notes.append(f"{label} ×{F.get('ind_penalty_mult', 0.9)}")
        if mult == 0.0:
            continue
        layer_delta, fl = 0.0, None
        if mode_cfg is not None:
            blk, mdelta, mnotes = market_adjust(cd["key"], btc, coin_ret24, mode_cfg)
            if blk:
                FILTER_STATS["btc_high_vol_block"] += 1
                continue
            fl = filter_layer(cd["key"], fscores, mode_cfg)
            if fl["reject"]:
                FILTER_STATS[fl["reject"]] += 1
                continue
            layer_delta = mdelta + fl["delta"]
            notes = notes + mnotes + fl["notes"]
        cd["fl"] = fl
        cd["raw"], cd["adj"], cd["notes"] = cd["score"], cd["score"] * mult + layer_delta, notes
        if cd["adj"] >= 60:
            eligible.append(cd)
    if not eligible:
        return None

    eligible.sort(key=lambda x: -x["adj"])
    best_by_group = {}
    for cd in eligible:
        group = STRATEGY_GROUP[cd["key"]]
        if group not in best_by_group:
            best_by_group[group] = cd
    independent = sorted(best_by_group.values(), key=lambda x: -x["adj"])
    top = independent[0]
    confirmations = {
        "trend_4h": bool(trend4_up or above50_4 or near_support),
        "trend_or_momentum_1h": bool(price > e50.iloc[-1] or (above_e9 and macd_up)),
        "unusual_volume_1h": bool(float(volr.iloc[-5:].max()) >= 1.5),
        "structure_or_support_1h_4h": bool(near_support or line_bounce or line_break_retest),
    }
    exceptional_ok = (top["adj"] >= 90 and confirmations["trend_4h"] and
                      confirmations["trend_or_momentum_1h"] and
                      (confirmations["unusual_volume_1h"] or confirmations["structure_or_support_1h_4h"]))
    if len(independent) >= 2:
        selected = independent
        mode = "multi_strategy"
    elif exceptional_ok and OPTIMIZED_FLAGS.get("strict_allow_single", True):
        selected = [top]
        mode = "exceptional_single"
    else:
        return None

    mtf_bonus = (3 if confirmations["trend_4h"] else 0) + (2 if confirmations["trend_or_momentum_1h"] else 0)
    agreement_count = len(selected)
    score = min(100, int(round(max(cd["adj"] for cd in selected) +
                               min(10, 5 * max(0, agreement_count - 1)) + mtf_bonus)))
    if score < min_score:
        return None

    valid = []
    first_reject = None
    for candidate in selected:
        candidate_for_entry = apply_15m_entry_timing(candidate, mtf15, price)
        plan, rej = build_plan(candidate_for_entry, a1, resistance)
        if plan is None:
            first_reject = first_reject or (candidate, rej)
        else:
            valid.append((candidate_for_entry, plan))
    if len(valid) < 2 and mode == "multi_strategy":
        if (not valid or not exceptional_ok or valid[0][0]["adj"] < 90
                or not OPTIMIZED_FLAGS.get("strict_allow_single", True)):
            if first_reject:
                cd, (code, text) = first_reject
                return {"reject": code, "reason": text, "key": cd["key"], "strategy": STRAT_LABEL[cd["key"]],
                        "score": int(round(cd["adj"]))}
            return None
        mode = "exceptional_single"
        valid = valid[:1]
    if not valid:
        if first_reject:
            cd, (code, text) = first_reject
            return {"reject": code, "reason": text, "key": cd["key"], "strategy": STRAT_LABEL[cd["key"]],
                    "score": int(round(cd["adj"]))}
        return None
    selected = [x[0] for x in valid]
    agreement_count = len(selected)
    score = min(100, int(round(max(cd["adj"] for cd in selected) +
                               min(10, 5 * max(0, agreement_count - 1)) + mtf_bonus)))
    if score < min_score:
        return None
    cd, plan = valid[0]
    keys = [x["key"] for x in selected]
    return {"key": cd["key"], "strategy": STRAT_LABEL[cd["key"]],
            "strategy_keys": keys, "strategies": [STRAT_LABEL[k] for k in keys],
            "agreement_count": agreement_count, "agreement_mode": mode,
            "score": score, "strength_score": score, "raw_score": float(cd["raw"]),
            "individual_scores": {x["key"]: round(float(x["adj"]), 1) for x in selected},
            "confirmations": confirmations, "mtf15": mtf15, "market_state": market_state,
            "notes": list(dict.fromkeys(n for x in selected for n in x["notes"])),
            "reasons": list(dict.fromkeys(r for x in selected for r in x["reasons"])),
            "etype": cd["etype"], "min_book": cd["min_book"], "price": price,
            "entry": plan["entry"], "stop": plan["stop"], "risk": plan["risk"],
            "tp1": plan["tp1"], "tp2": plan["tp2"], "headroom_r": plan["headroom_r"],
            "support": support, "resistance": resistance, "rsi": float(r.iloc[-1]),
            "trendlines": {"1h": tl1, "4h": tl4}, "vwap": vwap1,
            "anchored_vwap": avwap1, "adx1": adx1, "adx4": adx4,
            "squeeze": squeeze_on, "volume_pressure": vol_pressure,
            "filter_mode": FILTER_MODE,
            "filter_explain": {x["key"]: (x.get("fl") or {}).get("detail") for x in selected} if mode_cfg is not None else None}


def finalize(a, book, prof):
    spread = 0.0
    if book is not None:
        ratio, spread = book
        if spread > prof["max_spread"]:
            return False, "spread", f"السبريد {spread:.2f}% أعلى من {prof['max_spread']}%"
        a["book_ratio"] = float(ratio)
        a["spread_estimated"] = False
    else:
        if REQUIRE_BOOK or OPTIMIZED_FLAGS.get("strict_require_book"):
            return False, "no_book", "تعذر الحصول على دفتر أوامر موثوق (REQUIRE_BOOK مفعّل)"
        spread = float(prof["max_spread"])
        a["book_ratio"] = None
        a["spread_estimated"] = True
    cost = a["entry"] * (prof["fee_rt_pct"] + spread) / 100
    risk_net = a["risk"] + cost
    a["rr1"] = (a["tp1"] - a["entry"] - cost) / risk_net
    a["rr2"] = (a["tp2"] - a["entry"] - cost) / risk_net
    if a["rr2"] < max(MIN_REAL_RR, float(OPTIMIZED_FLAGS.get("strict_min_rr") or 0)):
        return False, "real_rr", f"R:R الفعلي للهدف 2 = {a['rr2']:.2f} بعد التكاليف"
    risk_frac = risk_net / a["entry"]
    a["size_pct"] = min(RISK_PCT / 100 / risk_frac * 100, prof["max_pos_pct"])
    a["risk_pct_actual"] = a["size_pct"] * risk_frac
    a["size_usd"] = PORTFOLIO_USD * a["size_pct"] / 100 if PORTFOLIO_USD > 0 else None
    a["cost_pct"] = prof["fee_rt_pct"] + spread
    if a["score"] < _floor(prof):
        return False, "score_after_book", f"الدرجة النهائية بعد سياق الدفتر {a['score']} أقل من الحد {_floor(prof)}"
    return True, "ok", "استوفى شروط الجودة والمخاطرة"


def tg(text):
    for attempt in range(2):
        try:
            r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                              json={"chat_id": CHAT_ID, "text": text, "parse_mode": "HTML",
                                    "disable_web_page_preview": True}, timeout=15)
            if r.status_code == 429 and attempt == 0:
                time.sleep(min(int(r.json().get("parameters", {}).get("retry_after", 3)), 60))
                continue
            if r.ok and r.json().get("ok"):
                return True
            print("خطأ تيليجرام:", r.status_code, r.text[:200])
            return False
        except Exception as e:
            print("تعذر الإرسال إلى تيليجرام:", e)
            return False
    return False


def load_state():
    try:
        return json.load(open(STATE_FILE, encoding="utf-8"))
    except Exception:
        return {}


def _append_jsonl(path, rec):
    rec["ts"] = int(time.time())
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"log error ({path}):", e)


def log_regime(rec):
    _append_jsonl(REGIME_LOG, rec)


def log_decision(item, status, reason, a=None, reg=None):
    rec = {"symbol": item["symbol"], "src": item["src"], "status": status, "reason": reason}
    if a:
        rec.update({k: a.get(k) for k in ("key", "score", "rr2", "etype", "strategy_keys",
                                           "agreement_count", "agreement_mode", "market_state")})
    if reg:
        rec["regime"] = reg["regime"]
    _append_jsonl(DECISION_LOG, rec)


def save_state(state):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f)
    os.replace(tmp, STATE_FILE)


def fmt(x):
    return f"{x:.6f}" if x < 1 else f"{x:.4f}" if x < 100 else f"{x:.2f}"


def message(item, a, book):
    pct = lambda v: (v / a["entry"] - 1) * 100
    lines = [f"🟢 <b>فرصة شراء: {item['name']}</b>",
             f"الاستراتيجية: {' + '.join(a.get('strategies', [a['strategy']]))}",
             f"قوة التقييم: {a['score']}/100 | استراتيجيات مستقلة متوافقة: {a.get('agreement_count', 1)}"]
    entry_state_ar = {"ready": "مناسب للدخول", "wait_pullback": "انتظار إعادة اختبار EMA9",
                      "wait_reclaim": "انتظار استعادة EMA9", None: "غير متاح"}
    lines.append(f"اتجاه 1h/4h: { {'bullish':'صاعد','bearish':'هابط','sideways':'عرضي'}.get(a.get('market_state'), 'غير محدد') } | توقيت الدخول 15m: {entry_state_ar.get(a.get('mtf15', {}).get('entry_state'), 'غير متاح')}")
    reg = a.get("regime")
    if reg and REGIME_MODE == "on":
        lines.append(f"🧭 حالة السوق: {LABEL_AR[reg['regime']]} (وضوح {reg['confidence']}%)")
    if a["etype"] == "immediate":
        lines.append("⏱ التنفيذ: دخول فوري حسب توقيت 15m")
    elif a["etype"] == "wait_15m_reclaim":
        lines.append(f"⏱ التنفيذ: انتظر إغلاق 15m فوق EMA9 عند/قرب {fmt(a['entry'])} قبل الدخول؛ ألغِ الفكرة إذا كُسر الوقف {fmt(a['stop'])}")
    elif a["etype"] == "wait_15m_retest":
        lines.append(f"⏱ التنفيذ: انتظر إعادة اختبار EMA9 على 15m قرب {fmt(a['entry'])}؛ ألغِ الفكرة إذا كُسر الوقف {fmt(a['stop'])}")
    else:
        lines.append(f"⏱ التنفيذ: انتظار إعادة اختبار المستوى قرب {fmt(a['entry'])}، ويُلغى إذا كُسر الوقف {fmt(a['stop'])}")
    lines += ["",
              f"💰 الدخول: <code>{fmt(a['entry'])}</code>",
              f"🛑 وقف الخسارة: <code>{fmt(a['stop'])}</code> ({pct(a['stop']):.1f}%)",
              f"🎯 الهدف 1: <code>{fmt(a['tp1'])}</code> (+{pct(a['tp1']):.1f}%)",
              f"🎯 الهدف 2: <code>{fmt(a['tp2'])}</code> (+{pct(a['tp2']):.1f}%)",
              f"📐 R:R الفعلي بعد الرسوم والانزلاق: الهدف 1 = {a['rr1']:.2f} | الهدف 2 = {a['rr2']:.2f}"]
    size = f"📦 حجم مركز استرشادي: {a['size_pct']:.1f}% من المحفظة (مخاطرة ≈ {a['risk_pct_actual']:.2f}%)"
    if a.get("size_usd"):
        size += f" ≈ ${a['size_usd']:,.0f}"
    lines.append(size)
    if a["resistance"]:
        extra = f" (مسافة {a['headroom_r']:.1f}R)" if a.get("headroom_r") else ""
        lines.append(f"مقاومة قريبة: {fmt(a['resistance'])}{extra}")
    if a["support"]:
        lines.append(f"دعم 4س/ديناميكي: {fmt(a['support'])}")
    lines.append(f"VWAP: {fmt(a['vwap'])} | Anchored VWAP: {fmt(a['anchored_vwap'])} | ADX 1h/4h: {a['adx1']:.0f}/{a['adx4']:.0f}")
    lines.append(f"ضغط الحجم: {a['volume_pressure']:+.2f} | BB/KC Squeeze: {'نعم' if a['squeeze'] else 'لا'}")
    if book:
        lines.append(f"نسبة الشراء/البيع في الدفتر: {book[0]:.2f} | السبريد: {book[1]:.2f}%")
    elif a.get("spread_estimated"):
        lines.append(f"الدفتر غير متاح؛ حُسب العائد على سبريد تحفظي {a['cost_pct'] - PROFILES[item['src']]['fee_rt_pct']:.2f}%")
    lines += ["", "التأكيدات الفنية:"] + [f"• {k}" for k, v in a.get("confirmations", {}).items() if v]
    lines += ["", "الأسباب:"] + [f"• {r}" for r in a["reasons"]]
    lines += ["", "⚠️ تحليل آلي وليس نصيحة مالية. حجم المركز استرشادي ويفترض مخاطرة ثابتة."]
    return "\n".join(lines)


def _load_outcomes():
    try:
        with open(OUTCOME_STATE_FILE, encoding="utf-8") as f:
            obj = json.load(f)
            return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _register_outcome(item, signal, now):
    active = _load_outcomes()
    signal_id = f"{item['src']}:{item['symbol']}:{int(now)}"
    active[signal_id] = {"signal_id": signal_id, "symbol": item["symbol"], "src": item["src"],
                         "sent_ts": int(now), "entry": float(signal["entry"]),
                         "tp1": float(signal["tp1"]), "tp2": float(signal["tp2"]),
                         "sl": float(signal["stop"]), "tp1_hit": False,
                         "etype": signal.get("etype", "immediate"),
                         "signal_price": float(signal.get("price", signal["entry"])),
                         "filled": signal.get("etype", "immediate") == "immediate",
                         "status": "active", "strategy_keys": signal.get("strategy_keys", [signal.get("key")]),
                         "agreement_count": int(signal.get("agreement_count", 1)),
                         "market_state": signal.get("market_state", "unknown"),
                         "score": int(signal.get("score", 0))}
    _save_outcomes(active)
    _append_jsonl(OUTCOME_LOG, {"signal_id": signal_id, "symbol": item["symbol"], "src": item["src"],
        "event": "SIGNAL", "signal_ts": int(now), "strategy_keys": active[signal_id]["strategy_keys"],
        "agreement_count": active[signal_id]["agreement_count"],
        "market_state": active[signal_id]["market_state"], "score": active[signal_id]["score"]})


def _has_active_signal(src, symbol):
    return any(x.get("src") == src and x.get("symbol") == symbol and x.get("status") == "active"
               for x in _load_outcomes().values())


def _save_outcomes(active):
    tmp = OUTCOME_STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(active, f, ensure_ascii=False)
    os.replace(tmp, OUTCOME_STATE_FILE)


def _track_outcomes():
    active = _load_outcomes()
    if not active:
        return
    symbols = {}
    for key, rec in active.items():
        symbols.setdefault((rec["src"], rec["symbol"]), []).append((key, rec))

    def fetch_group(group):
        (source, symbol), records = group
        try:
            return records, klines({"src": source, "symbol": symbol}, "1h", limit=250), None
        except Exception as e:
            return records, None, e

    with ThreadPoolExecutor(max_workers=min(SCAN_WORKERS, max(1, len(symbols)))) as pool:
        for records, df, error in pool.map(fetch_group, symbols.items()):
            if error or df is None or df.empty:
                continue
            times = (pd.to_numeric(df.t, errors="coerce") / 1000).to_numpy()
            for key, rec in records:
                start = np.searchsorted(times, rec["sent_ts"], side="right")
                for j in range(start, len(df)):
                    high, low = float(df.high.iloc[j]), float(df.low.iloc[j])
                    bar_ts = int(times[j])
                    event = None
                    if not rec.get("filled", True):
                        sig_px = rec.get("signal_price", rec["entry"])
                        touched = (low <= rec["entry"]) if rec["entry"] <= sig_px else (high >= rec["entry"])
                        if touched:
                            rec["filled"], rec["fill_ts"] = True, bar_ts
                            _append_jsonl(OUTCOME_LOG, {"signal_id": rec.get("signal_id", key),
                                "symbol": rec["symbol"], "src": rec["src"], "event": "FILL",
                                "entry": rec["entry"], "bar_ts": bar_ts, "signal_ts": rec["sent_ts"]})
                            if low <= rec["sl"]:
                                event = "SL"          # fill and stop in the same bar: stop first (conservative)
                            else:
                                continue              # fill bar: intrabar order unknown, no TP credit
                        elif j - start + 1 >= ENTRY_MAX_WAIT_BARS:
                            event = "UNFILLED"
                        else:
                            continue
                    elif low <= rec["sl"]:
                        event = "SL"
                    else:
                        if not rec["tp1_hit"] and high >= rec["tp1"]:
                            rec["tp1_hit"] = True
                            rec["tp1_ts"] = bar_ts
                            _append_jsonl(OUTCOME_LOG, {"signal_id": rec.get("signal_id", key),
                                "symbol": rec["symbol"], "src": rec["src"], "event": "TP1",
                                "entry": rec["entry"], "target": rec["tp1"], "bar_ts": bar_ts,
                                "signal_ts": rec["sent_ts"]})
                        if rec["tp1_hit"] and high >= rec["tp2"]:
                            event = "TP2"
                    if event:
                        _append_jsonl(OUTCOME_LOG, {"signal_id": rec.get("signal_id", key),
                            "symbol": rec["symbol"], "src": rec["src"], "event": event,
                            "entry": rec["entry"],
                            "target": rec["tp2"] if event == "TP2" else (rec["entry"] if event == "UNFILLED" else rec["sl"]),
                            "bar_ts": bar_ts, "signal_ts": rec["sent_ts"],
                            "tp1_hit": rec["tp1_hit"], "strategy_keys": rec.get("strategy_keys", []),
                            "agreement_count": rec.get("agreement_count", 1),
                            "market_state": rec.get("market_state", "unknown")})
                        rec["status"] = event
                        break
                if rec.get("status") != "active":
                    active.pop(key, None)
    _save_outcomes(active)


def _performance_report():
    records = {}
    try:
        with open(OUTCOME_LOG, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except (ValueError, TypeError):
                    continue
                sid = rec.get("signal_id") or f"{rec.get('src')}:{rec.get('symbol')}:{rec.get('signal_ts', 0)}"
                item = records.setdefault(sid, {"events": [], "strategy_keys": rec.get("strategy_keys", []),
                    "agreement_count": rec.get("agreement_count", 1),
                    "market_state": rec.get("market_state", "unknown")})
                if rec.get("strategy_keys"):
                    item["strategy_keys"] = rec["strategy_keys"]
                if rec.get("agreement_count") is not None:
                    item["agreement_count"] = rec["agreement_count"]
                if rec.get("market_state"):
                    item["market_state"] = rec["market_state"]
                if rec.get("event"):
                    item["events"].append((rec.get("bar_ts", rec.get("signal_ts", 0)), rec["event"]))
    except OSError:
        pass

    def summarize(items):
        total = len(items)
        tp1 = tp2 = sl = resolved = open_n = unfilled = 0
        for item in items:
            events = [e for _, e in sorted(item["events"], key=lambda x: x[0])]
            if "UNFILLED" in events:
                unfilled += 1
                continue
            has_tp1 = "TP1" in events
            final = next((e for e in reversed(events) if e in {"TP2", "SL"}), None)
            tp1 += int(has_tp1 and (final != "SL" or events.index("TP1") < events.index("SL")))
            tp2 += int(final == "TP2")
            sl += int(final == "SL")
            resolved += int(final is not None)
            open_n += int(final is None)
        entered = total - unfilled
        return {"signals": total, "unfilled": unfilled, "resolved": resolved, "open": open_n,
                "tp1_before_sl": tp1, "tp1_before_sl_pct_of_resolved": round(100 * tp1 / resolved, 2) if resolved else None,
                "tp2": tp2, "tp2_pct_of_entered": round(100 * tp2 / entered, 2) if entered else None,
                "sl": sl, "sl_pct_of_resolved": round(100 * sl / resolved, 2) if resolved else None}

    overall_items = list(records.values())
    strategies, confluence, regimes = {}, {}, {}
    for item in overall_items:
        for key in item["strategy_keys"] or ["unknown"]:
            strategies.setdefault(key, []).append(item)
        bucket = "2+" if int(item.get("agreement_count", 1)) >= 2 else "single_exceptional"
        confluence.setdefault(bucket, []).append(item)
        regimes.setdefault(item.get("market_state", "unknown"), []).append(item)
    report = {"generated_at": int(time.time()), "overall": summarize(overall_items),
              "by_strategy": {k: summarize(v) for k, v in strategies.items()},
              "by_confluence": {k: summarize(v) for k, v in confluence.items()},
              "by_market_state": {k: summarize(v) for k, v in regimes.items()},
              "methodology": "TP1 success is TP1 recorded before terminal SL; same-candle SL is conservatively first; pending-entry signals need a FILL (no TP credit on the fill bar) and expire as UNFILLED after ENTRY_MAX_WAIT_BARS; unfilled and open signals are excluded from resolved-rate denominators."}
    tmp = PERFORMANCE_REPORT + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        os.replace(tmp, PERFORMANCE_REPORT)
    except OSError as e:
        print("تعذر حفظ تقرير الأداء:", e)
    return report


def _send_chart(item, df, signal):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        view = df.tail(80).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(view.index, view.close, color="#2455a4", linewidth=1.3, label="Close")
        for name, color in (("entry", "#16803c"), ("tp1", "#24a148"), ("tp2", "#087f5b"), ("stop", "#d62728")):
            ax.axhline(signal[name], color=color, linestyle="--", label=name.upper())
        for label, color in (("vwap", "#e67e22"), ("anchored_vwap", "#8e44ad")):
            ax.axhline(signal[label], color=color, alpha=.8, linestyle=":", label=label)
        for tf, data in signal.get("trendlines", {}).items():
            for kind, color in (("support", "#149447"), ("resistance", "#c0392b")):
                line = data.get(kind) if data else None
                if line:
                    x0 = line["anchor_index"] - (len(df) - len(view))
                    x1 = len(view) - 1
                    y0 = line["anchor_value"] + line["slope"] * ((len(df) - len(view)) - line["anchor_index"])
                    y1 = line["value"]
                    ax.plot([x0, x1], [y0, y1], color=color, alpha=.8, linewidth=1.1,
                            label=f"{tf} {kind} trendline")
        ax.set_title(f"{item['symbol']} · 1h | trendline-aware signal")
        ax.grid(alpha=.2)
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        path = f"chart_{item['src']}_{item['symbol']}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        with open(path, "rb") as photo:
            response = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendPhoto",
                data={"chat_id": CHAT_ID, "caption": f"{item['name']} | 1h"}, files={"photo": photo}, timeout=25)
        if not response.ok:
            print("فشل إرسال صورة الشارت:", response.status_code)
        try:
            os.remove(path)
        except OSError:
            pass
    except Exception as e:
        print("تعذر رسم/إرسال الشارت الاختياري:", e)


def next_pause(elapsed):
    return SCAN_EVERY - elapsed if elapsed < SCAN_EVERY else OVERRUN_COOLDOWN


def scan_once():
    t0 = time.time()
    state = load_state()
    now = time.time()
    btc = btc_context()
    print(f"BTC 1h {btc['ch1']:+.2f}% | 4h {btc['ch4']:+.2f}% | الحالة: {btc['level']}")

    btc_ctx = None
    if REGIME_MODE != "off":
        try:
            btc_h4 = klines({"src": "spot", "symbol": "BTCUSDT"}, "4h")
            btc_ctx = btc_state(btc_h4)
            br = detect_regime(btc_h4, None)
            log_regime({"symbol": "BTCUSDT", "kind": "btc", "regime": br["regime"],
                        "confidence": br["confidence"], "metrics": br["metrics"]})
            print(f"حالة BTC: {br['regime']} ({br['confidence']}%) | سياق: {btc_ctx}")
        except Exception as e:
            print("regime BTC error:", e)
    if btc["level"] == "crash":
        print("انهيار حاد في BTC: إيقاف كل الإشارات في هذه الدورة")
        _track_outcomes()
        _performance_report()
        return

    _track_outcomes()
    universe = []
    if SCAN_SPOT:
        try:
            universe += spot_universe()
        except Exception as e:
            print("spot universe error:", e)
    if SCAN_ALPHA:
        try:
            universe += alpha_universe()
        except Exception as e:
            print("alpha universe error:", e)

    sent, stats = 0, collections.Counter()
    mode_cfg_scan = _mode_cfg()
    accepted_returns = []
    FILTER_STATS.clear()
    ready = []
    for item in universe:
        key = f"{item['src']}:{item['symbol']}"
        prof = PROFILES[item["src"]]
        if now - state.get(key, 0) >= prof["cooldown_h"] * 3600 and not _has_active_signal(item["src"], item["symbol"]):
            ready.append((item, prof))

    def prepare(pair):
        item, prof = pair
        try:
            h1, h4, h15 = klines(item, "1h"), klines(item, "4h"), klines(item, "15m")
            reg = detect_regime(h4, btc_ctx) if REGIME_MODE == "on" else None
            return item, prof, h1, h4, h15, reg, analyze(h1, h4, btc, prof, reg, h15=h15), None
        except Exception as exc:
            return item, prof, None, None, None, None, None, exc

    with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as pool:
        futures = [pool.submit(prepare, pair) for pair in ready]
        results = [f.result() for f in as_completed(futures)]
        if mode_cfg_scan is not None:      # strongest signals first so the correlation guard keeps the best one
            results.sort(key=lambda r: -(r[6]["score"] if r[6] and not r[6].get("reject") else -1))
        for item, prof, h1, h4, h15, reg, a, error in results:
            key = f"{item['src']}:{item['symbol']}"
            if error:
                print(f"{key}: {error}")
                continue
            if not a:
                continue
            if a.get("reject"):
                stats[a["reject"]] += 1
                log_decision(item, "rejected_" + a["reject"], a["reason"], a, reg)
                continue
            if REGIME_MODE == "shadow":
                reg = detect_regime(h4, btc_ctx)
            if reg:
                a["regime"] = reg
            book = depth_stats(item)
            ok, code, why = finalize(a, book, prof)
            status = "sent" if ok else "rejected_" + code
            if reg:
                log_regime({"symbol": item["symbol"], "kind": "candidate", "status": status,
                            "strategy": a["strategy"], "score": a["score"], "price": a["price"],
                            "regime": reg["regime"], "confidence": reg["confidence"]})
            if not ok:
                stats[code] += 1
                log_decision(item, status, why, a, reg)
                continue
            if mode_cfg_scan is not None:
                ret = h1.close.pct_change().tail(72).to_numpy()
                if len(accepted_returns) >= int(mode_cfg_scan["max_per_scan"]):
                    stats["scan_cap"] += 1
                    log_decision(item, "rejected_scan_cap", "تجاوز الحد الأقصى للإشارات في الدورة", a, reg)
                    continue
                hit = next((x for x in accepted_returns if len(x) == len(ret) and
                            np.isfinite(np.corrcoef(x[1:], ret[1:])[0, 1]) and
                            np.corrcoef(x[1:], ret[1:])[0, 1] >= float(mode_cfg_scan["corr_max"])), None)
                if hit is not None:
                    stats["correlated"] += 1
                    log_decision(item, "rejected_correlated", "مرتبطة بإشارة أقوى أُرسلت في هذه الدورة", a, reg)
                    continue
            if not tg(message(item, a, book)):
                stats["telegram_fail"] += 1
                log_decision(item, "telegram_fail", "فشل الإرسال إلى تيليجرام", a, reg)
                continue
            log_decision(item, "sent", why, a, reg)
            state[key] = now
            save_state(state)
            _register_outcome(item, a, now)
            if mode_cfg_scan is not None:
                accepted_returns.append(h1.close.pct_change().tail(72).to_numpy())
            if CHART_ALERTS:
                _send_chart(item, h1, a)
            sent += 1
    save_state(state)
    report = _performance_report()
    rej = " | ".join(f"{k}:{v}" for k, v in stats.most_common()) or "لا شيء"
    if FILTER_STATS:
        print("مرفوض بسبب طبقة الفلاتر:", dict(FILTER_STATS))
    print(f"انتهى المسح: {len(universe)} عملة، {sent} تنبيه، مرفوض ({rej}) خلال {time.time() - t0:.0f}ث")
    print(f"الأداء التراكمي: {report['overall']['signals']} توصية | TP1 قبل SL: {report['overall']['tp1_before_sl']} | TP2: {report['overall']['tp2']} | SL: {report['overall']['sl']} | مفتوحة: {report['overall']['open']}")


if __name__ == "__main__":
    if not TOKEN or not CHAT_ID:
        raise SystemExit("ضع TELEGRAM_TOKEN و TELEGRAM_CHAT_ID في متغيرات البيئة (GitHub Secrets)")
    if RUN_ONCE:
        scan_once()
    else:
        while True:
            start = time.time()
            try:
                scan_once()
            except Exception:
                traceback.print_exc()
            elapsed = time.time() - start
            pause = next_pause(elapsed)
            if elapsed >= SCAN_EVERY:
                print(f"مدة المسح {elapsed:.0f}ث تجاوزت {SCAN_EVERY}ث: تهدئة {pause:.0f}ث قبل الدورة التالية")
            else:
                print(f"مدة المسح {elapsed:.0f}ث | الدورة التالية بعد {pause:.0f}ث")
            time.sleep(pause)
