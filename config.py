"""Central V7 settings. Order: defaults < JSON file (V7_CONFIG_FILE) < env V7_OVERRIDES (JSON). No secrets live here."""
import copy, hashlib, json, os

STRATEGIES = ["dip_reversal", "trend_pullback", "breakout_retest", "liquidity_sweep_reclaim",
              "volatility_squeeze_breakout", "momentum_continuation"]
REVERSAL = {"dip_reversal", "liquidity_sweep_reclaim"}
BREAKOUT_FAMILY = {"breakout_retest", "volatility_squeeze_breakout", "momentum_continuation"}
FORBIDDEN_KEYS = {"leverage", "futures", "margin", "short", "short_selling", "auto_trade", "place_orders"}

DEFAULTS = {
    "version": "6.0.0",
    "engine": {"filter_mode": "baseline", "opt_preset": "baseline"},     # V5 modes; defaults unchanged
    "gating": "shadow",          # shadow: V7 soft layers are computed/logged but do not change what is sent | on: they gate
    "scan_every_min": 30,
    "capital_usd": 1000.0,
    "risk": {"risk_pct": 1.0, "per_strategy_risk_pct": {"confluence": 0.5, "trend_pullback": 0.5, "liquidity_sweep_reclaim": 0.5, "breakout_retest": 0.5, "momentum_continuation": 0.5, "dip_reversal": 0.5}, "max_total_open_risk_pct": 4.0, "max_open_signals": 8,
             "max_correlated_positions": 2, "corr_threshold": 0.85, "daily_loss_limit_pct": 3.0,
             "weekly_loss_limit_pct": 6.0, "max_position_pct_of_capital": 25.0,
             "fee_roundtrip_pct": 0.20, "slippage_pct": 0.05, "tp3_r": 4.5, "entry_zone_atr": 0.15},
    "liquidity": {"min_quote_volume_usd": {"spot": 1_000_000, "alpha": 500_000}, "max_spread_pct": 0.30,
                  "min_depth_usd_1pct": 20_000, "max_impact_pct": 0.30},
    "min_signal_score": 70, "min_rr": 1.0,
    "strategies": {k: (k != "volatility_squeeze_breakout") for k in STRATEGIES},   # squeeze OFF: real-data PF 0.11 (66 trades, -1.0R)
    # Notification policy per strategy (reviewed against REAL Binance candles, 34 coins, 2 years, after costs; see docs/V7_REPORT.md):
    #   send  = Telegram recommendation | paper = tracked silently (no message) | off = disabled
    "notify": {"trend_pullback": "send", "dip_reversal": "paper", "breakout_retest": "paper", "liquidity_sweep_reclaim": "send",
               "momentum_continuation": "paper", "volatility_squeeze_breakout": "off"},
    "notify_default": "paper",
    "strategy_evidence": {"trend_pullback": "الأقل خسارة تاريخيًا: PF 0.80 على 69 صفقة (Expectancy -0.09R)",
                          "breakout_retest": "PF 0.69 على 414 صفقة (-0.26R)", "momentum_continuation": "PF 0.56 على 19 صفقة (-0.28R)",
                          "liquidity_sweep_reclaim": "PF 0.41 على 13 صفقة (-0.42R)", "volatility_squeeze_breakout": "PF 0.11 على 66 صفقة (-1.0R)",
                          "dip_reversal": "لا صفقات كافية في الاختبار"},
    "trend": {"mode": "paper"},   # V7 daily trend module: paper (record only) | live (send) | off
    "bottom": {"mode": "live", "min_votes": 7},
    "bounce": {"mode": "live", "min_votes": 6},   # ارتداد من دعم/اقتناص سيولة بتوافق مؤشرات (بطلب المستخدم؛ الاختبار التاريخي خاسر)
    "notify_promote": {"enabled": True, "min_frac": 0.7, "max_against": 0},   # استراتيجية paper تُرسل إذا اتفقت >=70% من عناقيدها ولا معارض   # صيد القاع: live (send) | off
    "macro_gate": {"enabled": False, "ema_days": 200},   # no new Spot recommendations while BTC daily close < EMA200 (V7_MODE=on only)
    "filters": {"data_quality": True, "regime": True, "mtf": True, "structure": True, "candles": True,
                "liquidity": True, "volume": True, "volatility": True, "breakout_quality": True,
                "momentum": True, "btc": True, "correlation": True, "score_floor": True,
                "indicators_ext": True,            # compute + LOG extended indicators (does not change the score by itself)
                "retest_confirmation": False, "trend_alignment": False, "ext_confirmation": False, "strategy_agreement": True},   # extra soft filters: OFF until tested
    "weights": {"trend_alignment": 1.0, "momentum": 0.8, "volume": 0.8, "market_structure": 0.8, "liquidity": 0.6,
                "mtf_agreement": 1.0, "strategy_quality": 0.7, "market_regime": 0.8, "risk_reward": 0.6, "btc_context": 0.7},
    # untested defaults (examples from the brief) -- shadow until validated by backtests
    "regime_policy": {
        "strong_bullish": {"allow": None, "score_add": 0.0},
        "bullish": {"allow": None, "score_add": 0.0},
        "sideways": {"allow": None, "score_add": 0.0, "penalize": ["breakout_retest", "volatility_squeeze_breakout", "momentum_continuation"], "penalty": 6.0},
        "bearish": {"allow": None, "score_add": 6.0},
        "strong_bearish": {"allow": ["dip_reversal", "liquidity_sweep_reclaim"], "score_add": 10.0},
        "high_volatility": {"allow": None, "score_add": 8.0, "block": False},
        "low_volatility": {"allow": None, "score_add": 0.0},
    },
    "regime": {"high_vol_percentile": 90, "low_vol_percentile": 15},
    "volume": {"min_rvol_breakout": 1.2, "fading_ratio": 0.8},
    "volatility": {"max_atr_pct_rank": 97},
    "btc": {"mode": "penalty", "block_on_strong_bearish": False},   # penalty | block (untested policies)
    "gating_policy": {"mtf_strong_conflict_blocks": True, "min_depth_ok": True},
    "confluence": {            # strategy 7: signal from AGREEMENT of independent indicator clusters (untested -> paper by default)
        "mode": "paper",       # off | paper (tracked as paper, NOT sent) | live (sent like any other signal)
        "bull_threshold": 0.3, "bear_threshold": -0.3,
        "min_bull_clusters": 7, "max_bear_clusters": 1,
        "required_groups": ["trend_alignment", "momentum", "volume"],   # agreement must span these families, never one family alone
        "min_score": 70, "forbidden_regimes": ["strong_bearish"],
        "stop_atr_min": 0.8, "stop_atr_max": 3.5, "tp1_r": 1.2, "tp2_r": 2.0, "min_room_r": 1.3, "est_spread_pct": 0.10},
    "indicators": {},          # per indicator: {"enabled": true, "in_score": false, "weight": 1.0}; see docs/INDICATORS_REFERENCE.md
    "min_independent_groups": 0,   # 0 = off; N = (gating=on) require N independent score groups with value >= +0.3
    "ext_contradiction_clusters": 2,
    "agreement_min_frac": 0.5, "agreement_max_against": 1,   # strategy_agreement: >=50% of the strategy's indicator clusters support, <=1 oppose
    "calibration_file": "calibration.json",
    "mtf": {"use_daily": False, "strong_conflict_blocks": True},
    "tracker": {"pending_expiry_bars": 12, "max_hold_bars": 120, "tp_fractions": [0.4, 0.3, 0.3],
                "move_stop_to_be_after_tp1": False, "source": "live"},
    "data_quality": {"min_bars": 210, "max_gap_lookback": 120, "max_staleness_bars": 2, "max_range_pct": 50.0,
                     "max_fail_ratio": 0.5, "min_requests": 20},
    "telegram": {"legacy_format": False, "send_new": True, "send_fills": True, "send_targets": True,
                 "send_stop": True, "send_cancel": True, "send_expired": True, "daily_report_hour_utc": 20,
                 "risk_alert": True, "heartbeat_hours": 6},   # رسالة قصيرة "البوت يعمل" كل N ساعة لتتأكد أن المسح التلقائي شغّال (0 = إيقاف)
    "symbols": {"include": [], "exclude": []},
    "timeframes": ["15m", "1h", "4h"],
    "data_dir": "v7_data",
}


def _merge(a, b):
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


def _walk_keys(d):
    for k, v in d.items():
        yield str(k).lower()
        if isinstance(v, dict):
            yield from _walk_keys(v)


def validate_config(cfg):
    bad = FORBIDDEN_KEYS & set(_walk_keys(cfg))
    if bad:
        raise ValueError(f"V7 is Spot-analysis only; forbidden setting(s): {sorted(bad)}")
    if cfg["gating"] not in ("shadow", "on"):
        raise ValueError("gating must be 'shadow' or 'on'")
    return cfg


def load_config(file=None, overrides=None):
    cfg = copy.deepcopy(DEFAULTS)
    file = file or os.getenv("V7_CONFIG_FILE", "")
    if file and os.path.exists(file):
        _merge(cfg, json.load(open(file, encoding="utf-8")))
    env = os.getenv("V7_OVERRIDES", "")
    if env:
        _merge(cfg, json.loads(env))
    _merge(cfg, overrides or {})
    return validate_config(cfg)


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def secret(name):
    return os.getenv(name, "")


def redact(text):
    """Removes secrets (Telegram token / chat id, any *_KEY/*_SECRET env values) from any text before logging."""
    text = str(text)
    for name in ("TELEGRAM_TOKEN", "TELEGRAM_CHAT_ID"):
        v = os.getenv(name, "")
        if len(v) >= 6:
            text = text.replace(v, "***")
    for k, v in os.environ.items():
        if (k.endswith("_KEY") or k.endswith("_SECRET")) and len(v) >= 6:
            text = text.replace(v, "***")
    import re
    return re.sub(r"bot\d+:[A-Za-z0-9_-]+", "bot***", text)
