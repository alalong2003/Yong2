"""Signal Score (rule-based quality) vs Confidence (calibrated on independent historical data).
Evidence is grouped into 10 groups. Inside a group, evidence that measures the SAME information shares a `cluster`
and is averaged (so EMA + MACD, or CMF + OBV + MFI, never count as separate proofs). The score is NOT a probability."""
import math
import numpy as np

GROUPS = ["trend_alignment", "momentum", "volume", "market_structure", "liquidity",
          "mtf_agreement", "strategy_quality", "market_regime", "risk_reward", "btc_context"]
GROUP_AR = {"trend_alignment": "محاذاة الاتجاه", "momentum": "الزخم", "volume": "الحجم والتدفق",
            "market_structure": "بنية السوق", "liquidity": "السيولة", "mtf_agreement": "توافق الأطر",
            "strategy_quality": "جودة الاستراتيجية", "market_regime": "حالة السوق", "risk_reward": "العائد/المخاطرة",
            "btc_context": "سياق BTC"}
TIERS = [(85, "قوي"), (70, "جيد"), (55, "متوسط"), (0, "ضعيف")]


def group_value(evidence):
    """evidence: list of (cluster, value in [-1,1] or None, text[, weight]). Weighted mean inside a cluster, then a weighted mean across
    clusters (a cluster's weight = its strongest member's weight). Without weights this is the plain average used before."""
    by, texts = {}, []
    for ev in evidence:
        cluster, v, text = ev[0], ev[1], ev[2]
        w = float(ev[3]) if len(ev) > 3 else 1.0
        if v is None or not np.isfinite(v) or w <= 0:
            continue
        by.setdefault(cluster, []).append((float(v), w))
        texts.append((cluster, float(v), text))
    if not by:
        return None, []
    vals = [sum(v * w for v, w in vs) / sum(w for _, w in vs) for vs in by.values()]
    cw = [max(w for _, w in vs) for vs in by.values()]
    return float(np.average(vals, weights=cw)), texts


def tier(score):
    return next(name for lo, name in TIERS if score >= lo)


def score_signal(evidence_by_group, weights, strong=0.3, weak=-0.3):
    """-> dict(signal_score 0-100, tier, groups, strengths, weaknesses, coverage, explanation)."""
    groups, num, den, tot_w = {}, 0.0, 0.0, 0.0
    for g in GROUPS:
        w = float(weights.get(g, 0.0))
        tot_w += w
        val, texts = group_value(evidence_by_group.get(g, []))
        if val is None or w <= 0:
            groups[g] = {"value": None, "weight": w, "contribution": 0.0, "items": []}
            continue
        groups[g] = {"value": val, "weight": w, "contribution": 0.0, "items": texts,
                     "clusters": len({c for c, _, _ in texts})}
        num += w * val
        den += w
    mean = num / den if den > 0 else 0.0
    score = float(np.clip(50 + 50 * mean, 0, 100))
    for g, d in groups.items():
        if d["value"] is not None and den > 0:
            d["contribution"] = round(50 * d["weight"] * d["value"] / den, 2)
    strengths, weaknesses = [], []
    for g, d in groups.items():
        if d["value"] is None:
            continue
        top = sorted(d["items"], key=lambda x: -abs(x[1]))[:2]
        line = f"{GROUP_AR[g]} ({d['value']:+.2f}): " + "، ".join(t for _, _, t in top if t)
        if d["value"] >= strong:
            strengths.append(line)
        elif d["value"] <= weak:
            weaknesses.append(line)
    return {"signal_score": round(score, 1), "tier": tier(score), "groups": groups, "strengths": strengths,
            "weaknesses": weaknesses, "coverage": round(den / tot_w, 2) if tot_w else 0.0,
            "disclaimer": "Signal Score تقييم لجودة الإشارة وفق القواعد، وليس احتمال نجاح."}


# ---------------- calibration: Confidence ----------------
def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


class Calibrator:
    """Maps Signal Score bins to the observed success rate (TP1 before stop) on INDEPENDENT data.
    Refuses to fit on training data. A bin with fewer than `min_per_bin` outcomes yields no confidence."""
    def __init__(self, bins=None, meta=None):
        self.bins, self.meta = bins or [], meta or {}

    @classmethod
    def fit(cls, scores, successes, split, edges=(0, 60, 70, 80, 90, 101), min_per_bin=30, meta=None):
        if split not in ("validation", "test", "out_of_sample"):
            raise ValueError("calibration on training data is refused: use a validation/out-of-sample split")
        s, y = np.asarray(scores, float), np.asarray(successes, float)
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (s >= lo) & (s < hi)
            n, k = int(m.sum()), int(y[m].sum())
            lo_ci, hi_ci = wilson(k, n)
            bins.append({"lo": lo, "hi": hi, "n": n, "rate": (k / n if n else None), "ci": [lo_ci, hi_ci],
                         "reliable": n >= min_per_bin})
        m = dict(meta or {}, split=split, n_total=int(len(s)), min_per_bin=min_per_bin,
                 method="binned observed TP1-before-SL rate with Wilson 95% CI")
        return cls(bins, m)

    def lookup(self, score):
        for b in self.bins:
            if b["lo"] <= score < b["hi"] and b["reliable"]:
                return {"rate": b["rate"], "ci": b["ci"], "n": b["n"]}
        return None

    def describe(self, score):
        r = self.lookup(score)
        if r is None:
            return "الثقة غير معايرة (لا عينة كافية لهذه الدرجة)"
        return (f"ثقة معايرة: نسبة بلوغ الهدف الأول قبل الوقف تاريخيًا {r['rate']*100:.0f}% "
                f"(نطاق 95%: {r['ci'][0]*100:.0f}–{r['ci'][1]*100:.0f}%) على {r['n']} صفقة خارج العينة")

    def to_json(self):
        return {"bins": self.bins, "meta": self.meta}

    @classmethod
    def from_json(cls, d):
        return cls(d.get("bins"), d.get("meta"))
