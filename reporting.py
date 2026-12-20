"""Status/dashboard + report writers. Static files only (status.json, dashboard.html, markdown reports)."""
import html, json, os, time
import pandas as pd
from .metrics import compute_metrics, breakdown

DISC = "Signal Score ليس احتمال نجاح. النتائج المحاكاة بعد الرسوم والانزلاق لا تضمن أداءً مستقبليًا."


def write_status(data_dir, cfg, mode, stats, universe_n, scanned_n, issued, tracker):
    closed, active = tracker.closed(), tracker.active()
    df = pd.DataFrame(closed) if closed else pd.DataFrame()
    if len(df):
        df["fees_usd"] = 0.0
    st = {"updated_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "mode": mode, "gating": cfg["gating"],
          "universe": universe_n, "scanned": scanned_n, "issued": issued, "rejections": stats,
          "active": [{"id": k, "symbol": v["symbol"], "status": v["status"], "strategy": v.get("strategy"), "score": v.get("score")} for k, v in active.items()],
          "closed_total": len(closed), "live_metrics": compute_metrics(df, cfg["capital_usd"]) if len(df) else None,
          "by_strategy": breakdown(df, "strategy", capital=cfg["capital_usd"]) if len(df) else {},
          "by_regime": breakdown(df, "market_regime", capital=cfg["capital_usd"]) if len(df) else {}, "disclaimer": DISC}
    with open(os.path.join(data_dir, "status.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(data_dir, "dashboard.html"), "w", encoding="utf-8") as f:
        f.write(dashboard_html(st))
    return st


def _tbl(rows, head):
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def dashboard_html(st):
    m = st.get("live_metrics") or {}
    rej = _tbl(sorted(st["rejections"].items(), key=lambda kv: -kv[1]), ["سبب الرفض", "العدد"])
    act = _tbl([(a["symbol"], a["status"], a["strategy"], a["score"]) for a in st["active"]], ["العملة", "الحالة", "الاستراتيجية", "Score"])
    bs = _tbl([(k, v.get("trades"), v.get("profit_factor"), v.get("expectancy_r"), v.get("sample_warning") or "") for k, v in st["by_strategy"].items()],
              ["الاستراتيجية", "صفقات", "PF", "Expectancy R", "تحذير"])
    return f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V7 Dashboard</title>
<style>body{{font-family:system-ui;margin:16px;direction:rtl}}table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #8884;padding:4px 8px}}</style>
<h1>لوحة V7 — {html.escape(st['updated_utc'])} UTC</h1><p>الوضع: {st['mode']} | البوابات: {st['gating']} | عملات: {st['universe']} | فُحصت: {st['scanned']} | صدرت: {st['issued']}</p>
<h2>رفض</h2>{rej}<h2>توصيات نشطة</h2>{act}<h2>أداء live المغلق</h2><p>صفقات: {m.get('trades', 0)} | PF: {m.get('profit_factor')} | Expectancy: {m.get('expectancy_r')} | {html.escape(str(m.get('sample_warning') or ''))}</p>
<h2>حسب الاستراتيجية</h2>{bs}<p><small>{DISC}</small></p>"""


def fmt(x, nd=2):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def metrics_row(name, m):
    return (f"| {name} | {m.get('signals', 0)} | {m.get('trades', 0)} | {fmt(m.get('win_rate_pct'), 1)} | {fmt(m.get('profit_factor'))} | "
            f"{fmt(m.get('net_pnl_usd'))} | {fmt(m.get('max_drawdown_pct'))} | {fmt(m.get('expectancy_r'), 3)} | "
            f"{m.get('unfilled', 0)}/{m.get('cancelled', 0)} | {'نعم' if m.get('reliable') else 'لا (<30)'} |")


HEAD = ("| الإعداد | إشارات | صفقات مُفعّلة | Win% | PF | صافي $ | Max DD % | Expectancy R | غير مفعّلة/ملغاة | موثوق إحصائيًا |\n"
        "|---|---|---|---|---|---|---|---|---|---|")


def comparison_markdown(title, rows, data_label):
    """rows: {name: metrics}. data_label states WHAT data this is (e.g. 'SYNTHETIC — pipeline proof only')."""
    return f"### {title}\n**البيانات:** {data_label}\n\n{HEAD}\n" + "\n".join(metrics_row(n, m) for n, m in rows.items()) + f"\n\n> {DISC}\n"


def filter_attribution_markdown(attr):
    lines = ["| الفلتر (سبب الرفض الافتراضي) | إشارات متأثرة | صفقات محذوفة | Expectancy المحذوفة R | PF المحذوفة | Win% | الحكم |", "|---|---|---|---|---|---|---|"]
    for k, v in sorted(attr.items(), key=lambda kv: -kv[1]["signals_affected"]):
        lines.append(f"| {k} | {v['signals_affected']} | {v['removed_trades']} | {fmt(v['removed_expectancy_r'], 3)} | {fmt(v['removed_pf'])} | "
                     f"{fmt(v['removed_win_rate_pct'], 1)} | {v['verdict']} |")
    return "\n".join(lines)
