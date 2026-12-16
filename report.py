import html
import re


def _fmt(text):
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return t.replace("\n", "<br>")


def build_report(messages, source="data.csv"):
    parts = [
        "<html><head><meta charset='utf-8'><title>Data Chatbot Report</title>"
        "<style>body{font-family:sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem}"
        "table{border-collapse:collapse;font-size:14px}"
        "th,td{border:1px solid #ccc;padding:4px 8px}"
        ".kpi{display:inline-block;border:1px solid #ccc;border-radius:8px;"
        "padding:8px 16px;margin:4px}"
        "h3{margin-top:2rem;border-top:1px solid #eee;padding-top:1rem}</style></head><body>",
        f"<h1>Data Chatbot Report</h1><p>Dataset: {html.escape(source)}</p>",
    ]
    first_chart = True

    def chart_html(fig):
        nonlocal first_chart
        out = fig.to_html(full_html=False,
                          include_plotlyjs="cdn" if first_chart else False)
        first_chart = False
        return out

    for m in messages:
        if m["role"] == "user":
            parts.append(f"<h3>Q: {html.escape(m['text'])}</h3>")
            continue
        if m.get("text"):
            parts.append(f"<p>{_fmt(m['text'])}</p>")
        if m.get("kpis"):
            parts.append("".join(
                f"<div class='kpi'><small>{html.escape(str(k))}</small><br>"
                f"<b>{html.escape(str(v))}</b></div>" for k, v in m["kpis"]))
        if m.get("table") is not None:
            parts.append(m["table"].to_html())
        if m.get("chart") is not None:
            parts.append(chart_html(m["chart"]))
        for fig in m.get("charts") or []:
            parts.append(chart_html(fig))

    parts.append("</body></html>")
    return "\n".join(parts)