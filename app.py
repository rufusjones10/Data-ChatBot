import pandas as pd
import streamlit as st
from data_functions import *
from brain import ask_brain, suggest_followups
from executor import run_plan, run_plans
from fuzzy import resolve_filters
from report import build_report

st.set_page_config(page_title="Data Chatbot", page_icon="📊", layout="wide")
st.title("📊 Data Chatbot")

STARTERS = ["Build me a dashboard", "Give me insights", "Show a correlation heatmap"]

# ---------- load data ----------
with st.sidebar:
    uploaded = st.file_uploader("Upload your own CSV", type="csv")

if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
    except UnicodeDecodeError:
        uploaded.seek(0)
        df = pd.read_csv(uploaded, encoding="latin-1")
    source = uploaded.name
else:
    df = load_data()
    source = "data.csv"

# ---------- session state ----------
for key, default in [("messages", []), ("history", []), ("report", None),
                     ("suggestions", []), ("filters", [])]:
    if key not in st.session_state:
        st.session_state[key] = default

# new file = fresh chat
if st.session_state.get("source") != source:
    st.session_state.source = source
    st.session_state.messages = []
    st.session_state.history = []
    st.session_state.report = None
    st.session_state.suggestions = []
    st.session_state.filters = []

info = get_columns_info(df)
hints = value_hints(df)


# ---------- helpers ----------
def label(f):
    return f"{f['column']} {f.get('op', '==')} {f['value']}"


def active_text():
    return "; ".join(label(f) for f in st.session_state.filters)


def clean_filters(raw):
    return [f for f in (raw or [])
            if isinstance(f, dict) and f.get("column") is not None and "value" in f]


def merge_filters(active, new):
    keep = [a for a in active
            if not any(str(a["column"]).lower() == str(n["column"]).lower()
                       and a.get("op", "==") == n.get("op", "==") for n in new)]
    return keep + new


def history_text():
    recent = st.session_state.history[-3:]
    return "\n".join(
        f"User: {h['question']}\nFilters: {h['filters']}\nPlan: {h['steps']}"
        for h in recent)


def last_chart_spec():
    for m in reversed(st.session_state.messages):
        if m.get("spec"):
            return m["spec"]
    return None


def show(msg, key):
    if msg.get("text"):
        st.markdown(msg["text"])

    if msg.get("kpis"):
        cols = st.columns(len(msg["kpis"]))
        for col, (lab, value) in zip(cols, msg["kpis"]):
            col.metric(lab, value)

    if msg.get("table") is not None:
        t = msg["table"]
        st.dataframe(t, width="stretch")
        st.download_button(
            "⬇ Download CSV",
            data=t.to_csv(index=not isinstance(t.index, pd.RangeIndex)).encode("utf-8"),
            file_name="table.csv",
            mime="text/csv",
            key=f"{key}_csv",
        )

    if msg.get("chart") is not None:
        st.plotly_chart(msg["chart"], width="stretch", key=key)
        st.download_button(
            "⬇ Download chart (HTML)",
            data=msg["chart"].to_html(include_plotlyjs="cdn").encode("utf-8"),
            file_name="chart.html",
            mime="text/html",
            key=f"{key}_html",
        )

    if msg.get("charts"):
        charts = msg["charts"]
        for j in range(0, len(charts), 2):
            cols = st.columns(2)
            for k, fig in enumerate(charts[j:j + 2]):
                cols[k].plotly_chart(fig, width="stretch", key=f"{key}_{j + k}")


# ---------- sidebar info ----------
df_view, active_labels, _ = apply_filters(df, st.session_state.filters)

with st.sidebar:
    st.header("Your data")
    if active_labels:
        st.write(f"{len(df_view)} of {len(df)} rows (filtered), {df.shape[1]} columns")
    else:
        st.write(f"{df.shape[0]} rows, {df.shape[1]} columns")
    st.write(", ".join(df.columns))
    st.caption(
        "Try: 'build me a dashboard', 'top 5 by math score', "
        "'correlation heatmap', 'give me insights', "
        "'what influences math score', 'group similar students', "
        "'who is at risk in math', 'find unusual students', "
        "'only look at females' (then 'show everyone again'), "
        "'make it horizontal' (after a chart)"
    )

# ---------- active filter banner ----------
if st.session_state.filters:
    c1, c2 = st.columns([6, 1])
    c1.info("🔎 Active filter: " + " · ".join(label(f) for f in st.session_state.filters))
    if c2.button("Clear", key="clear_filters"):
        st.session_state.filters = []
        st.rerun()

# ---------- draw old messages ----------
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        show(msg, key=f"old_{i}")

# ---------- report (sidebar) ----------
with st.sidebar:
    st.divider()
    if st.session_state.messages and st.button("📄 Build report", key="build_report"):
        st.session_state.report = build_report(st.session_state.messages, source)
    if st.session_state.report:
        st.download_button(
            "⬇ Download report",
            data=st.session_state.report.encode("utf-8"),
            file_name="report.html",
            mime="text/html",
            key="download_report",
        )

# ---------- follow-up buttons ----------
if st.session_state.messages:
    options = st.session_state.suggestions
else:
    options = STARTERS

if options:
    st.caption("💡 Try next:")
    btn_cols = st.columns(len(options))
    for i, s in enumerate(options):
        if btn_cols[i].button(s, key=f"sugg_{len(st.session_state.messages)}_{i}",
                              width="stretch"):
            st.session_state.pending = s
            st.rerun()

# ---------- handle new question (only one chat_input in the file) ----------
pending = st.session_state.pop("pending", None)
typed = st.chat_input("Ask something about your data...")
question = typed or pending

if question:
    st.session_state.messages.append({"role": "user", "text": question})
    st.session_state.suggestions = []

    try:
        with st.spinner("Thinking..."):
            result = ask_brain(question, info, history_text(), active_text(), hints)
            plans = result["steps"]
            scope = result["scope"]
            new = resolve_filters(clean_filters(result["filters"]), df)

            one_time = []
            notes = []
            if scope == "clear":
                st.session_state.filters = []
            elif scope == "sticky":
                valid = []
                for n in new:
                    _, _, pr = apply_filters(df, [n])
                    if pr:
                        notes.append(f"Ignored a filter ({', '.join(pr)}).")
                    else:
                        valid.append(n)
                st.session_state.filters = merge_filters(st.session_state.filters, valid)
            else:
                one_time = new

            all_filters = st.session_state.filters + one_time
            run_df, labels, problems = apply_filters(df, all_filters)
            notes += [f"Ignored a filter ({p})." for p in problems]

            if run_df.empty:
                replies = [{"text": "No rows match those filters. Loosen them or say "
                                    "**show everyone again**."}]
            elif scope == "clear" and not plans:
                replies = [{"text": "Filters cleared. Showing all rows."}]
            else:
                spec = last_chart_spec()
                replies = run_plans(plans, run_df, spec, question, info, hints)
                if labels and replies:
                    note = (f"🔎 *Filtered by {', '.join(labels)} "
                            f"({len(run_df)} of {len(df)} rows)*")
                    replies[0]["text"] = note + "\n\n" + (replies[0].get("text") or "")
            if notes and replies:
                replies[0]["text"] = ("\n".join(f"*{n}*" for n in notes) + "\n\n"
                                      + (replies[0].get("text") or ""))

        st.session_state.history.append(
            {"question": question, "steps": plans, "filters": all_filters})
        try:
            st.session_state.suggestions = suggest_followups(question, plans, info)
        except Exception:
            st.session_state.suggestions = []
    except Exception as e:
        err = str(e)
        if "429" in err or "RESOURCE_EXHAUSTED" in err:
            text = ("The free Gemini quota is used up for now. "
                    "Wait a minute (or until tomorrow) and try again.")
        else:
            text = f"Something went wrong: {err}"
        replies = [{"text": text}]

    if not replies:
        replies = [{"text": "I couldn't work out a plan for that. Try rephrasing."}]

    for reply in replies:
        reply["role"] = "assistant"
        st.session_state.messages.append(reply)
    st.rerun()