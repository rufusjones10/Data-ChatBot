import pandas as pd
import streamlit as st
from data_functions import *
from brain import ask_brain, suggest_followups
from executor import run_plan, run_plans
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
if "messages" not in st.session_state:
    st.session_state.messages = []
if "history" not in st.session_state:
    st.session_state.history = []
if "report" not in st.session_state:
    st.session_state.report = None
if "suggestions" not in st.session_state:
    st.session_state.suggestions = []

# new file = fresh chat
if st.session_state.get("source") != source:
    st.session_state.source = source
    st.session_state.messages = []
    st.session_state.history = []
    st.session_state.report = None
    st.session_state.suggestions = []

info = get_columns_info(df)

# ---------- sidebar info ----------
with st.sidebar:
    st.header("Your data")
    st.write(f"{df.shape[0]} rows, {df.shape[1]} columns")
    st.write(", ".join(df.columns))
    st.caption(
        "Try: 'build me a dashboard', 'top 5 by math score', "
        "'correlation heatmap', 'give me insights', "
        "'what influences math score', 'group similar students', "
        "'who is at risk in math', 'find unusual students'"
    )


# ---------- helpers ----------
def show(msg, key):
    if msg.get("text"):
        st.markdown(msg["text"])

    if msg.get("kpis"):
        cols = st.columns(len(msg["kpis"]))
        for col, (label, value) in zip(cols, msg["kpis"]):
            col.metric(label, value)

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


def history_text():
    recent = st.session_state.history[-3:]
    return "\n".join(f"User: {h['question']}\nPlan: {h['steps']}" for h in recent)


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
            plans = ask_brain(question, info, history_text())
            replies = run_plans(plans, df)
        st.session_state.history.append({"question": question, "steps": plans})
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