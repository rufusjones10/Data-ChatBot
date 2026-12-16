import pandas as pd
import streamlit as st
from data_functions import *
from brain import ask_brain
from executor import run_plan, run_plans

st.set_page_config(page_title="Data Chatbot", page_icon="📊")
st.title("📊 Data Chatbot")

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

# new file = fresh chat
if st.session_state.get("source") != source:
    st.session_state.source = source
    st.session_state.messages = []
    st.session_state.history = []

info = get_columns_info(df)

with st.sidebar:
    st.header("Your data")
    st.write(f"{df.shape[0]} rows, {df.shape[1]} columns")
    st.write(", ".join(df.columns))
    st.caption("Try: 'top 5 by math score', 'histogram of math score', 'pie chart of <category column>'")


# ---------- helpers ----------
def show(msg, key):
    if msg.get("text"):
        st.markdown(msg["text"])
    if msg.get("kpis"):
        cols = st.columns(len(msg["kpis"]))
        for col, (label, value) in zip(cols, msg["kpis"]):
            col.metric(label, value)
    if msg.get("table") is not None:
        st.dataframe(msg["table"], width="stretch")
    if msg.get("chart") is not None:
        st.plotly_chart(msg["chart"], width="stretch", key=key)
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

# ---------- handle new question (only one chat_input in the file) ----------
if question := st.chat_input("Ask something about your data..."):
    st.session_state.messages.append({"role": "user", "text": question})

    try:
        with st.spinner("Thinking..."):
            plans = ask_brain(question, info, history_text())
            replies = run_plans(plans, df)
        st.session_state.history.append({"question": question, "steps": plans})
    except Exception as e:
        replies = [{"text": f"Something went wrong: {e}"}]

    if not replies:
        replies = [{"text": "I couldn't work out a plan for that. Try rephrasing."}]

    for reply in replies:
        reply["role"] = "assistant"
        st.session_state.messages.append(reply)
    st.rerun()