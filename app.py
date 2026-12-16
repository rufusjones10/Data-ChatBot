import pandas as pd
import streamlit as st
from data_functions import *
from brain import ask_brain
from executor import run_plan

st.set_page_config(page_title="Data Chatbot", page_icon="📊")
st.title("📊 Data Chatbot")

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

# new file = fresh chat
if st.session_state.get("source") != source:
    st.session_state.source = source
    st.session_state.messages = []
info = get_columns_info(df)
with st.sidebar:
    st.header("Your data")
    st.write(f"{df.shape[0]} rows, {df.shape[1]} columns")
    st.write(", ".join(df.columns))
    st.caption("Try: 'top 5 by math score', 'histogram of math score', 'pie chart of <category column>'")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show(msg, key):
    if msg.get("text"):
        st.markdown(msg["text"])
    if msg.get("table") is not None:
        st.dataframe(msg["table"], use_container_width=True)
    if msg.get("chart") is not None:
        st.plotly_chart(msg["chart"], use_container_width=True, key=key)


for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        show(msg, key=f"old_{i}")

if question := st.chat_input("Ask something about your data..."):
    st.session_state.messages.append({"role": "user", "text": question})

    try:
        with st.spinner("Thinking..."):
            plan = ask_brain(question, info)
            reply = run_plan(plan, df)
    except Exception as e:
        reply = {"text": f"Something went wrong: {e}"}

    reply["role"] = "assistant"
    st.session_state.messages.append(reply)
    st.rerun()