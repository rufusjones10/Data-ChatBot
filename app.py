import hmac
import os

import pandas as pd
import streamlit as st
from data_functions import *
from cleaning import ALL_COLUMNS, apply_op, apply_ops, auto_clean, scan_issues
from brain import ask_brain, suggest_followups
from executor import run_plans
from fuzzy import resolve_column, resolve_value
from loaders import ACCEPTED, load_file
from multi import MULTI_ACTIONS, pick_dataset, run_multi
from report import build_report
import storage

st.set_page_config(page_title="Data Chatbot", page_icon="📊", layout="wide")
st.title("📊 Data Chatbot")


# ---------- optional password gate (set APP_PASSWORD in secrets to turn it on) ----------
def password_gate():
    pw = None
    try:
        pw = st.secrets.get("APP_PASSWORD")
    except Exception:
        pw = None
    pw = pw or os.environ.get("APP_PASSWORD")
    if not pw or st.session_state.get("authed"):
        return
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(str(entered), str(pw)):
            st.session_state.authed = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()


password_gate()

STARTERS = ["Build me a dashboard", "Give me insights", "Check data quality"]
MULTI_STARTERS = ["Which columns link my files?", "Compare my files",
                  "Join my files"]
CLEAN_ACTIONS = {"clean_check", "clean", "clean_undo", "clean_reset"}

# ---------- session state ----------
for key, default in [("messages", []), ("history", []), ("report", None),
                     ("suggestions", []), ("filters", []), ("clean_ops", {}),
                     ("derived", {}), ("active_ds", None), ("selected_tables", []),
                     ("saved_names", {}), ("db_version", 0)]:
    if key not in st.session_state:
        st.session_state[key] = default


# ---------- database + cached loaders ----------
@st.cache_resource(show_spinner=False)
def get_engine():
    return storage.make_engine()


@st.cache_data(ttl=60, show_spinner=False)
def cached_tables(version):
    return storage.table_info(get_engine())


@st.cache_data(ttl=600, max_entries=30, show_spinner="Loading table...")
def cached_table(table, version):
    return storage.load_table(get_engine(), table)


@st.cache_data(show_spinner="Reading file...", max_entries=20)
def parse_file(filename, data):
    return load_file(filename, data)


try:
    engine, db_error = get_engine(), None
except Exception as e:
    engine = None
    db_error = str(e).replace(storage.db_url(), "[hidden]")[:300]

can_write = engine is not None and storage.is_writable(engine)
tables, names_t = [], []
flash = st.session_state.pop("flash", None)

# ---------- sidebar: database (primary) ----------
with st.sidebar:
    st.header("🗄️ Database")
    if flash:
        st.success(flash)
    if engine is None:
        st.error("Couldn't connect to the database.")
        st.caption(db_error or "")
        st.caption("You can still analyze uploaded files below.")
    else:
        st.caption(f"Connected: {storage.describe(engine)}")
        if storage.is_sqlite(engine):
            st.caption("⚠️ Local SQLite file. On Streamlit Cloud it resets when the app "
                       "restarts. Set DATABASE_URL in Secrets for a permanent database.")
        if not can_write:
            st.caption("Read-only connection: saving is disabled.")
        try:
            tables = cached_tables(st.session_state.db_version)
        except Exception as e:
            st.error(f"Couldn't list tables: {str(e)[:200]}")
        names_t = [t["table"] for t in tables]

        add = st.session_state.pop("add_tables", [])
        picked = [t for t in list(st.session_state.selected_tables) + list(add) if t in names_t]
        st.session_state.selected_tables = list(dict.fromkeys(picked))
        label_of = {t["table"]: f'{t["table"]} ({t["rows"]:,} rows × {t["columns"]})'
                    for t in tables}
        st.multiselect("Tables to analyze", names_t, key="selected_tables",
                       format_func=lambda t: label_of.get(t, t),
                       placeholder="Choose one or more tables")
        if not names_t:
            st.caption("No tables yet. Upload files below and save them, "
                       "or load the sample data.")
        if st.button("🔄 Refresh table list", key="refresh_tables"):
            st.session_state.db_version += 1
            st.rerun()

# ---------- sidebar: upload (secondary) ----------
uploaded_dfs, upload_src = {}, {}


def ukey(n):
    return f"{upload_src[n]}::{n}::{len(uploaded_dfs[n])}"


with st.sidebar:
    with st.expander("⬆️ Upload files (optional)",
                     expanded=(engine is None or not names_t)):
        uploads = st.file_uploader(
            "CSV, Excel, JSON, PDF, Word, HTML, XML, Parquet or SQLite files",
            type=ACCEPTED, accept_multiple_files=True, key="uploader")
        for f in uploads or []:
            try:
                frames, notes = parse_file(f.name, f.getvalue())
            except Exception as e:
                st.error(f"{f.name}: {e}")
                continue
            for note in notes:
                st.warning(f"{f.name}: {note}")
            for n, d in frames.items():
                name, i = n, 2
                while name in uploaded_dfs:
                    name = f"{n} ({i})"
                    i += 1
                uploaded_dfs[name] = d
                upload_src[name] = f.name

        for n, d in uploaded_dfs.items():
            done = " ✅ saved" if ukey(n) in st.session_state.saved_names else ""
            st.caption(f"{n}: {len(d):,} rows × {d.shape[1]} columns{done}")

        pending_save = [n for n in uploaded_dfs
                        if ukey(n) not in st.session_state.saved_names]
        if pending_save and can_write:
            overwrite = st.checkbox("Replace tables with the same name "
                                    "(only ones created here)", key="overwrite_tables")
            if st.button("💾 Save to the database", key="save_uploads"):
                added, errors = [], []
                for n in pending_save:
                    try:
                        t = storage.save_df(engine, uploaded_dfs[n], n,
                                            source=upload_src[n], overwrite=overwrite)
                        st.session_state.saved_names[ukey(n)] = t
                        added.append(t)
                    except Exception as e:
                        errors.append(f"{n}: {str(e)[:150]}")
                if added:
                    st.session_state.db_version += 1
                    st.session_state.add_tables = added
                    msg = f"Saved {len(added)} table(s) to the database."
                    if errors:
                        msg += " Failed: " + "; ".join(errors)
                    st.session_state.flash = msg
                    st.rerun()
                else:
                    st.error("Couldn't save: " + "; ".join(errors))

# ---------- assemble the datasets: database tables first, then temporary uploads ----------
raw_dfs = {}
for t in st.session_state.selected_tables:
    try:
        df_t, total = cached_table(t, st.session_state.db_version)
    except Exception as e:
        st.sidebar.error(f"Couldn't load {t}: {str(e)[:150]}")
        continue
    raw_dfs[t] = df_t
    if total > len(df_t):
        st.sidebar.warning(f"{t}: using the first {len(df_t):,} of {total:,} rows.")

for n, d in uploaded_dfs.items():
    if ukey(n) in st.session_state.saved_names:
        continue
    name, i = n, 2
    while name in raw_dfs:
        name = f"{n} ({i})"
        i += 1
    raw_dfs[name] = d

if not raw_dfs:
    st.info("👈 Pick one or more tables from the **Database** in the sidebar, or open "
            "**Upload files**. Any file with a table works: CSV, Excel, JSON, PDF, Word, "
            "HTML, XML, Parquet or SQLite.")
    if can_write and st.button("Load the sample dataset into the database"):
        try:
            t = storage.save_df(engine, load_data(), "students_performance",
                                source="sample data", overwrite=True)
            st.session_state.db_version += 1
            st.session_state.add_tables = [t]
        except Exception as e:
            st.error(f"Couldn't load the sample data: {e}")
        else:
            st.rerun()
    st.stop()

for n in list(st.session_state.clean_ops):
    if n not in raw_dfs and n not in st.session_state.derived:
        del st.session_state.clean_ops[n]


def current_datasets():
    """Selected tables + uploads + merged datasets, with cleaning steps replayed."""
    base = {**raw_dfs, **st.session_state.derived}
    return {n: apply_ops(d, st.session_state.clean_ops.get(n, []))
            for n, d in base.items()}


def schemas(ds):
    return ({n: get_columns_info(d) for n, d in ds.items()},
            {n: value_hints(d) for n, d in ds.items()})


datasets = current_datasets()
names = list(datasets)

with st.sidebar:
    if len(names) > 1:
        cur = st.session_state.active_ds
        if cur not in names:
            cur = names[0]
        active_name = st.selectbox("Active dataset", names, index=names.index(cur))
    else:
        active_name = names[0]
    st.session_state.active_ds = active_name

info, hints = schemas(datasets)
source_label = ", ".join(raw_dfs)


# ---------- helpers ----------
def label(f):
    return f"{f['column']} {f.get('op', '==')} {f['value']}"


def active_text():
    return "; ".join(label(f) for f in st.session_state.filters)


def clean_filters(raw):
    return [f for f in (raw or [])
            if isinstance(f, dict) and f.get("column") is not None and "value" in f]


def resolve_filters_multi(filters, ds):
    out = []
    for f in filters:
        f = dict(f)
        for d in ds.values():
            col = resolve_column(f.get("column"), list(d.columns))
            if col is not None:
                f["column"] = col
                f["value"] = resolve_value(d, col, f.get("value"))
                break
        out.append(f)
    return out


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


def handle_clean(plan, ds_name, cdf, multi):
    """Handles one data-cleaning step on one dataset and returns a reply."""
    action = plan.get("action")
    p = plan.get("params") or {}
    ops = st.session_state.clean_ops.setdefault(ds_name, [])
    tag = f" in **{ds_name}**" if multi else ""

    if action == "clean_check":
        table = scan_issues(cdf)
        if table.empty:
            return {"text": f"✅ No obvious data-quality problems found{tag}."}
        return {"text": (
            f"Found **{len(table)}** possible issue(s){tag}. Say **clean my data** to fix "
            "the safe ones automatically (spaces, spellings, text numbers, duplicates, "
            "missing values), or ask for a specific fix. Outliers are only flagged: "
            "check them before removing, since they can be real."),
            "table": table}

    if action == "clean_undo":
        if not ops:
            return {"text": f"There's nothing to undo{tag}."}
        last = ops.pop()
        return {"text": f"↩️ Undid{tag}: {last.get('desc', last.get('operation'))}"}

    if action == "clean_reset":
        if not ops:
            return {"text": f"The data is already in its original state{tag}."}
        count = len(ops)
        ops.clear()
        return {"text": f"↩️ Removed all {count} cleaning step(s){tag}. Back to the original data."}

    name = p.get("operation")
    if name == "auto":
        new_ops, _ = auto_clean(cdf)
        if not new_ops:
            return {"text": f"Nothing safe to fix automatically{tag}. "
                            "Say **check data quality** to see what's left."}
        ops.extend(new_ops)
        lines = "\n".join(f"- {o['desc']}" for o in new_ops)
        return {"text": (f"✅ Applied {len(new_ops)} safe fix(es){tag}:\n\n{lines}\n\n"
                         "Say **undo** to revert the last one, or **reset cleaning** "
                         "to go back to the original data.")}

    col = p.get("column")
    if isinstance(col, str) and col.strip().lower() not in ALL_COLUMNS:
        col = resolve_column(col, list(cdf.columns)) or col
    op = {"operation": name, "column": col,
          "method": p.get("method"), "value": p.get("value")}
    try:
        _, desc, changed = apply_op(cdf, op)
    except Exception as e:
        return {"text": f"Couldn't apply that fix: {e}"}
    if not changed:
        return {"text": desc}
    op["desc"] = desc
    ops.append(op)
    return {"text": f"✅ {desc}{tag}\n\nSay **undo** to revert it."}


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
with st.sidebar:
    st.header("Your data")
    for n, d in datasets.items():
        fs = [f for f in st.session_state.filters if f["column"] in d.columns]
        fdf, flabels, _ = apply_filters(d, fs)
        rows = (f"{len(fdf):,} of {len(d):,} rows (filtered)" if flabels
                else f"{len(d):,} rows")
        st.markdown(f"**{n}** · {rows}, {d.shape[1]} columns")
        st.caption(", ".join(map(str, d.columns)))

    logged = {n: o for n, o in st.session_state.clean_ops.items()
              if o and n in datasets}
    if logged:
        total_ops = sum(len(o) for o in logged.values())
        with st.expander(f"🧹 Cleaning log ({total_ops})"):
            for n, o in logged.items():
                st.write(f"**{n}**")
                for step in o:
                    st.write("• " + step.get("desc", str(step.get("operation"))))
            if st.button("Reset cleaning", key="reset_cleaning"):
                st.session_state.clean_ops = {}
                st.rerun()
        for n in logged:
            st.download_button(
                f"⬇ Download cleaned {n}",
                data=datasets[n].to_csv(index=False).encode("utf-8"),
                file_name=f"cleaned_{n}.csv", mime="text/csv",
                key=f"dl_clean_{n}")

    for n in st.session_state.derived:
        if n in datasets:
            st.download_button(
                f"⬇ Download {n}",
                data=datasets[n].to_csv(index=False).encode("utf-8"),
                file_name=f"{n}.csv", mime="text/csv",
                key=f"dl_merged_{n}")

    if can_write:
        to_save = {}
        for n in datasets:
            if n in st.session_state.derived:
                to_save[n] = n
            elif st.session_state.clean_ops.get(n):
                to_save[n] = f"{n}_cleaned"
        if to_save:
            with st.expander("💾 Save results to the database"):
                for n, tname in to_save.items():
                    if st.button(f"Save {n} as {tname}", key=f"save_res_{n}"):
                        ok = False
                        try:
                            t = storage.save_df(engine, datasets[n], tname,
                                                source="chatbot result")
                            st.session_state.db_version += 1
                            st.session_state.flash = (
                                f"Saved as table {t}. Pick it in the table list to "
                                "load it later.")
                            ok = True
                        except Exception as e:
                            st.error(f"Couldn't save: {str(e)[:150]}")
                        if ok:
                            st.rerun()

        mine = [t["table"] for t in tables if t.get("mine")]
        if mine:
            with st.expander("🗑 Delete tables created here"):
                victim = st.selectbox("Table", mine, key="victim")
                sure = st.checkbox("I understand this can't be undone", key="sure_delete")
                if st.button("Delete table", key="delete_table") and sure:
                    ok = False
                    try:
                        storage.delete_table(engine, victim)
                        st.session_state.db_version += 1
                        st.session_state.flash = f"Deleted table {victim}."
                        ok = True
                    except Exception as e:
                        st.error(f"Couldn't delete: {str(e)[:150]}")
                    if ok:
                        st.rerun()

    st.caption(
        "Try: 'average math score', 'top 5 by math score', 'build me a dashboard', "
        "'is the gender gap in math significant', 'only look at females' "
        "(then 'show everyone again'), 'check data quality' then 'clean my data'. "
        "With several tables or files: 'which columns link A and B', 'join A and B', "
        "'correlate math score in A with reading score in B', 'compare A, B and C'."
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

# ---------- report and clear chat (sidebar) ----------
with st.sidebar:
    st.divider()
    if st.session_state.messages and st.button("📄 Build report", key="build_report"):
        st.session_state.report = build_report(st.session_state.messages, source_label)
    if st.session_state.report:
        st.download_button(
            "⬇ Download report",
            data=st.session_state.report.encode("utf-8"),
            file_name="report.html",
            mime="text/html",
            key="download_report",
        )
    if st.session_state.messages and st.button("🗑 Clear chat", key="clear_chat"):
        st.session_state.messages = []
        st.session_state.history = []
        st.session_state.suggestions = []
        st.session_state.report = None
        st.rerun()

# ---------- follow-up buttons ----------
if st.session_state.messages:
    options = st.session_state.suggestions
else:
    options = MULTI_STARTERS if len(datasets) > 1 else STARTERS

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
            datasets = current_datasets()
            info, hints = schemas(datasets)
            result = ask_brain(question, info, history_text(), active_text(),
                               hints, active_name)
            plans = result["steps"]
            scope = result["scope"]
            new = resolve_filters_multi(clean_filters(result["filters"]), datasets)

            one_time, notes = [], []
            if scope == "clear":
                st.session_state.filters = []
            elif scope == "sticky":
                valid = []
                for n in new:
                    owner = next((d for d in datasets.values()
                                  if n["column"] in d.columns), None)
                    if owner is None:
                        notes.append(f"Ignored a filter (unknown column '{n['column']}').")
                        continue
                    _, _, pr = apply_filters(owner, [n])
                    if pr:
                        notes.append(f"Ignored a filter ({', '.join(pr)}).")
                    else:
                        valid.append(n)
                st.session_state.filters = merge_filters(st.session_state.filters, valid)
            else:
                one_time = new

            all_filters = st.session_state.filters + one_time
            multi = len(datasets) > 1
            replies = []

            if scope == "clear" and not plans:
                replies = [{"text": "Filters cleared. Showing all rows."}]
            else:
                spec = last_chart_spec()
                noted = False
                for step in plans[:3]:
                    action = step.get("action")
                    try:
                        if action in CLEAN_ACTIONS:
                            ds_name = pick_dataset(step.get("dataset"), datasets, active_name)
                            replies.append(handle_clean(step, ds_name, datasets[ds_name], multi))

                        elif action in MULTI_ACTIONS:
                            r = run_multi(step, datasets)
                            nd = r.pop("new_dataset", None)
                            if nd:
                                st.session_state.derived[nd[0]] = nd[1]
                                st.session_state.active_ds = nd[0]
                                active_name = nd[0]
                            replies.append(r)

                        else:
                            ds_name = pick_dataset(step.get("dataset"), datasets, active_name)
                            ds = datasets[ds_name]
                            fs = [f for f in all_filters if f["column"] in ds.columns]
                            run_df, labels, _ = apply_filters(ds, fs)
                            if run_df.empty:
                                replies.append({"text": f"No rows match those filters in **{ds_name}**. "
                                                        "Loosen them or say **show everyone again**."})
                                continue
                            rs = run_plans([step], run_df, spec, question, info, hints)
                            for r in rs:
                                if r.get("spec"):
                                    spec = r["spec"]
                            head = []
                            if multi:
                                head.append(f"📁 *{ds_name}*")
                            if labels and not noted:
                                head.append(f"🔎 *Filtered by {', '.join(labels)} "
                                            f"({len(run_df):,} of {len(ds):,} rows)*")
                                noted = True
                            if head and rs:
                                rs[0]["text"] = ("\n\n".join(head) + "\n\n"
                                                 + (rs[0].get("text") or ""))
                            replies.extend(rs)
                    except ValueError as e:
                        replies.append({"text": f"⚠️ {e}"})
                        continue

                    datasets = current_datasets()
                    info, hints = schemas(datasets)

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
        elif "503" in err or "UNAVAILABLE" in err:
            text = ("Gemini is very busy right now. "
                    "Please ask the same question again in a few seconds.")
        else:
            text = f"Something went wrong: {err}"
        replies = [{"text": text}]

    if not replies:
        replies = [{"text": "I couldn't work out a plan for that. Try rephrasing."}]

    for reply in replies:
        reply["role"] = "assistant"
        st.session_state.messages.append(reply)
    st.rerun()