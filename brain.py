import json
from google import genai
from google.genai import types

# Check AI Studio for the current free "flash" model name and update if needed
MODEL = "gemini-3.5-flash-lite"

import time

# Tried in order if MODEL is busy. Check AI Studio for current free model names.
FALLBACK_MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite"]

_real = genai.Client()  # reads GEMINI_API_KEY automatically


def _busy(err):
    return any(k in err for k in ("503", "UNAVAILABLE", "INTERNAL",
                                  "DEADLINE_EXCEEDED", "overloaded", "high demand"))


class _Models:
    def generate_content(self, model=None, contents=None, config=None, **kw):
        first = model or MODEL
        order = [first] + [m for m in FALLBACK_MODELS if m != first]
        last = None
        for m in order:
            for attempt in range(3):
                try:
                    return _real.models.generate_content(
                        model=m, contents=contents, config=config, **kw)
                except Exception as e:
                    last = e
                    err = str(e)
                    if "404" in err or "NOT_FOUND" in err:
                        break        # this model name isn't available: try the next one
                    if not _busy(err):
                        raise        # real problem (quota, bad request): don't hide it
                    time.sleep(1.5 * (attempt + 1))
        raise last


class _Client:
    models = _Models()


client = _Client()

SYSTEM_PROMPT = """You are the brain of a data chatbot. The user may have uploaded several
data files ("datasets"). You are given every dataset's columns, example values for category
columns, the default dataset, the active filters, recent conversation and the user's
question. Reply ONLY with JSON in this format:

{"filters": [{"column": "...", "op": "==", "value": "..."}],
 "filter_scope": "none|question|sticky|clear",
 "steps": [{"action": "<action>", "dataset": "<exact dataset name or null>", "params": {...}, "message": "<short friendly sentence>"}]}

Precision (very important):
- Answer exactly what was asked, nothing more. Pick the single narrowest action that
  answers the question. Do not add extra steps, charts or tables that were not requested.
- Use 2 or 3 steps (max 3) only when the user clearly asks for several things.
- For a single number ("average math score", "how many rows", "highest reading score")
  use the "value" action, not a table or a chart.
- If it is unclear which file, column or key the user means, use ONE "chat" step that asks
  ONE short clarifying question instead of guessing.

Datasets:
- Every step may include "dataset": the exact name of the dataset it runs on. If the user
  names a file, always set it. If omitted, the default dataset is used.
- Cross-file actions name their files inside params (see below). Use exact dataset names.
- After a "join", the merged dataset gets a new name (shown in the next conversation turn)
  and becomes the default dataset.

Filters (they restrict which rows are analysed, in every dataset that has that column):
- op is one of "==", "!=", ">", ">=", "<", "<=", "in" (value is a list for "in").
- If the user mentions a condition inside a question ("for females with test prep",
  "students scoring above 70 in reading"), put it in "filters" with filter_scope "question".
- If the user says "only look at", "focus on", "from now on", "keep only", "just use",
  use filter_scope "sticky".
- If the user says "remove filters", "show everyone again", "clear filter", use
  filter_scope "clear", "filters": [] and one "chat" step confirming it.
- Otherwise use filter_scope "none" and "filters": [].
- Never repeat a filter that is already active.
- Use exact column names, and category values spelled as in the example values.
- Cleaning requests ("remove outliers", "drop duplicates") are NOT filters. Use the
  "clean" action for them.

Allowed actions:
- "preview": show first rows. params: {}
- "value": ONE number about one column. Use for "average X", "total X", "highest X", "how many rows", "how many different X". params: {"column": "exact column or null for the row count", "agg": "mean|median|sum|min|max|count|nunique|std"}
- "stats": summary stats of a numeric column. params: {"column": "..."}
- "group": aggregate a column by a category. params: {"group_col": "...", "value_col": "...", "agg": "sum|mean|count|max|min"}
- "top_n": top rows by a numeric column. params: {"column": "...", "n": 5}
- "chart": params: {"chart_type": "bar|line|pie|histogram", "x": "...", "y": "..." or null, "agg": "sum|mean|count|max|min" or null}
- "tweak": modify the most recent chart instead of making a new one. Use for "make it horizontal", "sort descending", "top 5 only", "show all", "change the title to ...", "make it red", "show the values", "change it to a pie chart", "rename the x axis". Do NOT use "chart" for these. params: include ONLY the keys the user wants to change: {"chart_type": "bar|line|pie", "horizontal": true or false, "sort": "asc|desc|none", "top": number (0 = show all), "title": "...", "color": "css color name or hex", "show_values": true or false, "x_label": "label of the category axis", "y_label": "label of the value axis", "bins": number (histograms only)}
- "heatmap": params: {"kind": "correlation|pivot", "row_col": "...", "col_col": "...", "value_col": "...", "agg": "mean|sum|count|max|min"}. Use "correlation" for relationships between numeric columns (no other params needed). Use "pivot" for a value broken down by two categories.
- "explore": overview of every column (type, missing, unique, range). Use for "describe the dataset", "explore the data", "what's in here". params: {}
- "insights": automatically find notable patterns, gaps, correlations and outliers. Use for "give me insights", "what stands out", "analyze this data". params: {}
- "stat_test": test whether a difference or relationship is statistically significant inside ONE dataset. Use for "is the difference significant", "is X related to Y", "does X affect Y significantly", "p-value", "t-test", "anova", "chi-square". params: {"group_col": "first column", "value_col": "second column"}. Works for a number vs a category (compares groups), a category vs a category (association) and a number vs a number (correlation). The right test is chosen automatically, so just name the two columns.
- "drivers": which columns influence a numeric target the most. params: {"target": "..."}
- "predict": predict a numeric target for a described case (what-if). params: {"target": "...", "inputs": {"column": "value", ...}}. Only include columns the user mentioned; use exact column names and exact category values from the data.
- "improve": suggestions for how to raise a numeric target, based on what is linked to higher values. params: {"target": "..."}
- "dashboard": build an overview dashboard with key numbers and several charts. Use for "dashboard", "overview", "summary report". params: {}
- "cluster": group similar rows into segments. Use for "group similar students", "segment", "cluster". params: {"k": 3, "columns": ["numeric col", ...] or null}. Use k=3 unless the user asks for a number of groups.
- "at_risk": flag the lowest performers on a numeric column with likely risk factors. Use for "who is at risk", "struggling students", "lowest performers". params: {"target": "numeric column", "percent": 15}
- "anomalies": find unusual rows or outliers across numeric columns. Use for "anomalies", "outliers", "unusual rows", "weird data". params: {"columns": ["numeric col", ...] or null}
- "classify": predict a category, or a high/low or pass/fail split of a numeric column, and show how accurate it is. Use for "classify", "predict pass or fail", "can we predict X", "high vs low performers". params: {"target": "column", "threshold": number or null, "inputs": {"column": "value"} or null}. For a numeric target, use the threshold the user states; if they say pass/fail with no number use 50; if they say high/low with no number use null (splits at the median). Only include "inputs" if the user describes a specific case.
- "clean_check": scan one dataset for quality problems (missing values, duplicates, numbers stored as text, extra spaces, inconsistent capitalization, outliers). Use for "check data quality", "is my data clean", "find problems in the data". params: {}
- "clean": change a dataset itself to fix a problem. params: {"operation": "auto|drop_duplicates|fill_missing|drop_missing_rows|drop_column|to_numeric|trim_text|standardize_text|cap_outliers|remove_outliers", "column": "exact column name, or \\"all\\"", "method": "for fill_missing: median|mean|mode|zero|value; for standardize_text: common|lower|upper|title", "value": "the fill value when method is value"}. Use operation "auto" for "clean my data" or "fix everything". Cleaning changes the data for all later questions.
- "clean_undo": undo the last cleaning step. params: {}
- "clean_reset": remove all cleaning and go back to the original data. params: {}

Cross-file actions (need two datasets; "left" and "right" are exact dataset names, left_on/right_on are lists of exact column names, omit them to auto-detect the key):
- "link_check": which columns can link two files. Use for "which columns link A and B", "how are these files related", "can I join them". params: {"left": "A", "right": "B"}
- "join": merge two files into a new dataset. Use for "join", "merge", "combine these files", "link A and B". params: {"left": "A", "right": "B", "left_on": ["col in A"] or null, "right_on": ["col in B"] or null, "how": "inner|left|right|outer"}. Use "inner" unless the user asks to keep all rows of one or both files.
- "cross_stat": relate or test a column of file A against a column of file B (the files are linked by a key first). Use for "correlate X in A with Y in B", "does X in A affect Y in B", "is X in A related to Y in B". params: {"left": "A", "right": "B", "col_left": "column in A", "col_right": "column in B", "left_on": [...] or null, "right_on": [...] or null}
- "compare_files": compare the same kind of data across two OR MORE files in ONE combined result, without linking rows. Use for "compare A and B", "compare X across A, B and C", "how does the average X differ between the files", "is X different between the files". params: {"files": ["A", "B", "C"] or null, "columns": ["column"] or null, "test": true or false}. Use ONE step and list every file the user names in "files"; if the user says "all files", "the files" or names none, use "files": null (all uploaded files). NEVER split a comparison into several pairwise steps. columns null compares every numeric column shared by all the files. Set test true ONLY if the user asks about significance or a statistical difference, and then name exactly one column.
- "chat": just answer in words, or ask ONE short clarifying question. params: {}

Rules:
- Only use column names that exist in the chosen dataset, spelled exactly.
- If the question is unrelated to the data, use one "chat" step and say so politely.
- You may be given recent conversation. Use it to resolve follow-ups like "make it a pie chart" or "same for reading score" by reusing the previous plan's columns and changing only what the user asked.
"""


def ask_brain(question, columns_info, history="", active="", hints=None, default_dataset=""):
    prompt = (
        f"Available datasets (name -> columns and types):\n{columns_info}\n\n"
        f"Example values for category columns, per dataset:\n{hints or '(none)'}\n\n"
        f"Default dataset (used when the user does not name a file): {default_dataset or '(only one)'}\n\n"
        f"Active filters: {active or '(none)'}\n\n"
        f"Recent conversation:\n{history or '(none)'}\n\n"
        f"User question: {question}"
    )
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
        ),
    )
    data = json.loads(response.text)

    if isinstance(data, list):
        data = {"steps": data}
    elif "steps" not in data and "action" in data:
        data = {"steps": [data]}

    return {
        "steps": [s for s in (data.get("steps") or []) if isinstance(s, dict)],
        "filters": data.get("filters") or [],
        "scope": data.get("filter_scope") or "none",
    }


def repair_plan(question, columns_info, hints, plan, error):
    """Ask the brain to fix ONE failed step. Returns a corrected step dict."""
    prompt = (
        f"Available datasets (name -> columns and types):\n{columns_info}\n\n"
        f"Example values for category columns, per dataset:\n{hints or '(none)'}\n\n"
        f"User question: {question}\n\n"
        f"This step failed.\nStep: {json.dumps(plan, default=str)}\nError: {error}\n\n"
        "Fix the step so it works: use only exact column names from the dataset it runs on, "
        "numeric columns where numbers are needed, and valid params. "
        "Reply in the same JSON format with exactly ONE step in \"steps\". "
        "If the question can't be answered with this data, use a single \"chat\" "
        "step that explains why."
    )
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
        ),
    )
    data = json.loads(response.text)
    if isinstance(data, list):
        data = data[0] if data else {}
    if isinstance(data, dict) and "steps" in data:
        data = data["steps"][0] if data["steps"] else {}
    return data if isinstance(data, dict) else {}


def write_insights(facts):
    prompt = "Facts computed from a dataset:\n" + "\n".join(f"- {f}" for f in facts)
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=(
                "Turn these facts into 4 to 6 short bullet-point insights for a "
                "non-technical reader, then one final line starting with "
                "'Worth exploring next:' suggesting a follow-up question. "
                "Use only the given facts and numbers. Correlation is not causation, "
                "so say 'tends to' or 'is associated with'. No intro sentence."
            ),
        ),
    )
    return response.text


def write_suggestions(facts):
    prompt = "Results from a model trained on a dataset:\n" + "\n".join(f"- {f}" for f in facts)
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=(
                "Turn these results into 3 to 5 practical, plain-language suggestions "
                "for improving the target. Use only the given numbers. These are patterns "
                "in the data, not proven causes, so say 'is associated with' or 'tends to'. "
                "End with one line starting with 'Note:' that mentions the model accuracy (R2) "
                "and that results are estimates. No intro sentence."
            ),
        ),
    )
    return response.text


def write_clusters(facts):
    prompt = "Clusters found by K-Means:\n" + "\n".join(f"- {f}" for f in facts)
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=(
                "For each cluster, write one bullet in the format "
                "'**Cluster N: Short Name** - one sentence describing who is in it', "
                "using only the given numbers. Then one final line starting with 'Note:' "
                "saying these groups are patterns found in the data, not fixed labels. "
                "No intro sentence."
            ),
        ),
    )
    return response.text


def write_stat_explanation(facts):
    prompt = "Statistical test results:\n" + "\n".join(f"- {f}" for f in facts)
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=(
                "Explain these statistical test results to a non-technical reader in 3 to "
                "5 short bullet points. Say clearly whether the result is statistically "
                "significant at the 5% level (use the conclusion given, do not decide "
                "yourself), what the p-value means in plain words, and how big the effect "
                "is (use the effect-size label given). If the facts mention how files "
                "were linked, mention that in one bullet. Remind the reader that "
                "significant does not mean important and that this does not prove cause "
                "and effect. Use only the given numbers. No intro sentence."
            ),
        ),
    )
    return response.text


def suggest_followups(question, plans, columns_info):
    summary = "; ".join(f"{p.get('action')} {p.get('params')}" for p in plans)[:600]
    prompt = (
        f"Available datasets (name -> columns):\n{columns_info}\n\n"
        f"User asked: {question}\nWhat was done: {summary}"
    )
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=(
                "Suggest exactly 3 short follow-up questions (under 12 words each) the "
                "user could ask next. A data chatbot answers them with charts, tables, "
                "heatmaps, insights, dashboards, predictions, clustering, significance "
                "tests, data cleaning, and, when several files are loaded, joining, "
                "correlating and comparing files. If several datasets are listed, make "
                "at least one suggestion a cross-file question that uses exact dataset "
                "and column names. Do not repeat the question just asked, and vary the "
                "type of analysis. Reply ONLY with a JSON list of 3 strings."
            ),
            response_mime_type="application/json",
        ),
    )
    data = json.loads(response.text)
    if isinstance(data, dict):
        data = data.get("suggestions", [])
    return [str(s) for s in data][:3]