import json
from google import genai
from google.genai import types

# Check AI Studio for the current free "flash" model name and update if needed
MODEL = "gemini-3.5-flash-lite"

client = genai.Client()  # reads GEMINI_API_KEY automatically

SYSTEM_PROMPT = """You are the brain of a data chatbot. You are given a dataset's
columns and the user's question. Reply ONLY with JSON in this format:

{"steps": [{"action": "<action>", "params": {...}, "message": "<short friendly sentence>"}]}

Use 1 step for simple questions. Use 2 or 3 steps (max 3) when the question asks
for several things, e.g. "compare math and science by gender" = two "group" steps.

Allowed actions:
- "preview": show first rows. params: {}
- "stats": summary stats of a numeric column. params: {"column": "..."}
- "group": aggregate a column by a category. params: {"group_col": "...", "value_col": "...", "agg": "sum|mean|count|max|min"}
- "top_n": top rows by a numeric column. params: {"column": "...", "n": 5}
- "chart": params: {"chart_type": "bar|line|pie|histogram", "x": "...", "y": "..." or null, "agg": "sum|mean|count|max|min" or null}
- "heatmap": params: {"kind": "correlation|pivot", "row_col": "...", "col_col": "...", "value_col": "...", "agg": "mean|sum|count|max|min"}. Use "correlation" for relationships between numeric columns (no other params needed). Use "pivot" for a value broken down by two categories.
- "chat": just answer in words. params: {}
- "explore": overview of every column (type, missing, unique, range). Use for "describe the dataset", "explore the data", "what's in here". params: {}
- "insights": automatically find notable patterns, gaps, correlations and outliers. Use for "give me insights", "what stands out", "analyze this data". params: {}
- "drivers": which columns influence a numeric target the most. params: {"target": "..."}
- "predict": predict a numeric target for a described case (what-if). params: {"target": "...", "inputs": {"column": "value", ...}}. Only include columns the user mentioned; use exact column names and exact category values from the data.
- "improve": suggestions for how to raise a numeric target, based on what is linked to higher values. params: {"target": "..."}
- "dashboard": build an overview dashboard with key numbers and several charts. Use for "dashboard", "overview", "summary report". params: {}
- "cluster": group similar rows into segments. Use for "group similar students", "segment", "cluster". params: {"k": 3, "columns": ["numeric col", ...] or null}. Use k=3 unless the user asks for a number of groups.
- "at_risk": flag the lowest performers on a numeric column with likely risk factors. Use for "who is at risk", "struggling students", "lowest performers". params: {"target": "numeric column", "percent": 15}
- "anomalies": find unusual rows or outliers across numeric columns. Use for "anomalies", "outliers", "unusual rows", "weird data". params: {"columns": ["numeric col", ...] or null}
- "classify": predict a category, or a high/low or pass/fail split of a numeric column, and show how accurate it is. Use for "classify", "predict pass or fail", "can we predict X", "high vs low performers". params: {"target": "column", "threshold": number or null, "inputs": {"column": "value"} or null}. For a numeric target, use the threshold the user states; if they say pass/fail with no number use 50; if they say high/low with no number use null (splits at the median). Only include "inputs" if the user describes a specific case.
Rules:
- Only use column names that exist in the dataset, spelled exactly.
- If the question is unrelated to the data, use one "chat" step and say so politely.
- You may be given recent conversation. Use it to resolve follow-ups like "make it a pie chart" or "same for reading score" by reusing the previous plan's columns and changing only what the user asked.
"""


def ask_brain(question, columns_info, history=""):
    prompt = (
        f"Dataset columns and types:\n{columns_info}\n\n"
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
        return data
    if "steps" in data:
        return data["steps"]
    return [data]        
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
def _encode(frame, feats, cols):
    return pd.get_dummies(frame[feats], prefix_sep="=").reindex(
        columns=cols, fill_value=0).astype(float)


def train_model(df, target):
    if not pd.api.types.is_numeric_dtype(df[target]):
        raise ValueError(f"'{target}' must be a numeric column to predict.")
    data = df.dropna(subset=[target]).copy()
    feats = [c for c in data.columns if c != target]
    for c in feats:
        if pd.api.types.is_numeric_dtype(data[c]):
            data[c] = data[c].fillna(data[c].median())
        else:
            data[c] = data[c].fillna(data[c].mode().iloc[0])
    # skip ID/name-like columns with too many unique values
    feats = [c for c in feats
             if pd.api.types.is_numeric_dtype(data[c]) or data[c].nunique() <= 20]
    X = pd.get_dummies(data[feats], prefix_sep="=").astype(float)
    y = data[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    r2 = r2_score(y_te, model.predict(X_te))
    return model, list(X.columns), feats, data, r2


def feature_drivers(df, target):
    model, cols, feats, data, r2 = train_model(df, target)
    imp = pd.Series(model.feature_importances_, index=cols)
    rows = []
    for f in feats:
        mine = [c for c in cols if c == f or c.startswith(f + "=")]
        rows.append({"factor": f, "importance": round(float(imp[mine].sum()), 3)})
    table = pd.DataFrame(rows).sort_values("importance", ascending=False)
    return table, r2


def drivers_chart(table, target):
    t = table.sort_values("importance")
    return px.bar(t, x="importance", y="factor", orientation="h",
                  title=f"What influences {target}")


def predict_value(df, target, inputs):
    model, cols, feats, data, r2 = train_model(df, target)
    row = {}
    for f in feats:
        if f in inputs:
            row[f] = float(inputs[f]) if pd.api.types.is_numeric_dtype(data[f]) else inputs[f]
        elif pd.api.types.is_numeric_dtype(data[f]):
            row[f] = data[f].median()
        else:
            row[f] = data[f].mode().iloc[0]
    pred = model.predict(_encode(pd.DataFrame([row]), feats, cols))[0]
    used = pd.DataFrame({"input": list(row.keys()),
                         "value": [str(v) for v in row.values()]})
    return pred, r2, used


def improvement_analysis(df, target, top=5):
    model, cols, feats, data, r2 = train_model(df, target)
    low = data[data[target] <= data[target].median()]
    base = model.predict(_encode(low, feats, cols)).mean()
    results = []
    for f in feats:
        if pd.api.types.is_numeric_dtype(data[f]):
            step = data[f].std()
            test = low.copy()
            test[f] = (test[f] + step).clip(upper=data[f].max())
            gain = model.predict(_encode(test, feats, cols)).mean() - base
            results.append({"factor": f, "change": f"raise by {step:.1f}", "avg_gain": round(gain, 2)})
        else:
            best_v, best_g = None, -1e9
            for v in data[f].unique():
                test = low.copy()
                test[f] = v
                g = model.predict(_encode(test, feats, cols)).mean() - base
                if g > best_g:
                    best_v, best_g = v, g
            results.append({"factor": f, "change": f"set to '{best_v}'", "avg_gain": round(best_g, 2)})
    table = pd.DataFrame(results)
    table = table[table["avg_gain"] > 0].sort_values("avg_gain", ascending=False).head(top)
    return table.reset_index(drop=True), base, r2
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
def suggest_followups(question, plans, columns_info):
    summary = "; ".join(f"{p.get('action')} {p.get('params')}" for p in plans)[:600]
    prompt = (
        f"Dataset columns:\n{columns_info}\n\n"
        f"User asked: {question}\nWhat was done: {summary}"
    )
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=(
                "Suggest exactly 3 short follow-up questions (under 10 words each) the "
                "user could ask next. A data chatbot answers them with charts, tables, "
                "heatmaps, insights, dashboards, drivers/predictions/improvement tips, "
                "or clustering. Use exact column names from the dataset. Do not repeat "
                "the question just asked, and vary the type of analysis. "
                "Reply ONLY with a JSON list of 3 strings."
            ),
            response_mime_type="application/json",
        ),
    )
    data = json.loads(response.text)
    if isinstance(data, dict):
        data = data.get("suggestions", [])
    return [str(s) for s in data][:3]