import numpy as np
import pandas as pd
import plotly.express as px
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, IsolationForest
from sklearn.metrics import r2_score, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------- basics ----------
def load_data(path="StudentsPerformance.csv"):
    return pd.read_csv(path)


def get_columns_info(df):
    return {col: str(dtype) for col, dtype in df.dtypes.items()}


def filter_data(df, column, value):
    return df[df[column] == value]


def get_stats(df, column):
    return df[column].describe()


def group_stat(df, group_col, value_col, agg="sum"):
    result = df.groupby(group_col)[value_col].agg(agg).reset_index()
    return result.sort_values(value_col, ascending=False)


def top_n(df, column, n=5):
    return df.nlargest(n, column)


# ---------- charts ----------
def bar_chart(df, x, y, title=None):
    return px.bar(df, x=x, y=y, title=title)


def line_chart(df, x, y, title=None):
    return px.line(df, x=x, y=y, title=title)


def pie_chart(df, names, values, title=None):
    return px.pie(df, names=names, values=values, title=title)


def histogram(df, column, title=None):
    return px.histogram(df, x=column, title=title)


def heatmap_corr(df, title="Correlation heatmap"):
    corr = df.select_dtypes("number").corr().round(2)
    return px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                     zmin=-1, zmax=1, title=title)


def heatmap_pivot(df, row_col, col_col, value_col, agg="mean", title=None):
    pivot = df.pivot_table(index=row_col, columns=col_col,
                           values=value_col, aggfunc=agg).round(2)
    return px.imshow(pivot, text_auto=True, color_continuous_scale="Viridis",
                     aspect="auto", title=title or f"{agg} of {value_col}")


# ---------- exploration and insights ----------
def dataset_overview(df):
    rows = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            rng = f"{s.min()} to {s.max()}"
        else:
            rng = ", ".join(map(str, s.dropna().unique()[:4]))
        rows.append({
            "column": col,
            "type": str(s.dtype),
            "missing": int(s.isnull().sum()),
            "unique": int(s.nunique()),
            "range / examples": rng,
        })
    return pd.DataFrame(rows)


def compute_facts(df, max_facts=15):
    facts = [f"The dataset has {len(df)} rows and {df.shape[1]} columns."]
    num_cols = df.select_dtypes("number").columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols and df[c].nunique() <= 10]

    missing = df.isnull().mean()
    for col, frac in missing[missing > 0].items():
        facts.append(f"'{col}' has {frac:.0%} missing values.")

    if len(num_cols) >= 2:
        corr = df[num_cols].corr()
        pairs = [(a, b, corr.loc[a, b]) for a in num_cols for b in num_cols if a < b]
        pairs = [p for p in pairs if pd.notna(p[2])]
        pairs.sort(key=lambda t: abs(t[2]), reverse=True)
        for a, b, r in pairs[:3]:
            if abs(r) >= 0.5:
                facts.append(f"'{a}' and '{b}' are strongly correlated (r = {r:.2f}).")

    gaps = []
    for cat in cat_cols:
        for num in num_cols:
            means = df.groupby(cat)[num].mean()
            std = df[num].std()
            if len(means) < 2 or not std:
                continue
            effect = (means.max() - means.min()) / std
            if effect >= 0.3:
                gaps.append((effect,
                    f"Average '{num}' differs by '{cat}': highest for '{means.idxmax()}' "
                    f"({means.max():.1f}), lowest for '{means.idxmin()}' ({means.min():.1f})."))
    gaps.sort(key=lambda t: t[0], reverse=True)
    facts += [g[1] for g in gaps[:5]]

    for num in num_cols:
        q1, q3 = df[num].quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = int(((df[num] < q1 - 1.5 * iqr) | (df[num] > q3 + 1.5 * iqr)).sum())
        if n_out > 0:
            facts.append(f"'{num}' has {n_out} outliers (unusually low or high values).")

    for cat in cat_cols:
        share = df[cat].value_counts(normalize=True)
        if share.iloc[0] >= 0.7:
            facts.append(f"'{cat}' is imbalanced: {share.index[0]} makes up {share.iloc[0]:.0%} of rows.")

    return facts[:max_facts]


# ---------- prediction and improvement ----------
def _encode(frame, feats, cols):
    return pd.get_dummies(frame[feats], prefix_sep="=").reindex(
        columns=cols, fill_value=0).astype(float)


def _train_model(df, target):
    if not pd.api.types.is_numeric_dtype(df[target]):
        raise ValueError(f"'{target}' must be a numeric column to predict.")
    data = df.dropna(subset=[target]).copy()
    feats = [c for c in data.columns if c != target]
    for c in feats:
        if pd.api.types.is_numeric_dtype(data[c]):
            data[c] = data[c].fillna(data[c].median())
        else:
            data[c] = data[c].fillna(data[c].mode().iloc[0])
    feats = [c for c in feats
             if pd.api.types.is_numeric_dtype(data[c]) or data[c].nunique() <= 20]
    X = pd.get_dummies(data[feats], prefix_sep="=").astype(float)
    y = data[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    r2 = r2_score(y_te, model.predict(X_te))
    return model, list(X.columns), feats, data, r2


_MODEL_CACHE = {}


def train_model(df, target):
    key = (int(pd.util.hash_pandas_object(df, index=True).sum()), df.shape, target)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = _train_model(df, target)
    return _MODEL_CACHE[key]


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


# ---------- dashboard ----------
def build_dashboard(df):
    num = df.select_dtypes("number").columns.tolist()
    cat = [c for c in df.columns if c not in num and 2 <= df[c].nunique() <= 10]

    kpis = [("Rows", f"{len(df):,}"), ("Columns", str(df.shape[1]))]
    for c in num[:2]:
        kpis.append((f"Avg {c}", f"{df[c].mean():.1f}"))

    charts = []
    if num:
        charts.append(px.histogram(df, x=num[0], title=f"Distribution of {num[0]}"))
    if cat:
        counts = df[cat[0]].value_counts().reset_index()
        counts.columns = [cat[0], "count"]
        charts.append(px.pie(counts, names=cat[0], values="count",
                             title=f"{cat[0]} split"))
    if cat and num:
        g = df.groupby(cat[0])[num[0]].mean().reset_index()
        charts.append(px.bar(g, x=cat[0], y=num[0],
                             title=f"Average {num[0]} by {cat[0]}"))
    if len(cat) > 1 and num:
        charts.append(px.box(df, x=cat[1], y=num[0],
                             title=f"{num[0]} by {cat[1]}"))
    if len(num) >= 2:
        charts.append(px.scatter(df, x=num[0], y=num[1],
                                 color=cat[0] if cat else None,
                                 title=f"{num[0]} vs {num[1]}"))
        charts.append(heatmap_corr(df, "Correlations"))

    return {"kpis": kpis, "charts": charts}


# ---------- clustering ----------
def cluster_data(df, k=3, columns=None):
    num = df.select_dtypes("number").columns.tolist()
    cols = [c for c in (columns or num) if c in num] or num
    if len(cols) < 2:
        raise ValueError("Clustering needs at least 2 numeric columns.")

    k = max(2, min(int(k), 6))
    data = df.dropna(subset=cols).copy()
    if len(data) < k * 5:
        raise ValueError("Not enough rows to cluster.")

    X = StandardScaler().fit_transform(data[cols])
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    coords = PCA(n_components=2, random_state=42).fit_transform(X)

    data["Cluster"] = [f"Cluster {l}" for l in labels]
    data["Component 1"], data["Component 2"] = coords[:, 0], coords[:, 1]

    fig = px.scatter(
        data, x="Component 1", y="Component 2", color="Cluster",
        hover_data=cols, title=f"{k} groups of similar rows (2D view)",
        category_orders={"Cluster": sorted(data["Cluster"].unique())},
    )

    cat_cols = [c for c in data.columns
                if c not in cols + ["Cluster", "Component 1", "Component 2"]
                and data[c].nunique() <= 10]
    profile = data.groupby("Cluster")[cols].mean().round(1)
    profile.insert(0, "size", data.groupby("Cluster").size())
    for c in cat_cols:
        profile[f"most common {c}"] = data.groupby("Cluster")[c].agg(lambda s: s.mode().iloc[0])
    profile = profile.reset_index()

    overall = data[cols].mean()
    facts = []
    for _, r in profile.iterrows():
        parts = [f"{c} avg {r[c]:.1f} ({'above' if r[c] > overall[c] else 'below'} overall {overall[c]:.1f})"
                 for c in cols]
        parts += [f"most common {c}: {r[f'most common {c}']}" for c in cat_cols]
        facts.append(f"{r['Cluster']} ({int(r['size'])} rows, {r['size'] / len(data):.0%}): "
                     + "; ".join(parts))
    return fig, profile, facts


# ---------- at-risk and anomalies ----------
def find_at_risk(df, target, pct=15):
    if target not in df.columns or not pd.api.types.is_numeric_dtype(df[target]):
        raise ValueError(f"'{target}' must be a numeric column.")
    pct = max(5, min(int(pct), 50))
    thr = df[target].quantile(pct / 100)

    num = [c for c in df.select_dtypes("number").columns if c != target]
    cat = [c for c in df.columns
           if c not in num + [target] and df[c].nunique() <= 10]
    mean, std = df[target].mean(), df[target].std()

    weak = set()
    for c in cat:
        for v, m in df.groupby(c)[target].mean().items():
            if m < mean - 0.2 * std:
                weak.add((c, v))

    flagged = df[df[target] <= thr].copy()
    shown, keys = [], []
    for _, row in flagged.iterrows():
        s, k = [], []
        for c in num:
            if pd.notna(row[c]) and row[c] < df[c].mean() - 0.5 * df[c].std():
                s.append(f"low {c} ({row[c]:.0f})")
                k.append(f"low {c}")
        for c in cat:
            if (c, row[c]) in weak:
                s.append(f"{c} = {row[c]}")
                k.append(f"{c} = {row[c]}")
        shown.append(", ".join(s) if s else "none clear")
        keys.append(k)

    flagged.insert(0, "risk factors", shown)
    flagged = flagged.sort_values(target)
    table = flagged.head(25).rename_axis("row").reset_index()

    counts = Counter(k for ks in keys for k in ks)
    top = [f"{name} ({n / len(flagged):.0%})" for name, n in counts.most_common(4)]

    fig = px.histogram(df, x=target, nbins=30, title=f"{target}: at-risk cutoff")
    fig.add_vline(x=thr, line_dash="dash", line_color="red",
                  annotation_text=f"bottom {pct}%")

    summary = (f"**{len(flagged)}** rows are at or below **{thr:.1f}** on '{target}' "
               f"(the lowest {pct}%).")
    if top:
        summary += " Most common risk factors among them: " + ", ".join(top) + "."
    summary += (f" The table shows the {len(table)} lowest. These are patterns in the "
                "data, not verdicts about any individual.")
    return fig, table, summary


def find_anomalies(df, columns=None, contamination=0.03):
    num = df.select_dtypes("number").columns.tolist()
    cols = [c for c in (columns or num) if c in num] or num
    if len(cols) < 2:
        raise ValueError("Anomaly detection needs at least 2 numeric columns.")
    contamination = max(0.01, min(float(contamination), 0.1))

    data = df.dropna(subset=cols).copy()
    iso = IsolationForest(contamination=contamination, random_state=42).fit(data[cols])
    data["unusualness"] = -iso.score_samples(data[cols])
    data["Flag"] = ["Unusual" if p == -1 else "Normal" for p in iso.predict(data[cols])]

    z = (data[cols] - data[cols].mean()) / data[cols].std()
    why = []
    for idx in data.index:
        parts = [f"{c} {'high' if z.loc[idx, c] > 0 else 'low'} ({data.loc[idx, c]:.0f})"
                 for c in cols if abs(z.loc[idx, c]) > 2]
        why.append(", ".join(parts) if parts else "unusual combination of values")
    data["why unusual"] = why

    flagged = data[data["Flag"] == "Unusual"].sort_values("unusualness", ascending=False)
    table = (flagged.head(25)
             .drop(columns=["Flag", "unusualness"])
             .rename_axis("row").reset_index())
    cols_order = ["row", "why unusual"] + [c for c in table.columns
                                           if c not in ("row", "why unusual")]
    table = table[cols_order]

    fig = px.scatter(data, x=cols[0], y=cols[1], color="Flag",
                     color_discrete_map={"Normal": "#9aa0a6", "Unusual": "red"},
                     title=f"Unusual rows: {cols[0]} vs {cols[1]}",
                     hover_data=cols)
    summary = (f"Found **{len(flagged)}** unusual rows out of {len(data)}. "
               "Unusual doesn't mean wrong: it can be a data error or a real "
               "standout case, so check each one.")
    return fig, table, summary
# ---------- classification ----------
_CLF_CACHE = {}


def _train_classifier(df, target, threshold=None):
    if target not in df.columns:
        raise ValueError(f"Column '{target}' not found.")
    data = df.dropna(subset=[target]).copy()

    if pd.api.types.is_numeric_dtype(data[target]) and data[target].nunique() > 10:
        thr = float(threshold) if threshold is not None else float(data[target].median())
        y = pd.Series(
            np.where(data[target] >= thr, f"{target} >= {thr:g}", f"{target} < {thr:g}"),
            index=data.index)
        label = f"whether {target} is at least {thr:g}"
    else:
        if data[target].nunique() > 10:
            raise ValueError(f"'{target}' has too many categories to classify.")
        y = data[target].astype(str)
        label = f"'{target}'"

    if y.value_counts().min() < 10:
        raise ValueError("One of the classes has too few rows to learn from.")

    feats = [c for c in data.columns if c != target]
    for c in feats:
        if pd.api.types.is_numeric_dtype(data[c]):
            data[c] = data[c].fillna(data[c].median())
        else:
            data[c] = data[c].fillna(data[c].mode().iloc[0])
    feats = [c for c in feats
             if pd.api.types.is_numeric_dtype(data[c]) or data[c].nunique() <= 20]

    X = pd.get_dummies(data[feats], prefix_sep="=").astype(float)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=150, random_state=42,
                                   class_weight="balanced", n_jobs=-1)
    model.fit(X_tr, y_tr)

    pred = model.predict(X_te)
    classes = list(model.classes_)
    cm = pd.DataFrame(confusion_matrix(y_te, pred, labels=classes),
                      index=classes, columns=classes)

    cols = list(X.columns)
    imp = pd.Series(model.feature_importances_, index=cols)
    rows = []
    for f in feats:
        mine = [c for c in cols if c == f or c.startswith(f + "=")]
        rows.append({"factor": f, "importance": round(float(imp[mine].sum()), 3)})
    imp_table = pd.DataFrame(rows).sort_values("importance", ascending=False)

    return {
        "model": model, "cols": cols, "feats": feats, "data": data,
        "classes": classes, "cm": cm, "imp": imp_table, "label": label,
        "acc": accuracy_score(y_te, pred),
        "base": float(y_te.value_counts(normalize=True).max()),
    }


def classify_data(df, target, threshold=None, inputs=None):
    key = (int(pd.util.hash_pandas_object(df, index=True).sum()),
           df.shape, target, threshold)
    if key not in _CLF_CACHE:
        _CLF_CACHE[key] = _train_classifier(df, target, threshold)
    m = _CLF_CACHE[key]

    fig = px.imshow(m["cm"], text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x="Predicted", y="Actual", color="Rows"),
                    title="Confusion matrix (on rows the model never saw)")

    table = m["imp"].head(8)
    top = ", ".join(f"{r['factor']}" for _, r in m["imp"].head(3).iterrows())
    summary = (f"Predicting {m['label']}. Accuracy on unseen rows: **{m['acc']:.0%}**. "
               f"Always guessing the most common class would score {m['base']:.0%}. "
               f"Most influential factors: {top}.")
    if m["acc"] < m["base"] + 0.03:
        summary += " The model is barely better than guessing, so treat it as weak."

    if inputs:
        row = {}
        for f in m["feats"]:
            if f in inputs:
                row[f] = (float(inputs[f]) if pd.api.types.is_numeric_dtype(m["data"][f])
                          else inputs[f])
            elif pd.api.types.is_numeric_dtype(m["data"][f]):
                row[f] = m["data"][f].median()
            else:
                row[f] = m["data"][f].mode().iloc[0]
        proba = m["model"].predict_proba(
            _encode(pd.DataFrame([row]), m["feats"], m["cols"]))[0]
        table = (pd.DataFrame({"class": m["classes"],
                               "probability %": (proba * 100).round(1)})
                 .sort_values("probability %", ascending=False)
                 .reset_index(drop=True))
        summary += (f" For your case, the most likely outcome is "
                    f"**{table.iloc[0]['class']}** ({table.iloc[0]['probability %']}%). "
                    "Anything you didn't mention uses the typical value.")

    return fig, table, summary
    # ---------- filters ----------
def value_hints(df, max_unique=12):
    """Example values for category columns, so the brain spells filters correctly."""
    return {c: [str(v) for v in df[c].dropna().unique()[:max_unique]]
            for c in df.columns
            if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() <= max_unique}


def apply_filters(df, filters):
    """Returns (filtered_df, labels, problems)."""
    out = df
    labels, problems = [], []
    lower = {c.lower(): c for c in df.columns}

    for f in filters or []:
        raw_col = f.get("column")
        col = raw_col if raw_col in df.columns else lower.get(str(raw_col).lower())
        if col is None:
            problems.append(f"unknown column '{raw_col}'")
            continue

        op = f.get("op", "==")
        val = f.get("value")
        if isinstance(val, list) and op == "==":
            op = "in"

        try:
            if pd.api.types.is_numeric_dtype(out[col]):
                left = out[col]
                right = [float(v) for v in val] if isinstance(val, list) else float(val)
            else:
                if op in (">", ">=", "<", "<="):
                    problems.append(f"can't use '{op}' on text column '{col}'")
                    continue
                left = out[col].astype(str).str.strip().str.lower()
                right = ([str(v).strip().lower() for v in val] if isinstance(val, list)
                         else str(val).strip().lower())

            if op == "==":
                mask = left == right
            elif op == "!=":
                mask = ~left.isin(right) if isinstance(right, list) else left != right
            elif op == ">":
                mask = left > right
            elif op == ">=":
                mask = left >= right
            elif op == "<":
                mask = left < right
            elif op == "<=":
                mask = left <= right
            elif op == "in":
                mask = left.isin(right if isinstance(right, list) else [right])
            else:
                problems.append(f"unknown operator '{op}'")
                continue

            out = out[mask]
            labels.append(f"{col} {op} {val}")
        except Exception:
            problems.append(f"couldn't apply the filter on '{raw_col}'")

    return out, labels, problems
# ---------- rebuildable charts (used by chart + tweak) ----------
def build_chart(spec):
    d = spec["data"].copy()
    ct = spec.get("chart_type", "bar")
    x, y = spec.get("x"), spec.get("y")
    title = spec.get("title")
    horizontal = bool(spec.get("horizontal")) and ct == "bar"
    show_vals = bool(spec.get("show_values"))

    if ct == "histogram":
        fig = px.histogram(d, x=x, nbins=spec.get("bins"), title=title,
                           text_auto=show_vals)
    else:
        if y is None:
            raise ValueError("This chart can't be changed into that type. "
                             "Ask for a new chart instead.")

        # sort / top N (not for line charts, where order matters)
        if ct != "line":
            sort, top = spec.get("sort"), spec.get("top")
            if (sort or top) and pd.api.types.is_numeric_dtype(d[y]):
                d = d.sort_values(y, ascending=(sort == "asc"))
                if top:
                    d = d.head(int(top))

        if ct == "line":
            fig = px.line(d, x=x, y=y, title=title, markers=True)
            if show_vals:
                fig.update_traces(mode="lines+markers+text", texttemplate="%{y:.1f}",
                                  textposition="top center")
        elif ct == "pie":
            fig = px.pie(d, names=x, values=y, title=title)
        elif horizontal:
            fig = px.bar(d, x=y, y=x, orientation="h", title=title, text_auto=show_vals)
            fig.update_yaxes(autorange="reversed")
        else:
            fig = px.bar(d, x=x, y=y, title=title, text_auto=show_vals)

    color = spec.get("color")
    if color and ct != "pie":
        try:
            if ct == "line":
                fig.update_traces(line_color=color)
            else:
                fig.update_traces(marker_color=color)
        except Exception:
            pass  # unknown color name: keep the default

    xl, yl = spec.get("x_label"), spec.get("y_label")
    if ct != "pie":
        if horizontal:
            if xl:
                fig.update_yaxes(title_text=xl)
            if yl:
                fig.update_xaxes(title_text=yl)
        else:
            if xl:
                fig.update_xaxes(title_text=xl)
            if yl:
                fig.update_yaxes(title_text=yl)
    return fig