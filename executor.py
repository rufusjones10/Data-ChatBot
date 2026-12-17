import numpy as np
import pandas as pd

from data_functions import *
from brain import (write_insights, write_suggestions, write_clusters,
                   write_stat_explanation, repair_plan)
from fuzzy import resolve_plan
from stats_tests import run_stat_test

TWEAK_KEYS = ["chart_type", "horizontal", "sort", "top", "title", "color",
              "show_values", "x_label", "y_label", "bins"]

VALUE_NAMES = {"mean": "Average", "median": "Median", "sum": "Total",
               "min": "Minimum", "max": "Maximum", "std": "Standard deviation of",
               "count": "Number of non-missing values in",
               "nunique": "Number of distinct values in"}


def _run_plan(plan, df, last_spec=None):
    """Runs one (already column-resolved) plan.
    Returns {"text": ..., "table": ..., "chart": ..., "spec": ...}"""
    action = plan.get("action")
    p = plan.get("params") or {}
    msg = plan.get("message", "")

    try:
        if action == "preview":
            return {"text": msg, "table": df.head(10)}

        if action == "value":
            col = p.get("column")
            if not col:
                return {"text": f"**{len(df):,}** rows and **{df.shape[1]}** columns."}
            agg = str(p.get("agg") or "mean").lower()
            if agg not in VALUE_NAMES:
                raise ValueError(f"Unknown calculation '{agg}'.")
            s = df[col]
            if agg in ("mean", "median", "sum", "std") and not pd.api.types.is_numeric_dtype(s):
                raise ValueError(f"'{col}' isn't numeric, so its {agg} can't be computed.")
            v = getattr(s, agg)()
            if isinstance(v, (int, np.integer)):
                shown = f"{int(v):,}"
            elif isinstance(v, (float, np.floating)):
                shown = f"{float(v):,.2f}"
            else:
                shown = str(v)
            return {"text": f"{VALUE_NAMES[agg]} **{col}** = **{shown}** ({len(df):,} rows)"}

        if action == "stats":
            return {"text": msg, "table": get_stats(df, p["column"]).to_frame()}

        if action == "group":
            table = group_stat(df, p["group_col"], p["value_col"], p.get("agg", "sum"))
            return {"text": msg, "table": table}

        if action == "top_n":
            return {"text": msg, "table": top_n(df, p["column"], int(p.get("n", 5)))}

        if action == "chart":
            ct = p.get("chart_type", "bar")
            x, y, agg = p.get("x"), p.get("y"), p.get("agg")

            if ct == "histogram":
                spec = {"chart_type": "histogram", "data": df, "x": x, "y": None,
                        "title": f"Distribution of {x}"}
            else:
                if y is None:
                    data = df[x].value_counts().reset_index()
                    data.columns = [x, "count"]
                    y = "count"
                elif agg:
                    data = group_stat(df, x, y, agg)
                else:
                    data = df
                spec = {"chart_type": ct, "data": data, "x": x, "y": y,
                        "title": f"{y} by {x}"}
            return {"text": msg, "chart": build_chart(spec), "spec": spec}

        if action == "tweak":
            if last_spec is None:
                return {"text": "There's no chart to adjust yet. "
                                "Ask for a bar, line, pie or histogram first."}
            if (p.get("chart_type") == "histogram"
                    and last_spec["chart_type"] != "histogram"):
                return {"text": "I can't turn that chart into a histogram. "
                                "Ask for a histogram of a numeric column instead."}
            spec = dict(last_spec)
            for k in TWEAK_KEYS:
                v = p.get(k)
                if v is None:
                    continue
                if k == "top" and int(v) <= 0:
                    spec["top"] = None
                elif k == "sort" and v == "none":
                    spec["sort"] = None
                else:
                    spec[k] = v
            return {"text": msg, "chart": build_chart(spec), "spec": spec}

        if action == "heatmap":
            if p.get("kind") == "pivot":
                fig = heatmap_pivot(df, p["row_col"], p["col_col"],
                                    p["value_col"], p.get("agg", "mean"))
            else:
                fig = heatmap_corr(df)
            return {"text": msg, "chart": fig}

        if action == "explore":
            return {"text": msg, "table": dataset_overview(df)}

        if action == "insights":
            facts = compute_facts(df)
            return {"text": write_insights(facts)}

        if action == "stat_test":
            fig, table, facts, headline = run_stat_test(
                df, p["group_col"], p["value_col"])
            text = f"**{headline}**\n\n{write_stat_explanation(facts)}"
            return {"text": text, "chart": fig, "table": table}

        if action == "drivers":
            table, r2 = feature_drivers(df, p["target"])
            note = f"Model accuracy (R²): **{r2:.2f}**"
            if r2 < 0.3:
                note += " (weak, treat as rough)"
            return {"text": f"{msg}\n\n{note}",
                    "chart": drivers_chart(table, p["target"])}

        if action == "predict":
            pred, r2, used = predict_value(df, p["target"], p.get("inputs") or {})
            return {"text": f"{msg}\n\nPredicted **{p['target']}: {pred:.1f}** "
                            f"(model R² = {r2:.2f}). "
                            "Anything you didn't mention uses the typical value.",
                    "table": used}

        if action == "improve":
            t = p["target"]
            table, base, r2 = improvement_analysis(df, t)
            facts = [f"Model R2 for predicting '{t}' is {r2:.2f}.",
                     f"Lower-half rows have an average predicted {t} of {base:.1f}."]
            for _, r in table.iterrows():
                facts.append(f"For lower-half rows, '{r['factor']}': {r['change']} adds about "
                             f"+{r['avg_gain']} to predicted {t} on average.")
            return {"text": write_suggestions(facts), "table": table}

        if action == "dashboard":
            d = build_dashboard(df)
            return {"text": msg, "kpis": d["kpis"], "charts": d["charts"]}

        if action == "cluster":
            k = p.get("k") or 3
            fig, profile, facts = cluster_data(df, k, p.get("columns"))
            return {"text": write_clusters(facts), "chart": fig, "table": profile}

        if action == "at_risk":
            pct = p.get("percent") or 15
            fig, table, summary = find_at_risk(df, p["target"], pct)
            return {"text": f"{msg}\n\n{summary}", "chart": fig, "table": table}

        if action == "anomalies":
            fig, table, summary = find_anomalies(df, p.get("columns"))
            return {"text": f"{msg}\n\n{summary}", "chart": fig, "table": table}

        if action == "classify":
            fig, table, summary = classify_data(
                df, p["target"], p.get("threshold"), p.get("inputs"))
            return {"text": f"{msg}\n\n{summary}", "chart": fig, "table": table}

        return {"text": msg or "I'm not sure how to help with that."}

    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        return {"text": f"Couldn't do that: {err}", "error": err}


def run_plan(plan, df, last_spec=None):
    """Fix column names fuzzily, run the plan, mention any corrections."""
    plan, notes = resolve_plan(plan, df)
    r = _run_plan(plan, df, last_spec)
    if notes and not r.get("error"):
        r["text"] = ("🔎 *Matched " + ", ".join(notes) + "*\n\n"
                     + (r.get("text") or ""))
    return r


def _is_quota(err):
    return "429" in err or "RESOURCE_EXHAUSTED" in err


def run_plans(plans, df, last_spec=None, question="", info=None, hints=None):
    """Run up to 3 steps. A failed step is repaired by the brain and retried."""
    replies, spec, repairs = [], last_spec, 0

    for p in plans[:3]:
        r = run_plan(p, df, spec)
        tries = 0

        while r.get("error") and tries < 2 and repairs < 3 and not _is_quota(r["error"]):
            tries += 1
            repairs += 1
            try:
                fixed = repair_plan(question, info, hints, p, r["error"])
            except Exception:
                break
            if not fixed or not fixed.get("action"):
                break
            p = fixed
            r = run_plan(p, df, spec)
            if not r.get("error"):
                r["text"] = ("🔧 *I hit an error and fixed my approach automatically.*\n\n"
                             + (r.get("text") or ""))

        if r.get("error"):
            r["text"] = ("I couldn't complete that, even after retrying.\n\n"
                         f"`{r['error']}`\n\n"
                         "Try rephrasing, or name the exact column you want.")

        if r.get("spec"):
            spec = r["spec"]
        replies.append(r)

    return replies