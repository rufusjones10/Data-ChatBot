from data_functions import *
from brain import write_insights, write_suggestions, write_clusters

TWEAK_KEYS = ["chart_type", "horizontal", "sort", "top", "title", "color",
              "show_values", "x_label", "y_label", "bins"]


def run_plan(plan, df, last_spec=None):
    """Takes the brain's JSON plan, runs the matching function,
    returns {"text": ..., "table": ..., "chart": ..., "spec": ...}"""
    action = plan.get("action")
    p = plan.get("params") or {}
    msg = plan.get("message", "")

    try:
        if action == "preview":
            return {"text": msg, "table": df.head(10)}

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
            fig, profile, facts = cluster_data(df, p.get("k") or 3, p.get("columns"))
            return {"text": write_clusters(facts), "chart": fig, "table": profile}

        if action == "at_risk":
            fig, table, summary = find_at_risk(df, p["target"], p.get("percent") or 15)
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
        return {"text": f"Couldn't do that: {e}"}


def run_plans(plans, df, last_spec=None):
    """Run up to 3 steps. Each chart step updates the spec the next tweak builds on."""
    replies, spec = [], last_spec
    for p in plans[:3]:
        r = run_plan(p, df, spec)
        if r.get("spec"):
            spec = r["spec"]
        replies.append(r)
    return replies