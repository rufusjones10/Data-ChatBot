from data_functions import *
from brain import write_insights, write_suggestions, write_clusters


def run_plan(plan, df):
    """Takes the brain's JSON plan, runs the matching function,
    returns {"text": ..., "table": ..., "chart": ...}"""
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
                return {"text": msg, "chart": histogram(df, x, f"Distribution of {x}")}

            if y is None:
                data = df[x].value_counts().reset_index()
                data.columns = [x, "count"]
                y = "count"
            elif agg:
                data = group_stat(df, x, y, agg)
            else:
                data = df

            title = f"{y} by {x}"
            if ct == "line":
                fig = line_chart(data, x, y, title)
            elif ct == "pie":
                fig = pie_chart(data, x, y, title)
            else:
                fig = bar_chart(data, x, y, title)
            return {"text": msg, "chart": fig}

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


def run_plans(plans, df):
    """Run up to 3 steps and return a list of replies."""
    return [run_plan(p, df) for p in plans[:3]]