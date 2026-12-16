from data_functions import *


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

            # prepare the data for bar / line / pie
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

        return {"text": msg or "I'm not sure how to help with that."}

    except Exception as e:
        return {"text": f"Couldn't do that: {e}"}