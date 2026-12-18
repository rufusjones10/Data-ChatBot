import difflib
import re

import numpy as np
import pandas as pd
import plotly.express as px

from brain import write_stat_explanation
from fuzzy import resolve_column
from stats_tests import run_stat_test

MULTI_ACTIONS = {"link_check", "join", "cross_stat", "compare_files"}

LINK_COLS = ["left column", "right column", "relationship",
             "left values found in right", "right values found in left"]


# ---------- small helpers ----------
def pick_dataset(name, datasets, default=None):
    """Exact, case-insensitive or fuzzy match on a file name."""
    if name is None or str(name).strip() == "":
        return default if default in datasets else next(iter(datasets))
    if name in datasets:
        return name
    key = re.sub(r"\.csv$", "", str(name).strip(), flags=re.I).lower()
    low = {n.lower(): n for n in datasets}
    if key in low:
        return low[key]
    sub = [n for n in datasets if key and (key in n.lower() or n.lower() in key)]
    if len(sub) == 1:
        return sub[0]
    close = difflib.get_close_matches(key, list(low), n=1, cutoff=0.6)
    if close:
        return low[close[0]]
    raise ValueError(f"I couldn't find a file called '{name}'. "
                     f"Files available: {', '.join(datasets)}.")


def _as_list(v):
    if v is None or (isinstance(v, str) and v.strip() == "") or (
            isinstance(v, (list, tuple)) and len(v) == 0):
        return None
    return [v] if isinstance(v, str) else list(v)


def _two(p, datasets):
    names = list(datasets)
    if len(names) < 2:
        raise ValueError("Upload at least two files for cross-file questions.")
    left, right = p.get("left"), p.get("right")
    if left and right:
        a, b = pick_dataset(left, datasets), pick_dataset(right, datasets)
    elif len(names) == 2:
        a, b = names
    else:
        raise ValueError("Tell me which two files to use. Files available: "
                         + ", ".join(names) + ".")
    if a == b:
        raise ValueError("Pick two different files.")
    return a, b


def _files(p, datasets):
    """Two or more files for a comparison. No files named means all uploaded files."""
    want = _as_list(p.get("files"))
    if not want and p.get("left") and p.get("right"):
        want = [p["left"], p["right"]]
    if want:
        out = []
        for w in want:
            n = pick_dataset(w, datasets)
            if n not in out:
                out.append(n)
    else:
        out = [n for n in datasets if " + " not in n]
        if len(out) < 2:
            out = list(datasets)
    if len(out) < 2:
        raise ValueError("Upload at least two files to compare.")
    return out


def _unique_name(base, datasets):
    name, i = base, 2
    while name in datasets:
        name = f"{base} ({i})"
        i += 1
    return name


def _resolve_one(df, col, fname):
    if not col:
        raise ValueError(f"Tell me which column of '{fname}' to use.")
    r = resolve_column(col, list(df.columns))
    if r is None:
        raise ValueError(f"Column '{col}' isn't in '{fname}'. "
                         f"Its columns: {', '.join(map(str, df.columns))}.")
    return r


def _norm_name(c):
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


# ---------- keys ----------
def _key_series(s):
    """Comparable version of a key column: trimmed lowercase text, ints without '.0'."""
    if pd.api.types.is_numeric_dtype(s):
        def f(v):
            if pd.isna(v):
                return None
            return str(int(v)) if float(v).is_integer() else str(v)
    else:
        def f(v):
            return None if pd.isna(v) else str(v).strip().lower()
    return s.map(f)


def _safe_keys(s, side):
    """Key values where missing keys never match anything."""
    arr = _key_series(s).to_numpy(dtype=object)
    mask = pd.isna(arr)
    if mask.any():
        arr[mask] = [f"__null_{side}_{j}" for j in np.flatnonzero(mask)]
    return arr


def find_links(a, b):
    """Returns (table of candidate keys, best pair or None)."""
    def prep(df):
        out = {}
        for c in df.columns:
            k = _key_series(df[c]).dropna()
            if len(k):
                out[c] = (set(k), k.nunique() / len(k),
                          pd.api.types.is_numeric_dtype(df[c]))
        return out

    pa, pb = prep(a), prep(b)
    rows = []
    for ca, (sa, ua, num_a) in pa.items():
        for cb, (sb, ub, num_b) in pb.items():
            if num_a != num_b:
                continue
            a_uni, b_uni = ua >= 0.98, ub >= 0.98
            if not (a_uni or b_uni):
                continue
            inter = len(sa & sb)
            if not inter:
                continue
            fa, fb = inter / len(sa), inter / len(sb)
            score = max(fa if a_uni else 0, fb if b_uni else 0)
            if score < 0.3:
                continue
            rel = ("one-to-one" if a_uni and b_uni
                   else "one-to-many" if a_uni else "many-to-one")
            rows.append({
                "left column": ca, "right column": cb, "relationship": rel,
                "left values found in right": f"{fa:.0%}",
                "right values found in left": f"{fb:.0%}",
                "_score": score + (0.05 if _norm_name(ca) == _norm_name(cb) else 0)})

    if not rows:
        return pd.DataFrame(columns=LINK_COLS), None
    t = pd.DataFrame(rows).sort_values("_score", ascending=False).reset_index(drop=True)
    best = None
    if len(t) == 1 or t.loc[0, "_score"] - t.loc[1, "_score"] >= 0.05:
        best = (t.loc[0, "left column"], t.loc[0, "right column"])
    return t.drop(columns="_score").head(8), best


def _link_keys(p, a, b, na, nb):
    lo, ro = _as_list(p.get("left_on")), _as_list(p.get("right_on"))
    if lo and not ro:
        ro = lo
    if ro and not lo:
        lo = ro
    if lo:
        lo = [_resolve_one(a, c, na) for c in lo]
        ro = [_resolve_one(b, c, nb) for c in ro]
        if len(lo) != len(ro):
            raise ValueError("The key lists for the two files need the same length.")
        return lo, ro, False
    _, best = find_links(a, b)
    if best is None:
        raise ValueError(
            f"I couldn't pick one reliable key between '{na}' and '{nb}'. "
            f"Ask 'which columns link {na} and {nb}' to see the candidates, "
            "then tell me which to use, for example: join on student id.")
    return [best[0]], [best[1]], True


# ---------- merge ----------
def _merge(a, b, lo, ro, how, na, nb):
    """Returns (merged dataframe, stats dict)."""
    A, B = a.copy(), b.copy()
    hk = []
    for i, (cl, cr) in enumerate(zip(lo, ro)):
        h = f"__k{i}"
        hk.append(h)
        A[h] = _safe_keys(a[cl], "L")
        B[h] = _safe_keys(b[cr], "R")
    A["__rowL"] = np.arange(len(A))
    B["__rowR"] = np.arange(len(B))

    m = A.merge(B, on=hk, how="outer", indicator=True,
                suffixes=(f" ({na})", f" ({nb})"))
    both = m["_merge"] == "both"
    s = {
        "n_left": len(a), "n_right": len(b),
        "matched_left": int(m.loc[both, "__rowL"].nunique()),
        "matched_right": int(m.loc[both, "__rowR"].nunique()),
        "only_left": int(m.loc[m["_merge"] == "left_only", "__rowL"].nunique()),
        "only_right": int(m.loc[m["_merge"] == "right_only", "__rowR"].nunique()),
    }
    dup_l = bool(A[hk].duplicated().any())
    dup_r = bool(B[hk].duplicated().any())
    s["rel"] = ("one-to-one" if not dup_l and not dup_r
                else "one-to-many" if not dup_l
                else "many-to-one" if not dup_r else "many-to-many")

    keep = {"inner": ["both"], "left": ["both", "left_only"],
            "right": ["both", "right_only"],
            "outer": ["both", "left_only", "right_only"]}[how]
    res = (m[m["_merge"].isin(keep)]
           .drop(columns=hk + ["__rowL", "__rowR", "_merge"])
           .reset_index(drop=True))

    for cl, cr in zip(lo, ro):
        if cl == cr:
            ca_, cb_ = f"{cl} ({na})", f"{cl} ({nb})"
            if ca_ in res.columns and cb_ in res.columns:
                res[cl] = res[ca_].combine_first(res[cb_])
                res = res.drop(columns=[ca_, cb_])
    front = [c for c in dict.fromkeys(list(lo) + list(ro)) if c in res.columns]
    res = res[front + [c for c in res.columns if c not in front]]
    return res, s


def _pick(res, col, mine):
    cand = f"{col} ({mine})"
    if cand in res.columns:
        return cand
    if col in res.columns:
        return col
    raise ValueError(f"Column '{col}' is missing after linking the files.")


def _key_label(na, lo, nb, ro):
    return (", ".join(f"{na}.{c}" for c in lo) + " = "
            + ", ".join(f"{nb}.{c}" for c in ro))


# ---------- actions ----------
def _link_check(p, datasets):
    na, nb = _two(p, datasets)
    table, best = find_links(datasets[na], datasets[nb])
    if table.empty:
        return {"text": (
            f"No reliable shared key between **{na}** and **{nb}**. A key column needs "
            "mostly unique values (like an ID) in at least one file, with matching values "
            "in the other. If you know the linking columns, tell me, for example: "
            "join on student id.")}
    if best:
        text = (f"Best link between **{na}** and **{nb}**: "
                f"**{na}.{best[0]} = {nb}.{best[1]}**. Other candidates are below.")
    else:
        text = (f"Several columns could link **{na}** and **{nb}**. "
                "Tell me which one to use, for example: join on student id.")
    return {"text": text, "table": table}


def _join(p, datasets):
    na, nb = _two(p, datasets)
    a, b = datasets[na], datasets[nb]
    lo, ro, auto = _link_keys(p, a, b, na, nb)
    how = str(p.get("how") or "inner").lower()
    if how not in ("inner", "left", "right", "outer"):
        how = "inner"
    res, s = _merge(a, b, lo, ro, how, na, nb)
    if res.empty:
        raise ValueError(
            f"No rows matched on {_key_label(na, lo, nb, ro)}. The key values may be "
            "formatted differently, or the files may not describe the same records.")

    new_name = _unique_name(f"{na} + {nb}", datasets)
    keeps = {"inner": "only rows that match in both files",
             "left": f"all rows of {na}", "right": f"all rows of {nb}",
             "outer": "all rows from both files"}[how]
    text = (
        f"Linked **{_key_label(na, lo, nb, ro)}**"
        f"{' (key auto-detected)' if auto else ''}: {s['rel']} link, keeping {keeps}.\n\n"
        f"- Matched: {s['matched_left']:,} of {s['n_left']:,} rows in {na} "
        f"({s['matched_left'] / s['n_left']:.0%}) and {s['matched_right']:,} of "
        f"{s['n_right']:,} rows in {nb} ({s['matched_right'] / s['n_right']:.0%})\n"
        f"- Only in {na}: {s['only_left']:,} · Only in {nb}: {s['only_right']:,}\n"
        f"- Result: **{len(res):,} rows × {res.shape[1]} columns**, saved as "
        f"**{new_name}** and set as the active dataset.")
    if s["rel"] == "many-to-many":
        text += ("\n\n⚠️ Both files repeat some key values, so rows multiply when "
                 "matched. Check that these are the right columns.")
    text += "\n\nShowing the first 10 rows. Download the full file from the sidebar."
    return {"text": text, "table": res.head(10), "new_dataset": (new_name, res)}


def _cross_stat(p, datasets):
    na, nb = _two(p, datasets)
    a, b = datasets[na], datasets[nb]
    ca = _resolve_one(a, p.get("col_left"), na)
    cb = _resolve_one(b, p.get("col_right"), nb)
    lo, ro, auto = _link_keys(p, a, b, na, nb)

    res, s = _merge(a, b, lo, ro, "inner", na, nb)
    if res.empty:
        raise ValueError(f"No rows matched on {_key_label(na, lo, nb, ro)}, "
                         "so there is nothing to test.")
    fig, table, facts, headline = run_stat_test(res, _pick(res, ca, na), _pick(res, cb, nb))

    link_facts = [
        f"The files '{na}' and '{nb}' were linked on {_key_label(na, lo, nb, ro)} "
        f"({s['rel']}); {len(res):,} linked rows were used."]
    if s["rel"] != "one-to-one":
        link_facts.append("Some rows were repeated by the link, so the rows are not fully independent.")
    text = (f"**{headline}**\n\n"
            f"*{na}.{ca} vs {nb}.{cb}, linked on {_key_label(na, lo, nb, ro)}"
            f"{' (auto-detected)' if auto else ''}; {len(res):,} rows matched.*\n\n"
            f"{write_stat_explanation(link_facts + facts)}")
    return {"text": text, "chart": fig, "table": table}


def _lab(item):
    vals = list(dict.fromkeys(item.values()))
    return vals[0] if len(vals) == 1 else " / ".join(map(str, vals))


def _compare(p, datasets):
    """Compare the same data across 2 or more files in ONE chart and ONE table."""
    files = _files(p, datasets)
    dfs = {n: datasets[n] for n in files}
    want = _as_list(p.get("columns"))
    test = bool(p.get("test"))
    isnum = pd.api.types.is_numeric_dtype
    sizes = ", ".join(f"{n} ({len(d):,} rows)" for n, d in dfs.items())

    # items: one per compared column, each mapping file -> that file's column name
    items = []
    if want:
        for c in want:
            item, missing = {}, []
            for n, d in dfs.items():
                r = resolve_column(c, list(d.columns))
                if r is None:
                    missing.append(n)
                else:
                    item[n] = r
            if missing:
                raise ValueError(f"'{c}' isn't in: {', '.join(missing)}. "
                                 "Check the column name in those files.")
            items.append(item)
    else:
        lows = {n: {str(x).lower(): x for x in d.columns} for n, d in dfs.items()}
        first = files[0]
        for c in dfs[first].columns:
            item, ok = {first: c}, True
            for n in files[1:]:
                m = lows[n].get(str(c).lower())
                if m is None:
                    ok = False
                    break
                item[n] = m
            if ok and all(isnum(dfs[n][col]) for n, col in item.items()):
                items.append(item)
        if not items:
            raise ValueError("The files share no numeric columns with the same name. "
                             "Name the columns to compare.")

    # ----- significance test across all files -----
    if test:
        if len(items) != 1:
            raise ValueError("A significance test compares one column at a time. "
                             "Name a single column.")
        item = items[0]
        lab = _lab(item)
        stacked = pd.concat(
            [pd.DataFrame({"source file": n, lab: dfs[n][col].values})
             for n, col in item.items()], ignore_index=True)
        fig, table, facts, headline = run_stat_test(stacked, "source file", lab)
        facts = [f"Comparing '{lab}' across the files {', '.join(files)}. "
                 "Each file is treated as a separate group."] + facts
        return {"text": f"**{headline}**\n\n{write_stat_explanation(facts)}",
                "chart": fig, "table": table}

    # ----- category column: shares side by side in one chart -----
    if not all(isnum(dfs[n][col]) for it in items for n, col in it.items()):
        if len(items) != 1:
            raise ValueError("Compare category columns one at a time. Name a single column.")
        item = items[0]
        lab = _lab(item)
        shares = {n: dfs[n][col].astype(str).value_counts(normalize=True) * 100
                  for n, col in item.items()}
        cats = sorted(set().union(*[set(s.index) for s in shares.values()]))
        table = pd.DataFrame({"category": cats})
        long_rows = []
        for n in files:
            vals = [round(float(shares[n].get(c, 0)), 1) for c in cats]
            table[f"{n} %"] = vals
            for c, v in zip(cats, vals):
                long_rows.append({"category": c, "file": n, "share %": v})
        pct_cols = [f"{n} %" for n in files]
        table["spread (pp)"] = (table[pct_cols].max(axis=1) - table[pct_cols].min(axis=1)).round(1)
        fig = px.bar(pd.DataFrame(long_rows), x="category", y="share %", color="file",
                     barmode="group", title=f"{lab}: share of rows by category, all files")
        fig.update_traces(texttemplate="%{y:.1f}", textposition="outside")
        big = table.loc[table["spread (pp)"].idxmax()]
        text = (f"Share of each **{lab}** category across **{len(files)}** files "
                f"({sizes}). Largest spread: **{big['category']}** "
                f"({big['spread (pp)']:.1f} percentage points between the highest and "
                "lowest file).")
        return {"text": text, "chart": fig, "table": table}

    # ----- numeric columns: all files in one chart -----
    rows = []
    for item in items:
        lab = _lab(item)
        for n, col in item.items():
            s = dfs[n][col].dropna()
            rows.append({"column": lab, "file": n, "n": len(s),
                         "mean": round(s.mean(), 2), "median": round(s.median(), 2),
                         "std": round(s.std(), 2), "min": round(s.min(), 2),
                         "max": round(s.max(), 2)})
    table = pd.DataFrame(rows)
    ncols = table["column"].nunique()

    if ncols == 1:
        fig = px.bar(table, x="file", y="mean", color="file",
                     title=f"Average {table['column'].iloc[0]} by file")
    else:
        fig = px.bar(table, x="file", y="mean", color="file", facet_col="column",
                     facet_col_wrap=min(3, ncols),
                     title=f"Average values by file ({ncols} columns)")
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=", 1)[-1]))
    fig.update_traces(texttemplate="%{y:.2f}", textposition="outside")
    fig.update_layout(showlegend=False)

    lines = []
    for col, g in table.groupby("column", sort=False):
        g = g.dropna(subset=["mean"])
        if g.empty:
            continue
        hi, lo = g.loc[g["mean"].idxmax()], g.loc[g["mean"].idxmin()]
        lines.append(f"- **{col}**: highest {hi['file']} ({hi['mean']:.2f}), "
                     f"lowest {lo['file']} ({lo['mean']:.2f}), "
                     f"gap {hi['mean'] - lo['mean']:.2f}")
    text = (f"Compared **{ncols}** column(s) across **{len(files)}** files ({sizes}).\n\n"
            + "\n".join(lines))
    return {"text": text, "chart": fig, "table": table}


def run_multi(step, datasets):
    action = step.get("action")
    p = step.get("params") or {}
    try:
        if action == "link_check":
            return _link_check(p, datasets)
        if action == "join":
            return _join(p, datasets)
        if action == "cross_stat":
            return _cross_stat(p, datasets)
        if action == "compare_files":
            return _compare(p, datasets)
        return {"text": "I'm not sure how to do that across files."}
    except ValueError as e:
        return {"text": f"⚠️ {e}"}
    except Exception as e:
        msg = str(e)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            raise
        return {"text": f"Couldn't do that: {type(e).__name__}: {e}"}