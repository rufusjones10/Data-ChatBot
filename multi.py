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


def _compare(p, datasets):
    na, nb = _two(p, datasets)
    a, b = datasets[na], datasets[nb]
    want = _as_list(p.get("columns"))
    test = bool(p.get("test"))
    isnum = pd.api.types.is_numeric_dtype

    pairs = []
    if want:
        for c in want:
            ca = resolve_column(c, list(a.columns))
            cb = resolve_column(c, list(b.columns))
            if ca is None or cb is None:
                raise ValueError(
                    f"'{c}' isn't in both files. {na}: {', '.join(map(str, a.columns))}. "
                    f"{nb}: {', '.join(map(str, b.columns))}.")
            pairs.append((ca, cb))
    else:
        low_b = {str(c).lower(): c for c in b.columns}
        for ca in a.columns:
            cb = low_b.get(str(ca).lower())
            if cb is not None and isnum(a[ca]) and isnum(b[cb]):
                pairs.append((ca, cb))
        if not pairs:
            raise ValueError("The files share no numeric columns with the same name. "
                             "Name the columns to compare.")

    # ----- significance test across files -----
    if test:
        if len(pairs) != 1:
            raise ValueError("A significance test compares one column at a time. "
                             "Name a single column.")
        ca, cb = pairs[0]
        stacked = pd.concat(
            [pd.DataFrame({"source file": na, ca: a[ca].values}),
             pd.DataFrame({"source file": nb, ca: b[cb].values})],
            ignore_index=True)
        fig, table, facts, headline = run_stat_test(stacked, "source file", ca)
        facts = [f"Comparing '{ca}' in file '{na}' with '{cb}' in file '{nb}'. "
                 "The rows are treated as two separate groups."] + facts
        return {"text": f"**{headline}**\n\n{write_stat_explanation(facts)}",
                "chart": fig, "table": table}

    # ----- categorical column: compare shares -----
    if not all(isnum(a[ca]) and isnum(b[cb]) for ca, cb in pairs):
        if len(pairs) != 1:
            raise ValueError("Compare category columns one at a time. Name a single column.")
        ca, cb = pairs[0]
        sa = a[ca].astype(str).value_counts(normalize=True) * 100
        sb = b[cb].astype(str).value_counts(normalize=True) * 100
        cats = sorted(set(sa.index) | set(sb.index))
        table = pd.DataFrame({
            "category": cats,
            f"{na} %": [round(float(sa.get(c, 0)), 1) for c in cats],
            f"{nb} %": [round(float(sb.get(c, 0)), 1) for c in cats]})
        diff_col = f"difference ({nb} − {na}) pp"
        table[diff_col] = (table[f"{nb} %"] - table[f"{na} %"]).round(1)
        fig = px.bar(table.melt(id_vars="category", value_vars=[f"{na} %", f"{nb} %"],
                                var_name="file", value_name="share %"),
                     x="category", y="share %", color="file", barmode="group",
                     title=f"{ca}: share of rows by category")
        big = table.iloc[table[diff_col].abs().argmax()]
        text = (f"Share of each **{ca}** category in **{na}** ({len(a):,} rows) vs "
                f"**{nb}** ({len(b):,} rows). Largest gap: **{big['category']}** "
                f"({big[diff_col]:+.1f} percentage points).")
        return {"text": text, "chart": fig, "table": table}

    # ----- numeric columns: side-by-side stats -----
    diff_name = f"difference ({nb} − {na})"
    rows = []
    for ca, cb in pairs:
        x, y = a[ca].dropna(), b[cb].dropna()
        mx, my = x.mean(), y.mean()
        rows.append({
            "column": ca if ca == cb else f"{ca} / {cb}",
            f"{na} mean": round(mx, 2), f"{nb} mean": round(my, 2),
            diff_name: round(my - mx, 2),
            "% difference": round((my - mx) / abs(mx) * 100, 1) if mx else np.nan,
            f"{na} median": round(x.median(), 2), f"{nb} median": round(y.median(), 2),
            f"{na} std": round(x.std(), 2), f"{nb} std": round(y.std(), 2),
            f"{na} n": len(x), f"{nb} n": len(y)})
    table = pd.DataFrame(rows)
    long = pd.DataFrame({
        "column": list(table["column"]) * 2,
        "file": [na] * len(table) + [nb] * len(table),
        "mean": list(table[f"{na} mean"]) + list(table[f"{nb} mean"])})
    fig = px.bar(long, x="column", y="mean", color="file", barmode="group",
                 title=f"Average values: {na} vs {nb}")

    text = (f"Compared **{len(table)}** numeric column(s) between **{na}** "
            f"({len(a):,} rows) and **{nb}** ({len(b):,} rows).")
    pct = pd.to_numeric(table["% difference"], errors="coerce")
    if pct.notna().any():
        big = table.loc[pct.abs().idxmax()]
        text += (f" Largest gap: **{big['column']}** "
                 f"({big[diff_name]:+.2f}, {big['% difference']:+.1f}%).")
    if not want:
        low_b = {str(c).lower() for c in b.columns}
        low_a = {str(c).lower() for c in a.columns}
        only_a = [c for c in a.columns if str(c).lower() not in low_b]
        only_b = [c for c in b.columns if str(c).lower() not in low_a]
        if only_a:
            text += f"\n\nOnly in {na}: {', '.join(map(str, only_a))}."
        if only_b:
            text += f"\n\nOnly in {nb}: {', '.join(map(str, only_b))}."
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