import difflib
import re

import pandas as pd

# small, generic synonyms (applied to both your question and the column names)
ALIASES = {
    "maths": "math", "mathematics": "math",
    "marks": "score", "mark": "score",
    "sex": "gender",
}

SINGLE_KEYS = ["column", "group_col", "value_col", "x", "y",
               "row_col", "col_col", "target"]


def _norm(s):
    toks = re.sub(r"[^a-z0-9]+", " ", str(s).lower()).split()
    out = []
    for t in toks:
        t = ALIASES.get(t, t)
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


def resolve_column(name, columns):
    """Best matching real column for a name, or None."""
    if name in columns:
        return name
    if not isinstance(name, str):
        return None
    q = _norm(name)
    if not q:
        return None

    normed = {c: _norm(c) for c in columns}

    exact = [c for c, t in normed.items() if t == q]
    if len(exact) == 1:
        return exact[0]

    qs = set(q)
    sub = [c for c, t in normed.items() if qs <= set(t) or set(t) <= qs]
    if len(sub) == 1:
        return sub[0]

    keys = {" ".join(t): c for c, t in normed.items()}
    m = difflib.get_close_matches(" ".join(q), list(keys), n=1, cutoff=0.75)
    return keys[m[0]] if m else None


def resolve_value(df, col, value):
    """Fix spelling/case of a category value. Numeric columns are left alone."""
    if col not in df.columns or pd.api.types.is_numeric_dtype(df[col]):
        return value
    lookup = {str(u).lower().strip(): str(u) for u in df[col].dropna().unique()}

    def fix(v):
        key = str(v).lower().strip()
        if key in lookup:
            return lookup[key]
        m = difflib.get_close_matches(key, list(lookup), n=1, cutoff=0.8)
        return lookup[m[0]] if m else v

    return [fix(v) for v in value] if isinstance(value, list) else fix(value)


def resolve_plan(plan, df):
    """Returns (fixed_plan, notes). Unknown names are left unchanged."""
    plan = dict(plan)
    p = dict(plan.get("params") or {})
    cols = list(df.columns)
    notes = []

    def fix(name):
        if name is None:
            return name
        new = resolve_column(name, cols)
        if new is None:
            return name
        if str(new).lower() != str(name).lower():
            notes.append(f"'{name}' → '{new}'")
        return new

    for k in SINGLE_KEYS:
        if isinstance(p.get(k), str):
            p[k] = fix(p[k])

    if isinstance(p.get("columns"), list):
        p["columns"] = [fix(c) for c in p["columns"]]

    if isinstance(p.get("inputs"), dict):
        fixed = {}
        for c, v in p["inputs"].items():
            nc = fix(c)
            fixed[nc] = resolve_value(df, nc, v)
        p["inputs"] = fixed

    plan["params"] = p
    return plan, list(dict.fromkeys(notes))


def resolve_filters(filters, df):
    out = []
    for f in filters:
        f = dict(f)
        col = resolve_column(f.get("column"), list(df.columns))
        if col is not None:
            f["column"] = col
            f["value"] = resolve_value(df, col, f.get("value"))
        out.append(f)
    return out