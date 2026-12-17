import pandas as pd

ALL_COLUMNS = {"", "all", "*", "everything", "all columns", "none"}


# ---------- helpers ----------
def _is_text(s):
    return (not pd.api.types.is_numeric_dtype(s)
            and not pd.api.types.is_datetime64_any_dtype(s))


def _numeric(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _num_text(s):
    return pd.to_numeric(
        s.astype(str).str.strip().str.replace(",", "", regex=False), errors="coerce")


def _numeric_like(s):
    if not _is_text(s):
        return False
    nn = s.dropna()
    nn = nn[nn.astype(str).str.strip() != ""]
    if len(nn) < 5:
        return False
    return _num_text(nn).notna().mean() >= 0.9


def _has_spaces(s):
    t = s.dropna().astype(str)
    return bool((t != t.str.strip()).any())


def _inconsistent(s):
    t = s.dropna().astype(str).str.strip()
    return t.nunique() > t.str.lower().nunique()


def _variant_rows(s):
    t = s.dropna().astype(str).str.strip()
    canon = t.groupby(t.str.lower().values).transform(
        lambda x: x.value_counts().index[0])
    return int((t.values != canon.values).sum())


def _bounds(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def _cols(df, column):
    """None means 'all columns'."""
    if column is None or str(column).strip().lower() in ALL_COLUMNS:
        return None
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found.")
    return [column]


# ---------- scan ----------
def scan_issues(df):
    n = len(df)
    rows = []

    def add(issue, col, count, fix):
        rows.append({
            "issue": issue, "column": col, "rows affected": int(count),
            "share": f"{count / n:.1%}" if n else "0%", "suggested fix": fix})

    dup = int(df.duplicated().sum())
    if dup:
        add("Duplicate rows", "(all)", dup, "drop duplicates")

    for c in df.columns:
        s = df[c]
        miss = int(s.isna().sum())
        if miss:
            if miss / n > 0.6:
                fix = "drop the column (mostly empty)"
            elif _is_text(s):
                fix = "fill with the most common value"
            else:
                fix = "fill with the median"
            add("Missing values", c, miss, fix)

        if _is_text(s):
            if _numeric_like(s):
                add("Numbers stored as text", c, s.notna().sum(), "convert to numeric")
            else:
                t = s.dropna().astype(str)
                spaces = int((t != t.str.strip()).sum())
                if spaces:
                    add("Extra spaces", c, spaces, "trim spaces")
                if _inconsistent(s):
                    add("Inconsistent capitalization", c, _variant_rows(s),
                        "standardize text")
        elif _numeric(s) and s.nunique() > 10:
            lo, hi = _bounds(s.dropna())
            out = int(((s < lo) | (s > hi)).sum())
            if out:
                add("Outliers (IQR rule)", c, out,
                    "check them first; cap or remove only if they're errors")

        if n > 1 and s.nunique(dropna=True) <= 1:
            add("Constant column", c, n, "drop the column")

    return pd.DataFrame(rows, columns=["issue", "column", "rows affected",
                                       "share", "suggested fix"])


# ---------- apply ----------
def apply_op(df, op):
    """Returns (new_df, description, changed)."""
    name = op.get("operation")
    column = op.get("column")
    method = str(op.get("method") or "").lower()
    value = op.get("value")
    df = df.copy().reset_index(drop=True)
    n0 = len(df)

    if name == "drop_duplicates":
        out = df.drop_duplicates().reset_index(drop=True)
        k = n0 - len(out)
        if not k:
            return df, "No duplicate rows found.", False
        return out, f"Dropped {k} duplicate rows ({n0} → {len(out)} rows).", True

    if name == "fill_missing":
        cols = _cols(df, column) or [c for c in df.columns if df[c].isna().any()]
        method = method or "median"
        parts, total = [], 0
        for c in cols:
            s = df[c]
            m = int(s.isna().sum())
            if m == 0:
                continue
            if s.notna().sum() == 0:
                raise ValueError(f"'{c}' is completely empty, so there is nothing to fill from.")
            num = _numeric(s)
            if method == "value":
                if value is None or str(value) == "":
                    raise ValueError("Tell me which value to fill with.")
                if num:
                    try:
                        fill = float(value)
                    except ValueError:
                        raise ValueError(f"'{value}' isn't a number, and '{c}' is numeric.")
                else:
                    fill = str(value)
                label = f"{fill}"
            elif num and method == "mean":
                fill = s.mean()
                label = f"the mean ({fill:.2f})"
            elif num and method == "zero":
                fill = 0
                label = "0"
            elif num and method == "median":
                fill = s.median()
                label = f"the median ({fill:g})"
            else:
                fill = s.mode().iloc[0]
                label = f"the most common value ({fill})"
            df[c] = s.fillna(fill)
            total += m
            parts.append(f"'{c}' with {label}")
        if not total:
            return df, "No missing values to fill.", False
        shown = "; ".join(parts[:4])
        if len(parts) > 4:
            shown += f"; and {len(parts) - 4} more"
        return df, f"Filled {total} missing values ({shown}).", True

    if name == "drop_missing_rows":
        cols = _cols(df, column)
        out = df.dropna(subset=cols).reset_index(drop=True)
        k = n0 - len(out)
        if not k:
            return df, "No rows with missing values.", False
        where = f"in '{cols[0]}'" if cols else "in any column"
        return out, f"Dropped {k} rows with missing values {where} ({n0} → {len(out)} rows).", True

    if name == "drop_column":
        cols = _cols(df, column)
        if not cols:
            raise ValueError("Tell me which column to drop.")
        return df.drop(columns=cols), f"Dropped column '{cols[0]}'.", True

    if name == "to_numeric":
        cols = _cols(df, column) or [c for c in df.columns if _numeric_like(df[c])]
        parts, bad = [], 0
        for c in cols:
            if not _is_text(df[c]):
                if column is not None and str(column).strip().lower() not in ALL_COLUMNS:
                    return df, f"'{c}' is already numeric.", False
                continue
            before = int(df[c].isna().sum())
            conv = _num_text(df[c])
            bad += int(conv.isna().sum()) - before
            df[c] = conv
            parts.append(f"'{c}'")
        if not parts:
            return df, "No text columns that look like numbers.", False
        extra = f" {bad} values that weren't numbers became missing." if bad > 0 else ""
        return df, f"Converted {', '.join(parts)} to numeric.{extra}", True

    if name in ("trim_text", "standardize_text"):
        cols = _cols(df, column) or [c for c in df.columns if _is_text(df[c])]
        method = method or "common"
        fixed, parts = 0, []
        for c in cols:
            s = df[c]
            if not _is_text(s):
                continue
            t = s.astype(str).str.strip()
            if name == "trim_text":
                mapped = t
            elif method == "lower":
                mapped = t.str.lower()
            elif method == "upper":
                mapped = t.str.upper()
            elif method == "title":
                mapped = t.str.title()
            else:
                norm = t.str.lower()
                common = t.groupby(norm.values).agg(lambda x: x.value_counts().index[0])
                mapped = norm.map(common)
            new = s.where(s.isna(), mapped)
            k = int(((new.astype(str) != s.astype(str)) & s.notna()).sum())
            if k:
                df[c] = new
                fixed += k
                parts.append(f"'{c}'")
        if not fixed:
            return df, "Nothing to fix in the text columns.", False
        if name == "trim_text":
            return df, f"Trimmed extra spaces in {fixed} values ({', '.join(parts[:5])}).", True
        how = {"lower": "lowercase", "upper": "uppercase", "title": "title case"}.get(
            method, "the most common spelling")
        return df, f"Standardized {fixed} values to {how} ({', '.join(parts[:5])}).", True

    if name in ("cap_outliers", "remove_outliers"):
        cols = _cols(df, column)
        if name == "remove_outliers" and not cols:
            raise ValueError("Name the column to remove outliers from.")
        cols = cols or [c for c in df.columns if _numeric(df[c]) and df[c].nunique() > 10]
        parts, total = [], 0
        for c in cols:
            if not _numeric(df[c]):
                raise ValueError(f"'{c}' isn't numeric.")
            lo, hi = _bounds(df[c].dropna())
            mask = (df[c] < lo) | (df[c] > hi)
            k = int(mask.sum())
            if not k:
                continue
            if name == "cap_outliers":
                df[c] = df[c].clip(lo, hi)
            else:
                df = df[~mask].reset_index(drop=True)
            parts.append(f"'{c}' ({k})")
            total += k
        if not total:
            return df, "No outliers found (IQR rule).", False
        if name == "cap_outliers":
            return df, f"Capped {total} outlier values at the IQR limits: {', '.join(parts[:5])}.", True
        return df, f"Removed {total} outlier rows from {', '.join(parts)} ({n0} → {len(df)} rows).", True

    raise ValueError(f"Unknown cleaning operation '{name}'.")


def apply_ops(df, ops):
    """Replays the saved cleaning steps on the original data."""
    for op in ops:
        try:
            df, _, _ = apply_op(df, op)
        except ValueError:
            continue
    return df


def auto_clean(df):
    """Safe fixes only. Returns (ops_applied, cleaned_df)."""
    cur, ops = df, []

    def run(op):
        nonlocal cur
        cur, desc, changed = apply_op(cur, op)
        if changed:
            ops.append(dict(op, desc=desc))

    text_cols = [c for c in cur.columns if _is_text(cur[c])]
    if any(_has_spaces(cur[c]) for c in text_cols):
        run({"operation": "trim_text", "column": "all"})
    if any(_numeric_like(cur[c]) for c in cur.columns):
        run({"operation": "to_numeric", "column": "all"})
    for c in [c for c in cur.columns if _is_text(cur[c]) and _inconsistent(cur[c])]:
        run({"operation": "standardize_text", "column": c, "method": "common"})
    if cur.duplicated().any():
        run({"operation": "drop_duplicates"})
    for c in list(cur.columns):
        share = cur[c].isna().mean()
        if 0 < share <= 0.4 and cur[c].notna().any():
            run({"operation": "fill_missing", "column": c,
                 "method": "median" if _numeric(cur[c]) else "mode"})
    return ops, cur