import csv
import io
import json
import os
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd

ACCEPTED = ["csv", "tsv", "txt", "json", "jsonl", "ndjson", "xlsx", "xlsm", "xls",
            "parquet", "pdf", "docx", "html", "htm", "xml", "db", "sqlite", "sqlite3"]
MAX_ROWS = 200_000
MAX_PDF_PAGES = 150
COERCE_EXTS = {"pdf", "docx", "html", "htm"}  # text-based sources: turn "1,234" into numbers


# ---------- shared helpers ----------
def _decode(data):
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def dedupe_columns(cols):
    out, seen = [], {}
    for i, c in enumerate(cols):
        if isinstance(c, tuple):
            c = " ".join(str(x) for x in c if not str(x).startswith("Unnamed"))
        name = "" if c is None else str(c).strip()
        if not name or name.lower() == "nan" or name.startswith("Unnamed:"):
            name = f"column_{i + 1}"
        key = name.lower()
        if key in seen:
            seen[key] += 1
            name = f"{name}_{seen[key]}"
        else:
            seen[key] = 1
        out.append(name)
    return out


def stringify_df(df):
    """Lists/dicts become JSON text; mixed-type columns become text."""
    df = df.copy()
    for c in df.columns:
        if not pd.api.types.is_object_dtype(df[c]):
            continue
        s = df[c]
        sample = s.dropna().head(2000)
        if sample.empty:
            continue
        if any(isinstance(v, (list, dict, tuple, set)) for v in sample):
            s = s.map(lambda v: json.dumps(v, default=str)
                      if isinstance(v, (list, dict, tuple, set)) else v)
            df[c] = s
            sample = s.dropna().head(2000)
        if len({type(v) for v in sample}) > 1:
            df[c] = s.map(lambda v: None if (not isinstance(v, str) and pd.isna(v)) else str(v))
    return df


def coerce_numbers(df):
    for c in df.columns:
        s = df[c]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        txt = s.astype(str).str.replace(",", "", regex=False)
        txt = txt.str.replace(r"^[\$€£₹]\s*", "", regex=True).str.strip()
        valid = s.notna() & (txt != "") & (txt.str.lower() != "none")
        if valid.sum() < 3:
            continue
        parsed = pd.to_numeric(txt.where(valid), errors="coerce")
        if parsed[valid].notna().mean() >= 0.9:
            df[c] = parsed
    return df


def _tidy(df, coerce=False):
    df = df.copy()
    df.columns = dedupe_columns(df.columns)
    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if coerce:
        df = coerce_numbers(df)
    return stringify_df(df)


# ---------- readers ----------
def _read_delimited(data, ext):
    text = _decode(data)
    if ext == "tsv":
        sep = "\t"
    else:
        try:
            sep = csv.Sniffer().sniff(text[:5000], delimiters=",;\t|").delimiter
        except csv.Error:
            sep = ","
    try:
        return pd.read_csv(io.StringIO(text), sep=sep)
    except pd.errors.ParserError:
        return pd.read_csv(io.StringIO(text), sep=sep, engine="python", on_bad_lines="skip")


def _find_records(obj, depth=0):
    if isinstance(obj, list):
        return obj if obj and all(isinstance(x, dict) for x in obj) else None
    best = None
    if isinstance(obj, dict) and depth < 3:
        for v in obj.values():
            r = _find_records(v, depth + 1)
            if r is not None and (best is None or len(r) > len(best)):
                best = r
    return best


def _json_to_df(obj):
    recs = _find_records(obj)
    if recs is not None:
        return pd.json_normalize(recs)
    if isinstance(obj, list):
        return pd.DataFrame({"value": obj})
    if isinstance(obj, dict):
        if obj and all(isinstance(v, list) for v in obj.values()) \
                and len({len(v) for v in obj.values()}) == 1:
            return pd.DataFrame(obj)
        return pd.json_normalize(obj)
    return pd.DataFrame({"value": [obj]})


def _read_json(data):
    text = _decode(data).strip()
    try:
        return _json_to_df(json.loads(text))
    except json.JSONDecodeError:
        try:
            return pd.read_json(io.StringIO(text), lines=True)
        except ValueError:
            raise ValueError("I couldn't parse this JSON file.")


def _read_excel(stem, data):
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
    return {(stem if len(sheets) == 1 else f"{stem} - {sh}"): df
            for sh, df in sheets.items()}


def _is_num(x):
    try:
        float(str(x).replace(",", "").strip())
        return True
    except ValueError:
        return False


def _looks_like_header(row):
    cells = [("" if c is None else str(c).strip()) for c in row]
    filled = [c for c in cells if c]
    return (len(filled) >= max(2, int(0.7 * len(cells)))
            and not any(_is_num(c) for c in filled))


def _tables_to_frames(stem, tables):
    """Turns raw row lists (from PDF or Word tables) into DataFrames.
    Tables with the same header (continued on the next page) are merged."""
    groups = []
    for t in tables:
        if not t:
            continue
        ncol = max(len(r) for r in t)
        rows = []
        for r in t:
            r = [(c.strip() if isinstance(c, str) else c) for c in r] + [None] * (ncol - len(r))
            rows.append([None if (isinstance(c, str) and c == "") else c for c in r])
        if _looks_like_header(rows[0]) and len(rows) >= 2:
            cols = dedupe_columns(rows[0])
            low = [c.lower() for c in cols]
            g = next((g for g in groups if [c.lower() for c in g["cols"]] == low), None)
            if g is None:
                groups.append({"cols": cols, "rows": rows[1:]})
            else:
                g["rows"] += rows[1:]
        else:
            g = next((g for g in reversed(groups) if len(g["cols"]) == ncol), None)
            if g is None:
                groups.append({"cols": dedupe_columns([None] * ncol), "rows": rows})
            else:
                g["rows"] += rows
    frames = {}
    for i, g in enumerate(groups, 1):
        frames[stem if len(groups) == 1 else f"{stem} - table {i}"] = \
            pd.DataFrame(g["rows"], columns=g["cols"])
    return frames


def _read_pdf(stem, data, notes):
    try:
        import pdfplumber
    except ImportError:
        raise ValueError("PDF support needs the 'pdfplumber' package (pip install pdfplumber).")
    tables = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        pages = pdf.pages[:MAX_PDF_PAGES]
        if len(pdf.pages) > MAX_PDF_PAGES:
            notes.append(f"Only the first {MAX_PDF_PAGES} pages were read.")
        for page in pages:
            tables += page.extract_tables() or []
        frames = _tables_to_frames(stem, tables)
        if frames:
            return frames
        lines = []
        for pno, page in enumerate(pages, 1):
            for ln in (page.extract_text() or "").splitlines():
                if ln.strip():
                    lines.append((pno, ln.strip()))
    if not lines:
        raise ValueError("No tables or selectable text found in this PDF. "
                         "Scanned PDFs (images) need OCR, which isn't supported.")
    notes.append("No tables found in the PDF, so I loaded its text lines instead (page, text).")
    return {stem: pd.DataFrame(lines, columns=["page", "text"])}


def _read_docx(stem, data, notes):
    try:
        from docx import Document
    except ImportError:
        raise ValueError("Word support needs the 'python-docx' package (pip install python-docx).")
    doc = Document(io.BytesIO(data))
    tables = [[[c.text.strip() for c in row.cells] for row in t.rows] for t in doc.tables]
    frames = _tables_to_frames(stem, tables)
    if frames:
        return frames
    paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    if not paras:
        raise ValueError("No tables or text found in this Word file.")
    notes.append("No tables found in the Word file, so I loaded its paragraphs instead.")
    return {stem: pd.DataFrame({"paragraph": paras})}


def _read_html(stem, data):
    tables = pd.read_html(io.StringIO(_decode(data)))
    return {(stem if len(tables) == 1 else f"{stem} - table {i}"): t
            for i, t in enumerate(tables, 1)}


def _read_sqlite(data):
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        f.write(data)
        path = f.name
    frames = {}
    try:
        con = sqlite3.connect(path)
        try:
            names = [r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
            for t in names:
                safe = t.replace('"', '""')
                frames[t] = pd.read_sql_query(f'SELECT * FROM "{safe}" LIMIT {MAX_ROWS}', con)
        finally:
            con.close()
    finally:
        os.remove(path)
    return frames


# ---------- main entry ----------
def load_file(filename, data):
    """Returns ({dataset name: DataFrame}, [notes]). Raises ValueError for unusable files."""
    ext = Path(filename).suffix.lower().lstrip(".")
    stem = Path(filename).stem
    notes = []

    if ext in ("csv", "tsv", "txt"):
        frames = {stem: _read_delimited(data, ext)}
    elif ext in ("json", "jsonl", "ndjson"):
        frames = {stem: _read_json(data)}
    elif ext in ("xlsx", "xlsm", "xls"):
        frames = _read_excel(stem, data)
    elif ext == "parquet":
        frames = {stem: pd.read_parquet(io.BytesIO(data))}
    elif ext == "pdf":
        frames = _read_pdf(stem, data, notes)
    elif ext == "docx":
        frames = _read_docx(stem, data, notes)
    elif ext in ("html", "htm"):
        frames = _read_html(stem, data)
    elif ext == "xml":
        frames = {stem: pd.read_xml(io.BytesIO(data))}
    elif ext in ("db", "sqlite", "sqlite3"):
        frames = _read_sqlite(data)
    else:
        raise ValueError(f"Unsupported file type '.{ext}'. Supported: {', '.join(ACCEPTED)}.")

    out = {}
    for name, df in frames.items():
        df = _tidy(df, coerce=ext in COERCE_EXTS)
        if df.empty or df.shape[1] == 0:
            notes.append(f"Skipped '{name}' because it has no data.")
            continue
        if len(df) > MAX_ROWS:
            notes.append(f"'{name}' has {len(df):,} rows; only the first {MAX_ROWS:,} are used.")
            df = df.head(MAX_ROWS)
        out[name] = df
    if not out:
        raise ValueError("No tabular data found in this file.")
    return out, notes