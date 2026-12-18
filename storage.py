import os
import re
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url

from loaders import dedupe_columns, stringify_df

META = "_chatbot_meta"
MAX_ROWS = 200_000
DEFAULT_URL = "sqlite:///chatbot.db"
_WRITABLE = {}


def db_url():
    """DATABASE_URL from Streamlit secrets, then the environment, else a local SQLite file."""
    url = None
    try:
        import streamlit as st
        url = st.secrets.get("DATABASE_URL")
    except Exception:
        url = None
    url = str(url or os.environ.get("DATABASE_URL") or DEFAULT_URL).strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    return url


def _q(engine, name):
    return engine.dialect.identifier_preparer.quote(name)


def _ensure_meta(engine):
    try:
        with engine.begin() as c:
            c.execute(text(
                f"CREATE TABLE IF NOT EXISTS {META} (table_name VARCHAR(255) PRIMARY KEY, "
                "source VARCHAR(500), created_at VARCHAR(40))"))
        return True
    except Exception:
        return False


def make_engine():
    url = db_url()
    backend = make_url(url).get_backend_name()
    kwargs = {"pool_pre_ping": True, "pool_recycle": 300}
    if backend == "sqlite":
        kwargs["connect_args"] = {"check_same_thread": False}
    elif backend == "postgresql":
        kwargs["connect_args"] = {"connect_timeout": 10}
    engine = create_engine(url, **kwargs)
    with engine.connect() as c:
        c.execute(text("SELECT 1"))
    _WRITABLE[id(engine)] = _ensure_meta(engine)
    return engine


def is_writable(engine):
    return bool(_WRITABLE.get(id(engine), False))


def is_sqlite(engine):
    return engine.url.get_backend_name() == "sqlite"


def describe(engine):
    u = engine.url
    name = u.get_backend_name()
    if name == "sqlite":
        return f"SQLite · {u.database or 'memory'}"
    label = {"postgresql": "PostgreSQL", "mysql": "MySQL", "mariadb": "MariaDB"}.get(name, name)
    return f"{label} · {u.database} @ {u.host}"


def app_tables(engine):
    if not is_writable(engine):
        return set()
    try:
        with engine.connect() as c:
            return {r[0] for r in c.execute(text(f"SELECT table_name FROM {META}"))}
    except Exception:
        return set()


def table_info(engine):
    insp = inspect(engine)
    mine = app_tables(engine)
    out = []
    for t in sorted(insp.get_table_names()):
        if t == META or t.startswith("sqlite_"):
            continue
        try:
            cols = len(insp.get_columns(t))
            with engine.connect() as c:
                rows = c.execute(text(f"SELECT COUNT(*) FROM {_q(engine, t)}")).scalar()
        except Exception:
            continue
        out.append({"table": t, "rows": int(rows or 0), "columns": cols, "mine": t in mine})
    return out


def load_table(engine, table, limit=MAX_ROWS):
    q = _q(engine, table)
    with engine.connect() as c:
        total = int(c.execute(text(f"SELECT COUNT(*) FROM {q}")).scalar() or 0)
        df = pd.read_sql_query(text(f"SELECT * FROM {q} LIMIT {int(limit)}"), c)
    return df, total


def slug(name):
    s = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_") or "table"
    if s[0].isdigit():
        s = "t_" + s
    return s[:50]


def save_df(engine, df, name, source="", overwrite=False):
    """Saves a dataframe as a NEW table and returns its name. Existing tables are only
    replaced if this app created them and overwrite is True."""
    if not is_writable(engine):
        raise ValueError("This database connection is read-only.")
    existing = set(inspect(engine).get_table_names())
    mine = app_tables(engine)
    base = slug(name)
    table = base
    if table in existing and not (overwrite and table in mine):
        i = 2
        while f"{base}_{i}" in existing:
            i += 1
        table = f"{base}_{i}"

    out = stringify_df(df)
    out.columns = dedupe_columns([str(c)[:60] for c in out.columns])
    per_stmt = 900 if is_sqlite(engine) else 30000
    chunk = max(1, per_stmt // max(1, out.shape[1]))
    out.to_sql(table, engine, index=False,
               if_exists="replace" if table in existing else "fail",
               chunksize=chunk, method="multi")

    with engine.begin() as c:
        c.execute(text(f"DELETE FROM {META} WHERE table_name = :t"), {"t": table})
        c.execute(text(f"INSERT INTO {META} (table_name, source, created_at) "
                       "VALUES (:t, :s, :d)"),
                  {"t": table, "s": str(source)[:500],
                   "d": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    return table


def delete_table(engine, table):
    if table not in app_tables(engine):
        raise ValueError("I only delete tables that this app created.")
    with engine.begin() as c:
        c.execute(text(f"DROP TABLE IF EXISTS {_q(engine, table)}"))
        c.execute(text(f"DELETE FROM {META} WHERE table_name = :t"), {"t": table})