"""SQL checks built on the sqlite3 standard library (no GPU or ML packages needed)."""
import random
import re
import sqlite3
from collections import Counter

_QUOTED = re.compile(r"""('(?:[^']|'')*'|"(?:[^"]|"")*")""")


def extract_sql(text: str) -> str:
    """Pull a single SQL statement out of a model reply."""
    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    if fence:
        text = fence.group(1)
    start = re.search(r"\b(select|with)\b", text, re.I)
    if start:
        text = text[start.start():]
    # Cut at the first semicolon or blank line that is outside a quoted string.
    parts = _QUOTED.split(text)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            cut = re.search(r";|\n\s*\n", part)
            if cut:
                out.append(part[:cut.start()])
                break
        out.append(part)
    return "".join(out).strip()


def normalize(sql: str) -> str:
    """Ignore case, spacing and quote style, but keep the contents of string values."""
    parts = _QUOTED.split(sql.strip().rstrip(";"))
    for i, part in enumerate(parts):
        if i % 2:
            parts[i] = "'" + part[1:-1] + "'"
        else:
            part = re.sub(r"\s+", " ", part.lower())
            parts[i] = re.sub(r"\s*([(),=<>!])\s*", r"\1", part)
    return "".join(parts).strip()


def build_db(schema: str) -> sqlite3.Connection:
    """Create an in-memory database. Only CREATE TABLE statements are accepted."""
    db = sqlite3.connect(":memory:")
    statements = [s.strip() for s in schema.split(";") if s.strip()]
    if not statements:
        raise sqlite3.Error("empty schema")
    for statement in statements:
        if not re.match(r"create\s+table\b", statement, re.I):
            raise sqlite3.Error("schema may only contain CREATE TABLE")
        db.execute(statement)
    return db


def is_valid(sql: str, schema: str) -> bool:
    """True if the query is a read query that compiles against the schema."""
    if not re.match(r"\s*(select|with)\b", sql, re.I):
        return False
    try:
        db = build_db(schema)
        db.execute("EXPLAIN " + sql)
        return True
    except (sqlite3.Error, sqlite3.Warning):
        return False
    finally:
        if "db" in locals():
            db.close()


def _literals(sql: str):
    strings = [m[1:-1] for m in _QUOTED.findall(sql)]
    numbers = [float(n) if "." in n else int(n)
               for n in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", _QUOTED.sub(" ", sql))]
    return strings, numbers


def _fill(db, gold: str, seed: int, rows: int = 40):
    """Insert random rows, reusing values from the gold query so filters can match."""
    rng = random.Random(seed)
    strings, numbers = _literals(gold)
    text_pool = strings + ["alpha", "beta", "gamma"]
    num_pool = numbers + [n + d for n in numbers for d in (-1, 1)] + [0, 1, 2, 7, 100]
    tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    for table in tables:
        columns = db.execute(f'PRAGMA table_info("{table}")').fetchall()
        marks = ",".join("?" * len(columns))
        for _ in range(rows):
            values = []
            for column in columns:
                numeric = re.search(r"int|real|num|dec|float|doub", column[2], re.I)
                values.append(rng.choice(num_pool if numeric else text_pool))
            db.execute(f'INSERT INTO "{table}" VALUES ({marks})', values)


def _run(db, sql: str):
    steps = [0]

    def stop_runaway():
        steps[0] += 1
        return steps[0] > 2000  # a true value aborts the query

    db.set_progress_handler(stop_runaway, 1000)
    return db.execute(sql).fetchmany(5000)


def execution_match(pred: str, gold: str, schema: str, seeds=(0, 1, 2)) -> bool:
    """Do both queries return the same rows on several randomly filled databases?

    This is an approximation: two different queries can agree on random data.
    """
    if not is_valid(pred, schema):
        return False
    ordered = bool(re.search(r"\border\s+by\b", gold, re.I))
    for seed in seeds:
        try:
            db = build_db(schema)
            _fill(db, gold, seed)
            expected, got = _run(db, gold), _run(db, pred)
        except (sqlite3.Error, sqlite3.Warning, OverflowError):
            return False
        finally:
            if "db" in locals():
                db.close()
        same = expected == got if ordered else Counter(expected) == Counter(got)
        if not same:
            return False
    return True
