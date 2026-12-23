"""Run queries safely and decide whether two of them give the same result."""

import random
import re
import sqlite3
import time
from datetime import date, timedelta
from typing import List, Optional

READ_ONLY = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
MAX_ROWS = 1000


class Database:
    """An in-memory database that model-written SQL can read but not change."""

    def __init__(self, script: str, seed: Optional[int] = None):
        """With a seed, made-up rows are added, so each seed gives a different database."""
        self.db = sqlite3.connect(":memory:")
        self.db.executescript(script)
        if seed is not None:
            for table in self.tables():
                self._add_rows(table, random.Random(f"{seed} {table}"))
            self.db.commit()
        self.db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)  # no giant strings
        self.db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in READ_ONLY else sqlite3.SQLITE_DENY)

    def _add_rows(self, table: str, rng: random.Random, count: int = 25):
        cursor = self.db.execute(f'SELECT * FROM "{table}"')
        names, rows = [c[0] for c in cursor.description], cursor.fetchall()
        if not rows:
            return
        columns = [[v for v in column if v is not None] or [None] for column in zip(*rows, strict=True)]
        slots = ",".join("?" * len(names))
        for i in range(count):
            new = [_similar(rng, name, values, i) for name, values in zip(names, columns, strict=True)]
            self.db.execute(f'INSERT OR IGNORE INTO "{table}" VALUES ({slots})', new)  # skips duplicate keys

    def tables(self) -> List[str]:
        return [r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]

    def run(self, sql: str, seconds: float = 2) -> List[tuple]:
        deadline = time.monotonic() + seconds
        self.db.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        rows = self.db.execute(sql).fetchmany(MAX_ROWS + 1)
        if len(rows) > MAX_ROWS:
            raise sqlite3.Error("too many rows")
        return rows

    def close(self):
        self.db.close()


def _similar(rng: random.Random, name: str, values: list, i: int):
    """A believable new value for a column. Ids are often reused so that joins still find matches."""
    value = rng.choice(values)
    is_id = re.search(r"(^|_)id$|[a-z]Id$|ID$", name) is not None
    if is_id:
        return value if rng.random() < 0.6 or not isinstance(value, int) else max(
            v for v in values if isinstance(v, int)) + i + 1
    if isinstance(value, (int, float)) and rng.random() < 0.8:
        numbers = [v for v in values if isinstance(v, (int, float))]
        low, high = min(numbers), max(numbers)
        spread = max(high - low, abs(high) * 0.2, 2)
        new = rng.uniform(low - spread / 2 if low < 0 else max(0, low - spread / 2), high + spread / 2)
        return round(new) if isinstance(value, int) else round(new, 2)
    if isinstance(value, str):
        if re.fullmatch(r"\d{4}-\d\d-\d\d", value):
            try:
                return (date.fromisoformat(value) + timedelta(days=rng.randint(-400, 400))).isoformat()
            except ValueError:
                return value
        if rng.random() < 0.25:
            return f"Other {rng.randint(1, 5)}"
    return value


def databases(script: str) -> List[Database]:
    """The original and three larger variations. The sample tables have only a few rows, so on its own the
    original often gives the right answer to a wrong query."""
    return [Database(script), *(Database(script, seed) for seed in (1, 2, 3))]


def _value(value):
    if isinstance(value, (int, float)):
        return round(float(value), 4)
    return value


def same_rows(expected: List[tuple], actual: List[tuple], ordered: bool) -> bool:
    """Column names do not matter. Row order matters only if the question's own query sorts."""
    a, b = ([tuple(_value(v) for v in row) for row in rows] for rows in (expected, actual))
    if ordered:
        return a == b
    return sorted(a, key=repr) == sorted(b, key=repr)


def is_ordered(sql: str) -> bool:
    """True if the outermost query has ORDER BY."""
    depth, outer = 0, []
    for char in re.sub(r"'(?:[^']|'')*'", "''", sql):
        depth += (char == "(") - (char == ")")
        if depth == 0:
            outer.append(char)
    return re.search(r"\border\s+by\b", "".join(outer), re.I) is not None


def check(script: str, expected_sql: str, sql: str) -> str:
    """Returns "correct", "wrong" or "error"."""
    dbs = databases(script)
    try:
        for db in dbs:
            expected = db.run(expected_sql)
            try:
                actual = db.run(sql)
            except (sqlite3.Error, sqlite3.Warning, ValueError, UnicodeError):
                return "error"
            if not same_rows(expected, actual, is_ordered(expected_sql)):
                return "wrong"
        return "correct"
    finally:
        for db in dbs:
            db.close()


def extract_sql(answer: str) -> str:
    """Take the query out of a reply, so chatty models are not marked down for formatting."""
    if fence := re.search(r"```(?:\w+)?\s*\n?(.*?)(?:```|$)", answer, re.S):
        answer = fence.group(1)
    if start := re.search(r"\b(select|with)\b", answer, re.I):
        answer = answer[start.start():]
    return answer.split(";")[0].strip()
