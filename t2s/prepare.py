"""Build data/*.jsonl from the public dataset: python -m t2s.prepare

Only needed to change the data. The prepared files are in the repository.
"""

import json
import random
import re
import sqlite3
import urllib.request
from collections import Counter
from pathlib import Path

from t2s.prompt import schema_of
from t2s.sql import databases

REVISION = "740ab236e64503fba51be1101df7a1be83bf455d"
URL = f"https://huggingface.co/datasets/gretelai/synthetic_text_to_sql/resolve/{REVISION}/synthetic_text_to_sql_"
SIZES = {"train": 8000, "validation": 200, "test": 500}
# These give a different answer every day or every run.
UNSTABLE = re.compile(
    r"\b(now|curdate|current_date|current_time|current_timestamp|random|rand|getdate|localtime)\b", re.I)


def usable(row: dict) -> bool:
    """Keep read-only questions whose own query runs in SQLite and returns something."""
    sql, script = row["sql"].strip(), row["sql_context"]
    if not re.match(r"(select|with)\b", sql, re.I) or UNSTABLE.search(sql) or len(script) > 4000:
        return False
    if sql.rstrip("; \n").count(";"):
        return False
    # Some queries filter on a name the question never mentions. Nobody could guess those.
    question = row["sql_prompt"].lower()
    if any(re.search("[a-z]", text, re.I) and text.strip("% ").lower() not in question
           for text in re.findall(r"'((?:[^']|'')*)'", sql)):
        return False
    dbs = []
    try:
        dbs = databases(script)
        rows = [db.run(sql) for db in dbs]
    except (sqlite3.Error, sqlite3.Warning, OverflowError):
        return False
    finally:
        for db in dbs:
            db.close()
    return bool(schema_of(script)) and any(v is not None for row in rows[0] for v in row)


def key(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def convert(row: dict) -> dict:
    return {"id": row["id"], "type": row["sql_complexity"], "question": row["sql_prompt"].strip(),
            "context": row["sql_context"].strip(), "sql": row["sql"].strip()}


def read(split: str, cache: Path) -> list:
    import pyarrow.parquet as parquet

    path = cache / f"{split}.parquet"
    if not path.exists():
        cache.mkdir(exist_ok=True)
        urllib.request.urlretrieve(f"{URL}{split}.snappy.parquet", path)
    return parquet.read_table(path).to_pylist()


def take(rows: list, count: int, seen: set) -> list:
    """The first usable rows whose question and tables have not been used before."""
    chosen = []
    for row in rows:
        keys = {key(row["sql_prompt"]), key(schema_of(row["sql_context"])), key(row["sql"])}
        if keys & seen or not usable(row):
            continue
        seen |= keys
        chosen.append(convert(row))
        if len(chosen) == count:
            return chosen
    raise SystemExit(f"Only {len(chosen)} usable rows")


def main():
    train, test = (read(split, Path("data-raw")) for split in ("train", "test"))
    rng = random.Random(0)
    rng.shuffle(train)
    rng.shuffle(test)
    # Test first: training rows that share a question, a schema or a query with it are then skipped.
    seen = set()
    splits = {"test": take(test, SIZES["test"], seen)}
    rest = take(train, SIZES["validation"] + SIZES["train"], seen)
    splits["validation"], splits["train"] = rest[:SIZES["validation"]], rest[SIZES["validation"]:]
    for name, rows in splits.items():
        with open(f"data/{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        print(name, len(rows), dict(Counter(r["type"] for r in rows)))


if __name__ == "__main__":
    main()
