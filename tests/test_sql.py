import json

import pytest

from t2s.data import load
from t2s.prompt import messages, schema_of
from t2s.report import interval, p_value, report
from t2s.sql import Database, check, extract_sql, is_ordered

SHOP = """CREATE TABLE sales (id INT, city TEXT, amount INT, day DATE);
INSERT INTO sales VALUES (1, 'Pune', 10, '2024-01-05'), (2, 'Delhi; old', 30, '2024-02-05'),
(3, 'Pune', 20, '2024-03-05');
CREATE TABLE people (id INT PRIMARY KEY, name TEXT); INSERT INTO people VALUES (1, 'Asha'), (2, 'Ben');"""
PUNE = "SELECT SUM(amount) FROM sales WHERE city = 'Pune'"


@pytest.mark.parametrize("sql, expected", [
    (PUNE, "correct"),
    ("SELECT TOTAL(s.amount) AS x FROM sales s WHERE s.city LIKE 'pune'", "correct"),
    ("SELECT SUM(amount) FROM sales WHERE id <> 2", "wrong"),  # right on the three sample rows only
    ("SELECT 30", "wrong"), ("SELECT SUM(amount) FROM sales", "wrong"),
    ("SELECT nothing FROM sales", "error"), ("", "wrong"), ("DROP TABLE sales", "error"),
    ("SELECT zeroblob(2000000000)", "error"), ("ATTACH 'x.db' AS x", "error"),
    ("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) FROM n", "error"),
])
def test_check(sql, expected):
    assert check(SHOP, PUNE, sql) == expected


def test_order_matters_only_when_asked_for():
    up, down = "SELECT id FROM people ORDER BY id", "SELECT id FROM people ORDER BY id DESC"
    assert check(SHOP, up, down) == "wrong"
    assert check(SHOP, "SELECT id FROM people", down) == "correct"
    assert not is_ordered("SELECT * FROM (SELECT id FROM a ORDER BY id)")
    assert not is_ordered("SELECT 'order by' FROM a") and is_ordered("SELECT a FROM (SELECT 1) ORDER  BY a")


def test_variations_are_different_but_repeatable():
    def rows(seed):
        return Database(SHOP, seed).run("SELECT * FROM sales")
    assert rows(1) == rows(1) != rows(2) and len(rows(1)) == 28
    people = Database(SHOP, 1).run("SELECT id FROM people")
    assert len(people) == len(set(people)) > 2


@pytest.mark.parametrize("answer", [
    "SELECT 1;", "```sql\nSELECT 1;\n```", "Here you go:\n```\nSELECT 1\n```\nIt works.", "Sure! SELECT 1; Enjoy",
    "```sql\nSELECT 1",
])
def test_extract_sql(answer):
    assert extract_sql(answer) == "SELECT 1"


def test_prompt_hides_the_rows():
    schema = schema_of(SHOP)
    assert schema.count("CREATE TABLE") == 2 and "INSERT" not in schema and "Pune" not in schema
    assert "Asha" not in json.dumps(messages({"context": SHOP, "question": "Who?"}))


def test_shipped_data():
    splits = {name: load(name) for name in ("train", "validation", "test")}
    assert {k: len(v) for k, v in splits.items()} == {"train": 8000, "validation": 200, "test": 500}
    for field in ("question", "sql"):
        test = {r[field].lower() for r in splits["test"]}
        assert not test & {r[field].lower() for r in splits["train"] + splits["validation"]}
    schemas = {schema_of(r["context"]).lower() for r in splits["test"]}
    assert not schemas & {schema_of(r["context"]).lower() for r in splits["train"]}
    assert all(check(r["context"], r["sql"], r["sql"]) == "correct" for r in splits["test"])


def test_report():
    def result(name, marks):
        predictions = [{"id": i, "type": "basic SQL", "result": m} for i, m in enumerate(marks)]
        return {"name": name, "correct": marks.count("correct"), "errors": marks.count("error"),
                "total": len(marks), "predictions": predictions}
    text = report([result("base", ["wrong", "error", "correct"]), result("tuned", ["correct", "correct", "wrong"])])
    assert "| base | 1/3 (33.3%)" in text and "| base | 2 | 1 | 1 |" in text
    with pytest.raises(SystemExit):
        report([result("a", ["wrong"]), result("b", ["wrong", "wrong"])])
    assert p_value(8, 1) == pytest.approx(0.0390625) and round(interval(8, 10)[0], 3) == 0.49


def test_notebook_only_uses_options_that_exist():
    import re
    from pathlib import Path

    root = Path(__file__).parent.parent
    cells = json.loads((root / "train.ipynb").read_text(encoding="utf-8"))["cells"]
    text = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code").replace("\\\n", " ")
    commands = re.findall(r"python -m t2s\.(\w+)([^&\n]*)", text)
    assert {name for name, _ in commands} == {"train", "evaluate", "report", "publish"}
    for name, options in commands:
        source = (root / "t2s" / f"{name}.py").read_text(encoding="utf-8")
        assert all(f'"{option}"' in source for option in re.findall(r"--[\w-]+", options)), (name, options)
