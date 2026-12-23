"""The same prompt is used for training, the base model and the tuned model."""

import re

SYSTEM = "You write SQLite queries. Reply with one SQL query and nothing else."


def schema_of(script: str) -> str:
    """Only the CREATE statements. The rows are hidden, or the model could read answers from them."""
    without_text = re.sub(r"'(?:[^']|'')*'", lambda m: "'" + "x" * (len(m.group()) - 2) + "'", script)
    statements, start = [], 0
    for match in re.finditer(";|$", without_text):  # semicolons inside quotes are masked above
        statement = script[start:match.start()].strip()
        start = match.end()
        if re.match(r"create\b", statement, re.I):
            statements.append(statement + ";")
    return "\n".join(statements)


def messages(example: dict) -> list:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Tables:\n{schema_of(example['context'])}\n\nQuestion: {example['question']}"},
    ]
