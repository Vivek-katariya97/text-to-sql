import json
from pathlib import Path
from typing import List

from t2s.prompt import messages

DATA = Path(__file__).resolve().parent.parent / "data"


def load(split: str) -> List[dict]:
    lines = (DATA / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def with_examples(example: dict, shots: List[dict]) -> list:
    """The prompt, with solved examples before it if there are any."""
    system, question = messages(example)
    chat = [system]
    for shot in shots:
        chat += [messages(shot)[1], {"role": "assistant", "content": shot["sql"]}]
    return [*chat, question]


def pick_shots(count: int) -> List[dict]:
    """Short training examples of different types."""
    chosen, types = [], set()
    for row in load("train"):
        if len(chosen) == count:
            break
        if row["type"] not in types and len(row["context"]) < 700:
            types.add(row["type"])
            chosen.append(row)
    return chosen
