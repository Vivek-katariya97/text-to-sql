"""Compare the saved results: python -m t2s.report"""

import json
from math import comb, sqrt
from pathlib import Path

NAMES = ["base", "base-3-shot", "tuned"]


def interval(correct: int, total: int, z: float = 1.96) -> tuple:
    """95% Wilson interval."""
    p, scale = correct / total, 1 + z * z / total
    centre = (p + z * z / (2 * total)) / scale
    margin = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / scale
    return centre - margin, centre + margin


def p_value(fixed: int, broke: int) -> float:
    """Exact McNemar test on the questions where the two models differ."""
    n = fixed + broke
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(fixed, broke) + 1)) / 2**n) if n else 1.0


def report(results: list) -> str:
    if len({tuple(p["id"] for p in r["predictions"]) for r in results}) != 1:
        raise SystemExit("These results are for different questions, so they cannot be compared")
    lines = ["| Model | Correct | 95% range | Did not run |", "|---|---|---|---|"]
    for r in results:
        low, high = interval(r["correct"], r["total"])
        lines.append(f"| {r['name']} | {r['correct']}/{r['total']} ({r['correct'] / r['total']:.1%}) | "
                     f"{low:.1%}–{high:.1%} | {r['errors']} |")
    right = [{p["id"]: p["result"] == "correct" for p in r["predictions"]} for r in results]
    lines += ["", "| Compared with the last model | It fixed | It broke | p-value |", "|---|---|---|---|"]
    for r, before in zip(results[:-1], right[:-1], strict=True):
        fixed = sum(right[-1][i] and not ok for i, ok in before.items())
        broke = sum(ok and not right[-1][i] for i, ok in before.items())
        lines.append(f"| {r['name']} | {fixed} | {broke} | {p_value(fixed, broke):.2g} |")
    kinds = sorted({p["type"] for p in results[0]["predictions"]},
                   key=lambda k: -sum(p["type"] == k for p in results[0]["predictions"]))
    names = " | ".join(r["name"] for r in results)
    lines += ["", f"| Question type | {names} |", "|---" * (len(results) + 1) + "|"]
    for kind in kinds:
        cells = []
        for r in results:
            mine = [p["result"] == "correct" for p in r["predictions"] if p["type"] == kind]
            cells.append(f"{sum(mine)}/{len(mine)}")
        lines.append(f"| {kind.replace('_', ' ')} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    found = [Path(f"results/{name}.json") for name in NAMES]
    text = report([json.loads(p.read_text(encoding="utf-8")) for p in found if p.exists()])
    Path("results/README.md").write_text(text, encoding="utf-8")
    print(text)
