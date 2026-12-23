"""Write SQL for the test questions, run it and count correct results.

    python -m t2s.evaluate --name base
    python -m t2s.evaluate --name base-3-shot --shots 3
    python -m t2s.evaluate --name tuned --adapter output/adapter
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from t2s.data import load, pick_shots, with_examples
from t2s.sql import check, extract_sql
from t2s.train import BASE_MODEL, REVISION


def load_model(base: str, adapter: str | None):
    gpu = torch.cuda.is_available()
    revision = REVISION if base == BASE_MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        base, revision=revision, dtype=torch.float16 if gpu else torch.float32, device_map={"": 0} if gpu else None)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return tokenizer, model.eval()


@torch.inference_mode()
def generate(tokenizer, model, chats: list, batch: int, max_new_tokens: int = 256) -> list:
    config = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                              eos_token_id=tokenizer.eos_token_id)
    prompts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))  # similar lengths together, longest first
    answers = [""] * len(prompts)
    for start in range(0, len(order), batch):
        ids = order[start:start + batch]
        inputs = tokenizer([prompts[i] for i in ids], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(model.device)
        output = model.generate(**inputs, generation_config=config)[:, inputs["input_ids"].shape[1]:]
        for i, text in zip(ids, tokenizer.batch_decode(output, skip_special_tokens=True), strict=True):
            answers[i] = text
        print(f"{min(start + batch, len(order))}/{len(order)}", flush=True)
    return answers


def evaluate(args) -> dict:
    rows, shots = load(args.split)[:args.limit], pick_shots(args.shots)
    tokenizer, model = load_model(args.base, args.adapter)
    answers = generate(tokenizer, model, [with_examples(r, shots) for r in rows], args.batch)
    predictions = []
    for row, answer in zip(rows, answers, strict=True):
        sql = extract_sql(answer)
        predictions.append({"id": row["id"], "type": row["type"], "question": row["question"],
                            "expected": row["sql"], "sql": sql, "result": check(row["context"], row["sql"], sql)})
    counts = Counter(p["result"] for p in predictions)
    result = {"name": args.name, "base": args.base, "shots": args.shots, "tuned": bool(args.adapter),
              "split": args.split, "total": len(predictions), "correct": counts["correct"],
              "errors": counts["error"], "predictions": predictions}
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{args.name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{args.name}: {result['correct']}/{result['total']} correct, {result['errors']} did not run")
    return result


def parse(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--base", default=BASE_MODEL)
    parser.add_argument("--adapter")
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--limit", type=int)
    return parser.parse_args(argv)


if __name__ == "__main__":
    evaluate(parse())
