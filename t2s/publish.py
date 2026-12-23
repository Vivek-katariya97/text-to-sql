"""Upload the adapter to Hugging Face: python -m t2s.publish your-name/model-name

Log in first with `hf auth login`, or notebook_login() in Colab.
"""

import argparse
import json
from pathlib import Path

from t2s.report import NAMES, report
from t2s.train import BASE_MODEL

CARD = """---
base_model: {base}
library_name: peft
license: apache-2.0
datasets: [gretelai/synthetic_text_to_sql]
pipeline_tag: text-generation
tags: [text-to-sql, lora, sqlite]
language: en
---

# Text-to-SQL for SQLite

A LoRA adapter for [{base}](https://huggingface.co/{base}) that turns a question and table definitions into one
SQLite query. Trained on {examples} examples for {epochs} epochs ({minutes} minutes on {gpu}).

## Results

Each query was run on the example database and three larger variations. It counts only if the rows match on all four.

{table}

## Use it

```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

model = AutoPeftModelForCausalLM.from_pretrained("{repo}", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("{repo}")
messages = [
    {{"role": "system", "content": "{system}"}},
    {{"role": "user", "content": "Tables:\\nCREATE TABLE sales (city TEXT, amount INT);\\n\\n"
                                 "Question: Total sales in Pune?"}},
]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
output = model.generate(**inputs.to(model.device), max_new_tokens=256, do_sample=False)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Limits

- Trained and tested on synthetic questions with small, tidy schemas. Real databases are harder.
- It can write queries that run but answer the wrong question. Check them, and use a read-only connection.

Code, data and every prediction: {code}
"""


def card(repo: str, code: str) -> str:
    from t2s.prompt import SYSTEM

    log = json.loads(Path("results/training.json").read_text(encoding="utf-8"))
    results = [json.loads(Path(f"results/{n}.json").read_text(encoding="utf-8")) for n in NAMES]
    return CARD.format(base=BASE_MODEL, repo=repo, code=code, system=SYSTEM, table=report(results).split("\n\n")[0],
                       **{k: log[k] for k in ("examples", "epochs", "minutes", "gpu")})


if __name__ == "__main__":
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("--adapter", default="output/adapter")
    parser.add_argument("--code", default="https://github.com/Vivek-katariya97/text-to-sql")
    args = parser.parse_args()
    (Path(args.adapter) / "README.md").write_text(card(args.repo, args.code), encoding="utf-8")
    api = HfApi()
    api.create_repo(args.repo, exist_ok=True)
    api.upload_folder(repo_id=args.repo, folder_path=args.adapter, commit_message="Add LoRA adapter")
    print(f"https://huggingface.co/{args.repo}")
