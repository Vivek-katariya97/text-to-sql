"""Fine-tune with LoRA: python -m t2s.train

The original weights stay frozen and small extra matrices are trained, so it fits on a free GPU.
"""

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from t2s.data import load
from t2s.prompt import messages

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
IGNORE = -100


def encode(tokenizer, example: dict, max_tokens: int) -> dict | None:
    """Only the SQL counts towards the loss. The model is not trained to write questions."""
    prompt = tokenizer.apply_chat_template(messages(example), tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    sql_ids = tokenizer(example["sql"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(sql_ids) > max_tokens:
        return None  # cutting it off would teach unfinished SQL
    return {"input_ids": prompt_ids + sql_ids, "labels": [IGNORE] * len(prompt_ids) + sql_ids}


def pad_batch(tokenizer):
    def collate(rows: list) -> dict:
        width = max(len(r["input_ids"]) for r in rows)
        gaps = [width - len(r["input_ids"]) for r in rows]
        return {
            "input_ids": torch.tensor([r["input_ids"] + [tokenizer.pad_token_id] * g
                                       for r, g in zip(rows, gaps, strict=True)]),
            "labels": torch.tensor([r["labels"] + [IGNORE] * g for r, g in zip(rows, gaps, strict=True)]),
            "attention_mask": torch.tensor([[1] * len(r["input_ids"]) + [0] * g
                                            for r, g in zip(rows, gaps, strict=True)]),
        }
    return collate


def train(args) -> dict:
    set_seed(0)
    gpu = torch.cuda.is_available()
    bf16 = gpu and torch.cuda.is_bf16_supported(including_emulation=False)
    revision = REVISION if args.base == BASE_MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(args.base, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, revision=revision, dtype=torch.bfloat16 if bf16 else torch.float16 if gpu else torch.float32,
        device_map={"": 0} if gpu else None,
    )
    model.config.use_cache = False
    model.enable_input_require_grads()  # needed for gradient checkpointing with frozen weights
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()

    encoded = {split: [e for row in load(split)[:args.limit] if (e := encode(tokenizer, row, args.max_tokens))]
               for split in ("train", "validation")}
    print({split: len(rows) for split, rows in encoded.items()})

    output = Path(args.output)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output / "checkpoints"), num_train_epochs=args.epochs, learning_rate=args.lr,
            per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
            gradient_checkpointing=gpu, fp16=gpu and not bf16, bf16=bf16, use_cpu=not gpu,
            lr_scheduler_type="cosine", warmup_steps=args.warmup, weight_decay=0.01,
            eval_strategy="steps", eval_steps=args.eval_steps, save_steps=args.eval_steps, save_total_limit=1,
            logging_steps=max(args.eval_steps // 10, 1), report_to="none", seed=0,
            remove_unused_columns=False, label_names=["labels"],
        ),
        train_dataset=encoded["train"], eval_dataset=encoded["validation"], data_collator=pad_batch(tokenizer),
    )
    # A disconnected session continues from its last checkpoint.
    resume = any((output / "checkpoints").glob("checkpoint-*"))
    result = trainer.train(resume_from_checkpoint=resume)
    final = trainer.evaluate()
    model.save_pretrained(output / "adapter")
    tokenizer.save_pretrained(output / "adapter")
    log = {
        "base": args.base, "examples": len(encoded["train"]), "epochs": args.epochs, "learning_rate": args.lr,
        "minutes": round(result.metrics["train_runtime"] / 60, 1), "validation_loss": final["eval_loss"],
        "gpu": torch.cuda.get_device_name(0) if gpu else "none", "history": trainer.state.log_history,
    }
    Path("results").mkdir(exist_ok=True)
    Path(args.log).write_text(json.dumps(log, indent=1), encoding="utf-8")
    return log


def parse(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE_MODEL)
    parser.add_argument("--output", default="output")
    parser.add_argument("--log", default="results/training.json")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--limit", type=int, help="use only the first rows, for a quick check")
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse())
