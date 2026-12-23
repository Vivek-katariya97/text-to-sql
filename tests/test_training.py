"""Rehearse training and scoring with a tiny untrained model. Needs PyTorch, but no GPU."""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from t2s import evaluate, train  # noqa: E402
from t2s.data import load, pick_shots, with_examples  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("tiny"))
    tokenizer = transformers.AutoTokenizer.from_pretrained(train.BASE_MODEL, revision=train.REVISION)
    config = transformers.Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=2048, tie_word_embeddings=True,
        initializer_range=0.5)  # the output layer is frozen, so it has to be large enough to learn with
    torch.manual_seed(0)
    transformers.Qwen2ForCausalLM(config).save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return folder


def test_only_the_sql_is_learned(tiny):
    tokenizer = transformers.AutoTokenizer.from_pretrained(tiny)
    row = load("train")[0]
    encoded = train.encode(tokenizer, row, 768)
    learned = [t for t in encoded["labels"] if t != train.IGNORE]
    assert tokenizer.decode(learned) == row["sql"] + tokenizer.eos_token
    prompt = tokenizer.decode(encoded["input_ids"][:-len(learned)])
    assert prompt.endswith("<|im_start|>assistant\n") and row["question"] in prompt
    assert train.encode(tokenizer, row, 10) is None


def test_train_then_evaluate(tiny, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    options = ["--base", tiny, "--output", "out", "--limit", "16", "--batch", "4", "--eval-steps", "10",
               "--warmup", "2", "--lr", "0.01"]
    log = train.train(train.parse([*options, "--epochs", "6"]))
    losses = [entry["loss"] for entry in log["history"] if "loss" in entry]
    assert losses[-1] < losses[0] * 0.9, losses
    resumed = train.train(train.parse([*options, "--epochs", "7"]))  # as after a disconnect
    assert max(e["step"] for e in resumed["history"]) == 28

    base = evaluate.evaluate(evaluate.parse(["--name", "base", "--base", tiny, "--limit", "4", "--batch", "3"]))
    tuned = evaluate.evaluate(evaluate.parse(
        ["--name", "tuned", "--base", tiny, "--limit", "4", "--adapter", "out/adapter"]))
    assert base["total"] == tuned["total"] == 4 and tuned["tuned"]
    assert [p["sql"] for p in base["predictions"]] != [p["sql"] for p in tuned["predictions"]]
    assert json.loads((tmp_path / "results/tuned.json").read_text(encoding="utf-8")) == tuned


def test_few_shot_prompt_uses_training_examples():
    shots, test = pick_shots(3), load("test")
    assert len({s["type"] for s in shots}) == 3
    chat = with_examples(test[0], shots)
    assert [m["role"] for m in chat] == ["system", *["user", "assistant"] * 3, "user"]
