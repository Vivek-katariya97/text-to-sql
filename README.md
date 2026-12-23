# Text-to-SQL Fine-Tuning

[![CI](https://github.com/Vivek-katariya97/text-to-sql/actions/workflows/ci.yml/badge.svg)](https://github.com/Vivek-katariya97/text-to-sql/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Vivek-katariya97/text-to-sql/blob/main/train.ipynb)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Fine-tunes [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) with LoRA to turn questions into SQLite queries, on a free Colab GPU. Answers are scored by **running the queries**, not by comparing text.

**Results: training has not been run yet.**

## How it works

```mermaid
flowchart LR
    D[Public dataset] --> F[Keep questions whose<br/>query runs in SQLite]
    F --> T[8,000 training<br/>examples]
    F --> Q[500 test<br/>questions]
    T --> L[LoRA training]
    M[Base model] --> L --> N[Tuned model]
    Q --> E[Write SQL, run it,<br/>compare rows]
    M --> E
    N --> E
```

## How answers are scored

A query is correct if it returns the same rows as the reference query on **four** databases: the example one and three with 25 made-up rows added to each table.

The extra databases matter. The dataset's tables hold only a few rows, so wrong queries often give the right answer by luck. As a check, I removed the `WHERE` filter from correct queries. With small databases only, 44% of these broken queries still passed. With the larger ones, 7% did.

The base model is scored twice: with the plain prompt, and with three solved examples in the prompt. Fine-tuning is only worth the effort if it beats both.

## Design decisions

- **Rows are never shown to the model.** The dataset's text includes sample rows. Leaving them in would let the model read answers instead of writing queries.
- **Test questions are kept apart.** No training example shares a question, a set of tables or a query with the test set.
- **Unfair questions are removed.** Some reference queries filter on a name the question never mentions. Nobody could guess those, so they are left out of training and testing.
- **Only the SQL counts towards the training loss**, not the prompt.
- **Model-written SQL is untrusted.** It runs on an in-memory database that allows only reading, with limits on time, rows and value size.

## Run it

Training needs a GPU: [open the notebook in Colab](https://colab.research.google.com/github/Vivek-katariya97/text-to-sql/blob/main/train.ipynb), choose a T4 GPU and run all cells.

On your own machine with a GPU:

```bash
pip install torch -r requirements.txt
python -m t2s.evaluate --name base
python -m t2s.evaluate --name base-3-shot --shots 3
python -m t2s.train
python -m t2s.evaluate --name tuned --adapter output/adapter
python -m t2s.report
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

They cover the scoring, the data split and the SQL limits, and train and score a tiny model from start to finish. No GPU is needed.

## Project structure

```
├── train.ipynb       # run everything in Colab
├── t2s/
│   ├── prepare.py    # build the data
│   ├── prompt.py     # the prompt used everywhere
│   ├── train.py      # LoRA training
│   ├── evaluate.py   # write and score SQL
│   ├── sql.py        # safe execution and comparison
│   ├── report.py     # comparison tables
│   └── publish.py    # upload to Hugging Face
├── data/             # prepared examples
├── results/          # scores and every prediction
└── tests/
```

## Limitations
- The questions are synthetic, in English, with small and tidy schemas. Real company databases are harder.
- Only questions with a working SQLite reference query were kept, so the test is easier than the full dataset.
- Some reference queries may still not match their question well.
- A tie in a sorted result can mark a correct query as wrong.

## Data and licences
Examples come from [gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) (Apache 2.0), filtered and reformatted. The base model is Apache 2.0. The code is MIT.
