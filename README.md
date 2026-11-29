# BabyGPT

**A GPT-style language model I trained from scratch: my own BPE tokenizer, pretraining, chat fine-tuning, a KV-cache inference engine, and a chat web app on top.** No outside AI API anywhere in the stack.

<!-- Add the CI badge here after pushing to GitHub:
![CI](https://github.com/<your-username>/BabyGPT/actions/workflows/ci.yml/badge.svg) -->

## Results

| Checkpoint | Params | Data | Result |
|---|---|---|---|
| babygpt-10m-shakespeare | 10.8M | TinyShakespeare, chars | val loss **1.47** (target ~1.5) · [report](reports/shakespeare.md) |
| bpe8k / bpe32k tokenizers | — | TinyStories / FineWeb-Edu | **4.27 / 4.65** bytes/token, beating/matching GPT-2 with smaller vocabs · [report](reports/tokenizer.md) |
| babygpt-42m-base | 42.3M | 262M tokens of FineWeb-Edu | val loss **3.92**, no overfitting · [report](reports/babygpt_42m.md) |
| babygpt-42m-chat | 42.3M | + 150K SmolTalk chats | **65%** clean stops (base 0%), **0%** token leaks · [report](reports/babygpt_42m.md) |
| inference engine | — | — | KV cache: **3.4–8.3× faster**, ~100 tokens/s on a laptop CPU |

All training ran on a free Google Colab T4. See [MODEL_CARD.md](MODEL_CARD.md) for limitations.

## Status

| Phase | What | Status |
|---|---|---|
| 0 | Project skeleton and CI | ✅ |
| 1 | Character-level BabyGPT on TinyShakespeare | ✅ [report](reports/shakespeare.md) |
| 2 | Byte-level BPE tokenizer | ✅ [report](reports/tokenizer.md) |
| 3 | Data pipeline: shards, streaming prep | ✅ |
| 4 | Pretraining with exact resume, HellaSwag eval | ✅ 42M on a free T4; 124M needs a faster GPU |
| 5 | Chat fine-tuning (SFT) | ✅ stop rate 65%, target 95% |
| 6 | Inference engine with KV cache | ✅ |
| 7 | Chat app: FastAPI + web UI with token inspector | ✅ |
| 8 | Deploy and publish | 🔨 Dockerfile and smoke test ready; deploy pending |

The full plan is in [`docs/babygpt-roadmap.html`](docs/babygpt-roadmap.html) and [`docs/babygpt-build-plan.html`](docs/babygpt-build-plan.html).

## Setup

Needs [uv](https://docs.astral.sh/uv/) (`brew install uv`). It fetches Python 3.12 for this project only.

```bash
make setup   # create .venv and install BabyGPT with dev tools
make test    # run the test suite (CPU, ~15 seconds)
make lint    # ruff lint + format check
uv pip install --python .venv/bin/python -e ".[data,app]"   # dataset tools + chat server
```

## Chat with BabyGPT

Download `out/sft_42m/best.pt` from Google Drive (`My Drive/BabyGPT/out/sft_42m/`) into `out/sft_42m/`, then:

```bash
.venv/bin/python -m server --ckpt out/sft_42m/best.pt   # web app on http://127.0.0.1:8000
.venv/bin/python -m babygpt.chat --ckpt out/sft_42m/best.pt   # or chat in the terminal
```

The web app streams replies token by token, keeps chat history, and lets you hover any word
to see BabyGPT's other top choices and their probabilities.

## Reasoning mode

BabyGPT can think step by step before answering, the way reasoning models do:

```
<think>
Work out 859 + 914 column by column from the right.
ones: 9 + 4 = 13, write 3, carry 1
tens: 5 + 1 + 1 = 7, write 7
hundreds: 8 + 9 = 17, write 7, carry 1
thousands: write the carried 1
So 859 + 914 = 1773.
</think>
The answer is 1773.
```

It is fine-tuned on unlimited, always-correct worked solutions (addition with carries,
subtraction with borrows, multiplication by place value, word problems) mixed with general
chat. `python -m babygpt.eval.reasoning_eval` measures accuracy on unseen problems with and
without thinking. In the web app, tick **Reasoning** and the thinking appears as a collapsible
block. Training: open [`notebooks/babygpt-v0.3.0-reasoning-colab.ipynb`](notebooks/babygpt-v0.3.0-reasoning-colab.ipynb) in
Colab and Run all (it also continues pretraining on ~200M fresh tokens first).

## Train it yourself

```bash
# Phase 1: character-level model on Shakespeare
.venv/bin/python -m babygpt.data.prepare_shakespeare
make train CONFIG=configs/shakespeare_char.yaml

# Phase 2: tokenizers
.venv/bin/python -m babygpt.data.download_text --dataset fineweb-edu --mb 300
.venv/bin/python -m babygpt.tokenizer.train --input data/text/fineweb-edu.jsonl --vocab 32768 --out tokenizers/bpe32k.json

# Phases 3-5 on a Colab T4 (data prep, 42M pretraining, chat fine-tuning, evals)
bash scripts/overnight.sh
```

Training resumes exactly after a disconnect with `--resume`. On Colab, `notebooks/babygpt-v0.1.0-shakespeare-colab.ipynb`
shows the setup; `make colab-zip` bundles the code for upload.

## Layout

```
babygpt/        the Python package
  tokenizer/    character and byte-level BPE tokenizers
  data/         dataset prep, token shards, loaders, chat formatting
  model/        attention and the GPT model
  train/        pretraining (resumable), SFT, LR schedule, optimizer, checkpoints
  eval/         HellaSwag, chat suite
  inference/    KV cache, sampling, streaming engine
  chat.py       terminal chat
server/         FastAPI chat server + static web UI
configs/        one YAML file per training run
scripts/        overnight pipeline, loss plots, benchmark, smoke test
reports/        results write-ups and loss curves
tests/          136 tests; tiny models so they run on CPU in seconds
docs/           roadmap and build plan
```
