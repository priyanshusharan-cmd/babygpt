<div align="center">

<img src="assets/hero.svg" alt="BabyGPT works out 859 + 914 step by step" width="100%"/>

# BabyGPT user manual

Install it, chat with it, train it, measure it.

[Back to the README](../README.md) · [Model card](../MODEL_CARD.md) · [Changelog](../CHANGELOG.md) · [Privacy](PRIVACY_POLICY.md) · [Terms](TERMS_AND_CONDITIONS.md)

</div>

## Contents

**Using it**
1. [What to expect](#1-what-to-expect)
2. [Install](#2-install)
3. [Get a model](#3-get-a-model)
4. [Build the search index](#4-build-the-search-index)
5. [The web app](#5-the-web-app)
6. [The terminal chat](#6-the-terminal-chat)
7. [Settings, in plain words](#7-settings-in-plain-words)
8. [Reasoning mode](#8-reasoning-mode)
9. [Tools: calculator and search](#9-tools-calculator-and-search)

**Training it**

10. [How training fits together](#10-how-training-fits-together)
11. [Your first model: Shakespeare](#11-your-first-model-shakespeare)
12. [Tokenizers](#12-tokenizers)
13. [Preparing data](#13-preparing-data)
14. [Pretraining](#14-pretraining)
15. [Chat fine-tuning](#15-chat-fine-tuning)
16. [Preference tuning (DPO)](#16-preference-tuning-dpo)
17. [Training on Colab and Kaggle](#17-training-on-colab-and-kaggle)
18. [Config reference](#18-config-reference)

**Checking and running it**

19. [Evaluations](#19-evaluations)
20. [Server API](#20-server-api)
21. [Docker and hosting](#21-docker-and-hosting)
22. [Working on the code](#22-working-on-the-code)
23. [Troubleshooting](#23-troubleshooting)
24. [Questions and answers](#24-questions-and-answers)

---

## 1. What to expect

BabyGPT v1 has 42 million parameters. Large assistants have thousands of times more. It was built to
show every step of making a language model, not to replace one.

| It can | It can't |
|---|---|
| Hold a short, friendly chat | Be trusted on facts without search |
| Do the maths formats it was trained on, showing its steps | Solve new kinds of problems |
| Use a calculator (96% on calculator problems) | Follow a long conversation |
| Look things up in Simple Wikipedia (58% on the facts test) | Speak languages other than English well |

Check anything that matters somewhere else. Don't use it for medical, legal or financial advice.

## 2. Install

You need about 3 GB of free disk space and [uv](https://docs.astral.sh/uv/). uv downloads Python 3.12
for this project only, so your own Python isn't touched.

```bash
brew install uv          # or see the uv website for Linux and Windows
git clone https://github.com/priyanshusharan-cmd/babygpt.git
cd babygpt
make setup
make test
```

`make setup` creates `.venv`. Then add only what you need:

```bash
uv pip install --python .venv/bin/python -e ".[data,app,rag]"
```

| Extra | Adds | Needed for |
|---|---|---|
| `app` | FastAPI, uvicorn | The web app |
| `rag` | bm25s, scipy, PyStemmer | Wikipedia search |
| `data` | datasets, tiktoken | Downloading training text |
| `plot` | matplotlib | Loss curves |
| `track` | wandb | Tracking experiments |
| `dev` | pytest, hypothesis, ruff | Tests and linting |

## 3. Get a model

Models are attached to the [releases](https://github.com/priyanshusharan-cmd/babygpt/releases).
Each file is about 170 MB.

| File | Release | Use it for |
|---|---|---|
| `babygpt-v1.4.0-chat.pt` | v1.4.0 | **Chatting. Start here.** |
| `babygpt-v1.4.0-dpo.pt` | v1.4.0 | A failed experiment, kept for reference |
| `babygpt-v1.3.0-chat.pt` | v1.3.0 | The first version with search |
| `babygpt-v1.2.0-base.pt` | v1.2.0 | Fine-tuning your own chat model |

Check your download against the release's `SHA256SUMS.txt`:

```bash
shasum -a 256 babygpt-v1.4.0-chat.pt
```

**Only load checkpoints you trust.** Opening a PyTorch checkpoint this way can run code hidden inside it.
Stick to this repository's releases, or files you trained yourself.

## 4. Build the search index

Without an index BabyGPT still chats, but it answers from memory and is often wrong.

```bash
.venv/bin/python -m babygpt.rag.index
```

This downloads Simple English Wikipedia, cuts it into about 487,000 passages and writes the index to
`indexes/simple_wiki`. You do it once. After that search works offline.

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | `simple-wikipedia` | Which text to index |
| `--out` | `indexes/simple_wiki` | Where to save it |
| `--max-articles` | all | Index only the first N, for a quick try |

## 5. The web app

```bash
.venv/bin/python -m server --ckpt babygpt-v1.4.0-chat.pt --rag tool
```

Open <http://127.0.0.1:8000>.

| Part of the screen | What it does |
|---|---|
| **+ New** | Starts a new chat |
| Chat list | Opens an old chat. Point at one and press ✕ to delete it. |
| **Temperature**, **Top-p** | How adventurous the replies are. See [section 7](#7-settings-in-plain-words). |
| **Reasoning** | Thinks step by step before answering |
| **Send** | Sends your message. The reply appears word by word. |
| ↻ | Throws away the last reply and writes another |
| Point at any word in a reply | Shows the other words BabyGPT considered, with their chances |

That last one is worth trying. A confident word shows one choice near 100%. A shaky fact shows
several close together.

On screens narrower than 720 pixels the side panel is hidden, so chat history and settings are only
available on a wider window.

### Server options

| Option | Default | Meaning |
|---|---|---|
| `--ckpt` | required | The chat model |
| `--host`, `--port` | `127.0.0.1`, `8000` | Where it listens |
| `--device` | `auto` | `cpu`, `cuda` (NVIDIA) or `mps` (Apple) |
| `--db` | `out/chats.db` | Where chats are saved |
| `--index` | `indexes/simple_wiki` | The search index, used if it exists |
| `--memory` | `1` | How many past exchanges the model sees |
| `--rag` | `context` | `tool` for v1.3 and v1.4 models, `context` for v1.5 and later |

**Use `--rag tool` with v1.3.0 and v1.4.0.** Those models were trained to ask for a search themselves.
Later ones are handed the passage before they answer.

**Why `--memory 1`?** Small models tend to repeat an earlier reply for the rest of a chat. Showing only
the latest question avoids that. The cost: "and what about her?" won't work. Ask complete questions.

## 6. The terminal chat

```bash
.venv/bin/python -m babygpt.chat --ckpt babygpt-v1.4.0-chat.pt
```

Type a message and press Enter. `reset` starts over, `quit` leaves. Options: `--temperature`
(default 0.4) and `--device`. The terminal chat has the calculator but not Wikipedia search.

To see a base model continue raw text:

```bash
.venv/bin/python -m babygpt.sample --ckpt babygpt-v1.2.0-base.pt --prompt "The ocean is" --tokens 100
```

## 7. Settings, in plain words

BabyGPT writes one token (a word or part of one) at a time. Each time it has a list of candidates with
chances. The settings decide how it picks.

| Setting | Low | High | Try |
|---|---|---|---|
| **Temperature** | Picks the likeliest word. Steady, a bit dull. | Takes risks. Livelier, more mistakes. | 0.2 for facts, 0.4 for chat, 0.9 for poems |
| **Top-p** | Considers only the strongest candidates | Considers nearly all | 0.95 |

## 8. Reasoning mode

Tick **Reasoning** and BabyGPT writes its working in a *Thinking* block before the answer.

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

It was trained on addition with carries, subtraction with borrows, multiplication by place value and
simple word problems. On v1.0.0 it solved 93% of such problems with thinking and 25% without. On anything
else, reasoning mode mostly produces confident nonsense. Turn it off for ordinary chat.

## 9. Tools: calculator and search

The model asks for a tool by writing a tag. The engine runs the tool and writes the answer back in.

```
<calc>4821 * 37</calc><result>178377</result>
<search>capital of Japan</search><context>...a Wikipedia passage...</context>
```

- **The calculator** understands `+ - * / // %`, brackets, `×` and `÷`. It never runs other code. An
  expression over 64 characters returns `error`.
- **Search** returns one passage from the local index. If nothing fits, BabyGPT is trained to say it
  couldn't find it.

Both run on your computer.

---

## 10. How training fits together

<img src="assets/pipeline.svg" alt="Text, tokenizer, pretraining, fine-tuning, engine, chat app" width="100%"/>

| Stage | Input | Output | Typical time |
|---|---|---|---|
| Tokenizer | A few hundred MB of text | A JSON vocabulary | 2 minutes on a laptop |
| Data prep | Text and tokenizer | Token shards | Minutes to hours |
| Pretraining | Shards | A base model | 6.5 hours on a T4 for v1.0.0 |
| Fine-tuning | Base model and chats | A chat model | 30 minutes on a T4 for v1.0.0 |
| Evaluation | A model | JSON results | Minutes |

A laptop is fine for tokenizers, the Shakespeare model and chatting. Bigger models need a GPU.

## 11. Your first model: Shakespeare

This model has 10.8 million parameters, reads one character at a time and learns to imitate Shakespeare.

```bash
.venv/bin/python -m babygpt.data.prepare_shakespeare
make train CONFIG=configs/shakespeare_char.yaml
.venv/bin/python -m babygpt.sample --ckpt out/shakespeare/best.pt --prompt "ROMEO:" --tokens 300
```

Watch **val loss** fall. It should reach about 1.47. If training loss keeps falling while val loss
rises, the model is memorising instead of learning. More: [reports/shakespeare.md](../reports/shakespeare.md).

## 12. Tokenizers

A tokenizer turns text into numbers. The repository includes three trained ones:

| File | Vocabulary | Trained on | Bytes per token |
|---|---|---|---|
| `tokenizers/bpe8k.json` | 8,192 | TinyStories | 4.27 |
| `tokenizers/bpe32k.json` | 32,768 | FineWeb-Edu | 4.65 |
| `tokenizers/bpe32k-v2.json` | 32,768 | The v2 mix, one token per digit | 4.26 |

Train your own:

```bash
.venv/bin/python -m babygpt.data.download_text --dataset fineweb-edu --mb 300
.venv/bin/python -m babygpt.tokenizer.train \
  --input data/text/fineweb-edu.jsonl --vocab 32768 --out tokenizers/mine.json
```

| Option | Default | Meaning |
|---|---|---|
| `--input` | required | One or more text files |
| `--vocab` | required | Vocabulary size |
| `--out` | required | Where to save |
| `--max-mb` | 100 | How much text to use |
| `--holdout` | 0.05 | Share kept back to measure compression |

A model only works with the tokenizer it was trained with.

## 13. Preparing data

```bash
.venv/bin/python -m babygpt.data.prepare_tokens \
  --input data/text/fineweb-edu.jsonl --tokenizer tokenizers/bpe32k.json --out data/fineweb
```

| Option | Default | Meaning |
|---|---|---|
| `--tokenizer`, `--out` | required | Vocabulary, and the output folder |
| `--val-percent` | 0.5 | Share kept for validation |
| `--shard-size` | 100 million | Tokens per file |
| `--max-tokens` | no limit | Stop after this many |
| `--workers` | 4 | Parallel processes |
| `--skip-docs` | 0 | Skip documents you've already used |

`--input` takes `.jsonl`, or `.txt` with a blank line between documents.

## 14. Pretraining

```bash
make train CONFIG=configs/fineweb_42m.yaml
```

or, with options:

```bash
.venv/bin/python -m babygpt.train.pretrain --config configs/fineweb_42m.yaml --resume
```

| Option | Meaning |
|---|---|
| `--config` | The YAML file for this run |
| `--data-dir` | Where the shards are (default `data`) |
| `--out-dir` | Where checkpoints go |
| `--max-steps` | Stop early, for a quick test |
| `--device` | `auto`, `cpu`, `cuda` or `mps` |
| `--resume` | Continue from `latest.pt` exactly where it stopped |

`best.pt` has the lowest validation loss. `latest.pt` is for resuming.

A new model starts at a loss near the natural logarithm of its vocabulary: about 10.4 for 32,768 tokens.
A much higher start means something is wrong with the data.

Plot a run:

```bash
.venv/bin/python scripts/plot_loss.py out/<run>/log.csv loss.png --vocab 32768
```

## 15. Chat fine-tuning

```bash
.venv/bin/python -m babygpt.train.sft --config configs/v1.4.0/sft.yaml --init babygpt-v1.2.0-base.pt
```

The model learns only from the assistant's side of each conversation. `--hours` stops a run in time for
a limited session. The versioned folders in `configs/` hold the exact settings behind each release, and
the matching `scripts/train_v1_*.sh` prepares the data first.

## 16. Preference tuning (DPO)

```bash
.venv/bin/python -m babygpt.train.dpo --config configs/v1.4.0/dpo.yaml --init <chat model>
```

DPO shows the model pairs of better and worse replies. In v1.4.0 it backfired: the "worse" replies were
invented and easy to spot, so the model learned shortcuts and lost facts and maths. v1.5.0 changed to pairs
built from the model's own answers. Keep the model from before DPO and compare.

## 17. Training on Colab and Kaggle

Open a notebook from [`notebooks/`](../notebooks), turn on a GPU and choose **Run all**.

| Notebook | Where |
|---|---|
| `babygpt-v0.1.0-shakespeare-colab.ipynb` | Colab |
| `babygpt-v0.3.0-reasoning-colab.ipynb` | Colab |
| `babygpt-v1.0.0-kaggle.ipynb` to `v1.5.0` | Kaggle |
| `babygpt-v2-01` to `v2-08` | Kaggle, in order |

`make colab-zip` bundles the code for upload. Kaggle saves nothing from a session it stops, so the v2
scripts stop themselves early. [HANDOFF.md](../HANDOFF.md) describes that and other traps.

## 18. Config reference

```yaml
model:
  vocab_size: 65        # must match the tokenizer
  block_size: 256       # how many tokens it can see at once
  n_layer: 6
  n_head: 6
  d_model: 384          # must divide evenly by n_head
  dropout: 0.2          # helps small datasets, use 0 for big ones
train:
  dataset: shakespeare_char
  out_dir: out/shakespeare
  batch_size: 64
  grad_accum_steps: 1   # raise it when you lower batch_size
  max_steps: 5000
  lr: 0.001
  min_lr: 0.0001
  warmup_steps: 100
  weight_decay: 0.1
  grad_clip: 1.0
  eval_interval: 250
  eval_steps: 200
  log_interval: 10
  seed: 1337
  device: auto
  dtype: auto
  compile: false
```

**Out of memory?** Halve `batch_size` and double `grad_accum_steps`. The training result stays about the same.

---

## 19. Evaluations

| Command | Measures |
|---|---|
| `python -m babygpt.eval.chat_suite --ckpt M --out chat.json` | Clean stops and leaked special tokens |
| `python -m babygpt.eval.facts --ckpt M --index indexes/simple_wiki` | Short factual answers, with search |
| `python -m babygpt.eval.reasoning_eval --ckpt M` | Maths, with and without thinking |
| `python -m babygpt.eval.hellaswag --ckpt M` | Picking the sensible ending (25% is guessing) |
| `python -m babygpt.eval.bench --ckpt M` | Several standard tasks |
| `python scripts/bench_generate.py --ckpt M` | Speed, with and without the KV cache |

Use `.venv/bin/python`. Add `--rag tool` to `facts` and `chat_suite` for v1.3 and v1.4 models, and
`--base` to `facts` for base models.

## 20. Server API

| Method and path | Does |
|---|---|
| `GET /health` | Model name and size |
| `GET /api/conversations` | Lists chats |
| `GET /api/conversations/{id}` | One chat |
| `DELETE /api/conversations/{id}` | Deletes it |
| `POST /api/chat` | Streams a reply |

```bash
curl -N -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Hi! Who are you?", "max_tokens": 40}'
```

| Field | Default | Range |
|---|---|---|
| `message` | | cut at 20,000 characters |
| `conversation_id` | a new chat | |
| `regenerate` | `false` | |
| `temperature` | 0.4 | 0 to 2 |
| `top_p` | 0.95 | above 0, up to 1 |
| `max_tokens` | 256 | 1 to 512 |
| `reasoning` | `false` | |

Replies arrive as server-sent events: `token` events with the text and its alternatives, one `done` event,
then `[DONE]`. One client can send 30 messages a minute. Check a running server with
`./scripts/smoke_test.sh`.

## 21. Docker and hosting

```bash
docker build -t babygpt .
mkdir -p out/sft_42m && cp babygpt-v1.4.0-chat.pt out/sft_42m/best.pt
docker run -p 8000:8000 -v "$PWD/out:/app/out" babygpt
```

**Don't put the server on the open internet as it is.** It has no accounts. Anyone who can reach it can
read and delete every saved chat. Keep it on your own computer, or put a login in front of it.

It also needs more memory than most free hosting gives: PyTorch and the model take several hundred
megabytes before the first message.

## 22. Working on the code

| Command | Does |
|---|---|
| `make test` | Runs the tests on the CPU |
| `make lint` | Checks style |
| `make format` | Fixes style |
| `make clean` | Removes caches |

GitHub runs the lint and the tests on every push. Tests use tiny models and no network, because the
Kaggle notebooks run them before each training session.

## 23. Troubleshooting

| You see | Do this |
|---|---|
| `uv: command not found` | Install uv, then open a new terminal |
| `No module named fastapi` | Install the `app` extra |
| `No module named bm25s` | Install the `rag` extra |
| "Wikipedia search on" isn't printed at start | Build the index, or fix the `--index` path |
| Search tags show up but answers are poor | Add `--rag tool` for v1.3 and v1.4 |
| "Too many messages" | Wait a minute |
| CUDA out of memory | Halve `batch_size`, double `grad_accum_steps` |
| Odd results on an Apple GPU | Try `--device cpu` |
| The same phrase again and again | Raise the temperature slightly, or start a new chat |
| Loss is `nan` | Lower `lr` and check your data |

## 24. Questions and answers

**Is this GPT?** It's the same kind of model, a decoder-only transformer, written and trained here. It uses
no code or weights from OpenAI.

**Does it learn from my chats?** No. Chats are saved in a file on your computer and never used for training.

**Can I delete my chats?** Press ✕ next to a chat, or stop the server and delete `out/chats.db`.

**Can I use it in my project?** The code is under the MIT license. The training datasets have their own
licenses, listed on their pages.

**Why is it so often wrong?** It's tiny. Turn on search, ask one thing at a time, and check the answer.

---

<div align="center"><sub>BabyGPT is a small model trained from scratch. It often gets facts wrong.</sub></div>
