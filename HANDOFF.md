# BabyGPT v2: handoff (updated 27 Dec 2026: v2 is finished)

Read this first when you pick the project up again. It covers where training stands, what
to do next, and the Kaggle traps that have cost time before.

## 1. Where things stand

**The model:** BabyGPT v2 has 125M parameters, in SmolLM2-135M's shape (30 layers × 576,
9 query and 3 key/value heads, RoPE, RMSNorm, SwiGLU, QK-norm), with a 32K BPE tokenizer
(one token per digit). It learns English plus maths and is trained only on free Kaggle GPUs
(2× T4, 30 GPU hours a week), with Muon + AdamW and a WSD learning-rate schedule. Context
is 1,024 tokens in pretraining and 2,048 after the anneal.

| Kaggle notebook | What it does | Status |
|---|---|---|
| 01–03 Data Part 1–3 | tokenize 7.2B tokens for pretraining (CPU) | done |
| 04 Data Anneal | 1.2B tokens of the best data (CPU) | done |
| 05 Speed / ablation | speed test; Muon vs AdamW | done (Muon best) |
| 06 Pretrain | 13,700 steps × 524,288 tokens, 1,024 context | **done** (version 25) |
| 07 Anneal | 2,300 steps at 2,048 context, learning rate decays to ~0 | **done** (latest version) |
| 08 Chat | chat fine-tuning, then every evaluation | **done** (9.6 h, `BabyGPT v2.0 chat done`) |

**06 Pretrain**, 9 sessions, each continuing from the previous one's output:

| Run | Kaggle version | Steps | Best val loss |
|---|---|---|---|
| 1 | 3 | 0 → 2,040 | 3.2305 |
| 2 | 8 | → 3,960 | 3.1181 |
| 3 | 13 (4.9 h cap) | → 4,714 | 3.0953 |
| 4 | 14 | → 6,656 | 3.0544 |
| 5 | 16 | → 8,593 | 3.0368 |
| 6 | 18 (7.2 h cap) | → 9,734 | 3.0244 |
| 7 | 21 | → 11,441 | 3.0077 |
| 8 | 22 | → 13,248 | 2.9956 |
| 9 | 25 | → **13,700** (`main FINISHED`, `done.json`) | **2.9943** |

**07 Anneal**, 2 sessions:

| Session | Steps | Best val loss (anneal data) |
|---|---|---|
| 1 (version 3, 3.9 h cap) | 0 → 573 | 2.4859 |
| 2 (11 h) | → **2,300** (`anneal FINISHED`, `done.json`) | **2.3959** |

Averaging the last 5 snapshots gave 2.3966, slightly worse than `best.pt`, so
`final.pt` = `best.pt` (the averaging step works as designed). Speed ~23K tokens/s,
9.3 GB per GPU, gradient norm ~0.05.

**Benchmarks** (`bench.csv`, 500 questions each; random = 25% on the multiple-choice tasks):

| Checkpoint | HellaSwag | ARC-Easy | ARC-Challenge | SciQ | Arithmetic |
|---|---|---|---|---|---|
| Pretrain step 11,441 | 36.8% | 45.2% | 23.6% | 67.0% | 1.4% |
| Pretrain step 13,000 | 36.0% | 43.0% | 24.0% | 68.4% | 3.4% |
| Pretrain end (13,700) | 35.2% | 44.2% | 24.6% | 70.0% | 3.0% |
| Anneal step 573 | 36.8% | 44.2% | 25.6% | 71.2% | 3.4% |
| **Anneal end (2,300)** | **37.2%** | **49.0%** | **26.6%** | 69.8% | **5.0%** |

Differences of about ±2% are noise at 500 questions. The anneal gave the clearest gain
(ARC-Easy +5 points). Roughly: above GPT-2 small (124M) on HellaSwag and ARC-Easy, behind
SmolLM2-135M (trained on ~280× more data).

**08 Chat:** 12,000 fine-tuning steps, chat val loss 2.5356 → **1.3723** (new best at every
check). Output: `babygpt-v2/chat/sft/best.pt` plus `chat/evals/*.json`.

| Evaluation | Result |
|---|---|
| Reasoning, answer directly | 39% (add 56, sub 50, mul 44, word 42, calc 4) |
| Reasoning, think step by step | **92%** after #40 (calc 90); 75% on Kaggle, calc 6 |
| Facts, chat alone / chat + search / base | 32% / **68%** after #40 (42% on Kaggle) / 66% of 50 |
| Chat suite | stop rate 100%, leak rate 0%, avg 88 words |
| HellaSwag, full 10,042 | base 33.0%, chat 31.2% (GPT-2 small ~29%) |

The base facts score uses sentence completion, not chat, so the drop is partly format.
The Kaggle runs had a bug (#40): the v2 tokenizer merges `><`, so the search and calculator
tools never fired. Re-measured locally with the fix, the scores marked "after #40" are the real ones.
Weak spots for v2.1: answering directly (39%), facts without search, and writing clean search queries.

## 2. Next steps

1. **Try the model locally:** download `chat/sft/best.pt` (~500 MB) from 08 Chat's Output
   tab, then `.venv/bin/python -m babygpt.chat --ckpt <path>/best.pt` (the tokenizer is
   stored inside the checkpoint; Apple GPU is picked automatically).
2. **Write up the results** (README / model card); decide whether to publish the weights,
   for example on the Hugging Face Hub, and keep a backup copy outside Kaggle.
3. **v2.1 ideas, ranked:** rejection-sampled SFT + DPO on its own outputs; more calculator
   and fact (search) examples so tuning stops erasing facts; distillation from a bigger
   open model; the chat-history fix below. Extra pretraining tokens come last.

## 3. Kaggle traps

- **Pinned self-input:** a notebook's own output, added as an input, is pinned to a version.
  Before a run that continues from a previous one, update it: Input panel → ⋯ →
  **Check for updates** → **Update**, or the run silently redoes old steps.
- **Adding an input:** in the Add Input panel, click ⊕ once. It turns into ⊖ when added;
  clicking ⊖ removes it again. Close the panel with the X next to "Add Input".
- **Environment:** set Session options → Environment to **Always use latest environment**.
  Older notebooks were pinned to the November environment.
- **Lost sessions:** a session stopped by Kaggle (12-hour limit or zero quota) saves
  nothing, so runs stop themselves at `SESSION_HOURS` in `scripts/v2/session.env`
  (11 now). When less than a full session of quota is left, set it to the quota left minus
  ~40 minutes.
- **Queue:** new runs sometimes wait in a queue; Stop Session then Save Version again
  usually starts them. Queue time uses no quota.
- **Sign-in:** the private notebooks show "404" when the browser isn't signed in to the
  owner's account or a collaborator's. Sign in yourself; passwords are never stored anywhere.
- **Tests run on Kaggle:** every GPU notebook runs `pytest` before training (`GPU_SETUP` in
  `scripts/v2/make_notebooks.py`), so tests must stay fast and offline.

## 4. Code changes since the last handoff

All merged into `main`:
- **#29:** checkpoint averaging for the anneal (`babygpt/train/average.py`) and benchmarks
  after every session (`babygpt/eval/bench.py`, appended to `bench.csv`).
- **#31:** the anneal's 3-step preflight no longer crashes (`decay_steps` > `max_steps`), and
  restores continue from the copy of a run that got furthest. An end-to-end anneal test
  covers it.
- **#34:** 08 Chat fits a T4 (1 chat per GPU per micro-batch × 32 accumulation steps) and
  stops fine-tuning 1.5 h before the session ends, leaving time for the evaluations.
- **#35, #36, #37:** `SESSION_HOURS` changes to fit each week's quota (11 now).

## 5. Open decisions and ideas

- **Train on more data (~14B tokens)?** Pretraining scores were flat over its last sessions,
  and the anneal gave the bigger jump, so more pretraining data is likely a smaller win
  than better post-training. Revisit after seeing 08 Chat's evaluations.
- **Chat history:** `babygpt/chat.py` drops the oldest tokens when a chat outgrows the
  2,048-token context, which can cut off the system prompt. Better: always keep the system
  prompt and drop whole old turns. Small change, not done yet.
- **v2.1 post-training** (rejection sampling, on-policy DPO, merging): not now.
- **Backing checkpoints up to the Hugging Face Hub** would end the pinned-input problem.
  It needs a Hugging Face token saved as a Kaggle secret. Not started.
- **Kaggle's TPU quota** (20 h/week, unused) would need a PyTorch/XLA port. Maybe later.

## 6. Working on the code

- Workflow: every change goes on a feature branch → PR → CI green → squash-merge. Never
  commit straight to `main`.
- Local setup (Python 3.12, CPU PyTorch):
  ```bash
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
  uv pip install --python .venv/bin/python -e ".[dev,app,rag,data]"
  ```
- Tests: `.venv/bin/python -m pytest` (several minutes). Lint:
  `.venv/bin/ruff check . && .venv/bin/ruff format --check .`
- The plan behind all of this is in `docs/babygpt-v2-plan.md`.
