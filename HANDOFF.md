# BabyGPT v2: handoff (17 Dec 2026)

Read this first when you pick the project up again. It covers where training stands, what
to do next (in order), what is waiting in open pull requests, and the Kaggle traps that
have cost time before.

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
| **06 Pretrain** | 13,700 steps × 524,288 tokens, 1,024 context | **in progress, ~72%** |
| 07 Anneal | 2,300 steps at 2,048 context, learning rate decays to ~0 | not started |
| 08 Chat | chat fine-tuning, then every evaluation | not started |

**06 Pretrain runs so far.** Each run continues from the previous run's output.

| Run | Kaggle version | Steps | Best val loss |
|---|---|---|---|
| 1 | 3 | 0 → 2,040 | 3.2305 |
| 2 | 8 | → 3,960 | 3.1181 |
| 3 | 13 (4.9 h cap) | → 4,714 | 3.0953 |
| 4 | 14 | → 6,656 | 3.0544 |
| 5 | 16 | → 8,593 | 3.0368 |
| 6 | **18** (7.2 h cap) | 8,593 → ~9,860 expected | **not checked yet** |

Versions 9–11, 15 and 17 were cancelled (quota cap change or stuck in the queue).
Speed is ~1,940 steps per 11-hour session (~25.6K tokens/s).

**GPU quota:** this week's 30 hours are used up (run 6 took the last ~7.7 h). The weekly
reset was on 12 Dec, so the next is probably around **19 Dec**: check Kaggle → Settings → Quotas.

## 2. Next steps, in order

1. **Check run 6** (06 Pretrain, version 18): open the notebook's Logs. You should see
   `resumed from … at step 8593`, then `step … | val …` lines, then
   `time limit: stopped after step …, saved …`. Note the last step and the best val loss.
   (A `step 0 | val 10.49` line is only the 3-step preflight test, not a restart.)
2. **Merge PR #29** (checkpoint averaging + benchmarks, section 4) once its CI is green,
   before run 7. Kaggle clones `main` at the start of every session, so code only reaches
   Kaggle through `main`. It is safe to delay: run 7 just runs without benchmarks.
3. **After the weekly reset**, open a PR setting `SESSION_HOURS=11` in
   `scripts/v2/session.env` (it is 7.2 now), and merge it once CI is green.
4. **Point 06 Pretrain at run 6's output.** The notebook's own output, added as an input,
   is *pinned* to a version. In the editor: Input panel → "BabyGPT v2 06 Pretrain" →
   ⋯ (More actions) → **Check for updates** → **Update**. It must go from version 16 to
   **version 18**. Check again: no Update button should be left.
5. **Save Version → Save & Run All (Commit)** starts run 7. If it stays queued for more
   than a few minutes, go to the notebook page → View Active Events → ⋯ → Stop Session,
   then Save Version again. That has always started it straight away.
6. Run 7 (11 h) reaches ~step 11,800 and run 8 reaches 13,700: the log says
   `main FINISHED` and the output has `done.json`. Before each run, repeat step 4 with the
   newest version.
7. **07 Anneal:** Add Input → 04 Data Anneal, plus the finished 06 Pretrain version (the one
   with `done.json`). About 2 sessions. With PR #29 merged, it ends with
   `averaging the last checkpoints into final.pt`.
8. **08 Chat:** Add Input → the finished 07 Anneal. About 7 hours; it runs every evaluation
   at the end.

**Quota rule:** 30 h a week is two 11-hour runs plus ~8 h. When less than a full session
of quota is left, set `SESSION_HOURS` to the quota left minus ~40 minutes. A session that
Kaggle stops (12-hour limit or zero quota) **saves nothing**.

**Rough timeline:** in the week from ~19 Dec, runs 7–8 finish pretraining and the anneal
starts; in the following week, the anneal and chat finish. That puts v2 done around the end
of December.

## 3. Kaggle traps

- **Pinned self-input:** update it before *every* run (step 4), or the run silently redoes
  old steps.
- **Lost sessions:** a session stopped by Kaggle saves nothing, which is why runs stop
  themselves at `SESSION_HOURS`.
- **Queue:** new runs sometimes wait in a queue; restarting usually fixes it. Queue time
  uses no quota.
- **Sign-in:** the browser pane sometimes gets signed out of Kaggle, and the private notebook
  then shows "404". Sign in again yourself; passwords are never stored anywhere.
- **Tests run on Kaggle:** every GPU notebook runs `pytest` before training (`GPU_SETUP` in
  `scripts/v2/make_notebooks.py`), so tests must stay fast and offline.
- **Editor quirks:** notebook cells may not render in the browser pane, but Save Version
  still works. Don't click the cookie banner.

## 4. Open pull requests (not merged)

**PR #29: checkpoint averaging for the anneal, benchmarks after every session**
(branch `v2-anneal-averaging-and-benchmarks`)

1. **Checkpoint averaging.** Llama 3 averages checkpoints during annealing.
   - New train settings `snapshot_every` / `snapshot_from` (default 0 = off) save
     weights-only `snap_<step>.pt` files. The anneal saves steps 1900, 2000, …, 2300.
   - `babygpt/train/average.py` averages the last 5 into `avg.pt` and compares its val loss
     with `best.pt`. The better one is copied to `final.pt`, so averaging can't make the
     model worse. `average.json` says which one won.
   - `train.sh` runs it when a stage finishes, and `chat.sh` uses `anneal/final.pt` if it
     exists.
   - The 06 Pretrain stage is unchanged: no snapshots.
2. **Benchmarks after every session** (`babygpt/eval/bench.py`).
   - Tasks: HellaSwag, ARC-Easy, ARC-Challenge, SciQ (zero-shot, 500 questions each) and
     3-shot arithmetic (+ − ×).
   - `train.sh` scores the stage's model after training and appends a row to `bench.csv` in
     the output. The file is carried to the next session, so it builds a history across runs.
   - It is capped at 15 minutes and never fails a run; `BENCH=0` skips it. It should take
     ~1–3 minutes on Kaggle.
   - It was tested end to end with real downloads. The old GitHub HellaSwag file now returns
     404, and the Hugging Face mirror works.
   - The full local test suite wasn't re-run after the last small edits; CI covers it.

**PR #30: this file.**

**Reading `bench.csv`:** compare runs with each other, not with published numbers (the
scoring differs a little from lm-eval-harness). As a rough guide, a good 125M base model
gets HellaSwag ~30–40%, ARC-Easy ~45–55%, ARC-Challenge ~25–30%, SciQ ~70–80%, and low
arithmetic. Random guessing is 25% on the multiple-choice tasks.

## 5. Open decisions and ideas

- **Train on more data (~14B tokens instead of 7.2B)?** This was deferred to "week 3",
  which is now. It needs data parts 4–6 (CPU notebooks, no GPU quota) and ~6–7 more 06
  runs, about 2 more weeks. Decide from `bench.csv`: if the scores still rise clearly
  between runs, it's worth it.
- **The anneal at 2,048 context has never run on a T4.** It should fit: it uses the same
  tokens per micro-batch as pretraining, and PyTorch uses its memory-efficient attention
  kernel on T4s. If it runs out of memory, the 3-step preflight shows it within minutes. The
  fix is `batch_size: 2`, `grad_accum_steps: 128` in `configs/v2.0/anneal.yaml`, which keeps
  the same 524,288 tokens per step.
- **v2.1 post-training** (rejection sampling, on-policy DPO, merging): not now.
- **Backing checkpoints up to the Hugging Face Hub** would end the pinned-input problem and
  protect against lost sessions. It needs a Hugging Face token saved as a Kaggle secret.
  Not started.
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
