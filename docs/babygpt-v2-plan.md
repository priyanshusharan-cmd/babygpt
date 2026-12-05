# BabyGPT v2: architecture and implementation plan

v2 is a new model trained from scratch on **free Kaggle compute only**: English text plus
maths, ~125M parameters, a modern (Llama-style) architecture and a new tokenizer. Paid
compute, a ~1B model and Hindi (Devanagari + Hinglish) are left for v3.

## Why v2 starts from scratch, and why v2.x never has to again

v1.5 hit the 42M model's ceiling: HellaSwag stayed at 26.6% after ~3B tokens, and the chat
model forgot facts its base knew (40% → 8%). More fine-tuning can't fix capacity.

A new tokenizer or architecture makes old weights useless, so v2.0 changes both **once**
and then locks them. Every v2.x release continues from a v2 checkpoint:

| Release kind | Starts from | Kaggle time |
|---|---|---|
| better chat, tools, answers | v2 base | hours (fine-tuning only) |
| more knowledge | `stable.pt` (the main stage's last checkpoint, before the learning-rate decay): more tokens, then anneal again | 1-2 weeks |
| longer context | latest base: short extension run | ~1 day |

`stable.pt` is the key: continuing from a fully decayed model works badly, continuing from
the pre-decay checkpoint works as if training never stopped (the WSD schedule's purpose).

## Model: `babygpt-v2-125m`

Same shape as SmolLM2-135M, the strongest published model at this size.

| | v1.5 | v2 |
|---|---|---|
| parameters | 42.3M | **125.1M** |
| layers × width | 8 × 512 | **30 × 576** (deep and thin wins at small sizes: MobileLLM) |
| attention | 8 heads | **9 query heads, 3 key/value heads** (grouped-query attention; 3× smaller KV cache) |
| positions | learned, max 512 | **RoPE** (θ 10,000): 1024 tokens in the main stage, 2048 from the anneal on |
| norm | LayerNorm | **RMSNorm**, computed in float32 (T4 has no bf16; this keeps fp16 safe) |
| QK-norm | no | **yes** (RMSNorm on queries and keys: bounded attention logits, stable fp16) |
| MLP | GELU, 4× | **SwiGLU**, hidden 1536 |
| biases | yes | **no** |
| embeddings | tied | tied (saves 19M parameters, standard below ~500M) |

Parameter count: embeddings 32,768 × 576 = 18.9M; each block 3.54M (attention 0.88M, MLP
2.65M); 30 blocks = 106.2M; total **125.1M**. Every new piece is a `ModelConfig` flag whose
default is the v1 behaviour, so v1 checkpoints load and run unchanged.

## Tokenizer: `tokenizers/bpe32k-v2.json`

- Byte-level BPE (our own trainer), 32,768 tokens, same 4 special tokens.
- **Every digit is its own token** (split pattern `\p{N}` instead of GPT-4's `\p{N}{1,3}`),
  as in Llama 2, Mistral and SmolLM. "859" becomes 8 · 5 · 9, so carries and place value
  line up with tokens. This is the biggest single help for arithmetic.
- Trained on ~300 MB of the v2 pretraining mix (web, Wikipedia, maths, textbooks).

## Training recipe

Optimizer: **Muon** (momentum 0.95, lr 0.02) for every weight matrix in the blocks,
**AdamW** (lr 3e-3, betas 0.9/0.95) for embeddings and norm gains: the split nanochat and
the modded-nanogpt speedrun use. Schedule: **WSD** (warmup, stable, decay).

| Stage | Data | Tokens | Context | Steps × tokens/step | 2× T4 time |
|---|---|---|---|---|---|
| 1. main (stable lr) | FineWeb-Edu 50%, DCLM 22%, Wikipedia 10%, Cosmopedia v2 10%, FineMath-3+ 8% | 7.2B | 1024 | 13,700 × 524K | ~115 h (measured 17.6K tok/s) |
| 2. anneal (lr → 0) | FineWeb-Edu score≥4 30%, Cosmopedia v2 25%, Wikipedia 20%, FineMath-4+ 15%, Simple Wikipedia 10% | 1.2B | 2048 | 2,300 × 524K | ~20 h |
| 3. chat (SFT) | v1.4's proven mix: 300K chats, 60K step-by-step maths, Wikipedia search tool, calculator, simple questions, identity, "I don't know" for unknown facts | ~0.4B | 1024 | 12,000 | ~5 h |

Maths is ~8% of the main stage and ~15% of the anneal: maths text is English, it trains
step-by-step reasoning, and step-by-step maths is BabyGPT's strongest skill. All datasets
are open and ungated on Hugging Face (checked): `HuggingFaceFW/fineweb-edu` (sample-100BT),
`mlfoundations/dclm-baseline-1.0-parquet`, `wikimedia/wikipedia`,
`HuggingFaceTB/smollm-corpus` (cosmopedia-v2), `HuggingFaceTB/finemath`. Left out:
Nemotron-CC (gated) and Stack-Edu code (needs a separate download; code comes in v3).

If the quota runs short, the main stage can stop early (minimum ~4B tokens) and go straight
to the anneal: that is what WSD allows.

## Kaggle notebooks

Run them in order. Notebooks only clone `main` and call scripts, like v1.

| # | Kaggle title | Accelerator | Inputs | Time | Output |
|---|---|---|---|---|---|
| 01 | BabyGPT v2 01 Data Part 1 | none (CPU) | — | ~1.5 h | `v2_main_part1/` 2.4B tokens |
| 02 | BabyGPT v2 02 Data Part 2 | none | — | ~1.5 h | `v2_main_part2/` |
| 03 | BabyGPT v2 03 Data Part 3 | none | — | ~1.5 h | `v2_main_part3/` |
| 04 | BabyGPT v2 04 Data Anneal | none | — | ~1 h | `v2_anneal/` 1.2B tokens |
| 05 | BabyGPT v2 05 Speed and Ablation | GPU T4 x2 | 01 | ~3 h | tok/s, memory, v1 vs v2 vs v2+Muon |
| 06 | BabyGPT v2 06 Pretrain | GPU T4 x2 | 01, 02, 03, and 06 itself | ~11 runs × 11 h | `stable.pt` |
| 07 | BabyGPT v2 07 Anneal | GPU T4 x2 | 04, 06, and 07 itself | ~2 runs | `base.pt` |
| 08 | BabyGPT v2 08 Chat | GPU T4 x2 | 07 | ~7 h | `chat.pt` + evals |

Data notebooks need no GPU quota and can run at the same time. Training notebooks stop
themselves after 11 hours with a checkpoint saved; add the notebook's own previous output
as an input and run it again to continue exactly where it stopped.

Kaggle also offers a free TPU v5e-8 (much more raw compute), but it needs a PyTorch/XLA
port of the training loop; that is a later, optional experiment, not part of v2.0.

## Post-training: what the big labs do, and what fits a 125M model

Published recipes (InstructGPT, Llama 3, Tulu 3, Gemma, SmolLM3) share one shape:
SFT for format and tools → preference tuning (DPO-style) → RL with verifiable rewards for
reasoning → distillation and checkpoint merging, with an evaluation gate after every stage.
What carries over to BabyGPT, and when:

| Lab practice | BabyGPT v2 | When |
|---|---|---|
| curated, high-quality SFT data beats more data | v1.4's mix, the best measured v1 recipe; 2048-token chats | v2.0 |
| honesty / calibration: don't state facts the model doesn't know | "known QA": direct answers only for facts the base gets right, otherwise search or "I don't know" | v2.0 |
| tools instead of guessing (search, calculator) | Wikipedia search and calculator, longer passages (250 words) | v2.0 |
| evaluation gate per stage | held-out chat loss picks the checkpoint; the facts and chat tests are never trained on | v2.0 |
| rejection sampling on the model's own outputs (Llama 3) | sample several answers to checkable questions (maths, passages), keep the right ones | v2.1 |
| on-policy preference tuning (DPO/APO) | DPO on the model's own right vs wrong answers, plus an SFT term (built in v1.5) | v2.1 |
| checkpoint averaging / model merging (Llama 3, SmolLM3) | average the last checkpoints, merge SFT and DPO, keep what the dev set prefers | v2.1 |
| RL with verifiable rewards (GRPO) | skipped: published results show it hurts maths below ~0.5B | v3 |
| distillation from a bigger teacher | sequence-level only (SmolTalk, Cosmopedia are written by larger open models); logit distillation needs the teacher's tokenizer | v3 |

## Evaluations (each saved as JSON)

HellaSwag (target low 30s, v1.5: 26.6%), facts with and without search, chat suite
(clean stops, leaks), step-by-step maths with and without thinking, calculator maths. The
speed and ablation notebook must show v2 + Muon beating v1's architecture at equal tokens
before the long run starts.

## Code changes

1. `babygpt/model/`: RoPE, RMSNorm, SwiGLU, grouped-query attention, QK-norm, no-bias;
   KV cache sized by key/value heads.
2. `babygpt/train/`: Muon (+ AdamW for the rest), WSD schedule, per-group learning rates,
   `--hours` time limit that saves and exits cleanly.
3. `babygpt/tokenizer`, `babygpt/data/`: digit-split tokenizer, new datasets, `--part i/n`
   sharding of the streamed sources, `combine` to train on several data parts at once.
4. `configs/v2.0/`, `scripts/v2/` (data, speed and ablation, train, chat), and the notebooks
   written by `scripts/v2/make_notebooks.py`.

## Roadmap

| Version | Adds | Kaggle time |
|---|---|---|
| v2.0 | the model above: pretrain, anneal, chat with calculator and search | ~4-5 weeks |
| v2.1 | better chat: multi-turn, identity, "I don't know", on-policy DPO | ~1 day |
| v2.2 | more knowledge: +3-4B tokens from `stable.pt`, anneal again | ~2 weeks |
| v2.3 | reasoning: more `<think>` data, word problems, GSM8K-style maths, better search | ~2 days |
| v2.4 | 4096-token context | ~1-2 days |
| v2.5 | final v2: more pretraining if quota allows, polished chat, checkpoint averaging | ~1-2 weeks |
| v3 | paid compute: ~1B parameters, tokenizer with Devanagari, Hindi + Hinglish | — |
