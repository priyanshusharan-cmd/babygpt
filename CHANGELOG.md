# Changelog

All notable changes to BabyGPT. Versions follow [semantic versioning](https://semver.org).

## [1.4.0] - 2026-11-30

Simple questions, smarter search, and a DPO experiment. Fine-tuned on the v1.2.0 base.

### Models
- `babygpt-v1.4.0-chat` (recommended, before DPO): facts **58% with search** (v1.3.0: 56% with
  the same search), clean stop rate **94%**, step-by-step maths 64% (calculator 96%).
- `babygpt-v1.4.0-dpo` (experiment): facts 44% with search, maths 36%. Kept for reference.

### Added
- ~150K simple questions ("What is X?", "Who was X?") from Simple Wikipedia article openings.
- Search prefers the opening summary of the article a question names.
- DPO preference tuning written from scratch (pairs builder and trainer with a reference model).
- Chat app: `--memory N`; by default the model sees only the latest question, which stops it
  repeating a canned reply for the rest of a chat.

### Findings
- DPO with made-up "bad" replies backfired: the model told the pairs apart 99% of the time from
  style alone, learned to reply shorter, and lost facts and maths. v1.5.0 uses on-policy pairs.

## [1.3.0] - 2026-11-30

Look things up instead of guessing: a Wikipedia search tool. Fine-tuned on the v1.2.0 base;
the chat model is attached to the GitHub Release.

### Model
- `babygpt-v1.3.0-chat`: facts test **52% with search** (10% without; v1.2.0: 4%), clean stop
  rate **90%** on the held-out chat test, step-by-step maths 63% (calculator 94%), 0% leaks.

### Added
- Local Wikipedia search: BM25 over all of Simple English Wikipedia (487K passages), offline.
  Build it with `python -m babygpt.rag.index`; the chat app uses it with `--index`.
- Search tool: `<search>query</search>` → `<context>passage</context>`, answered from the passage.
- Knowledge-aware short answers (the planned v1.2.1 fix): direct answers only for questions the
  base model knows; otherwise search, or "I couldn't find it" instead of guessing.
- Search training data from SQuAD 2.0 and trivia grounded in the index.

### Fixed
- The chat app's repetition penalty no longer penalises copying the question into a search,
  and tool calls are written greedily, so search queries are copied exactly.

### Known issues
- Answers are only as good as the passage found: a search that lands on the wrong part of an
  article leads to "not sure" or a wrong answer.

## [1.2.0] - 2026-11-30

Knowledge from Wikipedia, identity through the system prompt, a calculator tool. Model weights
are attached to the GitHub Release.

### Models
- `babygpt-v1.2.0-base`: continued pretraining of v1.0.0 on ~2.0B new tokens (English
  Wikipedia without stubs ~1.2B, fresh FineWeb-Edu ~0.6B, Simple English Wikipedia x2).
  Facts test **30%** (v1.0.0: 12%). Val loss 3.096 on the new Wikipedia-heavy val set.
- `babygpt-v1.2.0-chat`: fine-tuned on ~260K real chats, 40K factual questions, persona chats
  and 40K maths. Step-by-step maths 55% (calculator problems 92%), HellaSwag 26.7%,
  stop rate 52% on a chat test it never trained on, 0% token leaks.

### Added
- Identity through the system prompt: persona chats teach the model to answer from it.
- Calculator tool: `<calc>expr</calc>` → `<result>value</result>` in the engine and app.
- Held-out facts test; Wikipedia/Simple Wikipedia data blends; a preflight that runs every
  pipeline step on a tiny scale before the long run.

### Known issues
- The chat model answers short fact questions with confident made-up names (facts test 4%):
  the trivia Q&A data taught a short-answer format beyond what it knows. Planned fix (v1.2.1):
  train short answers only on questions the base model gets right, "I'm not sure" otherwise.

## [1.1.0] - 2026-11-29

Chat fine-tuning redone on the v1.0.0 base. Model weights are attached to the GitHub Release.

### Model
- `babygpt-v1.1.0-chat`: introduces itself, answers simple questions in a sentence, refuses
  harmful requests. Facts test 10% (v1.0.0 chat: 2%), HellaSwag 26.4% (v1.0.0 chat: 25.2%).

### Changed
- Fine-tuning mix is chat-first: ~150K SmolTalk chats, 20K identity/facts/refusals, 15K maths
  (v1.0.0 was 83% maths). Long chats keep their first complete turns instead of being dropped.
- Default temperature 0.4. Training runs on every GPU (DDP); ~1.8x faster on Kaggle's 2x T4.

### Known issues
- Step-by-step maths fell from 93% to 18%: 15K maths examples were too few. v1.2.0 uses 40K.
- 11 of the 31 chat-test prompts were in the generated training data, so its 74% stop rate is
  inflated. They are excluded from training from v1.2.0 on.

## [1.0.0] - 2026-11-29

First full release. Model weights are attached to the GitHub Release.

### Models
- `babygpt-v1.0.0-base`: 42.26M parameters, pretrained from scratch on 917.5M FineWeb-Edu
  tokens. Val loss 3.579, HellaSwag 26.1%.
- `babygpt-v1.0.0-chat`: fine-tuned on 100K step-by-step maths problems plus SmolTalk chats.
  Maths 93% with thinking (25% without), clean stop rate 71%, 0% token leaks.

### Added
- One-command training pipeline (`scripts/train_v1.sh`) and Kaggle notebook.
- Reasoning mode with `<think>` working, plus a reasoning eval comparing think and direct.

### Fixed
- HellaSwag eval downloads from Hugging Face when the original GitHub file is unavailable.

## [0.3.0]
- Reasoning fine-tuning and continued pretraining (Colab).

## [0.2.0]
- 42M pretraining on 262M tokens, chat SFT, KV-cache engine, chat web app.

## [0.1.0]
- Character-level model on TinyShakespeare, byte-level BPE tokenizer.

[1.4.0]: https://github.com/priyanshusharan-cmd/babygpt/releases/tag/v1.4.0
[1.3.0]: https://github.com/priyanshusharan-cmd/babygpt/releases/tag/v1.3.0
[1.2.0]: https://github.com/priyanshusharan-cmd/babygpt/releases/tag/v1.2.0
[1.1.0]: https://github.com/priyanshusharan-cmd/babygpt/releases/tag/v1.1.0
[1.0.0]: https://github.com/priyanshusharan-cmd/babygpt/releases/tag/v1.0.0
