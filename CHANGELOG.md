# Changelog

All notable changes to BabyGPT. Versions follow [semantic versioning](https://semver.org).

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

[1.1.0]: https://github.com/priyanshusharan-cmd/babygpt/releases/tag/v1.1.0
[1.0.0]: https://github.com/priyanshusharan-cmd/babygpt/releases/tag/v1.0.0
