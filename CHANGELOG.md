# Changelog

All notable changes to BabyGPT. Versions follow [semantic versioning](https://semver.org).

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

[1.0.0]: https://github.com/priyanshusharan-cmd/babygpt/releases/tag/v1.0.0
