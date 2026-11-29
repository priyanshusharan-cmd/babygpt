# Model card: BabyGPT v1.0.0 (42M)

## Summary

A 42M-parameter decoder-only transformer (GPT-2 style), trained from scratch as a learning and
portfolio project. Pretrained on educational web text, then fine-tuned for chat and
step-by-step maths reasoning.

| | |
|---|---|
| Architecture | 8 layers, 8 heads, d_model 512, learned positions, pre-norm, GELU, tied embeddings |
| Context | 512 tokens |
| Tokenizer | byte-level BPE, 32,768 tokens incl. `<\|bos\|>`, `<\|user\|>`, `<\|assistant\|>`, `<\|end\|>` |
| Parameters | 42.26M |
| Checkpoints | `babygpt-v1.0.0-base.pt` (pretrained), `babygpt-v1.0.0-chat.pt` (chat + reasoning) |

## Training data

- **Pretraining:** 917.5M tokens from FineWeb-Edu `sample-10BT` (HuggingFaceFW), English web
  pages filtered for educational value.
- **Fine-tuning:** 118K conversations: generated step-by-step maths problems (addition,
  subtraction, multiplication, word problems) with `<think>` working, plus chats from
  `HuggingFaceTB/smol-smoltalk`. Loss on assistant turns only.

## Training compute

One free Kaggle T4 (float16): 6.5 hours of pretraining plus 30 minutes of fine-tuning.

## Evaluation

| Metric | Base | Chat |
|---|---|---|
| Pretraining val loss | 3.579 | n/a |
| Chat val loss | n/a | 0.553 |
| HellaSwag (10,042 examples, random 25%) | 26.1% | 25.2% |
| Maths with thinking / without (200 problems) | n/a | 93% / 25% |
| Clean stop rate (31 prompts) | n/a | 71% |
| Special-token leak rate | n/a | 0% |

Details in [reports/babygpt_v1.0.0.md](reports/babygpt_v1.0.0.md).

## Intended use

Learning, demos and experiments with the full LLM pipeline. It is a portfolio project.

## Limitations

- Small and briefly trained: frequent factual errors, reasoning is reliable only for the maths formats it was trained on.
- 512-token context: long conversations are trimmed from the oldest messages.
- English only in practice; other languages tokenize correctly but were barely seen in training.
- No safety tuning beyond what the chat data contains; replies may be wrong or inappropriate.
- Not for medical, legal, financial or any other advice.
