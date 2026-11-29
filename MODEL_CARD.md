# Model card: BabyGPT 42M chat

## Summary

A 42M-parameter decoder-only transformer (GPT-2 style), trained from scratch as a learning and
portfolio project. Pretrained on educational web text, then fine-tuned to follow a chat format.

| | |
|---|---|
| Architecture | 8 layers, 8 heads, d_model 512, learned positions, pre-norm, GELU, tied embeddings |
| Context | 512 tokens |
| Tokenizer | byte-level BPE, 32,768 tokens incl. `<\|bos\|>`, `<\|user\|>`, `<\|assistant\|>`, `<\|end\|>` |
| Parameters | 42.26M |
| Checkpoints | `base.pt` (pretrained), `sft_42m/best.pt` (chat) |

## Training data

- **Pretraining:** 262M tokens from FineWeb-Edu `sample-10BT` (HuggingFaceFW), English web
  pages filtered for educational value.
- **Chat fine-tuning:** 150,000 conversations from `HuggingFaceTB/smol-smoltalk`, a synthetic
  conversation set designed for small models. Loss on assistant turns only.

## Training compute

One free Google Colab T4 (float16): about 2 hours of pretraining plus 21 minutes of SFT.

## Evaluation

| Metric | Base | Chat |
|---|---|---|
| Pretraining val loss | 3.92 | n/a |
| Chat val loss | n/a | 2.09 |
| Clean stop rate (31 prompts) | 0% | 65% |
| Special-token leak rate | 16% | 0% |
| HellaSwag (random 25%) | see `reports/babygpt_42m.md` | |

## Intended use

Learning, demos and experiments with the full LLM pipeline. It is a portfolio project.

## Limitations

- Small and briefly trained: frequent factual errors, weak reasoning, no arithmetic reliability.
- 512-token context: long conversations are trimmed from the oldest messages.
- English only in practice; other languages tokenize correctly but were barely seen in training.
- No safety tuning beyond what the chat data contains; replies may be wrong or inappropriate.
- Not for medical, legal, financial or any other advice.
