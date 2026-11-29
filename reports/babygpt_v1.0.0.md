# BabyGPT v1.0.0: results

The first full release: a 42M-parameter model pretrained from scratch on 917M tokens, then
fine-tuned for chat and step-by-step maths. Trained in one Kaggle session on a free T4 GPU
(`notebooks/babygpt-v1.0.0-kaggle.ipynb`, `scripts/train_v1.sh`), about 7 hours end to end.

## Scorecard

| Metric | Result | Target |
|---|---|---|
| Pretraining val loss | **3.579** | ≤ 3.6 ✅ |
| Maths with thinking: addition / subtraction / word problems | **100% / 98% / 100%** | ≥ 80% ✅ |
| Maths with thinking: multiplication | 74% | — |
| Maths overall: with vs without thinking | **93% vs 25%** | — |
| Chat token leaks (31 prompts) | **0%** | 0% ✅ |
| Chat clean stop rate (31 prompts) | 71% | ≥ 90% ❌ |
| HellaSwag, base / chat (10,042 examples, random 25%) | 26.1% / 25.2% | ≥ 27% ❌ |

## Pretraining

![loss](babygpt_v1.0.0_loss.png)

- 14,000 steps × 65,536 tokens = 917.5M tokens of FineWeb-Edu, learning rate 1e-3 with
  warmup and cosine decay, float16 on a T4 at ~40K tokens/s (6.5 hours).
- Val loss fell from 10.51 to 3.579 and was still falling at the end, with train and val
  close together: no overfitting. The earlier 262M-token run reached 3.92.

## Fine-tuning (reasoning + chat)

- 118,218 training conversations: 100K generated step-by-step maths problems with `<think>`
  working, plus SmolTalk chats. Loss on assistant turns only; 5,000 steps, batch 32 (~30 min).
- Chat val loss fell from 3.06 to 0.553.

## Reasoning

On 50 unseen problems per task, thinking step by step lifts accuracy from 25% to 93%:

| Task | Direct | Think |
|---|---|---|
| Addition | 8% | 100% |
| Subtraction | 8% | 98% |
| Multiplication | 48% | 74% |
| Word problems | 36% | 100% |

The model can't add in its head, but it reliably runs the column-by-column procedure it was taught.

## Chat

22 of 31 prompts ended cleanly. It answers simple facts ("The capital of France is Paris."),
but it often repeats itself and makes up details on open questions. Replies that never
stopped covered coding, advice, a list, a maths definition, and the unsafe prompt.

## Honest assessment

- **Worked:** pretraining hit its target, and the reasoning fine-tune is a clear success.
- **Weak:** stopping (71%) and general knowledge. A 26% HellaSwag score is typical for 42M
  parameters on under 1B tokens.
- **Next:** v1.1 adds more pretraining data (aimed at HellaSwag and knowledge). v1.2 adds
  focused chat, identity and safety fine-tuning (aimed at the stop rate and refusals).

## Reproduce

Import the notebook into Kaggle, choose a T4 GPU, and Save Version (Run All). Or, on any CUDA machine:

```bash
OUT=out/v1.0.0 bash scripts/train_v1.sh
```
