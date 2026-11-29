# BabyGPT 42M: pretraining and chat fine-tuning

The first BabyGPT trained on real web text, then fine-tuned to chat. Everything is from
scratch: the BPE tokenizer, the model code, the training loops and the inference engine.

| | |
|---|---|
| Parameters | 42.26M (8 layers, 8 heads, d_model 512, context 512, 32,768-token vocab) |
| Hardware | one free Google Colab T4, float16 with loss scaling |
| Pretraining data | 300M tokens of FineWeb-Edu (sample-10BT), 292,683 documents, `tokenizers/bpe32k.json` |
| Chat data | 150,000 conversations from SmolTalk (`HuggingFaceTB/smol-smoltalk`) |

## Pretraining

4,000 steps × 65,536 tokens = **262M tokens** (just under one pass over the data) at about
38,000 tokens/s, roughly 2 hours.

![loss curve](babygpt_42m_loss.png)

| Step | Train loss | Val loss |
|---|---|---|
| 0 | 10.494 | 10.495 |
| 500 | 5.180 | 5.190 |
| 1,000 | 4.484 | 4.541 |
| 2,000 | 4.098 | 4.169 |
| 3,000 | 3.903 | 3.998 |
| 4,000 | 3.820 | **3.921** |

- **Correct start:** step-0 loss 10.49 ≈ ln(32,768) = 10.40, a uniform guess over the vocabulary.
- **No overfitting:** train and val stay within 0.1 of each other, because every token is new
  (less than one pass over the data). Compare the Shakespeare run, which overfit after 1,750 steps.
- **Still improving at the end:** val loss fell 0.08 over the last 1,000 steps. The model is
  compute-limited, not data-limited: the Chinchilla rule of thumb (~20 tokens per parameter)
  suggests ~850M tokens for this size, about 3× what one free session allowed.
- e^3.92 ≈ 50: at each step the model is effectively choosing among ~50 likely tokens out of 32,768.

## Chat fine-tuning (SFT)

3,000 steps × 32 conversations, learning rate 3e-4 → 3e-5, loss only on the assistant's tokens,
about 21 minutes.

| Step | Chat val loss |
|---|---|
| 2,000 | 2.159 |
| 2,500 | 2.113 |
| 3,000 | **2.093** (best, saved as `best.pt`) |

## Chat evaluation (31 fixed prompts, `evals/chat_prompts.jsonl`)

| Model | Clean stop rate | Special-token leaks | Avg reply length |
|---|---|---|---|
| Base model (pretraining only) | 0% | 16% | 135 words |
| **Chat model (after SFT)** | **65%** | **0%** | 88 words |

- **SFT taught the chat format.** The base model never ends its turn and sometimes writes
  `<|user|>`-style text; the chat model stops on its own in 65% of replies and never leaks
  special tokens.
- **Target not yet met:** the build plan's target is a ≥ 95% stop rate. The remaining 35% hit
  the 200-token limit, usually by rambling or repeating. Fixes: more SFT steps, filtering long
  training conversations, and a longer pretraining run (a stronger base model).

## Honest assessment

A 42M model trained for 2 hours on one free GPU is far smaller than ChatGPT-class models.
It produces fluent English and follows the chat turn format, but it often gets facts wrong
and loses the thread in longer answers. What this run shows is the full pipeline working at
small scale, with measured numbers at each stage.

## Still to fill in

The Colab session ended before these could be copied off the notebook:

- HellaSwag accuracy for the base and chat models (the eval ran; results are in
  `My Drive/BabyGPT/out/42m/hellaswag.json` and `.../sft_42m/hellaswag.json` if it finished)
- Example replies (`My Drive/BabyGPT/out/sft_42m/chat_suite.json` and `samples.txt`)

## Reproduce

```bash
bash scripts/overnight.sh   # on a Colab T4, from the repo root with Drive mounted
```
