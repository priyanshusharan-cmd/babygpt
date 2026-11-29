# Phase 1: character-level BabyGPT on TinyShakespeare

A 10.77M-parameter GPT (6 layers, 6 heads, d_model 384, context 256, dropout 0.2) trained from
scratch on TinyShakespeare (1.0M training characters, 65-character vocabulary).

- **Hardware:** free Google Colab T4, float16 with loss scaling
- **Speed:** ~118,000 tokens/s (about 70× the same run on the author's Mac GPU)
- **Run:** 5,000 steps × 16,384 tokens = 82M tokens (≈ 82 passes over the training text), about 15 minutes

![loss curve](shakespeare_loss.png)

| Step | Train loss | Val loss | Note |
|---|---|---|---|
| 0 | 4.303 | 4.300 | ≈ ln(65) = 4.17: a uniform guess over 65 characters |
| 500 | 1.526 | 1.723 | |
| 1,000 | 1.260 | 1.533 | |
| 1,750 | 1.090 | **1.472** | best val loss |
| 3,000 | 0.851 | 1.558 | |
| 5,000 | 0.598 | 1.743 | final, overfit |

**Result: best val loss 1.472, meeting the Phase 1 target of about 1.5.**

## What happened

- **Learning:** val loss fell from 4.30 to 1.47. At the best checkpoint, e^1.47 ≈ 4.4, so for
  each next character the model is effectively choosing among about 4 candidates instead of 65.
- **Overfitting after step 1,750:** train loss kept falling to 0.60 while val loss rose back
  to 1.74. With only 1 MB of text and 10.7M parameters, the model starts memorising the
  training text instead of learning patterns that carry over to unseen text.
- **Fix added to the code:** training now also saves `best.pt` (lowest val loss) next to
  `latest.pt`, so a run that overfits at the end still keeps its best model. Stopping around
  step 2,000 (or using more data) would give the same result in less time.

## Sample (final checkpoint, prompt "ROMEO:", temperature 0.8)

```
ROMEO:
Say that I live, that I hate thee store.

FRIAR LAURENCE:
Thou shalt not be found ere I was gone to him.

ROMEO:
In faith, I hope; I have it stay'd for for shame:
If that thy wits riddle were in so heavy,
I'll make a true part of thee. And let them away:
```

The model has learned the play format (speaker names in capitals, line breaks, verse rhythm),
real words and archaic forms ("thou shalt", "stay'd"), and character names that fit the
scene. The meaning drifts after a line or two, as expected at this size. Some of the
fluency of this overfit checkpoint comes from memorised phrases.

## Sanity checks that passed

- Step-0 loss 4.30 ≈ ln(65) = 4.17 (correct initialisation)
- `torch.float16` picked automatically on the T4 (bf16 would be emulated, which is slow)
- Gradient norm settled around 0.3 with no spikes; clipping at 1.0 never had to fight
- All 85 tests passed on the Colab GPU before training (1 CPU-only test skipped)

## Reproduce

```bash
python -m babygpt.data.prepare_shakespeare
python -m babygpt.train.pretrain --config configs/shakespeare_char.yaml
python -m babygpt.sample --ckpt out/shakespeare/best.pt --prompt "ROMEO:"
```
