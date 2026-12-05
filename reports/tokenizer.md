# Phase 2: BabyGPT tokenizers

Byte-level BPE tokenizers trained from scratch with `babygpt/tokenizer/bpe.py`
(GPT-4 split pattern, 4 special tokens). Compression is measured on the held-out last 5%
of each text sample; higher bytes per token means more text fits in the context window.

| Tokenizer | Trained on | Vocab | Merges | Train time | Peak RAM | Bytes/token | GPT-2 (50,257 vocab) |
|---|---|---|---|---|---|---|---|
| `tokenizers/bpe8k.json` | 190M chars of TinyStories | 8,192 | 7,932 | 26 s | 1.0 GB | **4.27** | 4.01 |
| `tokenizers/bpe32k.json` | 284M chars of FineWeb-Edu (sample-10BT) | 32,768 | 32,508 | 105 s | 3.8 GB | **4.65** | 4.62 |
| `tokenizers/bpe32k-v2.json` (one token per digit) | 284M chars of the v2 mix: FineWeb-Edu, DCLM, Wikipedia, FineMath, Cosmopedia | 32,768 | 32,508 | 118 s | 3.6 GB | **4.26** | 4.36 |
| demo only | 1.1M chars of TinyShakespeare | 4,096 | 3,836 | 0.7 s | — | 3.25 | — |

Measured on an Apple Silicon Mac with 16 GB RAM, Python 3.12.

## What the numbers say

- **bpe8k beats GPT-2 on stories with a vocab 6× smaller.** TinyStories uses a small,
  simple vocabulary, so 8k tokens specialised for it cover it better than a general 50k vocab.
- **bpe32k matches GPT-2 on web text with 35% fewer tokens.** A smaller vocab also means a
  smaller embedding matrix: 32,768 × 768 = 25.2M parameters instead of 38.6M at the 124M scale.
- **Training is fast in plain Python** because each distinct word is processed once
  (weighted by its count) and each merge only updates the words that contain the merged pair.
  A test checks this gives exactly the same merges as the slow textbook algorithm.

## Longest learned tokens

- bpe8k: ` accomplishment`, ` uncomfortable`, ` compassionate`, ` understanding`, ` neighbourhood`
- bpe32k: ` telecommunications`, ` disproportionately`, ` interdisciplinary`, ` neurotransmitters`

Both learned whole common words with their leading space, as expected from the GPT-4 split pattern.

## Reproduce

```bash
python -m babygpt.data.download_text --dataset tinystories --mb 200
python -m babygpt.data.download_text --dataset fineweb-edu --mb 300
python -m babygpt.tokenizer.train --input data/text/tinystories.txt --vocab 8192 --out tokenizers/bpe8k.json
python -m babygpt.tokenizer.train --input data/text/fineweb-edu.txt --vocab 32768 --out tokenizers/bpe32k.json
```
