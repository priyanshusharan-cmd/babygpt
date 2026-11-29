#!/usr/bin/env bash
# BabyGPT v1.2.0: knowledge. Continued pretraining on Wikipedia + FineWeb-Edu from the
# v1.0.0 base, then chat fine-tuning with factual Q&A, "I don't know" and the calculator.
#   bash scripts/train_v1_2.sh        # from the repo root, on GPUs (~9 hours on 2x T4)
# Steps are skipped when their output exists; pretraining resumes after an interruption.
set -euo pipefail
export PYTHONUNBUFFERED=1
source "$(dirname "$0")/gpus.sh"   # train = python, or torchrun on every GPU

OUT="${OUT:-out/v1.2.0}"     # on Kaggle: /kaggle/working/babygpt-v1.2.0
REL=https://github.com/priyanshusharan-cmd/babygpt/releases/download
mkdir -p "$OUT/evals" out/v1.0.0 out/v1.1.0
echo "BabyGPT v1.2.0 | output -> $OUT"

echo "== $(date) | 1/6 earlier models from the GitHub releases"
[ -f out/v1.0.0/base.pt ] || curl -sSfL -o out/v1.0.0/base.pt "$REL/v1.0.0/babygpt-v1.0.0-base.pt"
(cd out/v1.0.0 && curl -sSfL "$REL/v1.0.0/SHA256SUMS.txt" | grep base \
  | sed 's/babygpt-v1.0.0-//' | sha256sum -c -)
# v1.1.0 chat, only to compare against (skipped if that release doesn't exist)
[ -f out/v1.1.0/chat.pt ] || curl -sSfL -o out/v1.1.0/chat.pt \
  "$REL/v1.1.0/babygpt-v1.1.0-chat.pt" || rm -f out/v1.1.0/chat.pt

echo "== $(date) | 2/6 knowledge data: ~2.0B tokens (Wikipedia 62%, FineWeb-Edu 32%, Simple Wikipedia x2 6%)"
if [ ! -f data/knowledge_v1_2/meta.json ]; then
  python -m babygpt.data.prepare_tokens \
    --dataset wikipedia:0.62,fineweb-edu:0.32,simple-wikipedia*2:0.06 \
    --skip fineweb-edu=1000000 --min-chars wikipedia=2000 --max-tokens 2.01e9 \
    --tokenizer tokenizers/bpe32k.json --out data/knowledge_v1_2 --workers "$(nproc)"
fi

echo "== $(date) | 3/6 continued pretraining (30,600 steps)"
train -m babygpt.train.pretrain --config configs/v1.2.0/pretrain.yaml \
  --init out/v1.0.0/base.pt --out-dir "$OUT/base" --resume

echo "== $(date) | 4/6 fine-tuning data: ~260K real chats + 40K factual Q&A + 6K persona chats + 40K maths"
if [ ! -f data/sft_v1_2/meta.json ]; then
  python -m babygpt.data.reasoning --tokenizer tokenizers/bpe32k.json --out data/sft_v1_2 \
    --maths 40000 --chat 300000 --identity 6000 --qa 40000
fi

echo "== $(date) | 5/6 fine-tuning"
train -m babygpt.train.sft --config configs/v1.2.0/sft.yaml --init "$OUT/base/best.pt" \
  --out-dir "$OUT/chat"

echo "== $(date) | 6/6 evaluations (earlier versions scored the same way for comparison)"
E="$OUT/evals"
python -m babygpt.eval.facts --base --ckpt "$OUT/base/best.pt" --out "$E/facts_base.json"
python -m babygpt.eval.facts --base --ckpt out/v1.0.0/base.pt --out "$E/facts_base_v1.0.0.json"
python -m babygpt.eval.facts --ckpt "$OUT/chat/best.pt" --out "$E/facts_chat.json"
[ -f out/v1.1.0/chat.pt ] && python -m babygpt.eval.facts --ckpt out/v1.1.0/chat.pt \
  --out "$E/facts_chat_v1.1.0.json"
python -m babygpt.eval.chat_suite --ckpt "$OUT/chat/best.pt" --out "$E/chat_suite.json"
python -m babygpt.eval.reasoning_eval --ckpt "$OUT/chat/best.pt" --n 50 --out "$E/reasoning.json"
python -m babygpt.eval.hellaswag --ckpt "$OUT/base/best.pt" --out "$E/hellaswag_base.json"
python -m babygpt.eval.hellaswag --ckpt "$OUT/chat/best.pt" --out "$E/hellaswag_chat.json"

rm -f "$OUT/base/latest.pt"   # optimizer state isn't needed after training; keeps the download small
echo "== $(date) | BabyGPT v1.2.0 done"
ls -la "$OUT" "$OUT/base" "$OUT/chat" "$OUT/evals"
