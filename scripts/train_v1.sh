#!/usr/bin/env bash
# BabyGPT v1.0.0: the full pipeline in one GPU session (Kaggle T4, ~9 hours).
#   bash scripts/train_v1.sh            # from the repo root
# Steps are skipped when their output exists; pretraining resumes after an interruption.
set -euo pipefail
export PYTHONUNBUFFERED=1
source "$(dirname "$0")/gpus.sh"   # train = python, or torchrun on every GPU

OUT="${OUT:-out/v1.0.0}"     # on Kaggle: /kaggle/working/babygpt-v1.0.0 (kept as the output)
mkdir -p "$OUT/evals"
echo "BabyGPT v1.0.0 | output -> $OUT"

echo "== $(date) | 1/5 pretraining data: ~940M FineWeb-Edu tokens"
if [ ! -f data/fineweb_v1/meta.json ]; then
  python -m babygpt.data.prepare_tokens --dataset fineweb-edu --max-tokens 9.4e8 \
    --tokenizer tokenizers/bpe32k.json --out data/fineweb_v1 --workers "$(nproc)"
fi

echo "== $(date) | 2/5 pretraining (42M params, 14,000 steps)"
train -m babygpt.train.pretrain --config configs/v1.0.0/pretrain.yaml --out-dir "$OUT/base" --resume

echo "== $(date) | 3/5 fine-tuning data: 100K reasoning maths + 60K chats"
if [ ! -f data/sft_v1/meta.json ]; then
  python -m babygpt.data.reasoning --tokenizer tokenizers/bpe32k.json --out data/sft_v1 \
    --maths 100000 --chat 60000
fi

echo "== $(date) | 4/5 fine-tuning (reasoning + chat)"
train -m babygpt.train.sft --config configs/v1.0.0/sft.yaml --init "$OUT/base/best.pt" \
  --out-dir "$OUT/chat"

echo "== $(date) | 5/5 evaluations"
python -m babygpt.eval.reasoning_eval --ckpt "$OUT/chat/best.pt" --n 50 --out "$OUT/evals/reasoning.json"
python -m babygpt.eval.chat_suite --ckpt "$OUT/chat/best.pt" --out "$OUT/evals/chat_suite.json"
python -m babygpt.eval.hellaswag --ckpt "$OUT/base/best.pt" --out "$OUT/evals/hellaswag_base.json"
python -m babygpt.eval.hellaswag --ckpt "$OUT/chat/best.pt" --out "$OUT/evals/hellaswag_chat.json"

rm -f "$OUT/base/latest.pt"   # optimizer state isn't needed after training; keeps the download small
echo "== $(date) | BabyGPT v1.0.0 done"
ls -la "$OUT" "$OUT/base" "$OUT/chat" "$OUT/evals"
