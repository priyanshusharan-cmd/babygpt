#!/usr/bin/env bash
# BabyGPT v1.1.0: re-run chat fine-tuning on the v1.0.0 base model with a chat-first mix.
#   bash scripts/train_v1_1.sh            # from the repo root, on a GPU (~1 hour on a T4)
set -euo pipefail
export PYTHONUNBUFFERED=1
source "$(dirname "$0")/gpus.sh"   # train = python, or torchrun on every GPU

OUT="${OUT:-out/v1.1.0}"     # on Kaggle: /kaggle/working/babygpt-v1.1.0
RELEASE=https://github.com/priyanshusharan-cmd/babygpt/releases/download/v1.0.0
mkdir -p "$OUT/evals" out/v1.0.0
echo "BabyGPT v1.1.0 | output -> $OUT"

echo "== $(date) | 1/4 v1.0.0 models from the GitHub release"
for m in base chat; do
  [ -f "out/v1.0.0/$m.pt" ] || curl -sSfL -o "out/v1.0.0/$m.pt" "$RELEASE/babygpt-v1.0.0-$m.pt"
done
(cd out/v1.0.0 && curl -sSfL "$RELEASE/SHA256SUMS.txt" \
  | sed 's/babygpt-v1.0.0-//' | sha256sum -c -)

echo "== $(date) | 2/4 fine-tuning data: ~150K chats + 20K identity/facts + 15K maths"
if [ ! -f data/sft_v1_1/meta.json ]; then
  python -m babygpt.data.reasoning --tokenizer tokenizers/bpe32k.json --out data/sft_v1_1 \
    --maths 15000 --chat 170000 --identity 20000
fi

echo "== $(date) | 3/4 fine-tuning"
train -m babygpt.train.sft --config configs/v1.1.0/sft.yaml --init out/v1.0.0/base.pt \
  --out-dir "$OUT/chat"

echo "== $(date) | 4/4 evaluations (v1.0.0 chat re-scored at the same settings for comparison)"
python -m babygpt.eval.chat_suite --ckpt "$OUT/chat/best.pt" --out "$OUT/evals/chat_suite.json"
python -m babygpt.eval.chat_suite --ckpt out/v1.0.0/chat.pt --out "$OUT/evals/chat_suite_v1.0.0.json"
python -m babygpt.eval.reasoning_eval --ckpt "$OUT/chat/best.pt" --n 50 --out "$OUT/evals/reasoning.json"
python -m babygpt.eval.hellaswag --ckpt "$OUT/chat/best.pt" --out "$OUT/evals/hellaswag_chat.json"

echo "== $(date) | BabyGPT v1.1.0 done"
ls -la "$OUT" "$OUT/chat" "$OUT/evals"
