#!/usr/bin/env bash
# Full BabyGPT pipeline for one free Colab T4 session, run from the repo root:
#   1. stream FineWeb-Edu and tokenize ~300M tokens into shards
#   2. pretrain the 42M model (resumable)
#   3. tokenize SmolTalk conversations and chat fine-tune
#   4. score the chat model on the fixed prompt suite
# Each step is skipped if its output already exists, so the script is safe to re-run.
# Checkpoints stay on local disk (fast); best weights, logs and samples are copied to
# Google Drive regularly so they survive a disconnect.
set -euo pipefail

DRIVE="${DRIVE:-/content/drive/MyDrive/BabyGPT}"
OUT=out
mkdir -p "$DRIVE/out/42m" "$DRIVE/out/sft_42m" "$DRIVE/evals" "$OUT"

sync_to_drive() {
  for run in 42m sft_42m; do
    for f in best.pt log.csv samples.txt; do
      [ -f "$OUT/$run/$f" ] && cp -f "$OUT/$run/$f" "$DRIVE/out/$run/$f" || true
    done
  done
}

# Copy progress to Drive every 30 minutes in the background.
( while true; do sleep 1800; sync_to_drive; done ) &
SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true; sync_to_drive' EXIT

echo "== $(date) | 1/4 pretraining data"
if [ ! -f data/fineweb_edu/meta.json ]; then
  python -m babygpt.data.prepare_tokens --dataset fineweb-edu --max-tokens 3e8 \
    --tokenizer tokenizers/bpe32k.json --out data/fineweb_edu --workers "$(nproc)"
fi

echo "== $(date) | 2/4 pretraining"
python -m babygpt.train.pretrain --config configs/fineweb_42m.yaml --out-dir "$OUT/42m" --resume
sync_to_drive

echo "== $(date) | 3/4 chat fine-tuning"
if [ ! -f data/sft/meta.json ]; then
  python -m babygpt.data.prepare_sft --tokenizer tokenizers/bpe32k.json --out data/sft \
    --max-len 513 --max-convs 150000
fi
python -m babygpt.train.sft --config configs/sft_42m.yaml --init "$OUT/42m/best.pt" \
  --out-dir "$OUT/sft_42m"
sync_to_drive

echo "== $(date) | 4/4 chat evaluation"
python -m babygpt.eval.chat_suite --ckpt "$OUT/sft_42m/best.pt" --out "$DRIVE/evals/sft_42m.json"
python -m babygpt.eval.chat_suite --ckpt "$OUT/42m/best.pt" --out "$DRIVE/evals/base_42m.json" || true

echo "== $(date) | all done"
