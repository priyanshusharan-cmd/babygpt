#!/usr/bin/env bash
# BabyGPT v1.2.0: knowledge. Continued pretraining on Wikipedia + FineWeb-Edu from the
# v1.0.0 base, then chat fine-tuning on real conversations, factual questions, persona chats
# (identity through the system prompt) and maths with a calculator.
#   bash scripts/train_v1_2.sh                     # full run (~9 hours on 2x T4)
#   PREFLIGHT_ONLY=1 DEVICE=mps bash scripts/train_v1_2.sh   # just the preflight, e.g. on a Mac
#
# Safety:
# - A preflight first runs every step on a tiny scale (download, pretrain, fine-tune, every
#   eval) in a few minutes, so a bug fails before the hours-long run, not in the middle of it.
# - Steps are skipped when their output exists; pretraining resumes from latest.pt.
# - Evaluations can't lose the trained models: a failing eval is reported and skipped.
set -euo pipefail
export PYTHONUNBUFFERED=1
source "$(dirname "$0")/gpus.sh"   # train = python, or torchrun on every GPU

OUT="${OUT:-out/v1.2.0}"     # on Kaggle: /kaggle/working/babygpt-v1.2.0
DEVICE="${DEVICE:-cuda}"
REL=https://github.com/priyanshusharan-cmd/babygpt/releases/download
MIX="wikipedia:0.62,fineweb-edu:0.32,simple-wikipedia*2:0.06"
SHA256="sha256sum"; command -v sha256sum >/dev/null || SHA256="shasum -a 256"   # macOS
mkdir -p out/v1.0.0 out/v1.1.0
echo "BabyGPT v1.2.0 | output -> $OUT | device $DEVICE"

ev() {  # run an evaluation; a failure is reported but never stops the run
  "$@" || echo "!! evaluation failed (trained models are saved): $*"
}

echo "== $(date) | earlier models from the GitHub releases"
[ -f out/v1.0.0/base.pt ] || curl -sSfL -o out/v1.0.0/base.pt "$REL/v1.0.0/babygpt-v1.0.0-base.pt"
(cd out/v1.0.0 && curl -sSfL "$REL/v1.0.0/SHA256SUMS.txt" | grep base \
  | sed 's/babygpt-v1.0.0-//' | $SHA256 -c -)
[ -f out/v1.1.0/chat.pt ] || curl -sSfL -o out/v1.1.0/chat.pt \
  "$REL/v1.1.0/babygpt-v1.1.0-chat.pt" || rm -f out/v1.1.0/chat.pt

# ---------------------------------------------------------------- preflight
PRE="${PRE_DIR:-/tmp/babygpt-preflight}"
rm -rf "$PRE"
echo "== $(date) | PREFLIGHT: every step on a tiny scale"
python -m babygpt.data.prepare_tokens --dataset "$MIX" --skip fineweb-edu=1000 \
  --min-chars wikipedia=2000 --max-tokens 3e6 --tokenizer tokenizers/bpe32k.json \
  --out "$PRE/data/knowledge_v1_2" --workers 2
train -m babygpt.train.pretrain --config configs/v1.2.0/pretrain.yaml --data-dir "$PRE/data" \
  --init out/v1.0.0/base.pt --out-dir "$PRE/base" --max-steps 3 --device "$DEVICE"
python -m babygpt.data.reasoning --tokenizer tokenizers/bpe32k.json --out "$PRE/data/sft_v1_2" \
  --maths 200 --chat 300 --identity 100 --qa 200
train -m babygpt.train.sft --config configs/v1.2.0/sft.yaml --data-dir "$PRE/data" \
  --init "$PRE/base/best.pt" --out-dir "$PRE/chat" --max-steps 3 --device "$DEVICE"
python -m babygpt.eval.facts --base --ckpt "$PRE/base/best.pt" --out "$PRE/facts_base.json"
python -m babygpt.eval.facts --ckpt "$PRE/chat/best.pt" --out "$PRE/facts_chat.json"
python -m babygpt.eval.chat_suite --ckpt "$PRE/chat/best.pt" --out "$PRE/chat_suite.json"
python -m babygpt.eval.reasoning_eval --ckpt "$PRE/chat/best.pt" --n 2 --out "$PRE/reasoning.json"
python -m babygpt.eval.hellaswag --ckpt "$PRE/chat/best.pt" --limit 20 --out "$PRE/hs.json"
rm -rf "$PRE"
echo "== $(date) | PREFLIGHT passed: every step works"
if [ "${PREFLIGHT_ONLY:-0}" = "1" ]; then exit 0; fi

# ---------------------------------------------------------------- the real run
mkdir -p "$OUT/evals"
echo "== $(date) | 1/5 knowledge data: ~2.0B tokens (Wikipedia 62%, FineWeb-Edu 32%, Simple Wikipedia x2 6%)"
if [ ! -f data/knowledge_v1_2/meta.json ]; then
  python -m babygpt.data.prepare_tokens --dataset "$MIX" \
    --skip fineweb-edu=1000000 --min-chars wikipedia=2000 --max-tokens 2.01e9 \
    --tokenizer tokenizers/bpe32k.json --out data/knowledge_v1_2 --workers "$(nproc)"
fi

echo "== $(date) | 2/5 continued pretraining (30,600 steps)"
train -m babygpt.train.pretrain --config configs/v1.2.0/pretrain.yaml \
  --init out/v1.0.0/base.pt --out-dir "$OUT/base" --resume --device "$DEVICE"

echo "== $(date) | 3/5 fine-tuning data: ~260K real chats + 40K factual Q&A + 6K persona chats + 40K maths"
if [ ! -f data/sft_v1_2/meta.json ]; then
  python -m babygpt.data.reasoning --tokenizer tokenizers/bpe32k.json --out data/sft_v1_2 \
    --maths 40000 --chat 300000 --identity 6000 --qa 40000
fi

echo "== $(date) | 4/5 fine-tuning"
train -m babygpt.train.sft --config configs/v1.2.0/sft.yaml --init "$OUT/base/best.pt" \
  --out-dir "$OUT/chat" --device "$DEVICE"
rm -f "$OUT/base/latest.pt"   # optimizer state isn't needed after training; keeps the download small

echo "== $(date) | 5/5 evaluations (earlier versions scored the same way for comparison)"
E="$OUT/evals"
ev python -m babygpt.eval.facts --base --ckpt "$OUT/base/best.pt" --out "$E/facts_base.json"
ev python -m babygpt.eval.facts --base --ckpt out/v1.0.0/base.pt --out "$E/facts_base_v1.0.0.json"
ev python -m babygpt.eval.facts --ckpt "$OUT/chat/best.pt" --out "$E/facts_chat.json"
if [ -f out/v1.1.0/chat.pt ]; then
  ev python -m babygpt.eval.facts --ckpt out/v1.1.0/chat.pt --out "$E/facts_chat_v1.1.0.json"
fi
ev python -m babygpt.eval.chat_suite --ckpt "$OUT/chat/best.pt" --out "$E/chat_suite.json"
ev python -m babygpt.eval.reasoning_eval --ckpt "$OUT/chat/best.pt" --n 50 --out "$E/reasoning.json"
ev python -m babygpt.eval.hellaswag --ckpt "$OUT/base/best.pt" --out "$E/hellaswag_base.json"
ev python -m babygpt.eval.hellaswag --ckpt "$OUT/chat/best.pt" --out "$E/hellaswag_chat.json"

echo "== $(date) | BabyGPT v1.2.0 done"
ls -la "$OUT" "$OUT/base" "$OUT/chat" "$OUT/evals"
