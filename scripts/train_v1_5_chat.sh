#!/usr/bin/env bash
# v1.5.0 chat: v1.4.0's chat recipe (the model calls <search> itself) on the v1.5.0 annealed
# base, which knows more (facts 40% vs 30%). v1.5's own chat recipe (passage first) scored
# 18% with search at this size; v1.4's scored 58%. No DPO: it did not help in v1.4 or v1.5.
#   BASE=/kaggle/input/.../base/best.pt bash scripts/train_v1_5_chat.sh   (~1.5 hours on 2x T4)
set -euo pipefail
export PYTHONUNBUFFERED=1
source "$(dirname "$0")/gpus.sh"   # train = python, or torchrun on every GPU

OUT="${OUT:-out/v1.5.0}"
DEVICE="${DEVICE:-cuda}"
I=indexes/simple_wiki
mkdir -p "$OUT/base" "$OUT/evals"
[ -f "$OUT/base/best.pt" ] || cp "$BASE" "$OUT/base/best.pt"
ev() { "$@" || echo "!! evaluation failed (trained models are saved): $*"; }

PRE=/tmp/babygpt-v15chat-pre
rm -rf "$PRE"
echo "== $(date) | PREFLIGHT: every step on a tiny scale"
python -m babygpt.rag.index --max-articles 2000 --out "$PRE/index"
python -m babygpt.data.known_qa --ckpt "$OUT/base/best.pt" --n 200 --out "$PRE/known_qa.jsonl"
python -m babygpt.data.sft_v1_3 --tokenizer tokenizers/bpe32k.json --out "$PRE/data/sft_v1_4" \
  --chat 300 --maths 100 --identity 50 --squad 200 --simple 200 \
  --known-qa "$PRE/known_qa.jsonl" --index "$PRE/index"
train -m babygpt.train.sft --config configs/v1.4.0/sft.yaml --data-dir "$PRE/data" \
  --init "$OUT/base/best.pt" --out-dir "$PRE/sft" --max-steps 3 --device "$DEVICE"
python -m babygpt.eval.facts --ckpt "$PRE/sft/best.pt" --index "$PRE/index" --rag tool \
  --out "$PRE/facts.json"
python -m babygpt.eval.chat_suite --ckpt "$PRE/sft/best.pt" --index "$PRE/index" --rag tool \
  --out "$PRE/chat_suite.json"
rm -rf "$PRE"
echo "== $(date) | PREFLIGHT passed"

echo "== $(date) | 1/4 search index + which trivia the v1.5.0 base knows"
[ -f "$I/params.index.json" ] || python -m babygpt.rag.index --out "$I"
[ -f data/known_qa_v15.jsonl ] || python -m babygpt.data.known_qa --ckpt "$OUT/base/best.pt" \
  --n 60000 --out data/known_qa_v15.jsonl

echo "== $(date) | 2/4 fine-tuning data (the v1.4.0 mix)"
[ -f data/sft_v1_4/meta.json ] || python -m babygpt.data.sft_v1_3 \
  --tokenizer tokenizers/bpe32k.json --out data/sft_v1_4 \
  --chat 300000 --maths 60000 --identity 6000 --squad 50000 --simple 150000 \
  --known-qa data/known_qa_v15.jsonl --index "$I"

echo "== $(date) | 3/4 fine-tuning (12,000 steps)"
train -m babygpt.train.sft --config configs/v1.4.0/sft.yaml --init "$OUT/base/best.pt" \
  --out-dir "$OUT/chat" --device "$DEVICE"

echo "== $(date) | 4/4 evaluations (v1.4.0 scored the same way)"
E="$OUT/evals"
ev python -m babygpt.eval.facts --ckpt "$OUT/chat/best.pt" --index "$I" --rag tool \
  --out "$E/facts_chat_search.json"
ev python -m babygpt.eval.facts --ckpt "$OUT/chat/best.pt" --out "$E/facts_chat.json"
ev python -m babygpt.eval.chat_suite --ckpt "$OUT/chat/best.pt" --index "$I" --rag tool \
  --out "$E/chat_suite.json"
ev python -m babygpt.eval.reasoning_eval --ckpt "$OUT/chat/best.pt" --n 50 --out "$E/reasoning.json"
ev python -m babygpt.eval.hellaswag --ckpt "$OUT/chat/best.pt" --out "$E/hellaswag_chat.json"
echo "== $(date) | BabyGPT v1.5.0 chat done"
ls -lR "$OUT"
