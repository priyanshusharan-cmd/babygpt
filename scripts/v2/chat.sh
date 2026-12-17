#!/usr/bin/env bash
# BabyGPT v2 chat: fine-tune the annealed base with v1.4's proven chat recipe, then
# evaluate. Needs BabyGPT v2 07 Anneal (finished) as an input. ~7 hours on 2x T4.
source "$(dirname "$0")/common.sh"
source "$(dirname "$0")/session.env"
START="$(date +%s)"
BASE="$(find_newest babygpt-v2/anneal/final.pt)"  # averaged checkpoints, if they won
[ -n "$BASE" ] || BASE="$(find_newest babygpt-v2/anneal/best.pt)"
[ -n "$BASE" ] && [ -f "$(dirname "$BASE")/done.json" ] \
  || fail "add the finished BabyGPT v2 07 Anneal output as an input"
OUT="$WORK/babygpt-v2/chat"; E="$OUT/evals"; I=indexes/simple_wiki
mkdir -p "$E"
ev() { "$@" || echo "!! evaluation failed (the model is saved): $*"; }

PRE=/tmp/babygpt-v2-chat-pre; rm -rf "$PRE"
echo "== $(date) | PREFLIGHT: every step on a tiny scale"
python -m babygpt.rag.index --max-articles 2000 --out "$PRE/index"
python -m babygpt.data.known_qa --ckpt "$BASE" --n 100 --out "$PRE/known_qa.jsonl"
python -m babygpt.data.sft_v1_3 --tokenizer "$TOK" --out "$PRE/data/sft_v2" --max-len 2049 \
  --chat 300 --maths 100 --identity 50 --squad 200 --simple 200 \
  --known-qa "$PRE/known_qa.jsonl" --index "$PRE/index"
train -m babygpt.train.sft --config configs/v2.0/sft.yaml --data-dir "$PRE/data" \
  --init "$BASE" --out-dir "$PRE/sft" --max-steps 3 --device "$DEVICE"
python -m babygpt.eval.facts --ckpt "$PRE/sft/best.pt" --index "$PRE/index" --rag tool \
  --out "$PRE/facts.json"
python -m babygpt.eval.chat_suite --ckpt "$PRE/sft/best.pt" --index "$PRE/index" --rag tool \
  --out "$PRE/chat_suite.json"
rm -rf "$PRE"
echo "== $(date) | PREFLIGHT passed"

echo "== $(date) | 1/4 search index + which trivia the v2 base knows"
[ -f "$I/params.index.json" ] || python -m babygpt.rag.index --out "$I"
[ -f data/known_qa_v2.jsonl ] || python -m babygpt.data.known_qa --ckpt "$BASE" --n 60000 \
  --out data/known_qa_v2.jsonl

echo "== $(date) | 2/4 fine-tuning data (v1.4's mix, chats up to 2048 tokens)"
[ -f data/sft_v2/meta.json ] || python -m babygpt.data.sft_v1_3 --tokenizer "$TOK" \
  --out data/sft_v2 --max-len 2049 \
  --chat 300000 --maths 60000 --identity 6000 --squad 50000 --simple 150000 \
  --known-qa data/known_qa_v2.jsonl --index "$I"

# Fine-tune until the session's end minus 1.5 hours for the evaluations below: a session
# that Kaggle stops (12-hour limit, or no quota left) saves nothing.
SFT_HOURS="$(python -c "import time; print(round(max(0.5, ${HOURS:-$SESSION_HOURS} \
  - (time.time() - $START) / 3600 - 1.5), 2))")"
echo "== $(date) | 3/4 fine-tuning (12,000 steps, at most $SFT_HOURS hours)"
train -m babygpt.train.sft --config configs/v2.0/sft.yaml --init "$BASE" \
  --out-dir "$OUT/sft" --device "$DEVICE" --hours "$SFT_HOURS"
cp "$BASE" "$OUT/base.pt"

echo "== $(date) | 4/4 evaluations"
C="$OUT/sft/best.pt"
ev python -m babygpt.eval.facts --base --ckpt "$BASE" --out "$E/facts_base.json"
ev python -m babygpt.eval.facts --ckpt "$C" --index "$I" --rag tool --out "$E/facts_chat_search.json"
ev python -m babygpt.eval.facts --ckpt "$C" --out "$E/facts_chat.json"
ev python -m babygpt.eval.chat_suite --ckpt "$C" --index "$I" --rag tool --out "$E/chat_suite.json"
ev python -m babygpt.eval.reasoning_eval --ckpt "$C" --n 50 --out "$E/reasoning.json"
ev python -m babygpt.eval.hellaswag --ckpt "$BASE" --out "$E/hellaswag_base.json"
ev python -m babygpt.eval.hellaswag --ckpt "$C" --out "$E/hellaswag_chat.json"
echo "== $(date) | BabyGPT v2.0 chat done"
ls -lR "$OUT"
