#!/usr/bin/env bash
# Finish v1.5.0 from its fine-tuned model: on-policy pairs, DPO, dev check, evaluations.
# The first run's DPO step ran out of GPU memory; this redoes only the steps after SFT.
#   SFT=/kaggle/input/.../sft/best.pt BASE=/kaggle/input/.../base/best.pt bash scripts/finish_v1_5.sh
set -euo pipefail
export PYTHONUNBUFFERED=1
source "$(dirname "$0")/gpus.sh"   # train = python, or torchrun on every GPU

OUT="${OUT:-out/v1.5.0}"
DEVICE="${DEVICE:-cuda}"
I=indexes/simple_wiki
mkdir -p "$OUT/sft" "$OUT/base" "$OUT/chat" "$OUT/evals"
[ -f "$OUT/sft/best.pt" ] || cp "$SFT" "$OUT/sft/best.pt"
[ -f "$OUT/base/best.pt" ] || cp "$BASE" "$OUT/base/best.pt"
ev() { "$@" || echo "!! evaluation failed (trained models are saved): $*"; }

echo "== $(date) | 1/5 search index + which trivia the base knows"
[ -f "$I/params.index.json" ] || python -m babygpt.rag.index --out "$I"
[ -f data/known_qa_v15.jsonl ] || python -m babygpt.data.known_qa --ckpt "$OUT/base/best.pt" \
  --n 60000 --out data/known_qa_v15.jsonl

echo "== $(date) | PREFLIGHT: pairs + DPO on a tiny scale"
PRE=/tmp/babygpt-finish-pre
rm -rf "$PRE"
python -m babygpt.data.onpolicy --ckpt "$OUT/sft/best.pt" --index "$I" \
  --known-qa data/known_qa_v15.jsonl --out "$PRE/data/dpo_v1_5" --n-qa 64 --n-maths 32 --k 2
train -m babygpt.train.dpo --config configs/v1.5.0/dpo.yaml --data-dir "$PRE/data" \
  --init "$OUT/sft/best.pt" --out-dir "$PRE/dpo" --max-steps 3 --device "$DEVICE"
rm -rf "$PRE"
echo "== $(date) | PREFLIGHT passed"

echo "== $(date) | 2/5 on-policy pairs"
python -m babygpt.data.onpolicy --ckpt "$OUT/sft/best.pt" --index "$I" \
  --known-qa data/known_qa_v15.jsonl --out data/dpo_v1_5 --n-qa 8000 --n-maths 2000 --k 4

echo "== $(date) | 3/5 DPO"
train -m babygpt.train.dpo --config configs/v1.5.0/dpo.yaml --init "$OUT/sft/best.pt" \
  --out-dir "$OUT/dpo" --device "$DEVICE" || echo "!! DPO failed: keeping the fine-tuned model"

echo "== $(date) | 4/5 dev check: keep the better of fine-tuned vs DPO"
python -m babygpt.eval.dev --ckpts "$OUT/sft/best.pt" "$OUT/dpo/best.pt" \
  --pick "$OUT/chat/best.pt" --out "$OUT/evals/dev.json" \
  || cp "$OUT/sft/best.pt" "$OUT/chat/best.pt"

echo "== $(date) | 5/5 evaluations, both search modes"
E="$OUT/evals"
for m in tool context; do
  ev python -m babygpt.eval.facts --ckpt "$OUT/chat/best.pt" --index "$I" --rag "$m" \
    --out "$E/facts_chat_$m.json"
  ev python -m babygpt.eval.chat_suite --ckpt "$OUT/chat/best.pt" --index "$I" --rag "$m" \
    --out "$E/chat_suite_$m.json"
done
ev python -m babygpt.eval.facts --ckpt "$OUT/chat/best.pt" --out "$E/facts_chat.json"
ev python -m babygpt.eval.reasoning_eval --ckpt "$OUT/chat/best.pt" --n 50 --out "$E/reasoning.json"
ev python -m babygpt.eval.hellaswag --ckpt "$OUT/chat/best.pt" --out "$E/hellaswag_chat.json"
echo "== $(date) | BabyGPT v1.5.0 finished"
ls -lR "$OUT"
