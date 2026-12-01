#!/usr/bin/env bash
# BabyGPT v1.5.0, the final v1: high-quality annealing, context-first RAG, multi-turn
# chats, on-policy DPO, and a dev check that keeps the better model.
#   bash scripts/train_v1_5.sh                               # full run (~6.5 hours on 2x T4)
#   PREFLIGHT_ONLY=1 DEVICE=mps bash scripts/train_v1_5.sh   # just the preflight, e.g. on a Mac
#
# Safety: a preflight runs every step on a tiny scale first, so a bug fails in minutes.
# Steps are skipped when their output exists; annealing resumes from latest.pt. DPO and the
# evaluations can't lose the run: if DPO fails, the dev check keeps the fine-tuned model.
set -euo pipefail
export PYTHONUNBUFFERED=1
source "$(dirname "$0")/gpus.sh"   # train = python, or torchrun on every GPU

OUT="${OUT:-out/v1.5.0}"     # on Kaggle: /kaggle/working/babygpt-v1.5.0
DEVICE="${DEVICE:-cuda}"
REL=https://github.com/priyanshusharan-cmd/babygpt/releases/download
SHA256="sha256sum"; command -v sha256sum >/dev/null || SHA256="shasum -a 256"   # macOS
MIX="cosmopedia-v2:0.45,fineweb-edu-hq:0.30,wikipedia:0.13,simple-wikipedia*2:0.12"
mkdir -p out/v1.2.0 out/v1.3.0
echo "BabyGPT v1.5.0 | output -> $OUT | device $DEVICE"

ev() {  # run an evaluation; a failure is reported but never stops the run
  "$@" || echo "!! evaluation failed (trained models are saved): $*"
}

echo "== $(date) | earlier models from the GitHub releases"
[ -f out/v1.2.0/base.pt ] || curl -sSfL -o out/v1.2.0/base.pt "$REL/v1.2.0/babygpt-v1.2.0-base.pt"
(cd out/v1.2.0 && curl -sSfL "$REL/v1.2.0/SHA256SUMS.txt" | grep base \
  | sed 's/babygpt-v1.2.0-//' | $SHA256 -c -)
[ -f out/v1.3.0/chat.pt ] || curl -sSfL -o out/v1.3.0/chat.pt \
  "$REL/v1.3.0/babygpt-v1.3.0-chat.pt" || rm -f out/v1.3.0/chat.pt

# ---------------------------------------------------------------- preflight
PRE="${PRE_DIR:-/tmp/babygpt-preflight-v15}"
rm -rf "$PRE"
echo "== $(date) | PREFLIGHT: every step on a tiny scale"
python -m babygpt.data.prepare_tokens --dataset "$MIX" \
  --min-chars wikipedia=2000 --max-tokens 3e6 --tokenizer tokenizers/bpe32k.json \
  --out "$PRE/data/anneal_v1_5" --workers 2
train -m babygpt.train.pretrain --config configs/v1.5.0/anneal.yaml --data-dir "$PRE/data" \
  --init out/v1.2.0/base.pt --out-dir "$PRE/base" --max-steps 3 --device "$DEVICE"
python -m babygpt.rag.index --max-articles 2000 --out "$PRE/index"
python -m babygpt.data.known_qa --ckpt "$PRE/base/best.pt" --n 200 --out "$PRE/known_qa.jsonl"
python -m babygpt.data.sft_v1_5 --tokenizer tokenizers/bpe32k.json --out "$PRE/data/sft_v1_5" \
  --chat 300 --maths 100 --identity 50 --squad 200 --simple 300 --multi-turn 100 \
  --everyday-epochs 1 --known-qa "$PRE/known_qa.jsonl" --index "$PRE/index"
train -m babygpt.train.sft --config configs/v1.5.0/sft.yaml --data-dir "$PRE/data" \
  --init "$PRE/base/best.pt" --out-dir "$PRE/sft" --max-steps 3 --device "$DEVICE"
python -m babygpt.data.onpolicy --ckpt "$PRE/sft/best.pt" --index "$PRE/index" \
  --known-qa "$PRE/known_qa.jsonl" --out "$PRE/data/dpo_v1_5" --n-qa 40 --n-maths 20 --k 2
train -m babygpt.train.dpo --config configs/v1.5.0/dpo.yaml --data-dir "$PRE/data" \
  --init "$PRE/sft/best.pt" --out-dir "$PRE/dpo" --max-steps 3 --device "$DEVICE"
python -m babygpt.eval.dev --ckpts "$PRE/sft/best.pt" "$PRE/dpo/best.pt" \
  --pick "$PRE/chat/best.pt" --n 10 --maths 1 --out "$PRE/dev.json"
python -m babygpt.eval.facts --ckpt "$PRE/chat/best.pt" --index "$PRE/index" --rag context \
  --out "$PRE/facts.json"
python -m babygpt.eval.chat_suite --ckpt "$PRE/chat/best.pt" --index "$PRE/index" --rag context \
  --out "$PRE/chat_suite.json"
python -m babygpt.eval.reasoning_eval --ckpt "$PRE/chat/best.pt" --n 2 --out "$PRE/reasoning.json"
python -m babygpt.eval.hellaswag --ckpt "$PRE/chat/best.pt" --limit 20 --out "$PRE/hs.json"
rm -rf "$PRE"
echo "== $(date) | PREFLIGHT passed: every step works"
if [ "${PREFLIGHT_ONLY:-0}" = "1" ]; then exit 0; fi

# ---------------------------------------------------------------- the real run
mkdir -p "$OUT/evals"
echo "== $(date) | 1/8 annealing data: ~1.0B high-quality tokens"
if [ ! -f data/anneal_v1_5/meta.json ]; then
  python -m babygpt.data.prepare_tokens --dataset "$MIX" \
    --min-chars wikipedia=2000 --max-tokens 1.01e9 --tokenizer tokenizers/bpe32k.json --out data/anneal_v1_5 \
    --workers "$(nproc)"
fi

echo "== $(date) | 2/8 annealing (15,300 steps, learning rate decaying to ~0)"
train -m babygpt.train.pretrain --config configs/v1.5.0/anneal.yaml \
  --init out/v1.2.0/base.pt --out-dir "$OUT/base" --resume --device "$DEVICE"
rm -f "$OUT/base/latest.pt"

echo "== $(date) | 3/8 search index + which trivia the annealed base knows"
[ -f indexes/simple_wiki/params.index.json ] || python -m babygpt.rag.index --out indexes/simple_wiki
[ -f data/known_qa_v15.jsonl ] || python -m babygpt.data.known_qa --ckpt "$OUT/base/best.pt" \
  --n 60000 --out data/known_qa_v15.jsonl

echo "== $(date) | 4/8 fine-tuning data (context-first RAG, multi-turn, everyday chats)"
if [ ! -f data/sft_v1_5/meta.json ]; then
  python -m babygpt.data.sft_v1_5 --tokenizer tokenizers/bpe32k.json --out data/sft_v1_5 \
    --known-qa data/known_qa_v15.jsonl --index indexes/simple_wiki
fi

echo "== $(date) | 5/8 fine-tuning (14,000 steps)"
train -m babygpt.train.sft --config configs/v1.5.0/sft.yaml --init "$OUT/base/best.pt" \
  --out-dir "$OUT/sft" --device "$DEVICE"

echo "== $(date) | 6/8 on-policy DPO: the model's own right vs wrong answers"
if python -m babygpt.data.onpolicy --ckpt "$OUT/sft/best.pt" --index indexes/simple_wiki \
     --known-qa data/known_qa_v15.jsonl --out data/dpo_v1_5 --n-qa 8000 --n-maths 2000 --k 4; then
  train -m babygpt.train.dpo --config configs/v1.5.0/dpo.yaml --init "$OUT/sft/best.pt" \
    --out-dir "$OUT/dpo" --device "$DEVICE" || echo "!! DPO failed: keeping the fine-tuned model"
else
  echo "!! building DPO pairs failed: keeping the fine-tuned model"
fi

echo "== $(date) | 7/8 dev check: keep the better of fine-tuned vs DPO"
python -m babygpt.eval.dev --ckpts "$OUT/sft/best.pt" "$OUT/dpo/best.pt" \
  --pick "$OUT/chat/best.pt" --out "$OUT/evals/dev.json" \
  || cp "$OUT/sft/best.pt" "$OUT/chat/best.pt"

echo "== $(date) | 8/8 evaluations (v1.3.0 scored the same way where it applies)"
E="$OUT/evals"
I=indexes/simple_wiki
ev python -m babygpt.eval.facts --base --ckpt "$OUT/base/best.pt" --out "$E/facts_base.json"
ev python -m babygpt.eval.facts --ckpt "$OUT/chat/best.pt" --out "$E/facts_chat.json"
ev python -m babygpt.eval.facts --ckpt "$OUT/chat/best.pt" --index "$I" --rag context \
  --out "$E/facts_chat_search.json"
if [ -f out/v1.3.0/chat.pt ]; then
  ev python -m babygpt.eval.facts --ckpt out/v1.3.0/chat.pt --index "$I" --rag tool \
    --out "$E/facts_search_v1.3.0.json"
fi
ev python -m babygpt.eval.chat_suite --ckpt "$OUT/chat/best.pt" --index "$I" --rag context \
  --out "$E/chat_suite.json"
ev python -m babygpt.eval.reasoning_eval --ckpt "$OUT/chat/best.pt" --n 50 --out "$E/reasoning.json"
ev python -m babygpt.eval.hellaswag --ckpt "$OUT/base/best.pt" --out "$E/hellaswag_base.json"
ev python -m babygpt.eval.hellaswag --ckpt "$OUT/chat/best.pt" --out "$E/hellaswag_chat.json"

echo "== $(date) | BabyGPT v1.5.0 done"
ls -la "$OUT" "$OUT/base" "$OUT/sft" "$OUT/chat" "$OUT/evals"
