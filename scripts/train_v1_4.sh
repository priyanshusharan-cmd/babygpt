#!/usr/bin/env bash
# BabyGPT v1.4.0: answer simple questions, prefer good replies. Fine-tunes the v1.2.0 base on
# the v1.3.0 mix plus ~150K simple Wikipedia questions, then preference-tunes it with DPO.
# Search prefers the opening summary of the article a question names.
#   bash scripts/train_v1_4.sh                               # full run (~1.5-2 hours on 2x T4)
#   PREFLIGHT_ONLY=1 DEVICE=mps bash scripts/train_v1_4.sh   # just the preflight, e.g. on a Mac
#
# Safety: a preflight runs every step on a tiny scale first, so a bug fails in minutes.
# Steps are skipped when their output exists. Evaluations can't stop the run or lose models.
set -euo pipefail
export PYTHONUNBUFFERED=1
source "$(dirname "$0")/gpus.sh"   # train = python, or torchrun on every GPU

OUT="${OUT:-out/v1.4.0}"     # on Kaggle: /kaggle/working/babygpt-v1.4.0
DEVICE="${DEVICE:-cuda}"
REL=https://github.com/priyanshusharan-cmd/babygpt/releases/download
SHA256="sha256sum"; command -v sha256sum >/dev/null || SHA256="shasum -a 256"   # macOS
mkdir -p out/v1.2.0 out/v1.3.0
echo "BabyGPT v1.4.0 | output -> $OUT | device $DEVICE"

ev() {  # run an evaluation; a failure is reported but never stops the run
  "$@" || echo "!! evaluation failed (trained models are saved): $*"
}

echo "== $(date) | v1.2.0 models from the GitHub release"
for m in base chat; do
  [ -f "out/v1.2.0/$m.pt" ] || curl -sSfL -o "out/v1.2.0/$m.pt" "$REL/v1.2.0/babygpt-v1.2.0-$m.pt"
done
(cd out/v1.2.0 && curl -sSfL "$REL/v1.2.0/SHA256SUMS.txt" | sed 's/babygpt-v1.2.0-//' | $SHA256 -c -)

# ---------------------------------------------------------------- preflight
PRE="${PRE_DIR:-/tmp/babygpt-preflight-v14}"
rm -rf "$PRE"
echo "== $(date) | PREFLIGHT: every step on a tiny scale"
python -m babygpt.rag.index --max-articles 2000 --out "$PRE/index"
python -m babygpt.data.known_qa --ckpt out/v1.2.0/base.pt --n 200 --out "$PRE/known_qa.jsonl"
python -m babygpt.data.sft_v1_3 --tokenizer tokenizers/bpe32k.json --out "$PRE/data/sft_v1_4" \
  --chat 300 --maths 100 --identity 50 --squad 200 --simple 200 \
  --known-qa "$PRE/known_qa.jsonl" --index "$PRE/index"
train -m babygpt.train.sft --config configs/v1.4.0/sft.yaml --data-dir "$PRE/data" \
  --init out/v1.2.0/base.pt --out-dir "$PRE/sft" --max-steps 3 --device "$DEVICE"
python -m babygpt.data.dpo_pairs --tokenizer tokenizers/bpe32k.json --out "$PRE/data/dpo_v1_4" \
  --n 300
train -m babygpt.train.dpo --config configs/v1.4.0/dpo.yaml --data-dir "$PRE/data" \
  --init "$PRE/sft/best.pt" --out-dir "$PRE/chat" --max-steps 3 --device "$DEVICE"
python -m babygpt.eval.facts --ckpt "$PRE/chat/best.pt" --out "$PRE/facts.json"
python -m babygpt.eval.facts --ckpt "$PRE/chat/best.pt" --index "$PRE/index" --out "$PRE/facts_s.json"
python -m babygpt.eval.chat_suite --ckpt "$PRE/chat/best.pt" --index "$PRE/index" \
  --out "$PRE/chat_suite.json"
python -m babygpt.eval.reasoning_eval --ckpt "$PRE/chat/best.pt" --n 2 --out "$PRE/reasoning.json"
python -m babygpt.eval.hellaswag --ckpt "$PRE/chat/best.pt" --limit 20 --out "$PRE/hs.json"
rm -rf "$PRE"
echo "== $(date) | PREFLIGHT passed: every step works"
if [ "${PREFLIGHT_ONLY:-0}" = "1" ]; then exit 0; fi

# ---------------------------------------------------------------- the real run
mkdir -p "$OUT/evals"
echo "== $(date) | 1/6 Wikipedia search index (all of Simple English Wikipedia)"
[ -f indexes/simple_wiki/params.index.json ] || python -m babygpt.rag.index --out indexes/simple_wiki

echo "== $(date) | 2/6 which trivia questions the v1.2.0 base already knows"
[ -f data/known_qa.jsonl ] || python -m babygpt.data.known_qa --ckpt out/v1.2.0/base.pt \
  --n 60000 --out data/known_qa.jsonl

echo "== $(date) | 3/6 fine-tuning data: chats, maths, personas, SQuAD, trivia, simple questions"
if [ ! -f data/sft_v1_4/meta.json ]; then
  python -m babygpt.data.sft_v1_3 --tokenizer tokenizers/bpe32k.json --out data/sft_v1_4 \
    --chat 300000 --maths 60000 --identity 6000 --squad 50000 --simple 150000 \
    --known-qa data/known_qa.jsonl --index indexes/simple_wiki
fi

echo "== $(date) | 4/6 fine-tuning (12,000 steps)"
train -m babygpt.train.sft --config configs/v1.4.0/sft.yaml --init out/v1.2.0/base.pt \
  --out-dir "$OUT/sft" --device "$DEVICE"

echo "== $(date) | 5/6 preference tuning (DPO, 2,000 steps)"
[ -f data/dpo_v1_4/pairs.pt ] || python -m babygpt.data.dpo_pairs \
  --tokenizer tokenizers/bpe32k.json --out data/dpo_v1_4 --n 40000
train -m babygpt.train.dpo --config configs/v1.4.0/dpo.yaml --init "$OUT/sft/best.pt" \
  --out-dir "$OUT/chat" --device "$DEVICE"

echo "== $(date) | 6/6 evaluations (search on and off; fine-tuned vs DPO; v1.3.0 the same way)"
E="$OUT/evals"
I=indexes/simple_wiki
[ -f out/v1.3.0/chat.pt ] || curl -sSfL -o out/v1.3.0/chat.pt "$REL/v1.3.0/babygpt-v1.3.0-chat.pt" \
  || rm -f out/v1.3.0/chat.pt
ev python -m babygpt.eval.facts --ckpt "$OUT/chat/best.pt" --out "$E/facts_chat.json"
ev python -m babygpt.eval.facts --ckpt "$OUT/chat/best.pt" --index "$I" --out "$E/facts_chat_search.json"
ev python -m babygpt.eval.facts --ckpt "$OUT/sft/best.pt" --index "$I" --out "$E/facts_sft_search.json"
if [ -f out/v1.3.0/chat.pt ]; then
  ev python -m babygpt.eval.facts --ckpt out/v1.3.0/chat.pt --index "$I" \
    --out "$E/facts_search_v1.3.0.json"
fi
ev python -m babygpt.eval.chat_suite --ckpt "$OUT/chat/best.pt" --index "$I" --out "$E/chat_suite.json"
ev python -m babygpt.eval.reasoning_eval --ckpt "$OUT/chat/best.pt" --n 50 --out "$E/reasoning.json"
ev python -m babygpt.eval.hellaswag --ckpt "$OUT/chat/best.pt" --out "$E/hellaswag_chat.json"

echo "== $(date) | BabyGPT v1.4.0 done"
ls -la "$OUT" "$OUT/sft" "$OUT/chat" "$OUT/evals"
