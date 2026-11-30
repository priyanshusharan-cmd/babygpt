#!/usr/bin/env bash
# BabyGPT v1.3.0: look things up instead of guessing. Fine-tunes the v1.2.0 base with a
# Wikipedia search tool (RAG), knowledge-aware short answers, more maths and real chats.
#   bash scripts/train_v1_3.sh                               # full run (~1.5-2 hours on 2x T4)
#   PREFLIGHT_ONLY=1 DEVICE=mps bash scripts/train_v1_3.sh   # just the preflight, e.g. on a Mac
#
# Safety: a preflight runs every step on a tiny scale first, so a bug fails in minutes.
# Steps are skipped when their output exists. Evaluations can't stop the run or lose models.
set -euo pipefail
export PYTHONUNBUFFERED=1
source "$(dirname "$0")/gpus.sh"   # train = python, or torchrun on every GPU

OUT="${OUT:-out/v1.3.0}"     # on Kaggle: /kaggle/working/babygpt-v1.3.0
DEVICE="${DEVICE:-cuda}"
REL=https://github.com/priyanshusharan-cmd/babygpt/releases/download
SHA256="sha256sum"; command -v sha256sum >/dev/null || SHA256="shasum -a 256"   # macOS
mkdir -p out/v1.2.0
echo "BabyGPT v1.3.0 | output -> $OUT | device $DEVICE"

ev() {  # run an evaluation; a failure is reported but never stops the run
  "$@" || echo "!! evaluation failed (trained models are saved): $*"
}

echo "== $(date) | v1.2.0 models from the GitHub release"
for m in base chat; do
  [ -f "out/v1.2.0/$m.pt" ] || curl -sSfL -o "out/v1.2.0/$m.pt" "$REL/v1.2.0/babygpt-v1.2.0-$m.pt"
done
(cd out/v1.2.0 && curl -sSfL "$REL/v1.2.0/SHA256SUMS.txt" | sed 's/babygpt-v1.2.0-//' | $SHA256 -c -)

# ---------------------------------------------------------------- preflight
PRE="${PRE_DIR:-/tmp/babygpt-preflight-v13}"
rm -rf "$PRE"
echo "== $(date) | PREFLIGHT: every step on a tiny scale"
python -m babygpt.rag.index --max-articles 2000 --out "$PRE/index"
python -m babygpt.data.known_qa --ckpt out/v1.2.0/base.pt --n 200 --out "$PRE/known_qa.jsonl"
python -m babygpt.data.sft_v1_3 --tokenizer tokenizers/bpe32k.json --out "$PRE/data/sft_v1_3" \
  --chat 300 --maths 100 --identity 50 --squad 200 --known-qa "$PRE/known_qa.jsonl" \
  --index "$PRE/index"
train -m babygpt.train.sft --config configs/v1.3.0/sft.yaml --data-dir "$PRE/data" \
  --init out/v1.2.0/base.pt --out-dir "$PRE/chat" --max-steps 3 --device "$DEVICE"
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
echo "== $(date) | 1/5 Wikipedia search index (all of Simple English Wikipedia)"
[ -f indexes/simple_wiki/params.index.json ] || python -m babygpt.rag.index --out indexes/simple_wiki

echo "== $(date) | 2/5 which trivia questions the v1.2.0 base already knows"
[ -f data/known_qa.jsonl ] || python -m babygpt.data.known_qa --ckpt out/v1.2.0/base.pt \
  --n 60000 --out data/known_qa.jsonl

echo "== $(date) | 3/5 fine-tuning data: chats, maths, personas, SQuAD search, trivia"
if [ ! -f data/sft_v1_3/meta.json ]; then
  python -m babygpt.data.sft_v1_3 --tokenizer tokenizers/bpe32k.json --out data/sft_v1_3 \
    --chat 300000 --maths 60000 --identity 6000 --squad 50000 \
    --known-qa data/known_qa.jsonl --index indexes/simple_wiki
fi

echo "== $(date) | 4/5 fine-tuning (10,000 steps)"
train -m babygpt.train.sft --config configs/v1.3.0/sft.yaml --init out/v1.2.0/base.pt \
  --out-dir "$OUT/chat" --device "$DEVICE"

echo "== $(date) | 5/5 evaluations (search on and off; v1.2.0 scored the same way)"
E="$OUT/evals"
I=indexes/simple_wiki
ev python -m babygpt.eval.facts --ckpt "$OUT/chat/best.pt" --out "$E/facts_chat.json"
ev python -m babygpt.eval.facts --ckpt "$OUT/chat/best.pt" --index "$I" --out "$E/facts_chat_search.json"
ev python -m babygpt.eval.facts --ckpt out/v1.2.0/chat.pt --out "$E/facts_chat_v1.2.0.json"
ev python -m babygpt.eval.chat_suite --ckpt "$OUT/chat/best.pt" --index "$I" --out "$E/chat_suite.json"
ev python -m babygpt.eval.reasoning_eval --ckpt "$OUT/chat/best.pt" --n 50 --out "$E/reasoning.json"
ev python -m babygpt.eval.hellaswag --ckpt "$OUT/chat/best.pt" --out "$E/hellaswag_chat.json"
cp data/known_qa.jsonl "$E/known_qa.jsonl" || true

echo "== $(date) | BabyGPT v1.3.0 done"
ls -la "$OUT" "$OUT/chat" "$OUT/evals"
