#!/usr/bin/env bash
# BabyGPT v2 data: tokenize one slice of the pretraining data (CPU only, no GPU quota).
#   bash scripts/v2/data.sh main 1     # main stage, part 1 of 3 (2.4B tokens, ~1.5 hours)
#   bash scripts/v2/data.sh main 2     # parts are disjoint: run all three at once
#   bash scripts/v2/data.sh anneal     # anneal data (1.2B tokens)
# Output: $WORK/v2_main_part<N>/ or $WORK/v2_anneal/, then used as inputs to training.
source "$(dirname "$0")/common.sh"
STAGE="${1:?usage: data.sh main <1|2|3> | data.sh anneal}"
case "$STAGE" in
  main) PART="${2:?which part, 1-3?}"; MIX="$MAIN_MIX"; OUT="$WORK/v2_main_part$PART"
        ARGS=(--part "$PART/3"); TOKENS="${TOKENS:-2.4e9}" ;;
  anneal) MIX="$ANNEAL_MIX"; OUT="$WORK/v2_anneal"; ARGS=(); TOKENS="${TOKENS:-1.2e9}" ;;
  *) fail "unknown stage $STAGE" ;;
esac
WORKERS="$(nproc 2>/dev/null || sysctl -n hw.ncpu)"

echo "== $(date) | PREFLIGHT: 2M tokens from every source"
rm -rf /tmp/babygpt-v2-data-pre
python -m babygpt.data.prepare_tokens --dataset "$MIX" ${ARGS[@]+"${ARGS[@]}"} --min-chars wikipedia=2000 \
  --max-tokens 2e6 --tokenizer "$TOK" --out /tmp/babygpt-v2-data-pre --workers "$WORKERS"
rm -rf /tmp/babygpt-v2-data-pre

echo "== $(date) | $STAGE ${PART:+part $PART/3 }-> $OUT ($TOKENS tokens)"
python -m babygpt.data.prepare_tokens --dataset "$MIX" ${ARGS[@]+"${ARGS[@]}"} --min-chars wikipedia=2000 \
  --max-tokens "$TOKENS" --tokenizer "$TOK" --out "$OUT" --workers "$WORKERS"
du -sh "$OUT"
echo "== $(date) | done"
