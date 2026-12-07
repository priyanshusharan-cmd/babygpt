#!/usr/bin/env bash
# BabyGPT v2 pretraining, in Kaggle-sized sessions.
#   bash scripts/v2/train.sh main      # main stage: 13,700 steps, ~100 hours (~9 sessions)
#   bash scripts/v2/train.sh anneal    # anneal: 2,300 steps at 2048 tokens (~2 sessions)
# Each session runs for HOURS (default: SESSION_HOURS in session.env), saves latest.pt
# and exits. Add this notebook's own previous output as an input and run it again: it
# continues exactly where it stopped. A finished stage writes done.json.
source "$(dirname "$0")/common.sh"
STAGE="${1:?usage: train.sh main | anneal}"
source "$(dirname "$0")/session.env"
HOURS="${HOURS:-$SESSION_HOURS}"  # TRAIN_CONFIG=... swaps the config (tests use a tiny one)
INIT=()
case "$STAGE" in
  main) CFG="${TRAIN_CONFIG:-configs/v2.0/pretrain.yaml}"; DS=v2_main; NAME=pretrain
        PARTS="$(find_datasets v2_main_part)" ;;
  anneal) CFG="${TRAIN_CONFIG:-configs/v2.0/anneal.yaml}"; DS=v2_anneal; NAME=anneal
          PARTS="$(find_datasets v2_anneal)"
          STABLE="$(find_file babygpt-v2/pretrain/latest.pt)"
          [ -n "$STABLE" ] && [ -f "$(dirname "$STABLE")/done.json" ] \
            || fail "add the finished BabyGPT v2 06 Pretrain output as an input"
          INIT=(--init "$STABLE") ;;
  *) fail "unknown stage $STAGE" ;;
esac
[ -n "$PARTS" ] || fail "no $DS data found in $INPUTS: add the data notebooks' outputs as inputs"
echo "data parts:"; echo "$PARTS"
# shellcheck disable=SC2086  # one folder per line
python -m babygpt.data.combine --parts $PARTS --out "$DATA/$DS"

OUT="$WORK/babygpt-v2/$NAME"
restore_run "$OUT" "$NAME"
if [ -f "$OUT/done.json" ]; then
  echo "== $STAGE already finished: $(cat "$OUT/done.json")"; exit 0
fi

echo "== $(date) | PREFLIGHT: 3 steps"
train -m babygpt.train.pretrain --config "$CFG" --data-dir "$DATA" --out-dir /tmp/babygpt-v2-pre \
  --max-steps 3 --device "$DEVICE" ${INIT[@]+"${INIT[@]}"}
rm -rf /tmp/babygpt-v2-pre

echo "== $(date) | $STAGE: training for up to $HOURS hours"
train -m babygpt.train.pretrain --config "$CFG" --data-dir "$DATA" --out-dir "$OUT" \
  --resume --hours "$HOURS" --device "$DEVICE" ${INIT[@]+"${INIT[@]}"}
if [ -f "$OUT/done.json" ]; then
  echo "== $(date) | $STAGE FINISHED: $(cat "$OUT/done.json")"
else
  echo "== $(date) | session over: add this notebook's output as an input and run it again"
fi
ls -la "$OUT"; tail -3 "$OUT/log.csv"
