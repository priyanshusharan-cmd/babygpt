#!/usr/bin/env bash
# BabyGPT v2 speed test and ablation, before the 100-hour run (~2.5 hours on 2x T4).
# 1. Speed: the real 125M model, with and without torch.compile: tokens/s, GPU memory.
# 2. Ablation: three ~40M models on the same 150M tokens: v1's architecture with AdamW,
#    v2's architecture with AdamW, v2's with Muon. v2 + Muon should have the lowest loss.
# Needs BabyGPT v2 01 Data Part 1 as an input. Results: $WORK/speed_ablation.txt
source "$(dirname "$0")/common.sh"
PARTS="$(find_datasets v2_main_part1)"
[ -n "$PARTS" ] || fail "add BabyGPT v2 01 Data Part 1's output as an input"
python -m babygpt.data.combine --parts $PARTS --out "$DATA/v2_main"
R="$WORK/speed_ablation"; mkdir -p "$R"

for run in speed speed_compile; do
  echo "== $(date) | $run"
  train -m babygpt.train.pretrain --config "configs/v2.0/$run.yaml" --data-dir "$DATA" \
    --out-dir "/tmp/$run" --device "$DEVICE" 2>&1 | tee "$R/$run.log" \
    || echo "!! $run failed (see $R/$run.log)"
done
for run in ablate_v1 ablate_v2_adamw ablate_v2_muon; do
  echo "== $(date) | $run"
  train -m babygpt.train.pretrain --config "configs/v2.0/$run.yaml" --data-dir "$DATA" \
    --out-dir "$R/$run" --device "$DEVICE" 2>&1 | tee "$R/$run.log"
  rm -f "$R/$run"/*.pt
done

{
  echo "speed (125M, 2x T4): last logged steps"
  for run in speed speed_compile; do echo "$run:"; grep "tok/s" "$R/$run.log" | tail -2; done
  echo; echo "ablation, val loss after 150M tokens (lower is better):"
  for run in ablate_v1 ablate_v2_adamw ablate_v2_muon; do
    echo "$run: $(tail -1 "$R/$run/log.csv" | cut -d, -f3)"
  done
} | tee "$WORK/speed_ablation.txt"
