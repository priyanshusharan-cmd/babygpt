#!/usr/bin/env bash
# One Colab T4 session: more pretraining data, then reasoning fine-tuning, then evals.
# Run from the repo root with Google Drive mounted:
#   bash scripts/reasoning_colab.sh
# Steps are skipped if their output already exists, and pretraining resumes after a disconnect.
set -euo pipefail
export PYTHONUNBUFFERED=1

DRIVE="${DRIVE:-/content/drive/MyDrive/BabyGPT}"
BASE="${BASE:-$DRIVE/out/42m/base.pt}"   # the first pretraining run
SEEN_DOCS=292683                          # FineWeb-Edu documents the first run already used
mkdir -p "$DRIVE/out/42m_more" "$DRIVE/out/reason_42m"

save() { cp -f "$@" 2>/dev/null || true; }

pip install -q -e ".[data]"

echo "== $(date) | 1/5 fresh pretraining data (skipping documents already seen)"
if [ ! -f data/fineweb_edu_2/meta.json ]; then
  python -m babygpt.data.prepare_tokens --dataset fineweb-edu --skip-docs "$SEEN_DOCS" \
    --max-tokens 2.2e8 --tokenizer tokenizers/bpe32k.json --out data/fineweb_edu_2 --workers "$(nproc)"
fi

echo "== $(date) | 2/5 continued pretraining from $BASE"
python -m babygpt.train.pretrain --config configs/fineweb_42m_more.yaml --init "$BASE" --resume
save out/42m_more/best.pt out/42m_more/log.csv out/42m_more/samples.txt "$DRIVE/out/42m_more/"

echo "== $(date) | 3/5 reasoning + chat training data"
if [ ! -f data/sft_reason/meta.json ]; then
  python -m babygpt.data.reasoning --tokenizer tokenizers/bpe32k.json --out data/sft_reason \
    --maths 80000 --chat 30000
fi

echo "== $(date) | 4/5 reasoning fine-tuning"
python -m babygpt.train.sft --config configs/sft_reason_42m.yaml --init out/42m_more/best.pt
save out/reason_42m/best.pt out/reason_42m/log.csv out/reason_42m/samples.txt "$DRIVE/out/reason_42m/"

echo "== $(date) | 5/5 evaluations"
python -m babygpt.eval.reasoning_eval --ckpt out/reason_42m/best.pt --n 50 --out out/reason_42m/reasoning_eval.json
python -m babygpt.eval.chat_suite --ckpt out/reason_42m/best.pt --out out/reason_42m/chat_suite.json
python -m babygpt.eval.hellaswag --ckpt out/42m_more/best.pt --out out/42m_more/hellaswag.json
save out/reason_42m/*.json "$DRIVE/out/reason_42m/"
save out/42m_more/hellaswag.json "$DRIVE/out/42m_more/"
echo "== $(date) | all done"
