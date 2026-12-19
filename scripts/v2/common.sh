# Shared settings for the BabyGPT v2 scripts (sourced, not run).
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less memory fragmentation on the T4s
source "$(dirname "${BASH_SOURCE[0]}")/../gpus.sh"   # train = python, or torchrun on every GPU

export BABYGPT_PARAMS="125 million"   # the size in v2's system prompt
export BABYGPT_CONTEXT_WORDS=250      # longer search passages: v2 reads 2048 tokens
TOK=tokenizers/bpe32k-v2.json
DEVICE="${DEVICE:-cuda}"
INPUTS="${INPUTS:-/kaggle/input}"     # Kaggle: notebook outputs added with "Add Input"
if [ -z "${WORK:-}" ]; then           # Kaggle: /kaggle/working is saved as the output
  if [ -d /kaggle/working ]; then WORK=/kaggle/working; else WORK=out/v2.0-local; fi
fi
DATA="${DATA:-/tmp/babygpt-v2-data}"           # combined datasets (meta.json only, no copies)
mkdir -p "$WORK"

# Main stage: 50% FineWeb-Edu, 22% DCLM, 10% Wikipedia, 10% Cosmopedia, 8% FineMath.
MAIN_MIX="fineweb-edu-100bt:0.50,dclm:0.22,wikipedia:0.10,cosmopedia-v2:0.10,finemath-3plus:0.08"
# Anneal: the best data only.
ANNEAL_MIX="fineweb-edu-100bt-hq:0.30,cosmopedia-v2:0.25,wikipedia:0.20,finemath-4plus:0.15,simple-wikipedia:0.10"

fail() { echo "!! $*" >&2; exit 1; }

find_datasets() {  # dataset folders named NAME* (with a meta.json) anywhere in the inputs
  find -L "$INPUTS" -maxdepth 8 -name meta.json -path "*/$1*/meta.json" 2>/dev/null \
    | while read -r m; do dirname "$m"; done | sort -u
}

find_file() {  # the first file under the inputs whose path ends with RELPATH
  find -L "$INPUTS" -maxdepth 9 -path "*/$1" 2>/dev/null | head -1
}

run_step() {  # run_step DIR: the last step in DIR/log.csv (0 if there is none)
  local step
  step="$(tail -n 1 "$1/log.csv" 2>/dev/null | cut -d, -f1)" || step=0
  [[ "$step" =~ ^[0-9]+$ ]] || step=0
  echo "$step"
}

find_newest() {  # like find_file, but of several matches the one whose run got furthest
  local best="" best_step=-1 f step
  while IFS= read -r f; do
    step="$(run_step "$(dirname "$f")")"
    if [ "$step" -gt "$best_step" ]; then best="$f"; best_step="$step"; fi
  done < <(find -L "$INPUTS" -maxdepth 9 -path "*/$1" 2>/dev/null)
  echo "$best"
}

restore_run() {  # restore_run DIR NAME: copy the previous session's babygpt-v2/NAME into DIR
  local dir="$1" name="$2" prev
  mkdir -p "$dir"
  [ -f "$dir/latest.pt" ] && return 0
  prev="$(find_newest "babygpt-v2/$name/latest.pt")"
  if [ -n "$prev" ]; then
    echo "continuing from the previous session: $(dirname "$prev") (step $(run_step "$(dirname "$prev")"))"
    cp "$(dirname "$prev")"/* "$dir"/
  else
    echo "no previous session found in $INPUTS: starting this stage from the beginning"
  fi
}
