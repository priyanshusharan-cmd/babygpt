#!/usr/bin/env bash
# Check a running BabyGPT server: /health answers and one chat streams to [DONE].
#   ./scripts/smoke_test.sh http://127.0.0.1:8000
set -euo pipefail
URL="${1:-http://127.0.0.1:8000}"

echo "health: $(curl -fsS "$URL/health")"
out=$(curl -fsS -N -X POST "$URL/api/chat" -H "Content-Type: application/json" \
  -d '{"message": "Hi! Who are you?", "max_tokens": 40}')
echo "$out" | grep -q 'data: \[DONE\]' || { echo "FAIL: stream did not finish"; exit 1; }
reply=$(echo "$out" | grep '"type": "done"' | sed 's/.*"reply": "\(.*\)"}/\1/')
echo "reply: $reply"
echo "smoke test passed"
