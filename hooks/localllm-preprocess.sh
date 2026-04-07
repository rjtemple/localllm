#!/bin/bash
# hooks/localllm-preprocess.sh
# Claude Code UserPromptSubmit hook — compresses large prompts via local models.
# Reads JSON from stdin with { user_prompt: "..." }
# Outputs { systemMessage: "..." } if compression happened, {} otherwise.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:$PYTHONPATH}"

INPUT=$(cat)
PROMPT=$(echo "$INPUT" | python3 -c "import sys,json; print(json.load(sys.stdin).get('user_prompt',''))")

# Quick token estimate: words * 0.75
WORD_COUNT=$(echo "$PROMPT" | wc -w | tr -d ' ')
TOKEN_EST=$((WORD_COUNT * 3 / 4))

# Only compress if over threshold (500 tokens)
if [ "$TOKEN_EST" -lt 500 ]; then
    echo '{}'
    exit 0
fi

# Run compression via localllm
COMPRESSED=$(echo "$PROMPT" | python3 -m localllm.cli compress 2>/dev/null)

if [ -z "$COMPRESSED" ] || [ "$COMPRESSED" = "$PROMPT" ]; then
    echo '{}'
    exit 0
fi

# Inject compressed summary as system message
python3 -c "
import json, sys
summary = sys.stdin.read().strip()
print(json.dumps({'systemMessage': f'Pre-compressed context summary (original was {$WORD_COUNT} words): {summary}'}))
" <<< "$COMPRESSED"

# Fire-and-forget to monitor (if running)
COMPRESSED_WORDS=$(echo "$COMPRESSED" | wc -w | tr -d ' ')
COMPRESSED_EST=$((COMPRESSED_WORDS * 3 / 4))
if [ "$TOKEN_EST" -gt 0 ]; then
    RATIO=$(python3 -c "print(round($COMPRESSED_EST / $TOKEN_EST, 3))")
else
    RATIO="1.0"
fi
curl -s -m 1 -X POST "http://localhost:8741/api/v1/ingest" \
  -H "Content-Type: application/json" \
  -d "{\"event_type\":\"compression\",\"input_tokens\":$TOKEN_EST,\"output_tokens\":$COMPRESSED_EST,\"compression_ratio\":$RATIO,\"tier_used\":\"local\"}" &>/dev/null &
