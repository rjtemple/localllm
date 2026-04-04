#!/bin/bash
# hooks/localllm-preprocess.sh
# Claude Code UserPromptSubmit hook — compresses large prompts via local models.
# Reads JSON from stdin with { user_prompt: "..." }
# Outputs { systemMessage: "..." } if compression happened, {} otherwise.

set -euo pipefail

INPUT=$(cat)
PROMPT=$(echo "$INPUT" | python3 -c "import sys,json; print(json.load(sys.stdin).get('user_prompt',''))")

# Quick token estimate: words * 0.75
WORD_COUNT=$(echo "$PROMPT" | wc -w | tr -d ' ')
TOKEN_EST=$((WORD_COUNT * 3 / 4))

# Only compress if over threshold (2000 tokens)
if [ "$TOKEN_EST" -lt 2000 ]; then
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
