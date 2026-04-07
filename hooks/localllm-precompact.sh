#!/bin/bash
# hooks/localllm-precompact.sh
# Claude Code PreCompact hook — produces domain-aware summary before compaction.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:$PYTHONPATH}"

INPUT=$(cat)
TRANSCRIPT=$(echo "$INPUT" | python3 -c "
import sys, json
d = json.load(sys.stdin)
print(d.get('transcript_path', ''))
")

if [ -z "$TRANSCRIPT" ] || [ ! -f "$TRANSCRIPT" ]; then
    echo '{}'
    exit 0
fi

# Read last 5000 words of transcript (most recent context)
RECENT=$(tail -c 30000 "$TRANSCRIPT" 2>/dev/null || echo "")

if [ -z "$RECENT" ]; then
    echo '{}'
    exit 0
fi

COMPRESSED=$(echo "$RECENT" | python3 -m localllm.cli compress 2>/dev/null)

if [ -z "$COMPRESSED" ]; then
    echo '{}'
    exit 0
fi

python3 -c "
import json, sys
summary = sys.stdin.read().strip()
print(json.dumps({'systemMessage': f'Critical context preserved before compaction: {summary}'}))
" <<< "$COMPRESSED"
