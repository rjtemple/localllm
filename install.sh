#!/bin/bash
# install.sh — One-command setup for LocalLLM
# Usage: bash install.sh
#
# Installs Ollama, pulls models, sets up Python deps, config, and Claude Code hooks.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
CONFIG_DIR="$HOME/.config/localllm"
CLAUDE_SETTINGS="$HOME/.claude/settings.json"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

info()  { echo -e "${GREEN}[+]${NC} $1"; }
warn()  { echo -e "${YELLOW}[!]${NC} $1"; }
error() { echo -e "${RED}[x]${NC} $1"; exit 1; }

echo ""
echo "╔══════════════════════════════════════╗"
echo "║        LocalLLM Installer            ║"
echo "╚══════════════════════════════════════╝"
echo ""

# ── 1. Platform check ──────────────────────────────────────────────
OS="$(uname -s)"
if [ "$OS" = "Darwin" ]; then
    warn "macOS detected. This config is tuned for Linux."
    warn "It will still work, but consider adding an MLX tier for Apple Silicon."
elif [ "$OS" != "Linux" ]; then
    error "Unsupported platform: $OS. LocalLLM supports Linux and macOS."
fi

# ── 2. Python check ────────────────────────────────────────────────
if ! command -v python3 &>/dev/null; then
    error "Python 3 not found. Install Python 3.10+ and try again."
fi

PY_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
PY_MAJOR=$(echo "$PY_VERSION" | cut -d. -f1)
PY_MINOR=$(echo "$PY_VERSION" | cut -d. -f2)

if [ "$PY_MAJOR" -lt 3 ] || ([ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 10 ]); then
    error "Python 3.10+ required (found $PY_VERSION)"
fi
info "Python $PY_VERSION ✓"

# ── 3. Ollama ───────────────────────────────────────────────────────
if command -v ollama &>/dev/null; then
    info "Ollama already installed ✓"
else
    info "Installing Ollama..."
    curl -fsSL https://ollama.com/install.sh | sh
    info "Ollama installed ✓"
fi

# Start Ollama if not running
if ! pgrep -f "ollama serve" &>/dev/null; then
    info "Starting Ollama server..."
    ollama serve &>/dev/null &
    sleep 2
fi

# ── 4. Pull models ─────────────────────────────────────────────────
info "Pulling Gemma 4 E2B (fast tier, ~1.5GB)..."
ollama pull gemma4:e2b

info "Pulling Gemma 4 E4B (primary tier, ~3GB)..."
ollama pull gemma4:e4b

info "Models ready ✓"

# ── 5. Python dependencies ──────────────────────────────────────────
info "Installing Python dependencies..."
pip install -r "$REPO_DIR/requirements.txt" --quiet
info "Dependencies installed ✓"

# ── 6. Config symlink ───────────────────────────────────────────────
mkdir -p "$CONFIG_DIR"

if [ -L "$CONFIG_DIR/config.yaml" ]; then
    info "Config symlink exists → $(readlink "$CONFIG_DIR/config.yaml")"
elif [ -f "$CONFIG_DIR/config.yaml" ]; then
    warn "Existing config found. Backing up → config.yaml.bak"
    mv "$CONFIG_DIR/config.yaml" "$CONFIG_DIR/config.yaml.bak"
    ln -s "$REPO_DIR/config.yaml" "$CONFIG_DIR/config.yaml"
    info "Config symlinked ✓"
else
    ln -s "$REPO_DIR/config.yaml" "$CONFIG_DIR/config.yaml"
    info "Config symlinked ✓"
fi

# ── 7. Claude Code hooks ───────────────────────────────────────────
if [ ! -f "$CLAUDE_SETTINGS" ]; then
    warn "Claude Code settings not found at $CLAUDE_SETTINGS"
    warn "Creating settings with LocalLLM hooks..."
    mkdir -p "$(dirname "$CLAUDE_SETTINGS")"
    cat > "$CLAUDE_SETTINGS" << SETTINGS
{
  "hooks": {
    "UserPromptSubmit": [
      {
        "matcher": "*",
        "hooks": [
          {
            "type": "command",
            "command": "bash $REPO_DIR/hooks/localllm-preprocess.sh",
            "timeout": 15
          }
        ]
      }
    ],
    "PreCompact": [
      {
        "matcher": "",
        "hooks": [
          {
            "type": "command",
            "command": "bash $REPO_DIR/hooks/localllm-precompact.sh",
            "timeout": 30
          }
        ]
      }
    ]
  }
}
SETTINGS
    info "Claude Code settings created with hooks ✓"
else
    # Merge hooks into existing settings using Python
    python3 -c "
import json, sys

settings_path = '$CLAUDE_SETTINGS'
repo_dir = '$REPO_DIR'

with open(settings_path) as f:
    settings = json.load(f)

hooks = settings.setdefault('hooks', {})
changed = False

# UserPromptSubmit hook
preprocess_cmd = f'bash {repo_dir}/hooks/localllm-preprocess.sh'
ups_hooks = hooks.get('UserPromptSubmit', [])
if not any(preprocess_cmd in json.dumps(h) for h in ups_hooks):
    ups_hooks.append({
        'matcher': '*',
        'hooks': [{
            'type': 'command',
            'command': preprocess_cmd,
            'timeout': 15
        }]
    })
    hooks['UserPromptSubmit'] = ups_hooks
    changed = True

# PreCompact hook
precompact_cmd = f'bash {repo_dir}/hooks/localllm-precompact.sh'
pc_hooks = hooks.get('PreCompact', [])
if not any(precompact_cmd in json.dumps(h) for h in pc_hooks):
    pc_hooks.append({
        'matcher': '',
        'hooks': [{
            'type': 'command',
            'command': precompact_cmd,
            'timeout': 30
        }]
    })
    hooks['PreCompact'] = pc_hooks
    changed = True

if changed:
    with open(settings_path, 'w') as f:
        json.dump(settings, f, indent=2)
    print('Hooks merged into existing settings')
else:
    print('Hooks already present in settings')
"
    info "Claude Code hooks configured ✓"
fi

# ── 8. Run tests ────────────────────────────────────────────────────
info "Running tests..."
echo ""
cd "$REPO_DIR"
if python3 -m pytest tests/ -v -k "not integration" 2>&1; then
    echo ""
    info "All tests passed ✓"
else
    echo ""
    warn "Some tests failed. Check output above."
fi

# ── 9. Smoke test ───────────────────────────────────────────────────
echo ""
info "Smoke test — classifying a message via Ollama..."
RESULT=$(python3 -m localllm.cli classify "Can you help me refactor the auth module?" 2>/dev/null || echo "FAILED")
if [ "$RESULT" != "FAILED" ]; then
    info "Smoke test passed ✓"
    echo "  $RESULT"
else
    warn "Smoke test failed — Ollama may still be loading models. Try again in a minute:"
    echo "  python -m localllm.cli classify \"hello\""
fi

# ── Done ────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║                    Setup Complete                        ║"
echo "╠══════════════════════════════════════════════════════════╣"
echo "║                                                          ║"
echo "║  Config:  ~/.config/localllm/config.yaml                 ║"
echo "║  Hooks:   ~/.claude/settings.json                        ║"
echo "║  Models:  gemma4:e2b (fast) + gemma4:e4b (primary)       ║"
echo "║                                                          ║"
echo "║  LocalLLM is now active in Claude Code.                  ║"
echo "║  Large prompts (>2K tokens) will be auto-compressed.     ║"
echo "║                                                          ║"
echo "║  Try:  python -m localllm.cli classify \"hello\"            ║"
echo "║  Try:  python -m localllm.cli retrospective --days 7     ║"
echo "║                                                          ║"
echo "╠══════════════════════════════════════════════════════════╣"
echo "║  OPTIONAL: llama.cpp for heavy tier                      ║"
echo "║                                                          ║"
echo "║  1. Install: https://github.com/ggml-org/llama.cpp       ║"
echo "║  2. Download a GGUF model (e.g. Qwen3.5-35B)            ║"
echo "║  3. Run: llama-server -m model.gguf --port 8081          ║"
echo "║  4. The heavy tier auto-activates when llama-server runs ║"
echo "╚══════════════════════════════════════════════════════════╝"
