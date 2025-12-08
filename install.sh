#!/usr/bin/env bash
set -euo pipefail

# Simple installer for the agent UI dependencies
# Usage: bash agents/qwen3-4b-agent/install.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ_FILE="$SCRIPT_DIR/requirements.txt"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required. Please install Python 3.11+." >&2
  exit 1
fi

echo "Installing agent dependencies from $REQ_FILE ..."
python3 -m pip install --upgrade pip
python3 -m pip install -r "$REQ_FILE"

echo "Done. Start the agent with:"
echo "python agents/qwen3-4b-agent/agent_server.py"
