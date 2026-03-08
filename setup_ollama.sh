#!/usr/bin/env bash
# Setup script for Ollama + model download
#
# This handles the full setup flow:
#   1. Install Ollama (if not present)
#   2. Start the Ollama server (if not running)
#   3. Pull the requested model
#
# Usage:
#   ./setup_ollama.sh                  # defaults to qwen3.5:0.8b
#   ./setup_ollama.sh qwen3:0.6b       # specify a different model

set -euo pipefail

MODEL="${1:-qwen3.5:0.8b}"

echo "=== Ollama Setup ==="

# Step 1: Install Ollama if not present
if ! command -v ollama &>/dev/null; then
    echo "[1/3] Installing Ollama..."
    curl -fsSL https://ollama.com/install.sh | sh
else
    echo "[1/3] Ollama already installed: $(ollama --version)"
fi

# Step 2: Ensure the Ollama server is running
if ! curl -sf http://localhost:11434/api/tags &>/dev/null; then
    echo "[2/3] Starting Ollama server..."
    ollama serve &>/dev/null &
    # Wait for server to be ready (up to 15 seconds)
    for i in $(seq 1 15); do
        if curl -sf http://localhost:11434/api/tags &>/dev/null; then
            break
        fi
        sleep 1
    done
    if ! curl -sf http://localhost:11434/api/tags &>/dev/null; then
        echo "Error: Ollama server failed to start"
        exit 1
    fi
    echo "  Server started."
else
    echo "[2/3] Ollama server already running."
fi

# Step 3: Pull the model
echo "[3/3] Pulling model: ${MODEL}..."
ollama pull "${MODEL}"

echo ""
echo "=== Setup complete ==="
echo "Run benchmarks with: python benchmark.py --model ${MODEL}"
