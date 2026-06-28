#!/usr/bin/env bash
# Start the AI DataPrep Studio Streamlit frontend
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_DIR="$SCRIPT_DIR/frontend"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  🧪 AI DataPrep Studio – Frontend"
echo "  URL: http://localhost:8501"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

cd "$FRONTEND_DIR"
pip install -r requirements.txt -q
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
