#!/usr/bin/env bash
# Start the AI DataPrep Studio FastAPI backend
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$SCRIPT_DIR/backend"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  🧪 AI DataPrep Studio – Backend"
echo "  URL:  http://localhost:8000"
echo "  Docs: http://localhost:8000/docs"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

cd "$BACKEND_DIR"
pip install -r requirements.txt -q
uvicorn main:app --reload --host 0.0.0.0 --port 8000
