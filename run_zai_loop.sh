#!/bin/bash
# Self-resuming runner for a ZAI (GLM) model. Mirrors run_loop.sh but invokes
# run_zai.py <KEY_NAME> instead of run_model.py.
# Usage: run_zai_loop.sh KEY_NAME SLUG TARGET [openrouter_review args...]
cd ~/repos/peer-review
PY=/opt/anaconda3/envs/peer-review/bin/python
KEY="$1"; SLUG="$2"; TARGET="$3"; shift 3
JSONL="outputs/reviews_${SLUG}.jsonl"
SKIPPED="outputs/skipped_${SLUG}.txt"
while true; do
  n=0
  [ -f "$JSONL" ] && n=$(grep -c . "$JSONL")
  s=0
  [ -f "$SKIPPED" ] && s=$(grep -c . "$SKIPPED")
  echo "[$SLUG] $n / $TARGET (+$s permanently skipped) $(date)"
  if [ "$((n + s))" -ge "$TARGET" ]; then echo "[$SLUG] COMPLETE"; break; fi
  rm -f "outputs/.lock_${SLUG}"
  "$PY" run_zai.py "$KEY" "$@" || true
  sleep 15
done
