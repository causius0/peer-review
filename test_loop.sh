#!/bin/bash
# Incoming-paper reviewer: reviews the 504 downloading papers as the fetch
# lands them. Reruns until TARGET reviews exist. Several models can each run
# one of these alongside their cached-paper loop (different output slug).
# Usage: test_loop.sh KEY_NAME SLUG TARGET --model ... --split test ...
cd ~/repos/peer-review
PY=/opt/anaconda3/envs/peer-review/bin/python
KEY="$1"; SLUG="$2"; TARGET="$3"; shift 3
JSONL="outputs/reviews_${SLUG}.jsonl"
LOCK="outputs/.lock_${SLUG}"

while true; do
  n=0
  [ -f "$JSONL" ] && n=$(grep -c . "$JSONL")
  echo "[$SLUG] incoming reviews: $n / $TARGET $(date)"
  if [ "$n" -ge "$TARGET" ]; then echo "[$SLUG] COMPLETE"; break; fi
  rm -f "$LOCK"
  "$PY" run_model.py "$KEY" "$@" || true
  sleep 600
done
