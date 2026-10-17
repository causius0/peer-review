#!/bin/bash
# Sequential train queue: one model at a time over the 2715 cached papers.
# Waits for the still-running liquid job (lock file) before starting.
# Each step resumes from its checkpoint; a failed step is logged and skipped.
cd ~/repos/peer-review
PY=/opt/anaconda3/envs/peer-review/bin/python

while [ -f "outputs/.lock_openrouter_liquid_lfm-2.5-2.6b:free" ]; do
  echo "waiting for liquid train job... $(date)"
  sleep 300
done

run() {
  local slug="$1"; shift
  rm -f "outputs/.lock_${slug}"
  echo "=== starting ${slug} $(date) ==="
  "$PY" openrouter_review.py "$@" --mode live --concurrency 1 --retry-wait 30 --max-attempts 8 || echo "!!! ${slug} exited nonzero, continuing queue"
  echo "=== finished ${slug} $(date) ==="
}

run "openrouter_z-ai_glm-5.2:free" --model z-ai/glm-5.2:free
run "openrouter_nvidia_nemotron-3-super-120b-a12b:free" --model nvidia/nemotron-3-super-120b-a12b:free
run "openrouter_dots-studio_dots-3-note-preview:free" --model dots-studio/dots-3-note-preview:free
run "openrouter_minimax_minimax-m2.7:free" --model minimax/minimax-m2.7:free --no-structured
run "openrouter_minimax_minimax-m3:free" --model minimax/minimax-m3:free --no-structured
echo "TRAIN QUEUE COMPLETE $(date)"
