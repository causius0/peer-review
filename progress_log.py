#!/usr/bin/env python3
"""Stdout progress logger for the peer-review runs.

Prints one compact status line every 60s. Run it in the background so its
output shows in the sidebar terminal tab.
"""
import os
import time
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
CACHE = os.path.join(BASE, ".paper_cache")

TRAIN = [
    ("liquid", "openrouter_liquid_lfm-2.5-2.6b:free", 2715),
    ("m3", "openrouter_minimax_minimax-m3:free", 2715),
    ("glm4.7", "openrouter_glm-4.7-flash", 2715),
    ("nemo", "openrouter_nvidia_nemotron-3-super-120b-a12b:free", 2715),
    ("dots", "openrouter_dots-studio_dots-3-note-preview:free", 2715),
    ("m2.7", "openrouter_minimax_minimax-m2.7:free", 2715),
]


def count(path):
    try:
        with open(path, "rb") as f:
            return sum(1 for _ in f if _.strip())
    except FileNotFoundError:
        return 0


print("peer-review progress logger started (60s interval)", flush=True)
LOG = open(os.path.join(BASE, "progress.log"), "a", buffering=1)
while True:
    parts = []
    for label, slug, _ in TRAIN:
        parts.append(f"{label}:{count(os.path.join(OUT, f'reviews_{slug}.jsonl'))}")
    try:
        n_cache = len([f for f in os.listdir(CACHE) if f.endswith(".md")])
    except FileNotFoundError:
        n_cache = 0
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] cached {' '.join(parts)}"
    print(line, flush=True)
    LOG.write(line + "\n")
    time.sleep(60)
