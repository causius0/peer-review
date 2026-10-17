#!/usr/bin/env python3
"""Launch openrouter_review.py against ZAI (bigmodel.cn) using a ZAI API key
held in .env as <KEY_NAME>. Keeps the key out of process args / shell history.

Usage: run_zai.py <KEY_NAME> [openrouter_review args...]
  e.g. run_zai.py ZAI_API_KEY --model glm-4.7-flash --mode live --no-structured
"""
import os
import sys

from dotenv import load_dotenv

here = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(here, ".env"))

key_name = sys.argv[1]
zai_key = os.environ.get(key_name)
if not zai_key:
    sys.exit(f"error: {key_name} not found in .env")

# ZAI OpenAI-compatible chat endpoint (real path has no /v1 suffix).
os.environ["REVIEW_CHAT_URL"] = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
# openrouter_review.py reads OPENROUTER_API_KEY as the bearer token.
os.environ["OPENROUTER_API_KEY"] = zai_key

os.execv(sys.executable, [sys.executable, "openrouter_review.py"] + sys.argv[2:])
