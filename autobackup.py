#!/usr/bin/env python3
"""Periodically snapshot the six model review JSONLs into the peer_review
Postgres DB so progress survives even if outputs/*.jsonl are lost. Every 15 min,
inserts any review rows not yet present (upsert on model+paper_id).

Connection: postgres superuser via password from env PG_PASS (default below).
DB peer_review, table review_backup(model, paper_id, tier, decision,
human_decision, raw_json).
"""
import json
import os
import time

import psycopg2

PG_PASS = os.environ.get("PG_PASS", "P0stgr3S@!@")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
MODELS = {
    "liquid": "openrouter_liquid_lfm-2.5-2.6b:free",
    "m3": "openrouter_minimax_minimax-m3:free",
    "glm4.7": "openrouter_glm-4.7-flash",
    "nemo": "openrouter_nvidia_nemotron-3-super-120b-a12b:free",
    "dots": "openrouter_dots-studio_dots-3-note-preview:free",
    "m2.7": "openrouter_minimax_minimax-m2.7:free",
}


def connect():
    return psycopg2.connect(
        host="127.0.0.1", user="postgres", password=PG_PASS, dbname="peer_review"
    )


def load_rows(label, slug):
    rows = []
    path = os.path.join(OUT, f"reviews_{slug}.jsonl")
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    rows.append(
                        (
                            label,
                            r.get("id", ""),
                            str(r.get("tier", "")),
                            str(r.get("decision", "")),
                            str(r.get("human_decision", "")),
                            json.dumps(r, ensure_ascii=False),
                        )
                    )
    except FileNotFoundError:
        pass
    return rows


def sync():
    conn = connect()
    cur = conn.cursor()
    total = 0
    for label, slug in MODELS.items():
        rows = load_rows(label, slug)
        for row in rows:
            cur.execute(
                """INSERT INTO review_backup
                   (model,paper_id,tier,decision,human_decision,raw_json)
                   VALUES (%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (model,paper_id) DO NOTHING""",
                row,
            )
        total += len(rows)
    conn.commit()
    cur.close()
    conn.close()
    return total


if __name__ == "__main__":
    print("review autobackup started (15 min interval)", flush=True)
    while True:
        try:
            n = sync()
            print(f"[{time.strftime('%H:%M:%S')}] autobackup: {n} rows scanned", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{time.strftime('%H:%M:%S')}] autobackup error: {e}", flush=True)
        time.sleep(900)
