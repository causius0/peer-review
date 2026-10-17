#!/usr/bin/env python3
"""Live progress dashboard for the peer-review runs. Stdlib only.

Serves an auto-refreshing HTML page with per-model review counts.
"""
import csv
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".paper_cache")

TRAIN = [
    ("liquid-2.5", "openrouter_liquid_lfm-2.5-2.6b:free", 2715),
    ("minimax-m3", "openrouter_minimax_minimax-m3:free", 2715),
    ("GLM 5.2", "openrouter_z-ai_glm-5.2:free", 2715),
    ("nemotron-super-120B", "openrouter_nvidia_nemotron-3-super-120b-a12b:free", 2715),
    ("dots-3", "openrouter_dots-studio_dots-3-note-preview:free", 2715),
    ("minimax-m2.7", "openrouter_minimax_minimax-m2.7:free", 2715),
]
TEST = []  # incoming set parked; all models on the cached 2715


def count_lines(path):
    try:
        with open(path, "rb") as f:
            return sum(1 for _ in f if _.strip())
    except FileNotFoundError:
        return 0


def ledger_stats(slug):
    reviewed = retry = 0
    try:
        with open(os.path.join(OUT, f"paper_status_{slug}.csv")) as f:
            for row in csv.DictReader(f):
                if row.get("reviewed_by_claude") == "REVIEWED":
                    reviewed += 1
                else:
                    retry += 1
    except FileNotFoundError:
        pass
    return reviewed, retry


STATE = "/tmp/ai_rev/dash_state.json"


def rates(current):
    """Reviews completed since the previous page load, per slug."""
    prev = {}
    try:
        with open(STATE) as f:
            prev = json.load(f)
    except (FileNotFoundError, ValueError):
        pass
    now = __import__("time").time()
    out = {}
    for slug, done in current.items():
        p = prev.get(slug)
        if p and now > p[0]:
            out[slug] = (done - p[1]) * 3600.0 / (now - p[0])
        else:
            out[slug] = 0.0
    try:
        with open(STATE, "w") as f:
            json.dump({s: [now, d] for s, d in current.items()}, f)
    except OSError:
        pass
    return out


def rows(title, models, rate_of):
    out = []
    for label, slug, total in models:
        done = count_lines(os.path.join(OUT, f"reviews_{slug}.jsonl"))
        _, retry = ledger_stats(slug)
        pct = 100.0 * done / total if total else 0
        r = rate_of.get(slug, 0.0)
        out.append(
            f"<tr><td>{label}</td>"
            f"<td class='n'>{done}</td><td class='n'>{retry}</td>"
            f"<td class='n'>{total}</td>"
            f"<td><div class='bar'><div style='width:{pct:.1f}%'></div></div></td>"
            f"<td class='n'>{pct:.1f}%</td>"
            f"<td class='n'>+{r:.0f}/h</td></tr>"
        )
    return "\n".join(out)


def snapshot():
    try:
        n_cache = len([f for f in os.listdir(CACHE) if f.endswith(".md")])
    except FileNotFoundError:
        n_cache = 0
    current = {}
    for _, slug, _ in TRAIN + TEST:
        current[slug] = count_lines(os.path.join(OUT, f"reviews_{slug}.jsonl"))
    rate_of = rates(current)
    updated = __import__("datetime").datetime.now().strftime("%H:%M:%S")
    body = f"""
    <p class='dim'>updated {updated} (refreshes every 30s)</p>
    <h2>Cached papers (2,715 on disk)</h2>
    <table><tr><th>model</th><th>reviewed</th><th>to retry*</th>
    <th>total</th><th></th><th></th><th>pace</th></tr>
    {rows('train', TRAIN, rate_of)}</table>
    <p class='dim'>quota-capped: loops back off and retry automatically after the
    daily reset; nothing is lost.</p>
    <p class='dim'>*non-REVIEWED ledger rows are retried automatically — the big
    piles on GLM/nemotron are stale rows from the dead batch attempts, not real
    failures; the live loops retry them.
    Haiku 2500/2500 banked from the original runs (not shown).</p>
    """
    return f"""<!doctype html><html><head><meta charset='utf-8'>
    <meta http-equiv='refresh' content='30'>
    <title>peer-review progress</title>
    <style>body{{font-family:system-ui,sans-serif;background:#111;color:#eee;
    margin:2em}}table{{border-collapse:collapse}}td,th{{padding:.3em .8em;
    text-align:left;border-bottom:1px solid #333}}.n{{text-align:right;
    font-variant-numeric:tabular-nums}}.bar{{width:220px;height:10px;
    background:#333;border-radius:5px}}.bar div{{height:100%;
    background:#4af;border-radius:5px}}.dim{{color:#888}}</style>
    </head><body><h1>peer-review progress</h1>{body}</body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        page = snapshot().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)


if __name__ == "__main__":
    port = 8765
    while True:
        try:
            srv = HTTPServer(("127.0.0.1", port), H)
            break
        except OSError:
            port += 1
    print(f"dashboard on http://localhost:{port}", flush=True)
    srv.serve_forever()
