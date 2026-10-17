#!/usr/bin/env python3
"""Minimal OpenAI-compatible HTTP server around an MLX model, used to feed the
peer-review pipeline from a locally-run model (avoids mlx_lm.server's MPI
dependency, which crashes against conda's MPICH).

Endpoints: GET /v1/models ; POST /v1/chat/completions (OpenAI message format).
"""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else None
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8085
if not MODEL_DIR:
    sys.exit("usage: mlx_shim.py <model_dir> [port]")

print("loading model...", flush=True)
from mlx_lm import load, generate  # noqa: E402

model, tokenizer = load(MODEL_DIR)
print("model loaded, serving on :%d" % PORT, flush=True)

_LOCK = threading.Lock()


def run_generation(messages, max_tokens):
    # OpenAI -> mlx prompt. mlx_lm has its own chat template via apply_chat_template.
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    with _LOCK:
        text = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens)
    return text


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            self._json(200, {"object": "list", "data": [{"id": "local/lfm", "object": "model"}]})
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if not self.path.startswith("/v1/chat/completions"):
            self._json(404, {"error": {"message": "not found"}})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n))
            messages = req.get("messages", [])
            max_tokens = req.get("max_tokens", 512) or 512
            t0 = time.time()
            text = run_generation(messages, max_tokens)
            dt = time.time() - t0
            out = {
                "id": "local",
                "object": "chat.completion",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "created": int(time.time()),
                "_wall_s": round(dt, 2),
            }
            self._json(200, out)
        except Exception as e:  # noqa: BLE001
            self._json(500, {"error": {"message": str(e)}})


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
