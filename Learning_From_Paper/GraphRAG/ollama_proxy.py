"""
ollama_proxy.py — Proxy that translates OpenAI /v1/chat/completions requests
into Ollama native /api/chat with think:false, suppressing Qwen3 thinking mode.

Usage:
    python GraphRAG/ollama_proxy.py
    # Point GraphRAG api_base at http://localhost:11435/v1
"""

from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import json, os, urllib.request, time, threading

_LOG_LOCK = threading.Lock()

def _log_call(kind, model, prompt_tokens, completion_tokens, seconds, meta=None):
    path = os.environ.get("TOKEN_LOG")
    if not path:
        return
    rec = {"ts": round(time.time(), 3), "kind": kind, "model": model,
           "stage": os.environ.get("TOKEN_STAGE", ""),
           "prompt_tokens": int(prompt_tokens or 0),
           "completion_tokens": int(completion_tokens or 0),
           "seconds": round(seconds, 3)}
    if meta:
        rec["meta"] = meta
    with _LOG_LOCK:
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """Handle each request in a new thread so long Qwen3 calls don't block accepts."""
    daemon_threads = True

OLLAMA_BASE = "http://localhost:11434"
PROXY_PORT  = 11435
# Ollama can only run one inference at a time; this mutex serialises chat completions.
_OLLAMA_LOCK = threading.Lock()


def openai_to_ollama(data: dict) -> dict:
    """Convert OpenAI chat completion request to Ollama native /api/chat.

    Qwen3 thinking mode is disabled by passing think=false at the request
    root level (not inside options) — this is the only flag Ollama respects.
    With thinking off, responses are fast (~12 tokens for "hello") so we
    no longer need a large num_predict floor.
    """
    requested = data.get("max_tokens", 4096)
    model = data.get("model", "qwen3:14b")
    req = {
        "model":    model,
        "messages": data.get("messages", []),
        "stream":   False,
        "options": {
            "temperature": data.get("temperature", 0),
            "num_predict": max(requested, 4096),   # 4096 sufficient without thinking tokens
            "top_p":       data.get("top_p", 1.0),
        },
    }
    if "qwen" in model:
        req["think"] = False   # root-level flag — disables Qwen3 thinking mode
    return req


def ollama_to_openai(data: dict, model: str) -> dict:
    """Convert Ollama native /api/chat response to OpenAI format."""
    msg = data.get("message", {})
    return {
        "id":      "chatcmpl-proxy",
        "object":  "chat.completion",
        "created": int(time.time()),
        "model":   model,
        "choices": [{
            "index":         0,
            "message": {
                "role":    msg.get("role", "assistant"),
                "content": msg.get("content", ""),
            },
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens":     data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "total_tokens":      data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
        },
    }


class ProxyHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass   # suppress per-request noise

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body   = self.rfile.read(length)

        # Only intercept chat completions — pass everything else through
        if self.path.endswith("/chat/completions"):
            try:
                data  = json.loads(body)
                model = data.get("model", "qwen3:14b")
                if os.environ.get("PROXY_DEBUG"):
                    msgs = data.get("messages", [])
                    print(f"[proxy] {len(msgs)} messages, total chars: {sum(len(str(m)) for m in msgs)}")
                    for i, m in enumerate(msgs):
                        print(f"  [{i}] role={m.get('role')} len={len(str(m.get('content','')))} preview={str(m.get('content',''))[:80]!r}")
                native_req  = openai_to_ollama(data)
                native_body = json.dumps(native_req).encode()
                req = urllib.request.Request(
                    OLLAMA_BASE + "/api/chat",
                    data=native_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                t0 = time.time()
                with _OLLAMA_LOCK:   # serialise: Ollama does one inference at a time
                    with urllib.request.urlopen(req, timeout=900) as resp:
                        native_resp = json.loads(resp.read())
                _log_call("chat", model,
                          native_resp.get("prompt_eval_count", 0),
                          native_resp.get("eval_count", 0), time.time() - t0)
                openai_resp = ollama_to_openai(native_resp, model)
                if data.get("stream"):
                    # Client asked for SSE streaming (graphrag query path): emit the
                    # complete answer as one chunk, then a stop chunk, then [DONE].
                    msg = openai_resp["choices"][0]["message"]
                    base = {"id": "chatcmpl-proxy", "object": "chat.completion.chunk",
                            "created": int(time.time()), "model": model}
                    c1 = dict(base, choices=[{"index": 0, "delta":
                          {"role": "assistant", "content": msg["content"]},
                          "finish_reason": None}])
                    c2 = dict(base, choices=[{"index": 0, "delta": {},
                          "finish_reason": "stop"}], usage=openai_resp["usage"])
                    body = (f"data: {json.dumps(c1)}\n\n"
                            f"data: {json.dumps(c2)}\n\n"
                            "data: [DONE]\n\n").encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                resp_body = json.dumps(openai_resp).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                self.wfile.write(resp_body)
            except Exception as e:
                err = json.dumps({"error": str(e)}).encode()
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(err)
        else:
            # Pass through (embeddings, model list, etc.)
            req = urllib.request.Request(
                OLLAMA_BASE + self.path,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=300) as resp:
                    resp_body = resp.read()
                    try:
                        _u = json.loads(resp_body).get("usage", {})
                        _log_call("embed" if "embed" in self.path else "other",
                                  json.loads(body).get("model", "?"),
                                  _u.get("prompt_tokens", 0), 0, time.time() - t0,
                                  meta={"path": self.path})
                    except Exception:
                        pass
                    self.send_response(resp.status)
                    for k, v in resp.headers.items():
                        if k.lower() not in ("transfer-encoding", "connection"):
                            self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(resp_body)
            except urllib.error.HTTPError as e:
                body = e.read()
                self.send_response(e.code)
                self.end_headers()
                self.wfile.write(body)

    def do_GET(self):
        req = urllib.request.Request(OLLAMA_BASE + self.path, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                resp_body = resp.read()
                self.send_response(resp.status)
                for k, v in resp.headers.items():
                    if k.lower() not in ("transfer-encoding", "connection"):
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(resp_body)
        except Exception as e:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(str(e).encode())


if __name__ == "__main__":
    server = ThreadingHTTPServer(("localhost", PROXY_PORT), ProxyHandler)
    print(f"Ollama proxy  http://localhost:{PROXY_PORT}/v1  →  {OLLAMA_BASE}/api/chat  (think=False)")
    server.serve_forever()
