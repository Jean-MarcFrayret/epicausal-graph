"""Token/time telemetry for LLM and embedding calls.

Opt-in: records are appended (JSONL) to the file named by the TOKEN_LOG env var.
When TOKEN_LOG is unset, log_call is a no-op — pipeline behavior is unchanged.
Stage attribution comes from the TOKEN_STAGE env var (set by runners around each
phase) unless an explicit stage is passed.

Record fields: ts (unix), kind (chat|embed|judge), model, stage,
prompt_tokens, completion_tokens, seconds, meta (optional dict).
"""
from __future__ import annotations

import json
import os
import threading
import time

_LOCK = threading.Lock()


def log_call(
    kind: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    seconds: float,
    stage: str | None = None,
    meta: dict | None = None,
) -> None:
    path = os.environ.get("TOKEN_LOG")
    if not path:
        return
    rec = {
        "ts": round(time.time(), 3),
        "kind": kind,
        "model": model,
        "stage": stage or os.environ.get("TOKEN_STAGE", ""),
        "prompt_tokens": int(prompt_tokens or 0),
        "completion_tokens": int(completion_tokens or 0),
        "seconds": round(seconds, 3),
    }
    if meta:
        rec["meta"] = meta
    line = json.dumps(rec)
    with _LOCK:
        with open(path, "a") as f:
            f.write(line + "\n")
