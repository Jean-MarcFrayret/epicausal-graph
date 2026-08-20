"""Minimal Ollama API client. Sequential calls only (concurrent_requests=1)."""
from __future__ import annotations
import time
import requests

from src import telemetry

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen3:14b"
TIMEOUT = 900       # 15 minutes — P#3 with large evidence context can be slow
MAX_RETRIES = 4     # retries for transient errors (timeout / connection / 5xx)
# Sampling params MUST go under the "options" map — Ollama silently ignores
# top-level generation keys (this is why temperature=0 never took effect; see
# DISCOVERIES.md 2026-06-20). num_ctx is set explicitly so context size is not
# left to Ollama's silent default. 40960 = qwen3:14b's max trained context and
# the size Ollama loads the model at, so requested == loaded on both cold and
# warm server starts (largest observed prompt ~13K tokens, so ample headroom).
# seed pins greedy decoding for full reproducibility.
NUM_CTX = 40960
SEED = 0
# Universal runaway guard: caps generation length so no call can loop / over-generate
# into a timeout (a silent timeout corrupts the cost/time accounting). Generous enough
# for legitimate P#1/P#3 output; the audit passes a tighter cap + a repetition penalty
# because its open-ended prompt is prone to greedy repetition loops at T=0.
DEFAULT_NUM_PREDICT = 2048


def call(
    prompt: str,
    system: str = "",
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    suppress_think: bool = True,
    timeout: int = TIMEOUT,
    num_predict: int = DEFAULT_NUM_PREDICT,
    repeat_penalty: float | None = None,
) -> str:
    """
    Single synchronous call to Ollama with retry on timeout.
    suppress_think: prepend /no_think to suppress qwen3's reasoning chain.
    timeout: per-call read timeout in seconds (default: module TIMEOUT).
    num_predict: hard cap on generated tokens (runaway guard).
    repeat_penalty: if set, discourages repetition (breaks greedy loops).
    """
    user_content = f"/no_think\n\n{prompt}" if suppress_think else prompt

    options = {
        "temperature": temperature,
        "num_ctx": NUM_CTX,
        "seed": SEED,
        "num_predict": num_predict,
    }
    if repeat_penalty is not None:
        options["repeat_penalty"] = repeat_penalty

    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "options": options,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
    }

    for attempt in range(1, MAX_RETRIES + 1):
        t0 = time.time()
        try:
            response = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
            response.raise_for_status()
            data = response.json()
            telemetry.log_call(
                "chat", model,
                data.get("prompt_eval_count", 0), data.get("eval_count", 0),
                time.time() - t0,
            )
            return data["message"]["content"].strip()
        except requests.exceptions.RequestException as e:
            # Log every failed/timed-out attempt so its wall-clock is never invisible
            # to the cost accounting — a silent timeout otherwise inflates phase
            # wall-clock but appears nowhere in the token log.
            telemetry.log_call("chat", model, 0, 0, time.time() - t0,
                               meta={"status": e.__class__.__name__, "attempt": attempt})
            # Retry transient failures (timeout, dropped connection, Ollama 5xx
            # under memory pressure / model reload). Raise client errors (4xx)
            # immediately — retrying won't help those.
            resp = getattr(e, "response", None)
            transient = (
                isinstance(e, (requests.exceptions.Timeout,
                               requests.exceptions.ConnectionError))
                or (resp is not None and resp.status_code >= 500)
            )
            if transient and attempt < MAX_RETRIES:
                print(f"\n    [{e.__class__.__name__}, retrying {attempt}/{MAX_RETRIES - 1}] ",
                      end="", flush=True)
                time.sleep(5 * attempt)
            else:
                raise
