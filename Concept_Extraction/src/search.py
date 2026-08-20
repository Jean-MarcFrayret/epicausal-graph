"""
P#2 search mechanisms. All strategies receive the full Paper object so they
can record precise section-level locations for every passage they return.

Strategy A — keyword:   fast, no model, low recall on paraphrases
Strategy B — embedding: semantic via nomic-embed-text, better recall
Strategy C — llm_scan:  LLM judges relevance, highest recall + cost
"""
from __future__ import annotations
import re
import math
import time
from pathlib import Path

import requests

from src.models import KUCandidate, EvidencePassage, KUType
from src.chunker import Paper, Section
from src import ollama_client
from src import telemetry

EMBED_MODEL = "nomic-embed-text"
_PARA_SPLIT = re.compile(r"\n{2,}")


def _paragraphs_with_location(paper: Paper) -> list[tuple[str, str]]:
    """
    Return (section_title, paragraph_text) for every substantive paragraph
    in the paper, preserving section provenance.
    """
    result = []
    for section in paper.sections:
        for para in _PARA_SPLIT.split(section.text):
            para = para.strip()
            if len(para) > 60:
                result.append((section.title, para))
    return result


# ── Strategy A: keyword matching ─────────────────────────────────────────────

def search_keyword(candidate: KUCandidate, paper: Paper) -> list[EvidencePassage]:
    """
    Return paragraphs containing the candidate label (case-insensitive).
    Location = section title where the paragraph was found.
    For CKUs, also match on cause/effect key words.
    """
    terms = [candidate.label.lower()]
    if candidate.ku_type == KUType.CKU:
        for hint in [candidate.cause_hint, candidate.effect_hint]:
            if hint:
                terms += [w for w in hint.lower().split() if len(w) > 4]

    passages = []
    for section_title, para in _paragraphs_with_location(paper):
        if any(t in para.lower() for t in terms):
            passages.append(EvidencePassage(
                location=section_title,
                text=para,
            ))
    return passages


# ── Strategy B: embedding similarity ─────────────────────────────────────────

_EMBED_URL = "http://localhost:11434/api/embeddings"
_EMBED_MAX_RETRIES = 5
# nomic-embed-text returns HTTP 500 on inputs above its ~2048-token context.
# Empirically (dense academic text) ~2600 chars works and ~3000 fails, so cap
# well under that. Only the EMBEDDING is truncated — the full passage text is
# still stored for P#3. No-op for short (e.g. arXiv) paragraphs.
_EMBED_MAX_CHARS = 2000


def _embed(text: str) -> list[float]:
    """Embed text via nomic-embed-text. Long inputs are truncated to the model's
    limit (over-long paragraphs in report/guideline PDFs otherwise cause a
    deterministic 500); transient errors are retried with backoff.

    Empty input returns [] (scored as a non-match by _cosine). Persistent
    failure raises a clear message; the pipeline resumes from its checkpoint."""
    text = (text or "").strip()
    if not text:
        return []
    text = text[:_EMBED_MAX_CHARS]
    last_exc = None
    for attempt in range(1, _EMBED_MAX_RETRIES + 1):
        try:
            t0 = time.time()
            response = requests.post(
                _EMBED_URL,
                json={"model": EMBED_MODEL, "prompt": text},
                timeout=60,
            )
            response.raise_for_status()
            # /api/embeddings returns no token counts; log call + duration,
            # with input length for post-hoc token estimation.
            telemetry.log_call("embed", EMBED_MODEL, 0, 0, time.time() - t0,
                               meta={"chars": len(text)})
            return response.json()["embedding"]
        except (requests.exceptions.RequestException, KeyError, ValueError) as e:
            last_exc = e
            if attempt < _EMBED_MAX_RETRIES:
                print(f"\n    [embed retry {attempt}/{_EMBED_MAX_RETRIES - 1}: "
                      f"{e.__class__.__name__}] ", end="", flush=True)
                time.sleep(min(2 * attempt, 15))   # backoff: 2,4,6,8s
    raise RuntimeError(
        f"Embedding failed after {_EMBED_MAX_RETRIES} attempts ({last_exc!r}). "
        f"Check Ollama is running and '{EMBED_MODEL}' is pulled, then re-run — "
        f"the pipeline resumes from its checkpoint."
    ) from last_exc


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def search_embedding(
    candidate: KUCandidate,
    paper: Paper,
    threshold: float = 0.55,
    top_k: int = 15,
) -> list[EvidencePassage]:
    """
    Embed candidate label and each paragraph; return top_k above threshold.
    Location = section title + cosine score.
    """
    query = f"[CONCEPT] {candidate.label}"
    if candidate.ku_type == KUType.CKU and candidate.cause_hint and candidate.effect_hint:
        query = f"[CAUSE] {candidate.cause_hint} [EFFECT] {candidate.effect_hint}"

    query_vec = _embed(query)
    scored = []
    for section_title, para in _paragraphs_with_location(paper):
        score = _cosine(query_vec, _embed(para))
        if score >= threshold:
            scored.append((score, section_title, para))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        EvidencePassage(location=f"{st} (score={s:.3f})", text=p)
        for s, st, p in scored[:top_k]
    ]


# ── Strategy C: LLM scan ─────────────────────────────────────────────────────

def _load_p2_prompt() -> str:
    return (Path(__file__).parent.parent / "prompts" / "P2_evidence_gathering.md").read_text()

_P2_PROMPT = _load_p2_prompt()
_P2_SYSTEM = _P2_PROMPT.split("## SYSTEM\n")[1].split("\n## RULES")[0].strip()
_P2_RULES_AND_FORMAT = "\n".join(_P2_PROMPT.split("## RULES\n")[1:])


def search_llm(
    candidate: KUCandidate,
    paper: Paper,
    suppress_think: bool = True,
) -> list[EvidencePassage]:
    """
    Ask the LLM to find all relevant passages section by section.
    Each passage is tagged with its section title as location.
    suppress_think=False lets qwen3 reason about relevance — worth testing for P#2.
    """
    label = candidate.label
    if candidate.ku_type == KUType.CKU and candidate.cause_hint:
        label = f"{candidate.cause_hint} → {candidate.effect_hint}"

    # Feed sections one at a time so the LLM can attribute section titles accurately
    all_passages: list[EvidencePassage] = []
    for section in paper.sections:
        if len(section.text.strip()) < 100:
            continue
        prompt = (
            f"## RULES\n{_P2_RULES_AND_FORMAT}\n\n"
            f"## USER\n\n"
            f"Target KU:\n- Type: {candidate.ku_type.value}\n- Label: {label}\n\n"
            f"Section: {section.title}\n\n"
            f"Find every passage in this section that contributes something useful "
            f"about this concept. Use \"{section.title}\" as the location for all passages.\n\n"
            f"<PAPER_TEXT>\n{section.text}\n</PAPER_TEXT>"
        )
        raw = ollama_client.call(prompt=prompt, system=_P2_SYSTEM, suppress_think=suppress_think)
        all_passages.extend(_parse_passages(raw, fallback_location=section.title))

    return all_passages


def _parse_passages(raw: str, fallback_location: str = "unknown") -> list[EvidencePassage]:
    if raw.strip() in ("NO_EVIDENCE", ""):
        return []
    passages = []
    blocks = re.split(r"\nPASSAGE:", "\nPASSAGE:" + raw)[1:]
    for block in blocks:
        loc_match = re.search(r"location:\s*(.+)", block)
        text_match = re.search(r"text:\s*\|\n(.*?)(?=\n\S|\Z)", block, re.DOTALL)
        if text_match:
            location = loc_match.group(1).strip() if loc_match else fallback_location
            passages.append(EvidencePassage(location=location, text=text_match.group(1).strip()))
    return passages
