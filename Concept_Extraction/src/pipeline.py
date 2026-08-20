"""
Core P1 → P2 → P3 extraction pipeline with checkpoint/resume support.
Each KU is written to disk immediately after synthesis.
On restart, completed KUs are loaded and skipped automatically.
"""
from __future__ import annotations
import re
import yaml
import requests
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal

from src.models import KUCandidate, EvidencePassage, OKU, CKU, PKU, ECKU, KUType, ValidationStatus
from src.chunker import Paper
from src import ollama_client, parser
from src.recognition import (
    load_kb_entries,
    assess_kb_maturity,
    recognize_and_attribute,
    find_oku_match,
    SECTION_NOVEL_THRESHOLD,
    SECTION_COVERED_THRESHOLD,
    _embed,
    _cosine,
)

SearchFn = Callable[[KUCandidate, Paper], list[EvidencePassage]]

N_AUDIT_MAX = 2

# Cosine threshold above which an audit candidate is considered a near-duplicate
# of an already-completed candidate of the same KU type.
AUDIT_DEDUP_THRESHOLD = 0.85


def _dedup_audit_candidates(
    candidates: list[KUCandidate],
    completed_embeddings: dict[str, list[float]],  # ku_type.value → list of vecs
    threshold: float = AUDIT_DEDUP_THRESHOLD,
) -> tuple[list[KUCandidate], int]:
    """
    Filter audit candidates that are near-duplicates of already-completed KUs.
    Uses embedding cosine similarity per KU type — catches reformulations that
    exact label matching misses.
    Returns (filtered_list, n_dropped).
    """
    kept, dropped = [], 0
    for c in candidates:
        existing_vecs = completed_embeddings.get(c.ku_type.value, [])
        if not existing_vecs:
            kept.append(c)
            continue
        vec = _embed(c.label)
        if any(_cosine(vec, ev) >= threshold for ev in existing_vecs):
            dropped += 1
        else:
            kept.append(c)
            # Add this candidate's embedding so subsequent candidates in the same
            # batch are also checked against it.
            existing_vecs.append(vec)
    return kept, dropped


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


# ── Prompt loading ────────────────────────────────────────────────────────────

def _load_prompt(name: str) -> str:
    return (Path(__file__).parent.parent / "prompts" / name).read_text()

def _p1_system(t: str) -> str:
    return t.split("## SYSTEM\n")[1].split("\n## RULES")[0].strip()

def _p1_body(t: str) -> str:
    return "## RULES\n" + "\n".join(t.split("## RULES\n")[1:])

def _p3_system(t: str) -> str:
    return t.split("## SYSTEM\n")[1].split("\n---\n## SCHEMA")[0].strip()

def _p3_body(t: str) -> str:
    return "## SCHEMA RULES BY TYPE\n" + "\n".join(t.split("## SCHEMA RULES BY TYPE\n")[1:])


# ── P#1: discovery ────────────────────────────────────────────────────────────

def run_p1_sections(paper: Paper, ckpt_dir: Path | None = None) -> list[KUCandidate]:
    t_oku = _load_prompt("P1a_oku.md")
    t_cku_pku = _load_prompt("P1b_cku_ecku.md")
    valid = [s for s in paper.sections if len(s.text.strip()) >= 100]
    print(f"  [P#1] {_ts()} Discovery — {len(valid)} sections (2 passes each: OKU + CKU/ECKU)")

    all_candidates: list[KUCandidate] = []
    seen: set[str] = set()

    for i, section in enumerate(valid, 1):
        print(f"    [{i}/{len(valid)}] {section.title[:50]} ... ", end="", flush=True)
        new = 0

        # Pass A: OKU
        prompt_a = (
            f"{_p1_body(t_oku)}\n\n"
            f"Section: {section.title}\n\n<PAPER_TEXT>\n{section.text}\n</PAPER_TEXT>"
        )
        raw_a = ollama_client.call(prompt=prompt_a, system=_p1_system(t_oku))
        for c in parser.parse_p1(raw_a, paper.filename):
            c.section_page_start = section.page_start
            c.section_page_end = section.page_end
            if c.label.lower() not in seen:
                seen.add(c.label.lower())
                all_candidates.append(c)
                new += 1

        # Pass B: CKU + ECKU
        prompt_b = (
            f"{_p1_body(t_cku_pku)}\n\n"
            f"Section: {section.title}\n\n<PAPER_TEXT>\n{section.text}\n</PAPER_TEXT>"
        )
        raw_b = ollama_client.call(prompt=prompt_b, system=_p1_system(t_cku_pku))
        for c in parser.parse_p1(raw_b, paper.filename):
            c.section_page_start = section.page_start
            c.section_page_end = section.page_end
            if c.label.lower() not in seen:
                seen.add(c.label.lower())
                all_candidates.append(c)
                new += 1

        print(f"{new} new (total: {len(all_candidates)})")
        if ckpt_dir is not None:
            _save_state(ckpt_dir, all_candidates, set(), 0)

    return all_candidates


# ── P#2: evidence gathering ───────────────────────────────────────────────────

def run_p2(candidate: KUCandidate, paper: Paper, search_fn: SearchFn) -> list[EvidencePassage]:
    return search_fn(candidate, paper)


# ── P#3: synthesis ────────────────────────────────────────────────────────────

def _run_p3_raw(candidate: KUCandidate, passages: list[EvidencePassage], paper: Paper) -> str:
    t = _load_prompt("P3_synthesis.md")
    evidence = "\n\n".join(f"[{p.location}]\n{p.text}" for p in passages)
    prompt = (
        f"{_p3_body(t)}\n\n## USER\n\n"
        f"Synthesize the following evidence into a {candidate.ku_type.value} KU "
        f"for the concept: \"{candidate.label}\"\n\nEvidence passages:\n\n{evidence}"
    )
    return ollama_client.call(prompt=prompt, system=_p3_system(t))


def _attach_source_pages(ku, candidate: KUCandidate) -> None:
    """Stamp the authoritative source page range (from the originating section,
    not the LLM echo) onto a freshly-built KU."""
    if ku is not None and getattr(ku, "source", None) is not None \
            and candidate.section_page_start is not None:
        ku.source.page_start = candidate.section_page_start
        ku.source.page_end = candidate.section_page_end


def run_p3(candidate: KUCandidate, passages: list[EvidencePassage], paper: Paper) -> OKU | CKU | ECKU | PKU | None:
    if not passages:
        return None
    raw = _run_p3_raw(candidate, passages, paper)
    ku = parser.parse_p3(raw, candidate.ku_type, paper.filename)
    _attach_source_pages(ku, candidate)
    return ku


# ── Audit ─────────────────────────────────────────────────────────────────────

_AUDIT_SYSTEM = """You are a critical reviewer of knowledge extraction from scientific papers.
Given a paper and a list of already-extracted KU labels, identify what was MISSED.
Return ONLY the P#1 discovery format. If nothing was missed, return: NOTHING_MISSED"""


def run_audit(paper: Paper, extracted_labels: set[str]) -> list[KUCandidate]:
    summary = "\n".join(f"- {l}" for l in sorted(extracted_labels))
    prompt = (
        f"Already extracted:\n\n{summary}\n\n"
        f"Find missed KU candidates in this paper:\n\n"
        f"<PAPER_TEXT>\n{paper.full_text}\n</PAPER_TEXT>\n\n"
        f"Format:\nOKU_CANDIDATES:\n- <label>\n\nCKU_CANDIDATES:\n- cause: <...> | effect: <...> | relation: <...>\n\nECKU_CANDIDATES:\n- cause: <...> | effect: <...> | relation: <...> | epistemic: <establishes/supports/suggests/speculates/contests/refutes>"
    )
    # The audit sends the whole paper text — the most timeout-prone call in the pipeline.
    # It is also the least critical (it only looks for KUs the main passes missed).
    # A failure here must NOT abort the paper: skip the audit and keep what we extracted.
    try:
        # Bounded audit: the open-ended "find everything missed" prompt sends the whole
        # paper and, at T=0, greedy-loops into thousands of repeated candidates until it
        # times out. repeat_penalty breaks the loop; num_predict caps it as a safety net.
        raw = ollama_client.call(prompt=prompt, system=_AUDIT_SYSTEM, timeout=300,
                                 num_predict=800, repeat_penalty=1.5)
    except requests.exceptions.RequestException as exc:
        print(f"[audit skipped: {exc.__class__.__name__}] ", end="", flush=True)
        return []
    if "NOTHING_MISSED" in raw:
        return []
    return parser.parse_p1(raw, paper.filename)


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def _ckpt_dir(paper: Paper, p1_scope: str, p2_strategy: str) -> Path:
    paper_id = paper.filename.replace(".pdf", "").replace(" ", "_")
    return Path("KnowledgeBase") / "Papers" / paper_id / f"{p1_scope}_{p2_strategy}" / "_checkpoint"


def _ku_to_dict(ku: OKU | CKU | ECKU | PKU) -> dict:
    d = asdict(ku)
    d["type"] = ku.ku_type.value
    for k, v in list(d.items()):
        if hasattr(v, "value"):
            d[k] = v.value
    if isinstance(d.get("source"), dict):
        d["source"]["sections"] = d["source"].get("sections", [])
    return d


def _safe_label(label: str) -> str:
    return re.sub(r"[^\w]", "_", label)[:40]


def _save_passages(ckpt_dir: Path, label: str, passages: list[EvidencePassage]) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    data = [{"location": p.location, "text": p.text} for p in passages]
    (ckpt_dir / f"P2-{_safe_label(label)}.yaml").write_text(yaml.dump(data, allow_unicode=True))


def _load_passages(ckpt_dir: Path, label: str) -> list[EvidencePassage] | None:
    path = ckpt_dir / f"P2-{_safe_label(label)}.yaml"
    if not path.exists():
        return None
    data = yaml.safe_load(path.read_text()) or []
    return [EvidencePassage(location=d["location"], text=d["text"]) for d in data]


def _save_ku(ckpt_dir: Path, ku: OKU | CKU | ECKU | PKU, label: str) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / f"KU-{_safe_label(label)}.yaml").write_text(yaml.dump(_ku_to_dict(ku), allow_unicode=True))


def _save_state(ckpt_dir: Path, candidates: list[KUCandidate], completed: set[str], audit_iter: int) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "candidates": [
            {"ku_type": c.ku_type.value, "label": c.label,
             "cause_hint": c.cause_hint, "effect_hint": c.effect_hint,
             "relation_hint": c.relation_hint, "epistemic_hint": c.epistemic_hint}
            for c in candidates
        ],
        "completed_labels": sorted(completed),
        "audit_iter": audit_iter,
    }
    (ckpt_dir / "candidates.yaml").write_text(yaml.dump(data, allow_unicode=True))


def _load_checkpoint(ckpt_dir: Path) -> tuple[list[KUCandidate], set[str], list, int]:
    data = yaml.safe_load((ckpt_dir / "candidates.yaml").read_text()) or {}
    candidates = [
        KUCandidate(
            ku_type=KUType(c["ku_type"]), label=c["label"],
            cause_hint=c.get("cause_hint"), effect_hint=c.get("effect_hint"),
            relation_hint=c.get("relation_hint"), epistemic_hint=c.get("epistemic_hint"),
        )
        for c in data.get("candidates", [])
    ]
    completed = set(data.get("completed_labels", []))
    audit_iter = data.get("audit_iter", 0)

    ku_results = []
    for f in sorted(ckpt_dir.glob("KU-*.yaml")):
        raw = f.read_text()
        d = yaml.safe_load(raw) or {}
        ku_type = d.get("type")
        if ku_type == "OKU":
            ku = parser.parse_p3_oku(raw, "")
        elif ku_type == "CKU":
            ku = parser.parse_p3_cku(raw, "")
        elif ku_type == "ECKU":
            ku = parser.parse_p3_ecku(raw, "")
        elif ku_type == "PKU":
            ku = parser.parse_p3_pku(raw, "")
        else:
            ku = None
        if ku:
            ku_results.append(ku)

    return candidates, completed, ku_results, audit_iter


# ── Candidate processing ──────────────────────────────────────────────────────

def _process(
    candidate: KUCandidate,
    paper: Paper,
    search_fn: SearchFn,
    ku_results: list,
    completed: set[str],
    ckpt_dir: Path,
    min_passages: int = 2,
) -> None:
    # Load cached P#2 passages if available, otherwise run P#2 and save
    cached = _load_passages(ckpt_dir, candidate.label)
    if cached is not None:
        passages = cached
        p2_tag = "P#2 cached"
    else:
        passages = run_p2(candidate, paper, search_fn)
        _save_passages(ckpt_dir, candidate.label, passages)
        p2_tag = f"{len(passages)} passages"

    if len(passages) < min_passages:
        print(f"skipped ({len(passages)} passage{'s' if len(passages) != 1 else ''} < {min_passages})")
        return

    raw_p3 = _run_p3_raw(candidate, passages, paper)
    ku = parser.parse_p3(raw_p3, candidate.ku_type, paper.filename)
    _attach_source_pages(ku, candidate)
    if ku is not None:
        ku_results.append(ku)
        completed.add(candidate.label.lower())
        _save_ku(ckpt_dir, ku, candidate.label)
        flag = " [FLAGGED]" if ku.validation_status.value == "FLAGGED" else ""
        print(f"OK ({p2_tag}){flag}")
    else:
        # Log raw output so we can diagnose the failure pattern
        fail_path = ckpt_dir / f"FAIL-{_safe_label(candidate.label)}.txt"
        fail_path.write_text(raw_p3)
        print(f"parse failed (raw saved to {fail_path.name})")


# ── Full pipeline ─────────────────────────────────────────────────────────────

@dataclass
class ExtractionResult:
    paper_filename: str
    p1_scope: str
    p2_strategy: str
    oku_list: list[OKU]
    cku_list: list[CKU]
    ecku_list: list[ECKU]
    pku_list: list[PKU]  # legacy — empty for C8 runs
    candidate_count: int
    audit_iterations: int


def run_pipeline(
    paper: Paper,
    p1_scope: Literal["full", "sections"],
    search_fn: SearchFn,
    p2_strategy_name: str,
    n_audit_max: int = N_AUDIT_MAX,
    min_passages: int = 2,
) -> ExtractionResult:
    ckpt_dir = _ckpt_dir(paper, p1_scope, p2_strategy_name)

    # Resume or start fresh
    if (ckpt_dir / "candidates.yaml").exists():
        print(f"  [RESUME] Checkpoint found — loading progress ...")
        candidates, completed, ku_results, audit_iter = _load_checkpoint(ckpt_dir)
        print(f"  [RESUME] {len(completed)} KUs done, {len(candidates) - len(completed)} remaining")
    else:
        candidates = run_p1_sections(paper, ckpt_dir)
        completed: set[str] = set()
        ku_results = []
        audit_iter = 0
        _save_state(ckpt_dir, candidates, completed, audit_iter)

    initial_count = len(candidates)

    def _run_p2_then_p3(candidate_list: list[KUCandidate], label: str) -> None:
        # Phase 1: P#2 for all candidates (fast — no LLM for keyword/embedding)
        uncached = [c for c in candidate_list if _load_passages(ckpt_dir, c.label) is None]
        if uncached:
            print(f"\n  [{label} P#2] {_ts()} Gathering evidence for {len(uncached)} candidates ...")
            for i, c in enumerate(uncached, 1):
                print(f"    [{i}/{len(uncached)}] {c.ku_type.value} — {c.label[:55]} ... ", end="", flush=True)
                passages = run_p2(c, paper, search_fn)
                _save_passages(ckpt_dir, c.label, passages)
                print(f"{len(passages)} passages")

        # Phase 2: sort by passage count descending, then P#3
        scored = []
        for c in candidate_list:
            if c.label.lower() in completed:
                continue
            passages = _load_passages(ckpt_dir, c.label) or []
            scored.append((len(passages), c))
        scored.sort(key=lambda x: x[0], reverse=True)

        eligible = [(n, c) for n, c in scored if n >= min_passages]
        skipped  = [(n, c) for n, c in scored if n < min_passages]
        print(f"\n  [{label} P#3] {_ts()} {len(eligible)} candidates (sorted by evidence), skipping {len(skipped)} with <{min_passages} passages ...")
        for i, (n_passages, c) in enumerate(eligible, 1):
            print(f"    [{i}/{len(eligible)}] {c.ku_type.value} — {c.label[:55]} ({n_passages}p) ... ", end="", flush=True)
            passages = _load_passages(ckpt_dir, c.label) or []
            raw_p3 = _run_p3_raw(c, passages, paper)
            ku = parser.parse_p3(raw_p3, c.ku_type, paper.filename)
            _attach_source_pages(ku, c)
            if ku is not None:
                ku_results.append(ku)
                completed.add(c.label.lower())
                _save_ku(ckpt_dir, ku, c.label)
                flag = " [FLAGGED]" if ku.validation_status.value == "FLAGGED" else ""
                print(f"OK{flag}")
            else:
                fail_path = ckpt_dir / f"FAIL-{_safe_label(c.label)}.txt"
                fail_path.write_text(raw_p3)
                print(f"parse failed")
            _save_state(ckpt_dir, candidates, completed, audit_iter)

    _run_p2_then_p3(candidates, "Main")

    # Audit loop
    # completed_embeddings: per KU type, embeddings of already-completed candidate labels.
    # Built lazily here so we only embed when an audit round actually runs.
    completed_embeddings: dict[str, list[list[float]]] = {}
    for audit_round in range(audit_iter, n_audit_max):
        print(f"\n  [AUDIT {audit_round + 1}/{n_audit_max}] Checking for missed KUs ... ", end="", flush=True)
        new_candidates = run_audit(paper, completed)
        if not new_candidates:
            print("nothing missed")
            break
        # Build/refresh completed embeddings for deduplication
        if not completed_embeddings:
            for c in candidates:
                if c.label.lower() in completed:
                    completed_embeddings.setdefault(c.ku_type.value, []).append(_embed(c.label))
        new_candidates, n_dropped = _dedup_audit_candidates(new_candidates, completed_embeddings)
        if n_dropped:
            print(f"{len(new_candidates)} new candidates ({n_dropped} near-duplicates dropped)")
        else:
            print(f"{len(new_candidates)} new candidates")
        if not new_candidates:
            break
        audit_iter += 1
        candidates = candidates + new_candidates
        _save_state(ckpt_dir, candidates, completed, audit_iter)
        _run_p2_then_p3(new_candidates, f"Audit {audit_round + 1}")

    oku_list  = [k for k in ku_results if isinstance(k, OKU)]
    cku_list  = [k for k in ku_results if isinstance(k, CKU)]
    ecku_list = [k for k in ku_results if isinstance(k, ECKU)]
    pku_list  = [k for k in ku_results if isinstance(k, PKU)]

    return ExtractionResult(
        paper_filename=paper.filename,
        p1_scope=p1_scope,
        p2_strategy=p2_strategy_name,
        oku_list=oku_list,
        cku_list=cku_list,
        ecku_list=ecku_list,
        pku_list=pku_list,
        candidate_count=initial_count,
        audit_iterations=audit_iter,
    )


# ── Incremental pipeline (papers 2+) ─────────────────────────────────────────

def _run_p3_enrich_raw(
    candidate: KUCandidate,
    passages: list[EvidencePassage],
    paper: Paper,
    existing_oku_yaml: str,
) -> str:
    """Run the P#3-enrich prompt, returning the raw LLM response."""
    t = _load_prompt("P3_enrich_oku.md")
    # Extract the body after ## USER marker (the template part)
    body = t.split("## USER\n")[0].strip()
    evidence = "\n\n".join(f"[{p.location}]\n{p.text}" for p in passages)
    prompt = (
        f"{body}\n\n## USER\n\n"
        f"Existing OKU (from previous paper — do NOT re-state this):\n\n"
        f"{existing_oku_yaml}\n\n"
        f"New evidence passages from {paper.filename}:\n\n{evidence}\n\n"
        f"What does the new evidence genuinely add to the existing understanding of \"{candidate.label}\"?"
    )
    system = t.split("## SYSTEM\n")[1].split("\n---\n")[0].strip()
    return ollama_client.call(prompt=prompt, system=system)


def run_pipeline_incremental(
    paper: Paper,
    kb_run_dirs: Path | list[Path],
    search_fn: SearchFn,
    p2_strategy_name: str,
    n_audit_max: int = N_AUDIT_MAX,
    min_passages: int = 2,
) -> ExtractionResult:
    """
    Incremental extraction for papers 2+. The existing KB is read-only.
    New KUs are saved to a separate directory for this paper.

    Three-zone section classification:
      novel   (score < 0.45): full 2-pass P#1, no suppression
      mixed   (0.45–0.75):    P#1 with suppression list of known labels
      covered (score > 0.75): attribution only, skip P#1

    OKU candidate routing after P#1:
      exact / strong match (>0.82): enrichment → append version to existing OKU
      suspect match (0.65–0.82):    new KU flagged as possible_duplicate_of
      no match (<0.65):             genuinely new → normal P#2 + P#3
    """
    from src.storage import append_oku_version

    if isinstance(kb_run_dirs, Path):
        kb_run_dirs = [kb_run_dirs]

    print(f"\n  [INCREMENTAL] Loading KB from {len(kb_run_dirs)} run dir(s) ...")
    kb_entries = load_kb_entries(kb_run_dirs)
    print(f"  [INCREMENTAL] {len(kb_entries)} existing KU entries loaded")

    # ── Pre-scan: classify all sections ──────────────────────────────────────
    print(f"  [INCREMENTAL] Classifying sections "
          f"(novel<{SECTION_NOVEL_THRESHOLD} / covered>{SECTION_COVERED_THRESHOLD}) ...")
    report = assess_kb_maturity(paper, kb_entries)

    novel   = [a for a in report.section_assessments if a.zone == "novel"]
    mixed   = [a for a in report.section_assessments if a.zone == "mixed"]
    covered = [a for a in report.section_assessments if a.zone == "covered"]

    print(f"  [INCREMENTAL] {report.novel_sections} novel / "
          f"{report.mixed_sections} mixed / {report.covered_sections} covered "
          f"(coverage={report.coverage_ratio:.0%})")

    section_map = {s.title: s for s in paper.sections}

    # ── Covered sections: attribution only (no LLM) ───────────────────────────
    if covered:
        print(f"\n  [INCREMENTAL] Attribution pass on {len(covered)} covered sections ...")
        attributed = 0
        for a in covered:
            sec = section_map.get(a.section_title)
            if sec:
                attributed += len(recognize_and_attribute(sec, kb_entries, paper.filename))
        print(f"  [INCREMENTAL] {attributed} KU attributions recorded")

    # ── P#1 on novel + mixed sections ─────────────────────────────────────────
    active_sections = novel + mixed
    if not active_sections:
        print(f"\n  [INCREMENTAL] No novel/mixed sections — KB fully covers this paper.")
        return ExtractionResult(
            paper_filename=paper.filename,
            p1_scope="incremental",
            p2_strategy=p2_strategy_name,
            oku_list=[], cku_list=[], ecku_list=[], pku_list=[],
            candidate_count=0, audit_iterations=0,
        )

    ckpt_dir = _ckpt_dir(paper, "incremental", p2_strategy_name)

    if (ckpt_dir / "candidates.yaml").exists():
        print(f"  [RESUME] Checkpoint found — loading progress ...")
        candidates, completed, ku_results, audit_iter = _load_checkpoint(ckpt_dir)
        print(f"  [RESUME] {len(completed)} KUs done, {len(candidates) - len(completed)} remaining")
    else:
        # Build synthetic Paper with only novel+mixed sections
        active_titles = {a.section_title for a in active_sections}
        _active_secs = [s for s in paper.sections if s.title in active_titles]
        active_paper = Paper(
            filename=paper.filename,
            full_text="\n\n".join(f"{s.title}\n{s.text}" for s in _active_secs),
            sections=_active_secs,
        )

        # For mixed sections, pass known labels as suppression hints
        # We do this by temporarily annotating sections — P#1 runner will pass them
        # through the prompt if present (see run_p1_sections_with_suppression below)
        mixed_titles = {a.section_title: a.known_labels for a in mixed}

        candidates = run_p1_sections_incremental(active_paper, ckpt_dir, mixed_titles, kb_entries)
        completed: set[str] = set()
        ku_results = []
        audit_iter = 0
        _save_state(ckpt_dir, candidates, completed, audit_iter)

    initial_count = len(candidates)

    # ── Route OKU candidates: new vs enrichment vs suspect ────────────────────
    new_candidates: list[KUCandidate] = []
    enrich_candidates: list[tuple[KUCandidate, object]] = []  # (candidate, OKUMatch)

    for c in candidates:
        if c.label.lower() in completed:
            continue
        if c.ku_type == KUType.OKU:
            match = find_oku_match(c.label, kb_entries)
            if match and match.match_type in ("exact", "strong"):
                enrich_candidates.append((c, match))
            elif match and match.match_type == "suspect":
                c.relation_hint = f"possible_duplicate_of:{match.kb_entry.ku_id}(score={match.score:.2f})"
                new_candidates.append(c)
            else:
                new_candidates.append(c)
        else:
            new_candidates.append(c)

    # ── P#2 + P#3 for new candidates ─────────────────────────────────────────
    def _run_p2_then_p3(candidate_list: list[KUCandidate], phase_label: str) -> None:
        uncached = [c for c in candidate_list if _load_passages(ckpt_dir, c.label) is None]
        if uncached:
            print(f"\n  [{phase_label} P#2] {_ts()} Evidence for {len(uncached)} candidates ...")
            for i, c in enumerate(uncached, 1):
                print(f"    [{i}/{len(uncached)}] {c.ku_type.value} — {c.label[:55]} ... ", end="", flush=True)
                passages = run_p2(c, paper, search_fn)
                _save_passages(ckpt_dir, c.label, passages)
                print(f"{len(passages)} passages")

        scored = []
        for c in candidate_list:
            if c.label.lower() in completed:
                continue
            passages = _load_passages(ckpt_dir, c.label) or []
            scored.append((len(passages), c))
        scored.sort(key=lambda x: x[0], reverse=True)

        eligible = [(n, c) for n, c in scored if n >= min_passages]
        skipped  = [(n, c) for n, c in scored if n < min_passages]
        print(f"\n  [{phase_label} P#3] {_ts()} {len(eligible)} candidates, {len(skipped)} skipped ...")
        for i, (n_p, c) in enumerate(eligible, 1):
            dup_note = ""
            if c.relation_hint and "possible_duplicate_of" in (c.relation_hint or ""):
                dup_note = f" [~dup {c.relation_hint.split(':')[1][:10]}]"
            print(f"    [{i}/{len(eligible)}] {c.ku_type.value} — {c.label[:50]} ({n_p}p){dup_note} ... ", end="", flush=True)
            passages = _load_passages(ckpt_dir, c.label) or []
            try:
                raw_p3 = _run_p3_raw(c, passages, paper)
                ku = parser.parse_p3(raw_p3, c.ku_type, paper.filename)
                _attach_source_pages(ku, c)
                if ku is not None:
                    if c.relation_hint and "possible_duplicate_of" in (c.relation_hint or ""):
                        ku.validation_flags.append(c.relation_hint)
                        ku.validation_status = ValidationStatus.FLAGGED
                    ku_results.append(ku)
                    _save_ku(ckpt_dir, ku, c.label)
                    flag = " [FLAGGED]" if ku.validation_status.value == "FLAGGED" else ""
                    print(f"OK{flag}")
                else:
                    fail_path = ckpt_dir / f"FAIL-{_safe_label(c.label)}.txt"
                    fail_path.write_text(raw_p3)
                    print(f"parse failed")
            except Exception as exc:
                print(f"ERROR ({exc.__class__.__name__}) — skipping")
            completed.add(c.label.lower())
            _save_state(ckpt_dir, candidates, completed, audit_iter)

    if new_candidates:
        _run_p2_then_p3(new_candidates, "New")

    # ── P#2 + P#3-enrich for enrichment candidates ───────────────────────────
    if enrich_candidates:
        print(f"\n  [ENRICH P#2] {_ts()} Evidence for {len(enrich_candidates)} enrichment candidates ...")
        enrich_uncached = [(c, m) for c, m in enrich_candidates
                           if _load_passages(ckpt_dir, c.label) is None]
        for i, (c, _) in enumerate(enrich_uncached, 1):
            print(f"    [{i}/{len(enrich_uncached)}] {c.label[:55]} ... ", end="", flush=True)
            passages = run_p2(c, paper, search_fn)
            _save_passages(ckpt_dir, c.label, passages)
            print(f"{len(passages)} passages")

        print(f"\n  [ENRICH P#3] {_ts()} Enriching {len(enrich_candidates)} existing OKUs ...")
        for i, (c, match) in enumerate(enrich_candidates, 1):
            if c.label.lower() in completed:
                continue
            passages = _load_passages(ckpt_dir, c.label) or []
            if len(passages) < min_passages:
                print(f"    [{i}/{len(enrich_candidates)}] {c.label[:55]} — skipped (<{min_passages}p)")
                completed.add(c.label.lower())
                _save_state(ckpt_dir, candidates, completed, audit_iter)
                continue

            existing_yaml = match.kb_entry.source_file.read_text()
            print(f"    [{i}/{len(enrich_candidates)}] {c.label[:50]} "
                  f"(→ {match.kb_entry.ku_id}, {match.match_type}, {len(passages)}p) ... ",
                  end="", flush=True)

            try:
                raw_enrich = _run_p3_enrich_raw(c, passages, paper, existing_yaml)
                delta = parser.parse_p3_enrich(raw_enrich, paper.filename)
                if delta is not None:
                    version_num = append_oku_version(match.kb_entry.source_file, delta)
                    print(f"v{version_num} appended")
                else:
                    fail_path = ckpt_dir / f"FAIL-ENRICH-{_safe_label(c.label)}.txt"
                    fail_path.write_text(raw_enrich)
                    print(f"parse failed")
            except Exception as exc:
                print(f"ERROR ({exc.__class__.__name__}) — skipping enrichment")
            completed.add(c.label.lower())
            _save_state(ckpt_dir, candidates, completed, audit_iter)

    # ── Audit loop (novel+mixed sections only) ────────────────────────────────
    active_titles = {a.section_title for a in active_sections}
    active_secs_list = [s for s in paper.sections if s.title in active_titles]
    # Use only active-section text so the audit LLM doesn't see the whole paper —
    # passing full_text on a long paper causes it to generate hundreds of spurious candidates.
    active_full_text = "\n\n".join(
        f"{s.title}\n{s.text}" for s in active_secs_list
    )
    active_paper_for_audit = Paper(
        filename=paper.filename,
        full_text=active_full_text,
        sections=active_secs_list,
    )
    completed_embeddings: dict[str, list[list[float]]] = {}
    for audit_round in range(audit_iter, n_audit_max):
        print(f"\n  [AUDIT {audit_round + 1}/{n_audit_max}] ... ", end="", flush=True)
        new_audit = run_audit(active_paper_for_audit, completed)
        if not new_audit:
            print("nothing missed")
            break
        if not completed_embeddings:
            for c in candidates:
                if c.label.lower() in completed:
                    completed_embeddings.setdefault(c.ku_type.value, []).append(_embed(c.label))
        new_audit, n_dropped = _dedup_audit_candidates(new_audit, completed_embeddings)
        if n_dropped:
            print(f"{len(new_audit)} new candidates ({n_dropped} near-duplicates dropped)")
        else:
            print(f"{len(new_audit)} new candidates")
        if not new_audit:
            break
        audit_iter += 1
        candidates = candidates + new_audit
        _save_state(ckpt_dir, candidates, completed, audit_iter)
        _run_p2_then_p3(new_audit, f"Audit {audit_round + 1}")

    oku_list  = [k for k in ku_results if isinstance(k, OKU)]
    cku_list  = [k for k in ku_results if isinstance(k, CKU)]
    ecku_list = [k for k in ku_results if isinstance(k, ECKU)]
    pku_list  = [k for k in ku_results if isinstance(k, PKU)]

    return ExtractionResult(
        paper_filename=paper.filename,
        p1_scope="incremental",
        p2_strategy=p2_strategy_name,
        oku_list=oku_list,
        cku_list=cku_list,
        ecku_list=ecku_list,
        pku_list=pku_list,
        candidate_count=initial_count,
        audit_iterations=audit_iter,
    )


# ── P#1 with suppression (mixed sections) ────────────────────────────────────

def run_p1_sections_incremental(
    paper: Paper,
    ckpt_dir: Path | None,
    mixed_suppression: dict[str, list[str]],
    kb_entries: list,
) -> list[KUCandidate]:
    """
    Like run_p1_sections but for mixed sections passes a suppression list
    of already-known concept labels so the model skips re-proposing them.
    Novel sections (not in mixed_suppression) run with no suppression.
    """
    from src.models import KUType

    t_oku = _load_prompt("P1a_oku.md")
    t_cku_pku = _load_prompt("P1b_cku_ecku.md")
    valid = [s for s in paper.sections if len(s.text.strip()) >= 100]
    print(f"  [P#1] {_ts()} Incremental discovery — {len(valid)} sections "
          f"({len(mixed_suppression)} mixed with suppression)")

    all_candidates: list[KUCandidate] = []
    seen: set[str] = set()

    for i, section in enumerate(valid, 1):
        suppression = mixed_suppression.get(section.title, [])
        suppress_block = ""
        if suppression:
            labels = "\n".join(f"  - {l}" for l in suppression[:20])
            suppress_block = (
                f"\n\nALREADY IN KB — do NOT re-propose these concepts:\n{labels}\n"
                f"Focus only on concepts NOT in this list."
            )

        print(f"    [{i}/{len(valid)}] {section.title[:50]} "
              f"({'suppressing ' + str(len(suppression)) + ' known' if suppression else 'novel'}) ... ",
              end="", flush=True)
        new = 0

        for t, pass_name in [(t_oku, "OKU"), (t_cku_pku, "CKU+ECKU")]:
            prompt = (
                f"{_p1_body(t)}{suppress_block}\n\n"
                f"Section: {section.title}\n\n<PAPER_TEXT>\n{section.text}\n</PAPER_TEXT>"
            )
            raw = ollama_client.call(prompt=prompt, system=_p1_system(t))
            for c in parser.parse_p1(raw, paper.filename):
                c.section_page_start = section.page_start
                c.section_page_end = section.page_end
                if c.label.lower() not in seen:
                    seen.add(c.label.lower())
                    all_candidates.append(c)
                    new += 1

        print(f"{new} new (total: {len(all_candidates)})")
        if ckpt_dir is not None:
            _save_state(ckpt_dir, all_candidates, set(), 0)

    return all_candidates
