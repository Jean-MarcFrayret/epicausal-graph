"""
AI-assisted reconciliation pass (DD-032).

Calls Claude (Anthropic API) to annotate ALL three passes:

  Pass 0 — Exact-label groups (dedup queue):
    Multiple instances of the same label → synthesize canonical definition,
    recommend best base instance, confirm same concept.

  Pass 1 — Similarity pairs (dedup queue, different labels):
    Two concepts with different labels but high embedding similarity →
    Claude says keep_a / keep_b / keep_both + reasoning.

  Pass 2 — Anchor candidates (anchor queue):
    Cross-layer concept pairs → Claude says merge / link / separate
    + reasoning + proposed canonical label for merges.

Results are stored as `ai_proposal` blocks in the queue YAML files.
Nothing in the knowledge base is modified — proposals are advisory only.

Usage:
  python run.py --reconcile-ai               # annotate all passes
  python run.py --reconcile-ai --ai-model claude-opus-4-5

Environment:
  ANTHROPIC_API_KEY must be set (or passed via --api-key flag).
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path

import yaml

AI_MODEL_DEFAULT = "claude-opus-4-5"
DEDUP_QUEUE_FILENAME  = "dedup_review_queue.yaml"
ANCHOR_QUEUE_FILENAME = "anchor_review_queue.yaml"
CROSS_QUEUE_GLOB      = "cross_dedup_review_queue_*.yaml"


# ── Prompts ────────────────────────────────────────────────────────────────

def _prompt_group(label: str, instances: list[dict]) -> str:
    """Pass 0: N instances of the same label."""
    entries = ""
    for i, u in enumerate(instances, 1):
        entries += f"\n[{i}] ID: {u['id']} | Source: {u.get('source','?')}\n"
        entries += f"    Definition: {u.get('definition','NULL')}\n"
        if u.get("aliases"):
            entries += f"    Aliases: {', '.join(u['aliases'])}\n"
        if u.get("properties"):
            entries += f"    Properties: {u['properties']}\n"
        if u.get("child_concepts"):
            entries += f"    Child concepts: {', '.join(u['child_concepts'])}\n"
        if u.get("parts"):
            entries += f"    Parts: {', '.join(u['parts'])}\n"

    return f"""You are a scientific knowledge curator reviewing extractions from papers about AI agent memory systems.

The following {len(instances)} entries were extracted under the label "{label}" from different sections of the same paper. They may be redundant extractions of the same concept, or subtly different aspects of it.
{entries}
Tasks:
1. Are all entries describing the SAME concept? Answer: yes / partially / no
2. If yes or partially: write a canonical definition (2-4 sentences) synthesizing the best elements. Do not invent information.
3. Suggest a canonical label (keep existing unless a clearer name is evident).
4. Identify the best base instance ID (richest, most precise).
5. If partially or no: explain briefly what differs.

Respond in EXACTLY this format:

SAME_CONCEPT: yes|no|partially
CANONICAL_LABEL: <label>
CANONICAL_DEFINITION: <definition>
BEST_BASE: <OKU-ID>
REASONING: <1-3 sentences>"""


def _prompt_pair(concept_a: dict, concept_b: dict, pass_type: str) -> str:
    """Pass 1 (dedup) or Pass 2 (anchor): two different-label concepts."""
    if pass_type == "dedup":
        task = (
            "These two concepts have different labels but are semantically similar. "
            "Decide whether they are truly the same concept (keep one, discard the other) "
            "or genuinely distinct concepts that should both be kept."
        )
        decisions = "keep_a (discard B) | keep_b (discard A) | keep_both (they are distinct)"
        decision_key = "DECISION: keep_a|keep_b|keep_both"
    else:  # anchor
        task = (
            "These two concepts come from different knowledge layers (OKU/CKU/PKU). "
            "Decide whether they refer to the same real-world concept and should be "
            "linked by an Anchor Node."
        )
        decisions = "merge (same concept → create anchor node, provide canonical label) | link (related but distinct → create anchor) | separate (false positive → no anchor)"
        decision_key = "DECISION: merge|link|separate"

    def _fmt(c: dict) -> str:
        lines = f"  Label   : {c.get('label','?')}\n"
        lines += f"  Layer   : {c.get('layer','?')} | Role: {c.get('role','?')} | Paper: {c.get('paper','?')}\n"
        lines += f"  Context : {c.get('sentence','—')[:300]}\n"
        return lines

    canon_line = ""
    if pass_type == "anchor":
        canon_line = "\nCANONICAL_LABEL: <label if merge, else NULL>"

    return f"""You are a scientific knowledge curator reviewing extractions from papers about AI agent memory systems.

{task}

Concept A:
{_fmt(concept_a)}
Concept B:
{_fmt(concept_b)}

Options: {decisions}

Respond in EXACTLY this format:

{decision_key}{canon_line}
REASONING: <1-3 sentences explaining your decision>"""


# ── Parser ─────────────────────────────────────────────────────────────────

def _parse(text: str) -> dict:
    def _field(key: str) -> str | None:
        m = re.search(rf"^{key}:\s*(.+?)(?=\n[A-Z_]+:|$)", text,
                      re.MULTILINE | re.DOTALL)
        return m.group(1).strip() if m else None

    return {
        "same_concept":         _field("SAME_CONCEPT"),
        "decision":             _field("DECISION"),
        "canonical_label":      _field("CANONICAL_LABEL"),
        "canonical_definition": _field("CANONICAL_DEFINITION"),
        "best_base":            _field("BEST_BASE"),
        "reasoning":            _field("REASONING"),
    }


# ── API call ────────────────────────────────────────────────────────────────

def _call_claude(prompt: str, model: str, api_key: str) -> tuple[str, dict]:
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = msg.content[0].text.strip()
    usage = {"input": msg.usage.input_tokens, "output": msg.usage.output_tokens}
    return raw, usage


# ── Cross-paper prompt ─────────────────────────────────────────────────────

def _prompt_cross_pair(oku_a: dict, oku_b: dict) -> str:
    """Cross-paper: two OKUs from different papers with same or similar label."""
    def _fmt(o: dict) -> str:
        lines  = f"  Label      : {o.get('label','?')}\n"
        lines += f"  Paper/Run  : {o.get('paper','?')} ({o.get('run','?')})\n"
        lines += f"  Definition : {(o.get('definition') or 'NULL')[:400]}\n"
        return lines

    return f"""You are a scientific knowledge curator reconciling OKU concepts extracted from different papers about AI agent memory systems.

Two OKUs from different papers were flagged as potentially referring to the same concept.

OKU A:
{_fmt(oku_a)}
OKU B:
{_fmt(oku_b)}

Decide whether they represent the same real-world concept or are genuinely distinct.

Options:
  merge     — same concept; provide a canonical label
  keep_both — distinct concepts that should remain separate

Respond in EXACTLY this format:

DECISION: merge|keep_both
CANONICAL_LABEL: <canonical label if merge, else NULL>
REASONING: <1-3 sentences>"""


# ── Main pass ───────────────────────────────────────────────────────────────

def run_ai_reconciliation(
    kb_active_path: Path,
    model: str = AI_MODEL_DEFAULT,
    api_key: str | None = None,
) -> dict:
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "Anthropic API key not found. "
            "Set ANTHROPIC_API_KEY environment variable or use --api-key."
        )

    total_input = total_output = 0
    stats = {"pass0": 0, "pass1": 0, "pass2": 0, "skipped": 0}

    # ── Load OKU store ─────────────────────────────────────────────────────
    oku_store: dict[str, dict] = {}
    oku_dir = kb_active_path / "OKU"
    if oku_dir.exists():
        for f in oku_dir.glob("OKU-*.yaml"):
            with open(f, encoding="utf-8") as fh:
                u = yaml.safe_load(fh)
            if u:
                oku_store[u["id"]] = u

    # ══════════════════════════════════════════════════════════════════════
    # DEDUP QUEUE  (Pass 0 = exact-label groups, Pass 1 = similarity pairs)
    # ══════════════════════════════════════════════════════════════════════
    dedup_path = kb_active_path / DEDUP_QUEUE_FILENAME
    if dedup_path.exists():
        with open(dedup_path, encoding="utf-8") as f:
            dedup_data = yaml.safe_load(f) or {}
        pairs = dedup_data.get("pairs", [])

        # ── Pass 0: group by exact label ──────────────────────────────────
        label_to_idxs: dict[str, list[int]] = defaultdict(list)
        for idx, p in enumerate(pairs):
            la = (p.get("concept_a") or {}).get("label", "").strip().lower()
            lb = (p.get("concept_b") or {}).get("label", "").strip().lower()
            if la == lb:
                label_to_idxs[la].append(idx)

        exact_idxs = {i for idxs in label_to_idxs.values() for i in idxs}

        print(f"\n── Pass 0 — Exact-label groups ({len(label_to_idxs)} groups) ──")
        for label, idxs in sorted(label_to_idxs.items()):
            if pairs[idxs[0]].get("ai_proposal"):
                stats["skipped"] += 1
                continue

            unit_ids, seen = [], set()
            for i in idxs:
                for side in ("concept_a", "concept_b"):
                    uid = pairs[i].get(side, {}).get("unit_id", "")
                    if uid and uid not in seen:
                        seen.add(uid); unit_ids.append(uid)

            instances = [oku_store[uid] for uid in unit_ids if uid in oku_store]
            if not instances:
                continue

            display = pairs[idxs[0]]["concept_a"]["label"]
            print(f"  [{display}] {len(instances)} instances … ", end="", flush=True)
            try:
                raw, usage = _call_claude(_prompt_group(display, instances), model, api_key)
                proposal = _parse(raw)
                proposal["model"] = model
                for i in idxs:
                    pairs[i]["ai_proposal"] = proposal
                total_input += usage["input"]; total_output += usage["output"]
                print(f"{proposal.get('same_concept','?')} — {proposal.get('best_base','?')}  [{usage['input']}+{usage['output']} tok]")
                stats["pass0"] += 1
            except Exception as e:
                print(f"ERROR: {e}")

        # ── Pass 1: similarity pairs (different labels) ────────────────────
        sim_idxs = [i for i in range(len(pairs)) if i not in exact_idxs]
        print(f"\n── Pass 1 — Similarity pairs ({len(sim_idxs)} pairs) ──")
        for i in sim_idxs:
            p = pairs[i]
            if p.get("ai_proposal"):
                stats["skipped"] += 1
                continue
            la = p.get("concept_a", {}).get("label", "?")
            lb = p.get("concept_b", {}).get("label", "?")
            print(f"  [{la}] vs [{lb}] … ", end="", flush=True)
            try:
                raw, usage = _call_claude(
                    _prompt_pair(p["concept_a"], p["concept_b"], "dedup"), model, api_key)
                proposal = _parse(raw)
                proposal["model"] = model
                pairs[i]["ai_proposal"] = proposal
                total_input += usage["input"]; total_output += usage["output"]
                print(f"{proposal.get('decision','?')}  [{usage['input']}+{usage['output']} tok]")
                stats["pass1"] += 1
            except Exception as e:
                print(f"ERROR: {e}")

        dedup_data["pairs"] = pairs
        with open(dedup_path, "w", encoding="utf-8") as f:
            yaml.dump(dedup_data, f, allow_unicode=True,
                      sort_keys=False, default_flow_style=False)
        print(f"  → dedup queue updated")

    # ══════════════════════════════════════════════════════════════════════
    # ANCHOR QUEUE  (Pass 2)
    # ══════════════════════════════════════════════════════════════════════
    anchor_path = kb_active_path / ANCHOR_QUEUE_FILENAME
    if anchor_path.exists():
        with open(anchor_path, encoding="utf-8") as f:
            anchor_data = yaml.safe_load(f) or {}
        anchor_pairs = anchor_data.get("pairs", [])

        print(f"\n── Pass 2 — Anchor candidates ({len(anchor_pairs)} pairs) ──")
        for i, p in enumerate(anchor_pairs):
            if p.get("ai_proposal"):
                stats["skipped"] += 1
                continue
            la = p.get("concept_a", {}).get("label", "?")
            lb = p.get("concept_b", {}).get("label", "?")
            print(f"  [{la}] ↔ [{lb}] … ", end="", flush=True)
            try:
                raw, usage = _call_claude(
                    _prompt_pair(p["concept_a"], p["concept_b"], "anchor"), model, api_key)
                proposal = _parse(raw)
                proposal["model"] = model
                anchor_pairs[i]["ai_proposal"] = proposal
                total_input += usage["input"]; total_output += usage["output"]
                print(f"{proposal.get('decision','?')}  [{usage['input']}+{usage['output']} tok]")
                stats["pass2"] += 1
            except Exception as e:
                print(f"ERROR: {e}")

        anchor_data["pairs"] = anchor_pairs
        with open(anchor_path, "w", encoding="utf-8") as f:
            yaml.dump(anchor_data, f, allow_unicode=True,
                      sort_keys=False, default_flow_style=False)
        print(f"  → anchor queue updated")

    # ── Summary ────────────────────────────────────────────────────────────
    cost = (total_input * 15 + total_output * 75) / 1_000_000
    stats.update({
        "total_input_tokens":  total_input,
        "total_output_tokens": total_output,
        "estimated_cost_usd":  round(cost, 4),
    })
    return stats


# ── Cross-paper AI reconciliation ──────────────────────────────────────────

def run_cross_ai_reconciliation(
    kb_path: Path,
    threshold: float = 0.85,
    model: str = AI_MODEL_DEFAULT,
    api_key: str | None = None,
) -> dict:
    """Annotate cross_dedup_review_queue_{threshold}.yaml with Claude proposals."""
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "Anthropic API key not found. "
            "Set ANTHROPIC_API_KEY environment variable or use --api-key."
        )

    queue_path = kb_path / f"cross_dedup_review_queue_{threshold}.yaml"
    if not queue_path.exists():
        print(f"  No cross-paper queue found at {queue_path}")
        return {}

    with open(queue_path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    pairs = data.get("pairs", [])

    total_input = total_output = 0
    processed = skipped = errors = 0

    print(f"\n── Cross-paper AI pass — {len(pairs)} pairs (threshold={threshold}) ──")
    for i, p in enumerate(pairs):
        if p.get("ai_proposal"):
            skipped += 1
            continue
        oku_a = p.get("oku_a", {})
        oku_b = p.get("oku_b", {})
        la = oku_a.get("label", "?")
        lb = oku_b.get("label", "?")
        zone = p.get("zone", "?")
        print(f"  [{i+1}/{len(pairs)}] [{la}] ({oku_a.get('run','?')}) ↔ [{lb}] ({oku_b.get('run','?')}) [{zone}] … ",
              end="", flush=True)
        try:
            raw, usage = _call_claude(_prompt_cross_pair(oku_a, oku_b), model, api_key)
            proposal = _parse(raw)
            proposal["model"] = model
            pairs[i]["ai_proposal"] = proposal
            total_input  += usage["input"]
            total_output += usage["output"]
            print(f"{proposal.get('decision','?')}  [{usage['input']}+{usage['output']} tok]")
            processed += 1
        except Exception as e:
            print(f"ERROR: {e}")
            errors += 1

    data["pairs"] = pairs
    with open(queue_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, sort_keys=False, default_flow_style=False)
    print(f"  → {queue_path.name} updated")

    cost = (total_input * 15 + total_output * 75) / 1_000_000
    print(f"\n── Summary ──────────────────────────────────────────")
    print(f"  Pairs processed : {processed}")
    print(f"  Pairs skipped   : {skipped} (already had proposal)")
    print(f"  Errors          : {errors}")
    print(f"  Tokens used     : {total_input} in / {total_output} out")
    print(f"  Estimated cost  : ${round(cost, 4)}")
    return {
        "processed": processed, "skipped": skipped, "errors": errors,
        "total_input_tokens": total_input, "total_output_tokens": total_output,
        "estimated_cost_usd": round(cost, 4),
    }
