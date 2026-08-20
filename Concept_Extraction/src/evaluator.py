"""
Evaluate extraction results against the gold standard.
Metrics: recall, completeness, flagged rate.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.models import OKU, CKU, PKU
from src.pipeline import ExtractionResult


@dataclass
class GoldKU:
    id: str
    ku_type: str
    label: str
    distribution: str  # concentrated | distributed
    expected_fields: list[str]


@dataclass
class EvalResult:
    p1_scope: str
    p2_strategy: str
    total_gold: int
    found: int
    recall: float
    mean_completeness: float
    flagged_rate: float
    # Per-gold-KU match details
    matches: list[dict]


def load_gold_standard(path: str) -> list[GoldKU]:
    with open(path) as f:
        docs = list(yaml.safe_load_all(f))
    # Merge all documents into one dict
    data: dict = {}
    for doc in docs:
        if doc:
            data.update(doc)

    gold = []
    for section, type_label in [("OKUs", "OKU"), ("CKUs", "CKU"), ("PKUs", "PKU")]:
        for item in data.get(section, []):
            # Determine which fields we expect to be filled for completeness scoring
            if type_label == "OKU":
                expected = ["label", "definition"]
                if item.get("expected_parent"):
                    expected.append("parent_concept")
                if item.get("expected_parts"):
                    expected.append("parts")
            elif type_label == "CKU":
                expected = ["cause", "relation_type", "effect", "direction_confidence"]
                if item.get("expected_mechanism"):
                    expected.append("mechanism")
            else:
                expected = ["claim", "subject", "claim_type", "confidence_level", "confidence_basis"]

            if type_label == "PKU":
                label = item.get("claim", item.get("label", ""))
            elif type_label == "CKU":
                label = item.get("cause", item.get("label", ""))
            else:
                label = item.get("label", "")
            gold.append(GoldKU(
                id=item["id"],
                ku_type=type_label,
                label=label,
                distribution=item.get("distribution", "concentrated"),
                expected_fields=expected,
            ))
    return gold


def _label_match(gold_label: str, extracted_label: str) -> bool:
    """Loose label matching: both labels share significant words."""
    gold_words = set(gold_label.lower().split()) - {"a", "an", "the", "of", "in", "and", "or"}
    ext_words = set(extracted_label.lower().split()) - {"a", "an", "the", "of", "in", "and", "or"}
    if not gold_words:
        return False
    overlap = gold_words & ext_words
    return len(overlap) / len(gold_words) >= 0.5


def _completeness(ku: OKU | CKU | PKU, expected_fields: list[str]) -> float:
    filled = 0
    for field in expected_fields:
        val = getattr(ku, field, None)
        if val is not None and val != "" and val != [] and val != {}:
            filled += 1
    return filled / len(expected_fields) if expected_fields else 1.0


def evaluate(result: ExtractionResult, gold_standard_path: str) -> EvalResult:
    gold_kus = load_gold_standard(gold_standard_path)
    all_extracted = result.oku_list + result.cku_list + result.pku_list

    matches = []
    completeness_scores = []

    for gold in gold_kus:
        # Find best match among extracted KUs of same type
        type_filtered = [
            k for k in all_extracted
            if k.ku_type.value == gold.ku_type
        ]
        matched_ku = None
        for ku in type_filtered:
            if hasattr(ku, "cause"):
                label = f"{ku.cause} → {ku.effect}"
            elif hasattr(ku, "claim"):
                label = ku.claim
            else:
                label = getattr(ku, "label", "")
            if _label_match(gold.label, label):
                matched_ku = ku
                break

        if matched_ku is not None:
            comp = _completeness(matched_ku, gold.expected_fields)
            completeness_scores.append(comp)
            matches.append({
                "gold_id": gold.id,
                "gold_label": gold.label,
                "distribution": gold.distribution,
                "found": True,
                "completeness": round(comp, 3),
                "flagged": matched_ku.validation_status.value == "FLAGGED",
            })
        else:
            matches.append({
                "gold_id": gold.id,
                "gold_label": gold.label,
                "distribution": gold.distribution,
                "found": False,
                "completeness": 0.0,
                "flagged": False,
            })

    found = sum(1 for m in matches if m["found"])
    total = len(gold_kus)
    recall = found / total if total else 0.0
    mean_comp = sum(completeness_scores) / len(completeness_scores) if completeness_scores else 0.0

    flagged_count = sum(1 for k in all_extracted if k.validation_status.value == "FLAGGED")
    flagged_rate = flagged_count / len(all_extracted) if all_extracted else 0.0

    return EvalResult(
        p1_scope=result.p1_scope,
        p2_strategy=result.p2_strategy,
        total_gold=total,
        found=found,
        recall=round(recall, 3),
        mean_completeness=round(mean_comp, 3),
        flagged_rate=round(flagged_rate, 3),
        matches=matches,
    )


def print_report(eval_result: EvalResult) -> None:
    print(f"\n{'='*60}")
    print(f"Config: P1={eval_result.p1_scope}  P2={eval_result.p2_strategy}")
    print(f"{'='*60}")
    print(f"Recall:           {eval_result.found}/{eval_result.total_gold}  ({eval_result.recall:.1%})")
    print(f"Mean completeness:{eval_result.mean_completeness:.1%}  (found KUs only)")
    print(f"Flagged rate:     {eval_result.flagged_rate:.1%}")
    print()
    print(f"{'Gold ID':<20} {'Label':<35} {'Dist':<14} {'Found':<6} {'Comp'}")
    print("-" * 85)
    for m in eval_result.matches:
        found_str = "YES" if m["found"] else "---"
        comp_str = f"{m['completeness']:.0%}" if m["found"] else ""
        flag_str = " [F]" if m.get("flagged") else ""
        print(f"{m['gold_id']:<20} {m['gold_label'][:34]:<35} {m['distribution']:<14} {found_str:<6} {comp_str}{flag_str}")
