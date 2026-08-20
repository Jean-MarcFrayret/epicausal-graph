"""
Export the full 7-paper KB to a single KG Inspector-compatible folder.

Handles versioned OKUs (incremental pipeline format) by flattening to
the latest version's fields. De-duplicates by ku_id across papers.

Usage:
    python export_full_kb.py

Output: KnowledgeBase/Inspector/full_kb/
Then update KG_Inspector config.yaml to point there.
"""
from __future__ import annotations
import yaml
from pathlib import Path

PROJECT = Path(__file__).parent
KB_ROOT = PROJECT / "KnowledgeBase" / "Papers"
OUT_DIR = PROJECT / "KnowledgeBase" / "Inspector" / "full_kb"

KB_DIRS = [
    ("2602.05665v1",          "sections_embedding"),
    ("Survey_of_Memory_SSRN", "incremental_embedding"),
    ("2505.00675v3",          "incremental_embedding"),
    ("2512.13564v2",          "incremental_embedding"),
    ("2602.19320v2",          "incremental_embedding"),
    ("2603.07670v1",          "incremental_embedding"),
    ("AI_Memory",             "incremental_embedding"),
]


def _source_str(source) -> str:
    if not source:
        return ""
    if isinstance(source, str):
        return source
    paper = source.get("paper", "")
    sections = source.get("sections", [])
    if sections:
        return f"{paper} — {', '.join(str(s) for s in sections[:3])}"
    return paper


def convert_oku(data: dict, paper_id: str) -> dict:
    """Flatten versioned OKU to Inspector format (use latest version's fields)."""
    label = data.get("label", "")
    ku_id = f"{paper_id}/{data.get('ku_id') or label}"

    versions = data.get("versions", [])
    if versions:
        # Merge across versions: latest definition wins, accumulate children/parts
        definition = ""
        parent_concept = None
        child_concepts: list[str] = []
        parts: list[str] = []
        properties: dict = {}
        aliases: list[str] = []
        sources: list[str] = []
        for v in versions:
            if v.get("definition"):
                definition = v["definition"]
            if v.get("parent_concept"):
                parent_concept = v["parent_concept"]
            child_concepts += [c for c in v.get("child_concepts", [])
                                if c not in child_concepts]
            parts += [p for p in v.get("parts", []) if p not in parts]
            aliases += [a for a in v.get("aliases", []) if a not in aliases]
            src = _source_str(v.get("source"))
            if src and src not in sources:
                sources.append(src)
            if v.get("properties"):
                properties.update(v["properties"] if isinstance(v["properties"], dict)
                                  else {})
    else:
        definition    = data.get("definition", "")
        parent_concept = data.get("parent_concept")
        child_concepts = data.get("child_concepts") or []
        parts          = data.get("parts") or []
        properties     = data.get("properties") or {}
        aliases        = data.get("aliases") or []
        sources        = [_source_str(data.get("source"))]

    return {
        "id":               ku_id,
        "label":            label,
        "aliases":          aliases,
        "definition":       definition,
        "parent_concept":   parent_concept,
        "child_concepts":   child_concepts,
        "parts":            parts,
        "properties":       properties,
        "source":           "; ".join(s for s in sources if s),
        "validation_status": data.get("validation_status", "ACCEPTED"),
        "validation_flags":  data.get("validation_flags") or [],
    }


def convert_cku(data: dict, paper_id: str) -> dict:
    raw_id = data.get("ku_id") or f"{data.get('cause','')}→{data.get('effect','')}"
    ku_id = f"{paper_id}/{raw_id}"
    return {
        "id":                   ku_id,
        "cause":                data.get("cause", ""),
        "relation_type":        data.get("relation_type", ""),
        "effect":               data.get("effect", ""),
        "conditions":           data.get("conditions"),
        "direction_confidence": data.get("direction_confidence", ""),
        "mechanism":            data.get("mechanism"),
        "sources":              [_source_str(data.get("source"))],
        "cause_oku_id":         None,
        "effect_oku_id":        None,
        "validation_status":    data.get("validation_status", "ACCEPTED"),
        "validation_flags":     data.get("validation_flags") or [],
    }


def convert_pku(data: dict, paper_id: str) -> dict:
    ku_id = f"{paper_id}/{data.get('ku_id') or data.get('claim', '')[:60]}"
    return {
        "id":                     ku_id,
        "claim":                  data.get("claim", ""),
        "subject":                data.get("subject", ""),
        "claim_type":             data.get("claim_type", ""),
        "magnitude_or_comparison": data.get("magnitude_or_comparison"),
        "conditions":             data.get("conditions") or [],
        "confidence_level":       data.get("confidence_level", ""),
        "confidence_basis":       data.get("confidence_basis", ""),
        "linked_claim_id":        data.get("linked_claim_id"),
        "sources":                [_source_str(data.get("source"))],
        "subject_oku_id":         None,
        "validation_status":      data.get("validation_status", "ACCEPTED"),
        "validation_flags":       data.get("validation_flags") or [],
    }


CONVERTERS = {"OKU": convert_oku, "CKU": convert_cku, "PKU": convert_pku}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ku_type in ("OKU", "CKU", "PKU"):
        (OUT_DIR / ku_type).mkdir(exist_ok=True)

    seen_ids: dict[str, set[str]] = {"OKU": set(), "CKU": set(), "PKU": set()}
    counts = {"OKU": 0, "CKU": 0, "PKU": 0}
    skipped = {"OKU": 0, "CKU": 0, "PKU": 0}

    for paper_id, run_dir in KB_DIRS:
        base = KB_ROOT / paper_id / run_dir
        print(f"\n  {paper_id} / {run_dir}")
        for ku_type, convert_fn in CONVERTERS.items():
            src_folder = base / ku_type
            if not src_folder.exists():
                continue
            dst_folder = OUT_DIR / ku_type
            n = 0
            for f in sorted(src_folder.glob("*.yaml")):
                data = yaml.safe_load(f.read_text()) or {}
                converted = convert_fn(data, paper_id)
                ku_id = converted.get("id", "")
                if not ku_id:
                    continue
                if ku_id in seen_ids[ku_type]:
                    skipped[ku_type] += 1
                    continue
                seen_ids[ku_type].add(ku_id)
                # Use a safe filename
                safe_name = "".join(c if c.isalnum() or c in "-_" else "_"
                                    for c in ku_id)[:80]
                out_path = dst_folder / f"{safe_name}.yaml"
                # Avoid collisions from truncation
                if out_path.exists():
                    out_path = dst_folder / f"{safe_name}_{f.stem}.yaml"
                out_path.write_text(yaml.dump(converted, allow_unicode=True,
                                              sort_keys=False))
                n += 1
                counts[ku_type] += 1
            print(f"    {ku_type}: {n}")

    print(f"\n── Export complete ──────────────────────────────────")
    print(f"  OKU: {counts['OKU']}  CKU: {counts['CKU']}  PKU: {counts['PKU']}")
    print(f"  Skipped (duplicates): OKU={skipped['OKU']} CKU={skipped['CKU']} PKU={skipped['PKU']}")
    print(f"  Output: {OUT_DIR}")
    print(f"\nUpdate KG_Inspector/Inspector/config.yaml:")
    print(f"  kb_path: ../../Concept_Extraction/KnowledgeBase/Inspector/full_kb")


if __name__ == "__main__":
    main()
