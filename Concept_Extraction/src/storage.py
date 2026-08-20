"""YAML read/write for KUs. One file per KU, ID assigned on write."""
from __future__ import annotations
import re
from dataclasses import asdict
from pathlib import Path

import yaml

from src.models import OKU, CKU, PKU, KUType
from src.pipeline import ExtractionResult


def _next_id(directory: Path, prefix: str) -> str:
    existing = list(directory.glob(f"{prefix}-*.yaml"))
    if not existing:
        return f"{prefix}-0001"
    nums = []
    for f in existing:
        m = re.search(r"-(\d+)\.yaml$", f.name)
        if m:
            nums.append(int(m.group(1)))
    return f"{prefix}-{max(nums) + 1:04d}"


def _ku_to_dict(ku: OKU | CKU | PKU) -> dict:
    d = asdict(ku)
    # Convert enums to their string values
    for key, val in d.items():
        if hasattr(val, "value"):
            d[key] = val.value
    # Nested source
    if "source" in d and isinstance(d["source"], dict):
        src = d["source"]
        src["sections"] = src.get("sections", [])
    return d


def save_result(result: ExtractionResult, base_dir: str = "KnowledgeBase") -> dict[str, list[str]]:
    """
    Save all KUs from an extraction result to disk.
    Returns dict mapping ku_type → list of written file paths.
    """
    paper_id = result.paper_filename.replace(".pdf", "").replace(" ", "_")
    run_label = f"{result.p1_scope}_{result.p2_strategy}"

    root = Path(base_dir) / "Papers" / paper_id / run_label
    written: dict[str, list[str]] = {"OKU": [], "CKU": [], "ECKU": [], "PKU": []}

    for ku_type, ku_list in [
        ("OKU", result.oku_list),
        ("CKU", result.cku_list),
        ("ECKU", result.ecku_list),
        ("PKU", result.pku_list),
    ]:
        ku_dir = root / ku_type
        ku_dir.mkdir(parents=True, exist_ok=True)

        for ku in ku_list:
            ku_id = _next_id(ku_dir, ku_type)
            ku.ku_id = ku_id
            path = ku_dir / f"{ku_id}.yaml"
            with open(path, "w") as f:
                yaml.dump(_ku_to_dict(ku), f, allow_unicode=True, sort_keys=False)
            written[ku_type].append(str(path))

    _update_run_metadata(root, result)
    return written


def save_result_into(result: ExtractionResult, run_dir: Path) -> dict[str, list[str]]:
    """
    Append new KUs from an incremental extraction into an existing KB run dir.
    IDs continue from the highest existing number in each type directory.
    Also appends a provenance note to run_metadata.yaml.
    """
    written: dict[str, list[str]] = {"OKU": [], "CKU": [], "ECKU": [], "PKU": []}

    for ku_type, ku_list in [
        ("OKU", result.oku_list),
        ("CKU", result.cku_list),
        ("ECKU", result.ecku_list),
        ("PKU", result.pku_list),
    ]:
        ku_dir = run_dir / ku_type
        ku_dir.mkdir(parents=True, exist_ok=True)

        for ku in ku_list:
            ku_id = _next_id(ku_dir, ku_type)
            ku.ku_id = ku_id
            path = ku_dir / f"{ku_id}.yaml"
            with open(path, "w") as f:
                yaml.dump(_ku_to_dict(ku), f, allow_unicode=True, sort_keys=False)
            written[ku_type].append(str(path))

    # Append provenance to run_metadata
    meta_path = run_dir / "run_metadata.yaml"
    if meta_path.exists():
        meta = yaml.safe_load(meta_path.read_text()) or {}
    else:
        meta = {}
    incremental = meta.get("incremental_papers", [])
    incremental.append({
        "paper": result.paper_filename,
        "new_oku": len(result.oku_list),
        "new_cku": len(result.cku_list),
        "new_ecku": len(result.ecku_list),
        "new_pku": len(result.pku_list),
    })
    meta["incremental_papers"] = incremental
    with open(meta_path, "w") as f:
        yaml.dump(meta, f, sort_keys=False)

    return written


def _update_run_metadata(root: Path, result: ExtractionResult) -> None:
    meta_path = root / "run_metadata.yaml"
    with open(meta_path, "w") as f:
        yaml.dump({
            "paper": result.paper_filename,
            "p1_scope": result.p1_scope,
            "p2_strategy": result.p2_strategy,
            "candidate_count": result.candidate_count,
            "audit_iterations": result.audit_iterations,
            "oku_count": len(result.oku_list),
            "cku_count": len(result.cku_list),
            "ecku_count": len(result.ecku_list),
            "pku_count": len(result.pku_list),
            "flagged_count": sum(
                1 for k in result.oku_list + result.cku_list + result.ecku_list + result.pku_list
                if k.validation_status.value == "FLAGGED"
            ),
        }, f, sort_keys=False)


# ── Versioned OKU enrichment ──────────────────────────────────────────────────

def append_oku_version(oku_file: Path, version_delta: dict) -> int:
    """
    Append a new version entry to an existing versioned OKU file.
    The file must already be in versioned format (has a 'versions' list).
    Returns the new version number.
    """
    d = yaml.safe_load(oku_file.read_text()) or {}
    if "versions" not in d:
        raise ValueError(f"{oku_file} is not in versioned format — run migration first.")

    versions = d["versions"]
    new_version_number = len(versions) + 1
    version_entry = {"version": new_version_number, **version_delta}
    versions.append(version_entry)
    d["versions"] = versions

    oku_file.write_text(yaml.dump(d, allow_unicode=True, sort_keys=False))
    return new_version_number


# ── OKU format migration (run once after first paper) ────────────────────────

def migrate_flat_oku_to_versioned(oku_file: Path) -> bool:
    """
    Convert a flat OKU file to versioned format.
    The original content becomes versions[0] with version=1.
    Safe to call on already-versioned files (no-op).
    Returns True if migration was performed, False if already versioned.
    """
    d = yaml.safe_load(oku_file.read_text()) or {}

    if "versions" in d:
        return False  # already versioned

    # Extract top-level identity fields
    ku_id = d.pop("ku_id", None) or oku_file.stem
    label = d.pop("label", "")

    # Everything else becomes version 1
    v1 = {"version": 1, **d}

    new_d = {
        "ku_id": ku_id,
        "label": label,
        "versions": [v1],
    }

    oku_file.write_text(yaml.dump(new_d, allow_unicode=True, sort_keys=False))
    return True


def migrate_kb_run_to_versioned(kb_run_dir: Path) -> dict[str, int]:
    """
    Migrate all OKU files in a KB run dir to versioned format.
    CKU and PKU files are not versioned (new instances = new files).
    Returns {"migrated": N, "skipped": M}.
    """
    oku_dir = kb_run_dir / "OKU"
    if not oku_dir.exists():
        return {"migrated": 0, "skipped": 0}

    migrated = 0
    skipped = 0
    for f in sorted(oku_dir.glob("*.yaml")):
        if migrate_flat_oku_to_versioned(f):
            migrated += 1
        else:
            skipped += 1

    return {"migrated": migrated, "skipped": skipped}
