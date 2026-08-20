"""
Storage layer: read/write Knowledge Units as YAML files.

Structure:
  KnowledgeBase/
    Active/          ← current working run (OKU/ CKU/ PKU/ ANC/ index.yaml)
    Runs/
      Run_001/       ← archived runs with metadata
      Run_002/
      ...
"""

import yaml
from pathlib import Path
from typing import Optional, Union

from .models import OKU, CKU, PKU, ANC

KB_ROOT   = Path(__file__).parent.parent / "KnowledgeBase"
ACTIVE    = KB_ROOT / "Active"
INDEX_PATH = ACTIVE / "index.yaml"

LAYER_DIR = {
    "OKU": ACTIVE / "OKU",
    "CKU": ACTIVE / "CKU",
    "PKU": ACTIVE / "PKU",
    "ANC": ACTIVE / "ANC",
}

# Keep BASE as alias for reconciler compatibility
BASE = ACTIVE

KU = Union[OKU, CKU, PKU, ANC]


# ── Index helpers ──────────────────────────────────────────────────────────

def _load_index() -> dict:
    if not INDEX_PATH.exists():
        return {"concepts": {}, "counters": {"OKU": 0, "CKU": 0, "PKU": 0, "ANC": 0}}
    with open(INDEX_PATH) as f:
        data = yaml.safe_load(f) or {}
    data.setdefault("concepts", {})
    data.setdefault("counters", {"OKU": 0, "CKU": 0, "PKU": 0, "ANC": 0})
    return data


def _save_index(index: dict) -> None:
    with open(INDEX_PATH, "w") as f:
        yaml.dump(index, f, allow_unicode=True, sort_keys=False)


def next_id(layer: str) -> str:
    """Return the next available ID for a layer and increment the counter."""
    index = _load_index()
    n = index["counters"][layer] + 1
    index["counters"][layer] = n
    _save_index(index)
    return f"{layer}-{n:04d}"


def register_concept(label: str, layer: str, unit_id: str,
                     role: Optional[str] = None) -> None:
    index = _load_index()
    entry = index["concepts"].setdefault(label, {
        "oku": None, "cku": [], "pku": [], "anc": None
    })
    if layer == "OKU":
        entry["oku"] = unit_id
    elif layer == "CKU":
        entry["cku"].append({"id": unit_id, "role": role})
    elif layer == "PKU":
        entry["pku"].append(unit_id)
    elif layer == "ANC":
        entry["anc"] = unit_id
    _save_index(index)


def lookup_concept(label: str) -> Optional[dict]:
    index = _load_index()
    return index["concepts"].get(label)


# ── YAML read / write ──────────────────────────────────────────────────────

def save(unit: KU) -> Path:
    layer = unit.id.split("-")[0]
    path = LAYER_DIR[layer] / f"{unit.id}.yaml"
    with open(path, "w") as f:
        yaml.dump(unit.to_dict(), f, allow_unicode=True,
                  sort_keys=False, default_flow_style=False)
    return path


def load_oku(unit_id: str) -> OKU:
    with open(LAYER_DIR["OKU"] / f"{unit_id}.yaml") as f:
        return OKU.from_dict(yaml.safe_load(f))


def load_cku(unit_id: str) -> CKU:
    with open(LAYER_DIR["CKU"] / f"{unit_id}.yaml") as f:
        return CKU.from_dict(yaml.safe_load(f))


def load_pku(unit_id: str) -> PKU:
    with open(LAYER_DIR["PKU"] / f"{unit_id}.yaml") as f:
        return PKU.from_dict(yaml.safe_load(f))


def load_anc(unit_id: str) -> ANC:
    with open(LAYER_DIR["ANC"] / f"{unit_id}.yaml") as f:
        return ANC.from_dict(yaml.safe_load(f))


def list_layer(layer: str) -> list:
    loaders = {"OKU": load_oku, "CKU": load_cku, "PKU": load_pku, "ANC": load_anc}
    loader = loaders[layer]
    units = []
    for path in sorted(LAYER_DIR[layer].glob(f"{layer}-*.yaml")):
        units.append(loader(path.stem))
    return units


def list_flagged(layer: str) -> list:
    return [u for u in list_layer(layer) if u.validation_status == "FLAGGED"]


# ── Stats snapshot ─────────────────────────────────────────────────────────

def snapshot_stats() -> dict:
    """Return a dict of counts and flag rates for all layers."""
    stats = {}
    for layer in ("OKU", "CKU", "PKU", "ANC"):
        units   = list_layer(layer)
        flagged = [u for u in units
                   if getattr(u, "validation_status", None) == "FLAGGED"]
        stats[layer] = {
            "total":    len(units),
            "flagged":  len(flagged),
            "flag_rate": round(len(flagged) / len(units), 4) if units else 0.0,
        }
    return stats


# ── Archive helpers ────────────────────────────────────────────────────────

def _next_run_dir() -> Path:
    """Return the next available Runs/Run_NNN path that does not yet exist."""
    runs = KB_ROOT / "Runs"
    runs.mkdir(exist_ok=True)
    existing = sorted(runs.glob("Run_*"))
    # Find highest existing number and increment
    if existing:
        last_n = max(int(p.name.split("_")[1]) for p in existing)
    else:
        last_n = 0
    return runs / f"Run_{last_n + 1:03d}"


def archive_active(metadata: dict) -> Path:
    """
    Move the Active folder contents into a new Runs/Run_NNN directory.
    Writes a run_metadata.yaml file. Resets Active for the next run.
    Returns the archive path.
    """
    import shutil

    run_dir = _next_run_dir()
    run_dir.mkdir(parents=True)

    # Copy layer folders
    for layer in ("OKU", "CKU", "PKU", "ANC"):
        src = ACTIVE / layer
        dst = run_dir / layer
        if src.exists():
            shutil.copytree(src, dst)

    # Copy index
    if INDEX_PATH.exists():
        shutil.copy(INDEX_PATH, run_dir / "index.yaml")

    # Write stats snapshot into the archive
    metadata["stats"] = snapshot_stats()
    with open(run_dir / "run_metadata.yaml", "w") as f:
        yaml.dump(metadata, f, allow_unicode=True,
                  sort_keys=False, default_flow_style=False)

    # Reset Active
    _reset_active()

    return run_dir


def _reset_active() -> None:
    """Clear all units from Active and reset the index."""
    import shutil
    for layer in ("OKU", "CKU", "PKU", "ANC"):
        layer_dir = ACTIVE / layer
        if layer_dir.exists():
            shutil.rmtree(layer_dir)
        layer_dir.mkdir()

    _save_index({"concepts": {},
                 "counters": {"OKU": 0, "CKU": 0, "PKU": 0, "ANC": 0}})
