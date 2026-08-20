#!/usr/bin/env python3
"""A8 ablation prep: rebuild ONLY the OKU pool with OKU_PROPERTIES=1 (property-augmented
embed text + context), swap it into a copy of the main set-cover index, save tagged.
Reuses the existing reports/CKU/ECKU pools — so no 3h synthesis rebuild.

Usage: OKU_PROPERTIES=1 .venv/bin/python build_A8_index.py
"""
import os
os.environ["OKU_PROPERTIES"] = "1"   # MUST precede importing benchmark_c8 (read at import time)
import json
import benchmark_c8 as B
from build_setcover_reports import _pool

assert B._PROPS_ENABLED, "OKU_PROPERTIES not enabled — env not picked up before import"
B.configure_corpus("scm")
B._patch_load_merged()
okus, ckus, eckus, lbl = B.load_all_kus()

print(f"Re-embedding {len(okus)} OKUs WITH properties ...")
okus_pool = _pool(okus, "OKU", B._oku_embed_text, B._oku_context)

src = "Benchmark/scm_setcover_index.json"
dst = "Benchmark/scm_setcover_index_A8props.json"
idx = json.load(open(src))
idx["okus"] = okus_pool                         # swap ONLY the OKU pool
idx.setdefault("counts", {})["oku_props"] = True
json.dump(idx, open(dst, "w"))
print(f"Wrote {dst}: {len(okus_pool)} OKU re-embedded with properties; reports/CKU/ECKU reused.")
# sanity: show one property-bearing context
sample = next((o for o in okus_pool if "properties:" in o["context"]), None)
print("sample OKU context with properties:\n", (sample["context"][:300] if sample else "(none had properties)"))
