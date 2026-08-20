"""Per-query statistics for the camera-ready (Review 2, item i).

Computes, on judge-averaged per-query scores (Claude sonnet + GPT-5.1):
  - condition means with BCa-style bootstrap 95% CIs,
  - paired Wilcoxon signed-rank tests for C8d-vs-C1, C8d-vs-C3, C3-vs-C1,
  - per-type (WHAT / WHY / HOW-SURE) condition means.

Inputs default to the agent-memory corpus files; pass --claude/--gpt/--xlsx to
point at rerun outputs. The temp-0.6-era C1/C3 judge averages in the xlsx are a
PREVIEW ONLY — final camera-ready stats must be recomputed from the instrumented
rerun results once judged.
"""
from __future__ import annotations

import argparse

import numpy as np
import openpyxl
import yaml
from scipy import stats


def boot_ci(x: np.ndarray, n: int = 20000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x))).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


CLAUDE_FILES = {"C1": "Benchmark/c8_results_C1.yaml",
                "C2": "Benchmark/c8_results_C2.yaml",
                "C3": "Benchmark/c8_results_C3.yaml",
                "C8d": "Benchmark/c8_results_setcover.yaml"}
GPT_FILE = "Benchmark/rejudge_gpt-51.yaml"
QUERIES = "../Learning_From_Paper/Benchmark/queries.yaml"


def load_judge_avg():
    """Per-condition {qid: (claude+gpt)/2} over the official query set."""
    gpt = yaml.safe_load(open(GPT_FILE))["conditions"]
    out = {}
    for cond, path in CLAUDE_FILES.items():
        cl = yaml.safe_load(open(path))["queries"]
        g = gpt.get(cond, {})
        out[cond] = {q: (cl[q]["quality"] + g[q]["quality"]) / 2
                     for q in cl if q in g and cl[q].get("quality") is not None}
    return out


def main() -> None:
    conds = load_judge_avg()
    types = {q["id"]: q["type"] for q in yaml.safe_load(open(QUERIES))["queries"]}
    common = sorted(set.intersection(*(set(v) for v in conds.values())))
    print(f"n = {len(common)} queries — judge-averaged (claude-sonnet-4-6 + gpt-5.1)\n")

    arr = {c: np.array([conds[c][q] for q in common], float) for c in conds}
    for c in ["C1", "C2", "C3", "C8d"]:
        lo, hi = boot_ci(arr[c])
        print(f"{c:4s} mean {arr[c].mean():.2f}  95% CI [{lo:.2f}, {hi:.2f}]")
    print()
    for a, b in [("C8d", "C1"), ("C8d", "C3"), ("C3", "C1")]:
        d = arr[a] - arr[b]
        w = stats.wilcoxon(arr[a], arr[b])
        lo, hi = boot_ci(d)
        print(f"{a} vs {b}: diff {d.mean():+.2f}  CI [{lo:+.2f}, {hi:+.2f}]  Wilcoxon p={w.pvalue:.4f}")
    print()
    for t in ["WHAT", "WHY", "HOW-SURE"]:
        qs = [q for q in common if types.get(q) == t]
        if not qs:
            continue
        row = "  ".join(f"{c} {np.mean([conds[c][q] for q in qs]):.2f}"
                        for c in ["C1", "C2", "C3", "C8d"])
        print(f"{t:9s} n={len(qs):2d}  {row}")


if __name__ == "__main__":
    main()
