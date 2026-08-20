# EpiCausal Graph

Reproducibility artifact for:

> J.-M. Frayret, "Epistemic Causal Graphs for Goal-Driven Retrieval from Scientific
> Corpora in Autonomous AI Agents," *IEEE AIDIST 2026*.

A fully local pipeline that extracts typed Knowledge Units from scientific PDFs —
**OKU** (ontology), **CKU** (causal), **ECKU** (epistemic causal, six-level confidence
vocabulary) — into a single typed graph, summarised by greedy set-cover synthesis
units, and queried through a goal-driven typed router. Runs on consumer hardware
(Apple Silicon + Ollama; no cloud inference for the pipeline itself).

This repository is a single-commit snapshot of the code and results behind the
camera-ready paper. It is not the development history.

## Where the paper's claims live

| Paper says | Path |
|---|---|
| pipeline implementation | `Concept_Extraction/src/`, `Concept_Extraction/benchmark_c8.py`, `synthesis_setcover.py`, `build_setcover_reports.py`, `run_anchor_pass.py`, `run_cross_reconcile.py` |
| benchmark suites | `Learning_From_Paper/Benchmark/queries.yaml` (Study 1, 26 queries) · `Concept_Extraction/Benchmark_scm/queries.yaml` (Study 2, 33 queries) |
| prompt templates | `Concept_Extraction/prompts/` (extraction, evidence, synthesis) · `Learning_From_Paper/GraphRAG*/prompts/` (GraphRAG baseline) |
| reference answers | `Learning_From_Paper/Benchmark/reference_answers.yaml` · `Concept_Extraction/Benchmark_scm/reference_answers.yaml` |
| ablation results | `Concept_Extraction/Benchmark/*.yaml` — `scm_results_setcover_A*.yaml` are the ablation runs, `scm_*_rejudge_gpt.yaml` / `scm_rejudge_claude.yaml` the independent judge rescorings |
| token / latency logs | `Concept_Extraction/logs/*.jsonl.gz` — 444,497 per-call records; schema in `logs/README.md` |
| Table 2 (structural quality) | `Concept_Extraction/compute_table2.py` — regenerates cohesion, causal retention, and chance baselines |

## Requirements

Python 3.11+, [Ollama](https://ollama.com), and roughly 64 GB RAM for the 31B
generator. Pull the three models the paper uses:

```bash
ollama pull qwen3:14b && ollama pull gemma4:31b && ollama pull nomic-embed-text
```

Each of the two sibling projects has its own virtual environment (the historical
two-project layout is preserved so all relative paths work):

```bash
cd Concept_Extraction && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

`requirements-lock.txt` holds the exact pinned versions used for the paper;
`Learning_From_Paper/graphrag-env-lock.txt` does the same for the GraphRAG baseline
(graphrag==3.1.0), which needs its own environment because of conflicting pins.

## Corpora

Source PDFs are **not redistributed** — they are copyrighted by their publishers.
Study 1 is seven surveys on AI agent memory; Study 2 is a 21-paper supply chain
management corpus. Both are identified by DOI / arXiv ID in the paper. Place the
PDFs in `Concept_Extraction/Corpus/` (Study 1) and `Concept_Extraction/Corpus/SCM/`
(Study 2) to re-run extraction.

## Reproduce

Extraction is the expensive half — roughly a day per corpus on an M2 Max. The
published result YAMLs let you check the numbers without paying that cost.

```bash
cd Concept_Extraction
./run_c8d_clean.sh          # Study 1: extract → dedup → reconcile → anchor → set-cover → index → benchmark → judge
./run_c8d_clean_SCM.sh      # Study 2, same pipeline
.venv/bin/python compute_table2.py   # Table 2, from a built knowledge base
```

Ablations: `run_A4A5_sweep.sh` (anchor and reconciliation thresholds),
`run_ablations_tersefix.sh` (component ablations), `run_sweep_n33.sh` (33-query
baselines). Judge rescoring (`rejudge_openai.py`, `rejudge_claude.py`) calls
external APIs and expects `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` in the
environment — these are the only steps that leave your machine.

## Determinism, and one honest caveat

Every model call in the reported runs uses `temperature=0`. An earlier round of
experiments unknowingly ran at Ollama's default 0.6, because the temperature
parameter was nested at the wrong level of the request payload; everything reported
in the paper was re-extracted from scratch after that was fixed.

Note what `temperature=0` does and does not buy. A full from-scratch rerun with
identical model digests reproduced the knowledge base's *structure* to within about
10% (569 vs 559 OKU, 431 vs 382 CKU), not unit for unit: greedy decoding is not
bit-reproducible on GPU, and the incremental extraction cascade amplifies small
differences. The claim is a deterministic *configuration*, not identical artifacts.

## Not included

- **The built knowledge bases and graph indexes.** Regenerable from the corpus via
  the scripts above. They embed verbatim evidence passages from copyrighted papers,
  which is why they are not redistributed here.
- **Ablations A3 and A7.** A3 (Leiden vs. set-cover end-to-end, 5 replications) and
  A7 (GraphRAG global-search mode) were scoped but not run for the camera-ready;
  they are the obvious next tests, not results being withheld.
- **Raw stdout logs.** Progress output and library warnings; the `.jsonl.gz`
  counters carry every measurement the paper uses.

## License

MIT — see [LICENSE](LICENSE).
