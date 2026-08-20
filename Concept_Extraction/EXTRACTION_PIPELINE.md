# The EpiCausal Extraction Pipeline — Pseudocode Overview

*A clear, high-level description of how EpiCausal turns a corpus of scientific PDFs into a
single typed, evidence-grounded knowledge base. Written for oral scientific communication;
faithful to the implementation in `src/` and the corpus driver `run_c8d_clean_SCM.sh`.*

---

## What it produces

**Input:** a corpus of scientific papers (PDF).
**Output:** one merged **knowledge graph** of typed *Knowledge Units* (KUs), each grounded in
the passages it was built from and traceable to a page range.

Three KU types:
- **OKU** — *Ontology*: a concept, with IS-A / HAS-PART links and properties.
- **CKU** — *Causal*: cause → effect, with the mechanism.
- **ECKU** — *Epistemic-Causal*: a causal claim carrying its epistemic status (how the source
  frames it). *(Supersedes the older PKU.)*

The pipeline has two levels: **(A)** extract each paper into KUs, and **(B)** assemble all
papers' KUs into one reconciled graph.

---

## Top level

```
BUILD_KNOWLEDGE_BASE(corpus):
    accumulated_KB ← ∅
    for each paper in corpus (oldest → newest):          # chronological order
        paper_KUs ← EXTRACT_PAPER(paper, context = accumulated_KB)
        paper_KUs ← DEDUP_WITHIN_PAPER(paper_KUs)
        accumulated_KB ← accumulated_KB ∪ paper_KUs       # incremental accumulation

    merged ← RECONCILE_ACROSS_PAPERS(accumulated_KB)      # merge duplicate concepts corpus-wide
    merged ← RESOLVE_ONTOLOGY_PARENTS(merged)             # wire the IS-A / HAS-PART graph
    merged ← ANCHOR_CAUSAL_TO_ONTOLOGY(merged)            # link causal layer to concept layer
    return merged
```

**Why incremental (oldest → newest):** each new paper is extracted *against* the knowledge
already accumulated, so recurring concepts are recognised rather than re-invented — the KB grows
like a reader who remembers earlier papers.

---

## Extracting one paper — the P#1 → P#2 → P#3 core

```
EXTRACT_PAPER(paper, context):

    # ── P#1  DISCOVERY : find candidate KUs, section by section ───────────────
    sections ← SPLIT_INTO_SECTIONS(paper)     # by headings; ≥100 chars; ≤30k-char cap
    candidates ← ∅
    for each section in sections:
        candidates += LLM_extract(section, prompt = "OKU")          # Pass A: concepts
        candidates += LLM_extract(section, prompt = "CKU + ECKU")   # Pass B: causal claims
    candidates ← dedup_by_label(candidates)   # one entry per concept, paper-wide

    # ── P#2  EVIDENCE : ground each candidate in the text ─────────────────────
    for each c in candidates:
        c.passages ← RETRIEVE(c, paper)       # semantic search, embeddings, cosine ≥ 0.55

    # ── P#3  SYNTHESIS : build KUs, most-supported first ──────────────────────
    candidates ← sort candidates by |passages| descending      # priority = evidence count
    KUs ← ∅
    for each c in candidates:
        if |c.passages| < 2:  skip            # not enough support → not synthesised
        ku ← LLM_synthesize(c, c.passages)    # write the typed KU from its evidence only
        ku.source_pages ← c.section_pages     # stamp provenance
        KUs += ku

    # ── AUDIT : second look for anything missed (recall) ──────────────────────
    repeat up to 2 times:
        missed ← LLM_audit(paper, already_found = KUs)   # re-scan whole paper
        missed ← drop_near_duplicates(missed, KUs)       # by embedding similarity
        if missed = ∅:  break
        run P#2 and P#3 on missed; add results to KUs

    return KUs
```

---

## Phase by phase (one line you can say aloud, + why it matters)

- **P#1 — Discovery.** *"We split each paper into sections and make two focused passes per
  section: one for concepts, one for causal claims."*
  Two passes because asking one prompt to find *both* ontology and causality at once dilutes it;
  separating them raises recall on each. Sections (not fixed windows) keep each argument intact.

- **P#2 — Evidence gathering.** *"For every candidate we retrieve the passages that actually
  support it, using semantic embedding search."*
  Uses `nomic-embed-text` and cosine similarity with a **0.55** threshold. This is what makes
  the KB *grounded* rather than hallucinated — nothing is written without supporting text.

- **P#3 — Synthesis.** *"We synthesise the best-supported candidates first, and drop any with
  fewer than two supporting passages."*
  Ordering by evidence count spends effort where support is strongest; the **≥ 2 passages** rule
  is a precision guard. Each KU is written **only from its retrieved evidence**, and stamped with
  its source page range for traceability.

- **Audit.** *"Then we do up to two audit passes to catch KUs the first sweep missed."*
  A bounded recall booster; stops early when nothing new is found.

---

## Assembling the corpus (level B)

- **Dedup within a paper** — remove near-identical KUs a single paper produced across its
  sections (all layers, in place).
- **Reconcile across papers** — merge KUs that denote the *same concept* in different papers into
  one canonical node (embedding match, high threshold ≈ 0.92). This is what turns 21 separate
  paper-KBs into one shared graph.
- **Resolve ontology parents** — turn textual `IS-A` / `HAS-PART` / parts references into real
  edges between OKU nodes, building the concept hierarchy.
- **Anchor causal → ontology** — link each causal claim (CKU/ECKU) to the concepts (OKU) it is
  about, so the causal layer sits *on top of* the ontology layer rather than floating free.

---

## The three sentences for a slide

1. **Discover** candidate concepts and causal claims, section by section, in two focused LLM
   passes per section.
2. **Ground** each candidate by retrieving its supporting passages with semantic search — no
   evidence, no KU.
3. **Synthesise** the best-supported candidates into typed, page-traceable Knowledge Units, then
   **reconcile** them across the whole corpus into one epistemic-causal graph.

---

*Parameters are centralised in code: sectioning in `src/chunker.py` (see `P1_CHUNKING.md`);
retrieval threshold in `src/search.py`; discovery/evidence/synthesis orchestration and the
`min_passages = 2`, `N_AUDIT_MAX = 2` constants in `src/pipeline.py`; corpus assembly in
`run_cross_reconcile.py`, `resolve_oku_parents.py`, `run_anchor_pass.py`.*
