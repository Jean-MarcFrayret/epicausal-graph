# C8 — Epistemic Edges: Folding PKUs into the CKU Layer

## Status
Design only (2026-06-16). Not yet implemented.

---

## Motivation: PKUs are graph orphans

In C6/C6b/C7, PKUs are a floating layer. They are extracted separately from the
OKU/CKU graph, embedded independently, and assigned to Leiden clusters by cosine
similarity after the fact. They never participate in the graph structure.

Consequence: community reports generated from the OKU/CKU graph do not naturally
encode epistemic register. HOW-SURE queries retrieve PKUs correctly (weight 0.9
in C7), but the generator receives confidence metadata without structural context
— it does not know *which concepts* the confidence claims belong to, or how they
connect to the causal chains it also retrieved.

Result: HOW-SURE scores have plateaued at 2.00 across C6b and C7, despite
progressively more sophisticated retrieval.

---

## The C8 Hypothesis

Epistemic claims are not a different *type* of knowledge — they are a different
*relation type* between concepts. "The literature suggests with moderate confidence
that forgetting improves memory efficiency" is structurally:

```
cause:    evidence from the literature
relation: SUPPORTS_WITH_MODERATE_CONFIDENCE
effect:   forgetting improves memory efficiency
```

This is a CKU with an epistemic relation type, not a standalone propositional claim.

If we reformulate PKUs as typed CKU edges, they become first-class graph citizens:
- They participate in Leiden clustering
- Community reports naturally include epistemic qualifications ("studies suggest...",
  "evidence is mixed on...")
- HOW-SURE queries retrieve the same community reports as WHY queries, but the
  reports now carry the epistemic register built in

---

## Proposed Epistemic Relation Types

Extend the CKU `relation_type` field with epistemic variants:

| Relation type | Meaning | Strength |
|---------------|---------|---------|
| `ESTABLISHES` | Strong consensus, multiple independent studies | High |
| `SUPPORTS` | Positive evidence, not yet consensus | Moderate-high |
| `SUGGESTS` | Preliminary or indirect evidence | Moderate |
| `SPECULATES` | Theoretical claim, no direct empirical support | Low |
| `CONTESTS` | Evidence contradicts a prior claim | Varies |
| `REFUTES` | Strong counter-evidence to a prior claim | High (negative) |

These complement the existing causal relation types (CAUSES, ENABLES, INHIBITS,
REQUIRES, etc.) without replacing them. A CKU can be both causal AND epistemic:
"context window saturation CAUSES performance degradation [ESTABLISHES]" encodes
both the mechanism and the confidence in one edge.

---

## Schema Change

**Decision (2026-06-16):** PKUs are replaced by a proper subtype `ECKU` (Epistemic Causal
Knowledge Unit), not by a boolean flag on CKU. A subtype is cleaner for retrieval — pool
routing can filter by `ku_type` without reading an extra field.

**Decision (2026-06-16):** An ECKU carries two separate fields: `relation_type` (the causal
structure) and `epistemic_relation` (confidence in that claim). These are distinct questions.
"Context saturation CAUSES performance degradation" is the claim; "SUGGESTS" is how sure we
are. A single epistemic relation type replacing the causal type would lose that distinction.

Current PKU structure (deprecated):
```yaml
ku_type: PKU
claim: "forgetting improves memory efficiency"
subject: "selective forgetting"
claim_type: CAUSAL_CLAIM
confidence_level: MODERATE
confidence_basis: "supported by multiple agent memory benchmarks"
```

ECKU replacement:
```yaml
ku_type: ECKU
cause: "selective forgetting"
relation_type: CAUSES            # the causal structure (CAUSES / ENABLES / INHIBITS / etc.)
effect: "improved memory efficiency"
epistemic_relation: SUGGESTS     # confidence in the claim (see relation type table above)
mechanism: "supported by multiple agent memory benchmarks"
conditions: null
```

`relation_type` answers "what is the causal structure?".
`epistemic_relation` answers "how confident are we in that structure?".
At retrieval time: HOW-SURE queries upweight on `epistemic_relation`; WHY queries upweight
on `relation_type`. Both fields live in the same graph edge.

**Report generation note:** the community report prompt must read both fields together to
produce calibrated language — "context saturation **may cause** performance degradation
*(evidence: preliminary)*" rather than assertive language driven by `relation_type: CAUSES`
alone. Flag this when writing the C8 report generation prompt.

---

## Impact on Pipeline

### P#1b prompt change
The current P1b prompt extracts CKU (causal) and PKU (propositional) as separate
types. Under C8, P1b would extract:
- Physical causal CKUs (unchanged): CAUSES, ENABLES, INHIBITS, REQUIRES
- Epistemic CKUs (new): ESTABLISHES, SUPPORTS, SUGGESTS, SPECULATES, CONTESTS, REFUTES

The field `cause` becomes "the subject or evidence source", `effect` becomes "the claim",
and `mechanism` becomes "the confidence basis".

### Graph construction change
`build_graph()` in `benchmark_c7.py` (or its C8 successor) adds epistemic edges
alongside causal edges. No structural change needed — just more edge types.

### Leiden clustering change
Epistemic edges connect concepts that share an evidential relationship. This will
likely produce tighter, more semantically coherent clusters for HOW-SURE topics
(e.g. all claims about memory efficiency cluster together with their evidence basis).

### Community report change
The `_generate_report()` prompt gains an epistemic block alongside the causal block:
```
EPISTEMIC EDGES:
- selective forgetting → [SUPPORTS] → improved memory efficiency
  (basis: multiple agent memory benchmarks, confidence: MODERATE)
```
Gemma will naturally write "studies suggest that forgetting improves efficiency..."
from this input — the right register for HOW-SURE queries, without any special-casing.

### Retrieval change
The weight table for EPISTEMIC queries:
- CKU pool weight increases (epistemic edges are now in the CKU pool)
- PKU pool disappears (absorbed into CKU)
- Reports pool benefits because epistemic content is now in the graph

---

## Migration Path

1. **Update kb-schema**: add epistemic relation types to CKU schema definition
   in `Shared/kb-schema/`
2. **Update P1b prompt**: extract epistemic CKUs instead of PKUs
3. **Re-extract all 7 papers**: full pipeline rerun (~6 hrs/paper)
4. **Update build_index()**: include epistemic CKUs, remove PKU pool
5. **Update weight table**: EPISTEMIC queries upweight CKU pool
6. **Benchmark C8**: compare HOW-SURE scores against C7 baseline (2.00)

---

## Expected Outcome

- HOW-SURE: improvement from 2.00 toward 2.50+ (epistemic register now in reports)
- WHAT/WHY: neutral or slight improvement (graph is richer)
- Risk: if epistemic edges fragment clusters that were previously coherent, WHAT
  scores could drop — monitor this

---

## Open Questions

1. ~~Should `epistemic_status` be a boolean flag or a proper subtype?~~
   **Resolved (2026-06-16):** proper subtype `ECKU`. Cleaner for pool routing at retrieval time.

2. ~~How to handle claims that are both causal AND epistemic?~~
   **Resolved (2026-06-16):** dual-field schema — `relation_type` for the causal structure,
   `epistemic_relation` for confidence. Both are always present on an ECKU.

3. What happens to the existing PKU confidence vocabulary (ESTABLISHED_FACT /
   STRONG_EVIDENCE / MODERATE_EVIDENCE / PRELIMINARY / SPECULATIVE)?
   Map directly to epistemic relation types: ESTABLISHED_FACT → ESTABLISHES,
   STRONG_EVIDENCE → SUPPORTS, MODERATE_EVIDENCE → SUGGESTS,
   PRELIMINARY → SPECULATES.

4. Should the old PKU extraction be kept in parallel for a transition period?
   Probably yes: run P1b in both modes, compare extraction quality on one paper
   before committing to full re-extraction.

---

## Future Work

### Anchor node pass ("dreaming")

Post-extraction consolidation pass that links the OKU and CKU/ECKU layers. Scans all
`cause` and `effect` fields across CKU/ECKU, matches them against OKU labels by embedding
similarity, and writes cross-layer pointers onto the OKU (`causal_roles` list). This pass
is deliberately post-extraction and offline:

- Does not block incremental extraction — new papers add ECKUs first, dreaming wires links later
- Can be re-run as the KB grows without touching existing KU files
- Is load-bearing for the reasoner (see below) — multi-hop OKU→CKU→OKU traversal requires
  these links to exist

Analogy: human memory consolidation during sleep — the KB self-organizes after the fact,
not during learning.

**Implemented (2026-06-19) — `run_anchor_pass.py`.** Anchors CKU/ECKU `cause`/`effect`
to OKUs by embedding similarity, 3-zone (strong ≥0.80 → `{cause,effect}_oku_id`;
candidate 0.60–0.80 → `possible_{cause,effect}_oku_id`; none → null). First run over the
7-paper C8 KB: 792 edges anchored against 2096 OKU label/alias embeddings.
Result: cause strong 65% / candidate 34% / none 1%; effect strong 45% / candidate 50% /
none 5%. The pass does NOT create OKUs — unmatched endpoints are left null.

#### Coverage gap surfaced: causally-referenced-but-undefined concepts

47 cause/effect phrases matched no OKU (cosine <0.60) — concepts the literature uses in
causal claims but no paper defined as a standalone OKU. These are OKU candidates a future
dreaming pass could promote (do NOT auto-create — many are phrase-level, not concepts).
Full list as of the 2026-06-19 anchor run:

Unanchored CAUSES (11): distilling gold trajectories into abstract procedures; false
conclusion that approach A always fails; implicit understanding of human psychology; loss
of command history; making the window bigger; monolithic design; multi-key NIAH tasks; need
to expunge sensitive, harmful, or private content; probation period; quality gates;
truncating histories.

Unanchored EFFECTS (36): accurate assessment of gains; assessment of gains; brittleness of
strictly typed graphs; catastrophic loss; coherent responses; determination of whether
gains are "free"; diagnostic signal; discovery of frequent subsequences; duplicated effort;
efficient top-down navigation; enhanced multi-asset portfolio management; failure on edge
cases; high-quality responses; important details; interference; introduction of untracked
risk; limited damage; lossless exchange; low-frequency, high-importance details; manual
identification of research topics; opaqueness; principled balance; principled design;
redundant work; retirement of stale entries; signal clarity; signal-to-noise ratio; silent
corruption; specific details smoothing; successful organization of Valentine's party; unique
items; verifiable evidence selection.

Many of these are genuinely phrase-level (not concepts) — e.g. "successful organization of
Valentine's party" is an example, not an ontology concept. A dreaming-pass promotion step
would need a quality filter, not blanket promotion.

### Relaxed Ontology Reasoner (separate project)

The ECKU layer makes C8 the right extraction substrate for the Relaxed Ontology Reasoner
design that crystallized in DISCOVERIES.md (2026-06-14/15). The reasoner traverses the KB
across KU types — OKUs to identify concepts, CKUs for physical causal chains, ECKUs for
epistemic chains — and synthesizes answers with explicit epistemic grounding.

**Medical papers as target domain (next corpus after AI memory):**
Clinical epistemology maps directly onto the ECKU vocabulary:
- `ESTABLISHES` ↔ RCT-level evidence
- `SUPPORTS` ↔ observational study evidence
- `SUGGESTS` ↔ case series / expert inference
- `CONTESTS` / `REFUTES` ↔ contradicted findings, retracted claims

Medicine is full of genuine `CONTESTS` and `REFUTES` edges — contested literature — which
will exercise parts of the graph that the AI memory corpus never reaches. Multi-hop epistemic
reasoning ("beta-blockers ENABLES heart rate reduction [ESTABLISHES] → SUGGESTS reduced
mortality in CHF [MODERATE]") is exactly the use case the reasoner is designed for.

The Relaxed Ontology Reasoner should be created as a dedicated project when C8 benchmarks
confirm that ECKU extraction quality is sufficient to support multi-hop reasoning.
