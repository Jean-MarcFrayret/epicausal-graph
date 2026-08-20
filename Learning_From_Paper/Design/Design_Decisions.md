# Design Decision Log

Each entry records a decision point: what we chose, what we considered, and why.
Ordered chronologically. Never delete old entries — mark them REVISED if superseded.

---

## DD-001 — Do not use RAG or vector search as the retrieval mechanism

**Date:** 2026-06-04
**Decision:** The system will NOT use Retrieval-Augmented Generation (RAG) or vector
embedding search as its primary retrieval mechanism.

**Why:** RAG retrieves by *semantic similarity* — it finds text that looks like the query.
This is useful for fuzzy search but it does not respect the *type* of knowledge being
sought. A "why" question and a "what" question can share the same keywords but need
completely different answers from completely different knowledge structures.

**Alternatives considered:**
- Standard RAG (rejected: ignores query intent)
- GraphRAG (rejected: still fundamentally retrieval by similarity over a graph,
  not goal-driven typed navigation)

**Consequence:** We need our own query routing logic based on query *type*, not
query *similarity*.

---

## DD-002 — Three-layer knowledge architecture

**Date:** 2026-06-04
**Decision:** Knowledge will be stored in three parallel, typed layers:
1. **Ontology** — structural/definitional knowledge ("what is X?")
2. **Causal Graph** — cause-effect knowledge ("why does X happen?")
3. **Proposition Store** — hedged, scoped, confidence-weighted claims ("how sure are we that X?")

**Why:** Different retrieval goals need different graph topologies.
Mixing them in one structure forces every query to filter irrelevant edge types at
traversal time, and blurs the meaning of edges (is this connection structural or causal?).

**What the corpus says:**
- All six survey papers recognize knowledge graphs as the best substrate for
  relational reasoning, but none separate structural from causal edges.
- Paper 2603.07670v1 explicitly flags "causally grounded retrieval" as an *unsolved*
  open challenge.
- The Proposition layer (hedged claims with confidence and scope) has no direct
  equivalent in any of the six papers — closest is "strategy-based experience memory"
  in 2512.13564v2.

**Alternatives considered:**
- Single typed-edge graph (rejected: efficient to store, but query routing becomes
  complex and the graph topology mixes structural and dynamic knowledge)
- Two layers only, ontology + causal (rejected: scientific papers contain many claims
  that are neither purely structural nor purely causal — they are empirical propositions
  with confidence levels, conditions, and source attribution)

---

## DD-003 — Goal-driven typed query routing

**Date:** 2026-06-04
**Decision:** The retrieval system will classify every incoming query by *type* before
deciding which layer to search. The query type determines the entry point and traversal
strategy.

**Why:** This is the architectural insight that makes the three-layer design efficient.
Without typed routing, having three layers just adds lookup overhead. With typed routing,
each query goes directly to the structure optimized for it.

**Query types identified so far (draft):**
- **WHAT** → enters the Ontology layer
- **WHY / BECAUSE** → enters the Causal Graph layer
- **HOW MUCH / IS IT TRUE THAT** → enters the Proposition Store

**What the corpus says:**
- Paper AI_Memory.pdf introduces "organizational ontologies" as the solution to the
  "Routing Constraint" but calls the design "more art than science."
- No paper in the corpus organizes the memory *structure* around query type as the
  primary architectural driver. This is a novel contribution.

**Open question:** What happens when a query spans types?
(e.g., "What is episodic memory and why does it degrade over long tasks?")
→ Needs cross-layer navigation via anchor nodes. See DD-004.

---

## DD-004 — Anchor node linking layer

**Date:** 2026-06-04
**Decision:** Concepts that appear in more than one layer will be registered as
**anchor nodes** — entries in a linking table that maps a concept identifier to its
presence across layers.

**Why:** A query often starts in one layer and needs to pivot to another mid-reasoning.
For example: a WHY query navigates the Causal Graph, finds a node called "EpisodicMemory",
and then needs a structural definition of it — which lives in the Ontology.
Without anchor nodes, this pivot requires a full-text search across layers.
With anchor nodes, it is a direct lookup.

**Structure (draft):** Each anchor node entry contains:
- A shared concept identifier (a unique name)
- A pointer to the corresponding node in the Ontology (if it exists there)
- A pointer to the corresponding node(s) in the Causal Graph (if it exists there)
- A pointer to the corresponding Proposition(s) about it (if any exist)

**What the corpus says:**
- No paper in the corpus describes this linking layer. The closest is HippoRAG's
  "relational graph index" (paper 2505.00675v3) but that operates within a single
  space, not across heterogeneous layers.
- This is a novel architectural element.

---

## DD-030 — Query design bias mitigated by researcher-novice formulation

**Date:** 2026-06-04
**Decision:** Test queries were formulated by a researcher new to the AI agent
memory domain, based solely on reading the corpus papers without prior
knowledge of the extracted knowledge base structure.

**Why this matters:** Queries designed by KB architects risk circular evaluation.
A novice researcher's questions reflect genuine learning needs, not KB structure.
This is stated explicitly in the paper and acknowledged as a limitation alongside
the mitigation.

---

## DD-029 — MRR added as retrieval quality metric independent of LLM answering

**Date:** 2026-06-04
**Decision:** Mean Reciprocal Rank (MRR) is added as a fourth metric.
For each query, a gold standard set of relevant KUs is defined manually once.
MRR measures how highly the retrieval system ranks the first relevant KU,
independently of the LLM answering step.

**Why:** Precision alone (fraction of retrieved context that is relevant) does
not capture whether important content was retrieved at all. MRR captures
ranking quality and is a standard IR metric that reviewers recognise.

---

## DD-028 — Statistical testing: Wilcoxon signed-rank test, p<0.05, Cohen's d

**Date:** 2026-06-04
**Decision:** Quality score differences between conditions are tested with
Wilcoxon signed-rank test (non-parametric, appropriate for 1-5 ordinal scores).
Significance threshold: p < 0.05. Effect size reported as Cohen's d.
40 queries provides adequate statistical power for medium effect sizes.

---

## DD-027 — Three ablation conditions isolate CKU, PKU, and anchor node contributions

**Date:** 2026-06-04
**Decision:** Three ablations of C4 (Our system) are added:
- A1: OKU + PKU only (no causal layer) — expected to degrade on causal queries
- A2: OKU + CKU only (no proposition layer) — expected to degrade on epistemic queries
- A3: All three layers but no anchor nodes — expected to degrade on mixed queries

**Why:** Without ablations, it is impossible to attribute improvement to a
specific architectural component. Reviewers always ask. These three ablations
are targeted and implementable without major new code.

---

## DD-026 — Benchmark query model is gemma4:31b; response time is a measured metric

**Date:** 2026-06-04
**Decision:** All four benchmark conditions use gemma4:31b (via Ollama) as the
query/reasoning model. Response time (wall-clock seconds) is measured for every
query in every condition.

**Why gemma4:31b:** Separates extraction (qwen3:14b) from reasoning (gemma4:31b),
mirroring real-world agentic deployments. Stronger reasoning makes quality
differences between retrieval conditions more visible.

**Why measure time:** Response time quantifies the computational cost of each
retrieval architecture. The LLM-only condition is expected to be slowest due to
large context; this is a finding worth reporting, not a nuisance variable.

---

## DD-025 — Baseline 0 is full-paper long-context LLM (no retrieval)

**Date:** 2026-06-04
**Decision:** A fourth baseline condition is added: the full text of the paper
is stuffed directly into the context window with no retrieval, indexing, or
extraction. gemma4:31b's 256k token context window accommodates one full paper.

**Why:** The "long context makes RAG unnecessary" argument has become prominent
since 2024. This baseline directly addresses it and quantifies the computational
cost of not having a knowledge architecture. Expected to have highest recall
but lowest precision, and slowest response time.

**Scope:** One paper per query session (not all 6 simultaneously) to keep
context size tractable and conditions comparable.

---

## DD-024 — All benchmark conditions use qwen3:14b for extraction, gemma4:31b for queries

**Date:** 2026-06-04
**Decision:** To eliminate model capability as a confounding variable, all
systems use qwen3:14b for any extraction/indexing LLM calls (including
GraphRAG, configured via Ollama). All systems use gemma4:31b for query
answering. Both models run locally on the same hardware (M2 Max, 64GB).

**Why:** If different models were used across conditions, quality differences
could be attributed to the model rather than the architecture. Using the same
model for all conditions ensures the only variable is the retrieval architecture.

**Citation value:** This methodological choice can be stated explicitly in the
paper: "To eliminate model capability as a confound, all conditions use
identical models and hardware."

---

## DD-023 — GraphRAG configured to use local Ollama instead of OpenAI API

**Date:** 2026-06-04
**Decision:** GraphRAG baseline uses qwen3:14b via Ollama (settings.yaml:
api_type: ollama) rather than the OpenAI API default.

**Why:** Using GPT-4 for GraphRAG extraction while using qwen3:14b for our
system would introduce a model-quality confound. Same model, same hardware,
same conditions — the only variable is the architecture.

**Configuration:** settings.yaml llm section set to api_type: ollama,
model: qwen3:14b, api_base: http://localhost:11434

---

## DD-022 — Benchmark design: four conditions, 20 queries, three query types

**Date:** 2026-06-04
**Decision:** The benchmark evaluates four retrieval conditions on 20 test
queries drawn from the corpus, measuring response time, context size, and
answer quality (GPT-4-as-judge + human validation on 25% sample).

**Four conditions:**
1. LLM only — full paper text in context, no retrieval
2. Naive RAG — nomic-embed-text chunks, top-k similarity retrieval
3. GraphRAG — entity graph via Microsoft GraphRAG CLI, community summarization
4. Our system — typed KU retrieval with goal-driven routing

**20 queries split by type:**
- 7 STRUCTURAL (WHAT) — tests ontology layer advantage
- 7 CAUSAL (WHY) — tests causal graph layer advantage
- 6 EPISTEMIC (HOW SURE) — tests proposition store advantage

**Hypothesis:** Our system wins specifically on Causal and Epistemic queries.
On Structural queries, performance is expected to be comparable across systems.

**Metrics per query per condition:**
1. Response time (wall-clock seconds)
2. Context size (tokens injected)
3. Answer quality (GPT-4-as-judge score 1–5)
4. Retrieval precision (fraction of injected context that is relevant)

---

## DD-021b — DD-021 fix caused precision/recall tradeoff in OKU extraction

**Date:** 2026-06-05
**Finding:** The sharpened child_concepts/parts prompt (DD-021) eliminated
IS-A/HAS-PART overlap entirely (0% in Run_005 vs 5% in Run_004) but caused
OKU count to drop from 267 to 47 — an 82% reduction. CKU and PKU counts
were stable (46 and 30 respectively), confirming the effect is specific to
the OKU prompt change.

**Interpretation:** The clarified prompt made the model more conservative —
it now extracts only well-defined standalone concepts rather than every
mentioned term. This is a classic precision/recall tradeoff in LLM extraction.

**Decision for benchmark:** Run_004 prompt (267 OKUs) is used for the full
corpus extraction and benchmark, as higher recall is more important for
retrieval coverage. Run_005 (47 OKUs, zero overlap) is reported as a
methodological finding demonstrating the tradeoff.

---

## DD-021 — OKU prompt sharpened to enforce child_concepts vs parts distinction

**Date:** 2026-06-04
**Decision:** The OKU extraction prompt explicitly distinguishes child_concepts
(IS-A: sub-types) from parts (HAS-PART: components/metrics) with examples,
and adds a mutual-exclusivity rule: the same item cannot appear in both fields.

**Problem found in Run_004:** When a paper lists items under a concept
(e.g. "System Efficiency includes: Latency, Token Overhead, Storage Efficiency"),
qwen3:14b populates BOTH child_concepts AND parts with the same list.
This produces logically contradictory OKUs where a concept is simultaneously
a sub-type AND a component of its parent.

**Root cause:** The original prompt used neutral phrasing
("narrower sub-types" vs "components") without examples or exclusivity rule.
The model defaulted to populating both when uncertain.

**Fix:** Added explicit examples and the rule: "If an item appears in
CHILD_CONCEPTS it must NOT appear in PARTS, and vice versa."

**Consequence:** Run_005 needed — re-run Survey_of_Memory_SSRN.pdf with
the fixed prompt to verify the improvement. This creates a third comparison
point for the paper's results section (Run_001 → Run_004 → Run_005).

---

## DD-020 — LLM extraction temperature set to 0.0

**Date:** 2026-06-04
**Decision:** All three extraction passes (OKU, CKU, PKU) call qwen3:14b with
temperature explicitly set to 0.0, overriding Ollama's default of 0.8.

**Why:** Extraction is a structured fill-in-the-blank task, not a generative one.
Temperature 0.0 makes output fully deterministic — the same chunk always produces
the same units. This has three concrete benefits:
1. **Reproducibility** — runs can be compared and debugged reliably.
2. **Label consistency** — a concept label will not be paraphrased differently
   across chunks, which would create false duplicates in the reconciliation pass.
3. **Hallucination reduction** — the model picks the single most probable token
   at each step rather than sampling, reducing the risk of invented field values.

**Known tradeoff:** When the model is genuinely uncertain between two valid
interpretations, it always picks the same one, which may not always be the best.
This is acceptable — the validation and human review stages exist to catch errors.
Reproducibility is worth more than occasional creative variation in this context.

**Implementation:** `options={"temperature": 0.0}` in `src/extractor.py`, applied
to all three LLM calls.

---

## DD-019 — Reconciliation split into two separate passes: deduplication then anchoring

**Date:** 2026-06-04
**Decision:** The reconciliation module runs two distinct passes:
1. **Dedup pass** — same-layer, high similarity → probable extraction duplicate
   (same concept extracted twice from different chunks). Human decision: keep_a / keep_b / keep_both.
2. **Anchor pass** — cross-layer, above threshold → legitimate anchor candidate.
   Human decision: merge / link / separate.

Both passes label pairs as same_paper or cross_paper for reviewer context.
Each pass writes its own review queue file (dedup_review_queue.yaml, anchor_review_queue.yaml).

**Why:** The original single-pass conflated two fundamentally different problems.
A same-layer duplicate is an extraction artifact to be cleaned up.
A cross-layer match is a semantic bridge to be preserved as an anchor node.
Treating them the same leads to anchor nodes being created for duplicates,
and duplicates being missed entirely.

**No impact on single-paper runs** — the cross-paper case simply produces no pairs.
Fix was applied before scaling to the full corpus.

---

## DD-018 — Storage format: YAML flat files, one per Knowledge Unit

**Date:** 2026-06-04
**Decision:** Each Knowledge Unit is stored as a single YAML file named by its ID
(e.g., `OKU-0042.yaml`). Files are organized in layer folders under `KnowledgeBase/`:
`OKU/`, `CKU/`, `PKU/`, `ANC/`. A single `index.yaml` maps canonical labels to IDs
for fast concept lookup without scanning all files.

**Why YAML over alternatives:**
- More human-readable than JSON (no quotes on every key, cleaner lists) — important
  for manual review of flagged units
- One file per unit = granular git diffs, easy to inspect and edit individually
- No database engine required — Python reads/writes with PyYAML trivially
- SQLite rejected: requires a tool to inspect, not human-readable
- Markdown with frontmatter rejected: querying fields requires custom parsing

**Consequence:** Graph traversal is implemented by loading the file pointed to by
an ID reference — simple file I/O, no query language needed for version one.

---

## DD-017 — Semantic similarity for reconciliation uses sentence + role tag as embedding input

**Date:** 2026-06-04
**Decision:** When embedding concepts for the reconciliation pass, the input to the
embedding model is not the bare concept label, but the sentence in which the concept
appears (from the Source field) prefixed with a role tag indicating its function in
the Knowledge Unit.

**Role tags:**
- `[CONCEPT]` — concept defined in an OKU
- `[CAUSE]` — concept appearing as Cause in a CKU
- `[EFFECT]` — concept appearing as Effect in a CKU
- `[SUBJECT]` — concept appearing as Subject in a PKU

**Example:**
- `[CAUSE] the agent's context window fills up during long tasks`
- `[SUBJECT] the context window limits the amount of history available`

**Why:** Two concepts can be semantically close but play different roles across layers.
Embedding bare labels loses this distinction. Embedding the sentence alone may merge
concepts that are topically similar but functionally distinct. The role tag preserves
the functional context and prevents false identity resolution.

**Embedding model:** Nomic (or equivalent local model — runs on M2 Max).
Used exclusively in the reconciliation pass. Not used anywhere else in the system.

---

## DD-016 — Reconciliation pass uses semantic similarity to flag candidate anchor nodes

**Date:** 2026-06-04
**Decision:** Anchor nodes are NOT created during extraction. The three layers are
built independently. A dedicated post-processing reconciliation pass compares concepts
across layers using semantic similarity and flags candidates for human review.

**Threshold structure (exact values to be calibrated empirically):**
- similarity > HIGH_THRESHOLD → probable duplicate → human review (merge or separate)
- similarity > MID_THRESHOLD → possible related concept → human review (link or separate)
- similarity < MID_THRESHOLD → treat as distinct → no anchor node created

**Why deferred:** Premature anchoring based on surface label matching creates false
links that are hard to detect and harder to fix. A post-hoc reconciliation pass works
from a complete view of all three layers simultaneously and can be smarter about
ambiguous cases. Inspired by sleep consolidation theory: connections are made after
encoding, not during. *(See DD-015)*

---

## DD-015 — Three layers are built independently; anchor nodes created in post-processing

**Date:** 2026-06-04
**Decision:** During extraction, OKU, CKU, and PKU layers are populated independently
with no cross-layer linking. Anchor nodes are created only during the reconciliation
pass, after all three layers are fully built for a given paper.

**Why:** Concepts extracted early in the process are provisional. Their scope and
identity may shift as more of the paper is processed. Creating anchor nodes
incrementally risks linking units that refer to superficially similar but genuinely
distinct concepts. Independent layers can be validated separately before reconciliation.

**Consequence:** Cross-layer retrieval (pivot via anchor node) is not available
until the reconciliation pass completes. This is acceptable for version one.
The knowledge base is fully operational only after all four extraction stages complete.

---

## DD-014 — Automatic validation checks field completeness, vocabulary, and link integrity

**Date:** 2026-06-04
**Decision:** After each extraction pass, an automatic validation step checks:
1. All required fields are present and non-empty
2. Relation type values (CKU) and Claim type values (PKU) are from the defined vocabulary
3. Any ID references (OKU links, PKU links) resolve to existing units
Units failing any check are flagged for human review. Units passing all checks
are accepted into the layer.

**What triggers a human review flag:**
- Missing required field
- Vocabulary violation (free-text where a fixed value is required)
- Broken ID reference
- Semantic similarity above threshold during reconciliation (see DD-016)

---

## DD-013 — Chunk size is a design experiment parameter, not a fixed value

**Date:** 2026-06-04
**Decision:** Chunk size (the unit of text fed to the LLM during extraction) is
not fixed in the design. It is treated as an experimental parameter to be evaluated
across at least three levels: sentence, paragraph, and section.

**Quality metrics to measure:**
- Extraction speed (wall-clock time per paper)
- Unit completeness (proportion of required fields filled)
- Unit coherence (does the extracted unit make sense in isolation — human-assessed
  on a sample)

**Why:** Chunk size has a known impact on LLM extraction quality. Too small (sentence)
loses context needed to fill fields like Conditions or Mechanism. Too large (section)
may overload a local model's working context and produce merged or confused units.
The optimal size is empirically determined, not assumed.

**Consequence:** The first experimental run uses one paper across all chunk sizes
before committing to a default for the full corpus.

---

## DD-012 — Mixed queries are decomposed; LLM signals retrieval needs via structured format

**Date:** 2026-06-04
**Decision:** Queries spanning multiple types are decomposed into typed sub-queries
before routing. Each sub-query is routed and retrieved independently. Results are
assembled into one context block before the LLM is called.

When the LLM needs knowledge not present in its context, it signals this via a
structured line: `NEED_MORE: [type] about [concept]` — not free text.
The router parses this as a new typed query and runs another retrieval cycle.

**Why:** Decomposition keeps the router simple — it only handles one type at a time.
The LLM handles composition, which it is well-suited for. The structured NEED_MORE
format ensures the router can act on the signal without natural language parsing.

**Safeguard:** The retrieval loop has a maximum iteration cap to prevent infinite cycles.
Exact number to be determined during implementation.

---

## DD-011 — Query routing uses rules only; LLM is called for composition only

**Date:** 2026-06-04
**Decision:** The query router uses keyword-based rules to classify query types.
No LLM is invoked for routing or retrieval. The LLM is called exactly once per
retrieval cycle, after all relevant Knowledge Units have been fetched, to compose
the final answer.

**Why:** Rules are fast, transparent, and deterministic — critical for a system
running on a slow local LLM (MacBook M2 Max). Calling the LLM for routing would
add a full inference cycle before any retrieval even begins. The prompt structure
is deliberately designed so the LLM only sees finished, structured context —
it never needs to know how the retrieval works.

**Fallback:** For ambiguous queries that do not clearly match any rule, the system
defaults to a STRUCTURAL query (Ontology). This is the safest fallback — definitions
are the most broadly useful starting point.

---

## DD-010 — Every concept at every granularity level gets its own anchor node

**Date:** 2026-06-04
**Decision:** Child concepts get their own anchor nodes, independent of their parent's
anchor node. `Episodic Memory` and `Short-term Episodic Memory` are separate entries.

**Why:** A child concept may independently participate in causal links or propositions
that do not involve its parent. Sharing an anchor node with the parent would make those
links unreachable by direct lookup.

**The hierarchy is not duplicated:** The parent-child relationship is already captured
in the OKU fields (Parent concept / Child concepts). The anchor layer only tracks
*where* a concept lives across layers, not how concepts relate to each other.

---

## DD-009 — One sentence can produce Knowledge Units in multiple layers simultaneously

**Date:** 2026-06-04
**Decision:** Extraction is not one-sentence-one-unit. A single sentence from a paper
may produce a CKU, a PKU, and register anchor nodes, all at the same time.

**Why:** Scientific sentences are dense. A sentence like "RAG reduces hallucination
by 30% in long-horizon tasks by limiting reliance on parametric memory" contains:
- A causal structure (suitable for CKU)
- A quantitative empirical claim with conditions (suitable for PKU)
The two units are complementary, not redundant: the CKU captures *what causes what*,
the PKU captures *how confident we are and under what conditions*.

**Consequence for the extraction process:** The extractor must analyze each sentence
for all three unit types, not stop after finding one. The anchor node layer ensures
the resulting units are linked to each other.

---

## DD-008 — Mechanism field in CKU is optional but absence is flagged

**Date:** 2026-06-04
**Decision:** The Mechanism field in the Causal Unit is optional, but when absent
the unit is marked as mechanism-unknown.

**Why:** Papers do not always explain the mechanism behind a causal claim — they
sometimes just report it. Making the field required would force hallucination or
block extraction. Flagging its absence preserves scientific honesty and also surfaces
an interesting gap: links without mechanisms are weaker candidates for reasoning.

---

## DD-007 — Contradicts and correlates-with belong in the Proposition Store

**Date:** 2026-06-04
**Decision:** The relation types *contradicts* and *correlates-with* will NOT be
part of the Causal Graph vocabulary. They will be handled in the Proposition Store.

**Why:** These are epistemic relations — they describe relationships between *claims*
(paper A says X, paper B says not-X; X tends to co-occur with Y without known direction).
The Causal Graph must stay purely causal to allow clean directed traversal.
Mixing epistemic and causal edges would contaminate the graph topology.

**Consequence:** The Proposition Store becomes richer — it handles not just hedged
empirical claims but also inter-claim relations (contradiction, correlation).

---

## DD-006 — Ontology Unit schema finalized

**Date:** 2026-06-04
**Decision:** The OKU schema is approved with 10 fields as drafted.

**Confirmed constraints:**
- Definition field: 1–3 sentences maximum
- Single inheritance: one parent concept only (no multiple inheritance)
- No confidence field on OKUs (hedged claims belong in the Proposition Store)
- No free-form notes field (gaps signal missing schema fields, not workarounds)

**Rationale for single inheritance:** Simplicity first. Multiple inheritance adds
expressiveness but complicates traversal and extraction. Can be revisited once the
system is working end-to-end.

---

## DD-034 — NULL-definition OKUs excluded from cross-paper embedding

**Date:** 2026-06-05
**Decision:** OKUs with a NULL or empty definition field are excluded from the
cross-paper reconciliation embedding pass.

**Why:** A NULL definition produces a degenerate embedding (near-zero or
low-entropy vector). Cosine similarity between two degenerate vectors is
artificially high — in testing, "AI Memory" (NULL definition) matched
"Latency Budgets", "Privacy Governance", and "Contradiction Handling" at
similarity 1.0. These are completely unrelated concepts. Including such
OKUs poisons the similarity matrix and produces false cross-paper candidates.

**Root cause:** OKU-0018 ("AI Memory") was extracted from a chunk where the
concept was referenced but not formally defined. The extractor correctly
set definition=NULL and validation_status=FLAGGED. The cross-paper embedder
should have respected the FLAGGED status as a signal to skip.

**Implication for methodology:** Any OKU that is FLAGGED for a missing
definition contributes no semantic signal to cross-paper reconciliation and
should be treated as incomplete. This is noted as a limitation: concepts
that are referenced but never formally defined in any paper will not
participate in cross-paper vocabulary alignment.

**Fix:** The cross-reconciler now filters out OKUs where
`definition` is NULL, empty, or the literal string "NULL" before embedding.
The count of skipped OKUs is reported in the run summary.

---

## DD-033 — Run_005 and Run_006 excluded from cross-paper analysis (prompt inconsistency)

**Date:** 2026-06-05
**Decision:** Run_005 and Run_006 (both Survey_of_Memory_SSRN.pdf) are excluded from
all cross-paper reconciliation, benchmark, and heatmap analyses.

**Why:** These runs used the strict DD-021 OKU extraction prompt (IS-A/HAS-PART
enforcement), which produced only 47 OKUs vs 267 for the same paper with the original
prompt (Run_004). Comparing a 47-OKU run against runs with 120–369 OKUs from other
papers using the original prompt is methodologically unsound — the vocabulary and
granularity are incompatible. This is the "apples vs oranges" problem.

**Canonical run for Survey_of_Memory_SSRN.pdf:** Run_004 (267 OKU, original prompt,
reconciled, linking pass applied).

**Marker:** Both excluded runs have `exclude_from_analysis: true` in their
run_metadata.yaml files.

---

## DD-035 — Graph traversal as a retrieval enhancement over pure embedding similarity (planned ablation A4)

**Date:** 2026-06-06
**Decision:** Embedding similarity (cosine over nomic-embed-text vectors) is the
current C4 retrieval mechanism — it identifies the top-K KUs most similar to the
query. A planned ablation **A4** will extend this with **typed graph traversal**:
after the embedding step identifies entry-point KUs, the graph structure of the
KB is walked to collect 1-hop neighbours, enriching the generation context with
related but not necessarily top-similarity units.

**Motivation:** Pure embedding similarity finds strong lexical/semantic matches
but ignores the relational structure that distinguishes the KU-KB from a flat
vector store. Two KUs with modest query similarity may carry critical explanatory
value if they are cause/effect partners of a highly relevant KU, or if they are
parent/child concepts in the OKU ontology. This relational signal is currently
wasted at retrieval time.

**Traversal strategy (query-type-aware):**
- **WHAT query** → entry OKUs expanded to IS-A parents, HAS-PART children, and
  any CKUs in which the OKU appears as cause or effect node.
- **WHY query** → entry CKUs expanded to their cause OKU and effect OKU, giving
  the generator the full causal chain rather than just the CKU definition.
- **HOW-SURE query** → entry PKUs expanded to the CKU they qualify, grounding
  the confidence claim in the underlying causal relationship.
- **All types** → any ANC (anchor) node linked to a retrieved KU is included,
  pulling in cross-paper or cross-layer synonyms.

**Implementation note:** The KU-KB already stores typed edges (child_oku_ids,
part_oku_ids, cause_oku_id, effect_oku_id, anchor_id). A4 requires only a
graph-walking retrieval layer on top of the existing data — no re-extraction.

**Alternatives considered:**
- Full multi-hop traversal (rejected for now: risk of context explosion and
  topic drift beyond 2 hops; revisit once 1-hop baseline is measured)
- PageRank-style scoring over the graph (interesting but adds complexity before
  the 1-hop signal is validated)
- Community summary retrieval (GraphRAG pattern — tested as C2/C3; loses edge
  semantics by collapsing the graph into flat summaries)

**Relationship to existing conditions:**
- C4 (current): embedding similarity only, top-5 KUs + source passages
- A4 (planned): same embedding entry point, then 1-hop typed expansion
- The delta between C4 and A4 isolates the contribution of graph structure

**Status:** Planned. To be implemented after C4 source-passage results are
confirmed and the C2/C3 GraphRAG baseline is established.

---

## DD-031 — Cross-paper OKU reconciliation uses frequency-weighted similarity ordering

**Date:** 2026-06-05
**Decision:** Cross-paper OKU deduplication uses a two-factor priority score:
  W(a, b) = S(a, b) × √(f_a × f_b)
where S is cosine similarity between OKU embeddings (label + definition) and
f_i = (number of papers containing concept i) / (total papers in corpus).

**Algorithm:**
1. Embed all OKUs once (label + definition) using nomic-embed-text.
2. Compute pairwise cosine similarity for CROSS-PAPER pairs only (same-paper
   deduplication is already handled at Stage 4 per-paper reconciliation).
3. Filter: keep only pairs where S ≥ MID_THRESHOLD (0.85).
4. Weight by geometric mean of per-paper frequencies: W = S × √(f_a × f_b).
   Geometric mean chosen over arithmetic mean because it rewards pairs where
   BOTH concepts are widespread — if only one side is frequent, the pair may
   be a false positive (a niche term confused with a core concept).
5. Sort by W descending → reconciliation queue.
6. Partition by zone:
   - AUTO zone (S ≥ 0.92): agent reconciles autonomously.
   - REVIEW zone (0.85 ≤ S < 0.92): agent asks the user for validation.
   This implements the human-in-the-loop design where the agent escalates
   near-threshold decisions rather than hallucinating confidence.
7. Visualize the reordered heatmap using hierarchical agglomerative clustering
   (average linkage) for diagnostic / explainability purposes.

**Alternatives considered:**
- Arithmetic mean of frequencies (rejected: does not penalize one-sided frequency)
- Product f_a × f_b (rejected: over-rewards both-high cases quadratically)
- No frequency weighting (rejected: all candidate pairs treated equally, but
  corpus-wide concepts like "agent memory" deserve higher reconciliation priority)

**Rationale:** Concepts appearing in many papers are the shared vocabulary of the
field — getting their reconciliation right first builds the most connected backbone
of the knowledge graph. Near-threshold pairs are inherently ambiguous and benefit
from human judgment rather than autonomous decision.

---

## DD-005 — Human-friendly schema notation

**Date:** 2026-06-04
**Decision:** All schemas will be written in plain structured prose with labeled fields,
not in JSON Schema, Python code, or formal logic notation.

**Why:** The primary author is not a programmer. Schemas must be readable, debatable,
and refinable in natural language before any code is written. Code is generated from
the agreed schema, not the other way around.

**Format chosen:** Named field blocks with: field name, plain-English description,
type in simple terms (text / yes-no / number / list / link), and whether it is required.
