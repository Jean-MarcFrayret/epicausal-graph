# Benchmark Design

Evaluates five retrieval conditions on 40 typed test queries drawn from the corpus.
The goal is to demonstrate that goal-driven typed retrieval produces more relevant
context than untyped similarity-based retrieval — particularly on causal and
epistemic queries.

---

## The five conditions

| ID | Name | Extraction model | Query model | Context strategy |
|---|---|---|---|---|
| C0 | LLM only | — | gemma4:31b | Full paper text in context (~256k tokens) |
| C1 | Naive RAG | nomic-embed-text | gemma4:31b | Top-5 chunks by cosine similarity |
| C2 | GraphRAG (local) | qwen3:14b (Ollama) | gemma4:31b | Community summary retrieval |
| C3 | GraphRAG (GPT-4) | gpt-4 (OpenAI) | gemma4:31b | Community summary retrieval |
| C4 | Our system | qwen3:14b (Ollama) | gemma4:31b | Typed KU retrieval (OKU/CKU/PKU) |

**Key methodological note:** C2 and C4 use identical extraction models and hardware.
C3 is included to show that GraphRAG's architectural limitation (query-type blindness)
persists even with a state-of-the-art extraction model — confirming the limitation
is architectural, not model-quality-dependent. (DD-022, DD-023, DD-024)

---

## Ablation conditions (for C4 only)

Three targeted ablations isolate the contribution of each architectural component:

| ID | Name | Layers active | Routing |
|---|---|---|---|
| A1 | No causal layer | OKU + PKU only | WHAT + HOW-SURE only |
| A2 | No proposition layer | OKU + CKU only | WHAT + WHY only |
| A3 | No anchor nodes | OKU + CKU + PKU, isolated | No cross-layer pivoting |

**Hypothesis:** A1 degrades on causal queries. A2 degrades on epistemic queries.
A3 degrades on mixed queries requiring cross-layer navigation.
Full C4 outperforms all three ablations on their respective weak query types.

---

## Metrics per query per condition

| Metric | How measured | When |
|---|---|---|
| **Response time** | Wall-clock seconds, query start to answer complete | Automatically |
| **Context size** | Token count of prompt sent to gemma4:31b | Automatically |
| **Answer quality** | Multi-LLM-judge score 1–5, averaged across judges | Post-hoc |
| **Mean Reciprocal Rank (MRR)** | Rank of first relevant KU in retrieved set | Post-hoc |
| **Query router accuracy** | Fraction of queries correctly classified by type | Diagnostic |

### Multi-LLM judge panel

To avoid single-model bias, answer quality is scored by three independent judges:
- GPT-4 (OpenAI)
- gemma4:31b (local — same model used for answering, tests self-consistency)
- Claude Sonnet (Anthropic)

Final score = mean of three judges. Inter-judge agreement reported (Krippendorff's α).
Human validation on 25% random sample; inter-rater agreement target ≥ 0.70 (Cohen's κ).

### Answer quality rubric (1–5)

- **5** — Complete, accurate, directly addresses the question with appropriate detail
- **4** — Mostly complete, minor gaps or imprecision
- **3** — Partially correct, missing key elements or containing minor errors
- **2** — Superficial or mostly incorrect
- **1** — Wrong, irrelevant, or empty

### Mean Reciprocal Rank (MRR)

For each query, a gold standard set of relevant KUs is defined manually (once).
MRR = mean of 1/rank(first relevant KU) across all queries.
Measures retrieval quality independently of the LLM answering step.

### Statistical testing

Wilcoxon signed-rank test on quality scores between each pair of conditions.
Significance threshold: p < 0.05. Effect size reported (Cohen's d).
40 queries provides adequate statistical power for detecting medium effect sizes.

---

## Query design note

Test queries were formulated by a researcher new to the AI agent memory domain,
based solely on reading the corpus papers without prior knowledge of the extracted
knowledge base structure. This minimises query design bias toward the KB content.
Queries cover both single-paper and cross-paper synthesis questions, reflecting
the realistic use case of a student or researcher learning a new domain.

---

## The 40 test queries

Queries are grounded in the corpus (6 survey papers on AI agent memory).
The first 20 target single-paper concepts; the second 20 require cross-paper
synthesis — the most important test of cross-paper anchor nodes.

---

### STRUCTURAL queries — "What is X?" (14 queries)
*Tests the Ontology layer.*

**S1.** What is the 4W Memory Taxonomy and what are its four dimensions?
*(Source: Survey_of_Memory_SSRN.pdf)*

**S2.** What is the difference between episodic memory and semantic memory
in AI agents?
*(Source: multiple papers)*

**S3.** What are the three types of persistent memory storage substrates
identified in the literature?
*(Source: Survey_of_Memory_SSRN.pdf, 2505.00675v3.pdf)*

**S4.** What is the Complementary Learning Systems Theory and how does it
relate to AI memory design?
*(Source: Survey_of_Memory_SSRN.pdf)*

**S5.** What is a Temporal Knowledge Graph and how does it differ from a
standard Knowledge Graph?
*(Source: 2602.05665v1.pdf)*

**S6.** What is procedural memory in the context of AI agents and what
distinguishes it from declarative memory?
*(Source: Survey_of_Memory_SSRN.pdf)*

**S7.** What is the Memory Frontier concept and what tradeoff does it describe?
*(Source: AI_Memory.pdf)*

**S8.** What are the six core memory operations proposed in the operations-based
taxonomy of agent memory?
*(Source: 2505.00675v3.pdf)*

**S9.** What is metacognitive memory and what role does it play in AI agents?
*(Source: Survey_of_Memory_SSRN.pdf)*

**S10.** What is the difference between parametric and non-parametric persistent
memory?
*(Source: Survey_of_Memory_SSRN.pdf, 2505.00675v3.pdf)*

**S11.** What are the four types of graph memory architectures described in the
graph memory survey?
*(Source: 2602.05665v1.pdf)*

**S12.** What is the POMDP framework and how is it applied to formalise agent
memory management?
*(Source: 2603.07670v1.pdf)*

**S13.** What is the distinction between Forms, Functions, and Dynamics in the
memory taxonomy proposed by Hu et al.?
*(Source: 2512.13564v2.pdf)*

**S14.** What is the Routing Constraint in memory system design and what is the
proposed solution?
*(Source: AI_Memory.pdf)*

---

### CAUSAL queries — "Why does X happen?" (14 queries)
*Tests the Causal Graph layer.*

**C1.** Why do isolated memory models in multi-agent systems lead to performance
degradation?
*(Source: Survey_of_Memory_SSRN.pdf)*

**C2.** Why does context window saturation cause performance degradation in
long-horizon tasks?
*(Source: 2603.07670v1.pdf, AI_Memory.pdf)*

**C3.** Why does unstructured natural language communication between agents
lead to inefficiency?
*(Source: Survey_of_Memory_SSRN.pdf)*

**C4.** Why does parametric memory enable rapid inference without explicit
retrieval?
*(Source: Survey_of_Memory_SSRN.pdf, 2505.00675v3.pdf)*

**C5.** Why do privacy risks prevent researchers from using authentic long-term
dialogue data for benchmarking?
*(Source: Survey_of_Memory_SSRN.pdf)*

**C6.** Why does reliance on GPT-4 for benchmark construction create barriers
to reproducibility?
*(Source: Survey_of_Memory_SSRN.pdf)*

**C7.** Why does episodic memory in AI agents introduce risks that require
study and mitigation?
*(Source: Survey_of_Memory_SSRN.pdf)*

**C8.** Why does graph-based indexing enable multi-hop queries that vector
retrieval cannot support?
*(Source: 2505.00675v3.pdf, 2602.05665v1.pdf)*

**C9.** Why does sleep-time compute improve long-term memory quality?
*(Source: AI_Memory.pdf)*

**C10.** Why does the absence of unified evaluation criteria make it difficult
to compare agent memory systems?
*(Source: Survey_of_Memory_SSRN.pdf, 2512.13564v2.pdf)*

**C11.** Why does storing full abstractive summaries cause storage requirements
to inflate massively?
*(Source: Survey_of_Memory_SSRN.pdf)*

**C12.** Why does selective attention enable transfer of information from
sensory to short-term memory?
*(Source: Survey_of_Memory_SSRN.pdf)*

**C13.** Why does vector-based retrieval break lexical matching constraints?
*(Source: Survey_of_Memory_SSRN.pdf)*

**C14.** Why does the separation of index from content improve memory system
efficiency?
*(Source: Survey_of_Memory_SSRN.pdf)*

---

### EPISTEMIC queries — "How sure are we that X?" (12 queries)
*Tests the Proposition Store.*

**E1.** How well established is the claim that graph-based memory systems
outperform RAG-based systems?
*(Source: Survey_of_Memory_SSRN.pdf, 2602.05665v1.pdf)*

**E2.** How confident is the literature that human short-term memory capacity
is approximately 7 items?
*(Source: Survey_of_Memory_SSRN.pdf)*

**E3.** How well established is the claim that vector storage is especially
useful for semantic similarity retrieval?
*(Source: Survey_of_Memory_SSRN.pdf)*

**E4.** How reliable is the Update Accuracy metric for evaluating dynamic
memory systems?
*(Source: Survey_of_Memory_SSRN.pdf)*

**E5.** Is there consensus in the literature about evaluation criteria for
LLM-based agent memory?
*(Source: Survey_of_Memory_SSRN.pdf, 2512.13564v2.pdf)*

**E6.** How well established is the claim that memory abstraction improves
agent performance?
*(Source: Survey_of_Memory_SSRN.pdf, 2512.13564v2.pdf)*

**E7.** How confident is the literature that long-term memory is necessary
for autonomous AI agents?
*(Source: 2603.07670v1.pdf, 2502.06975v1.pdf)*

**E8.** Is causally grounded retrieval a solved problem in the current
literature?
*(Source: 2603.07670v1.pdf — explicitly named as unsolved)*

**E9.** How well established is the claim that knowledge graphs enable
reasoning that vector stores cannot?
*(Source: 2505.00675v3.pdf, 2602.05665v1.pdf)*

**E10.** How much does the design of organisational ontologies for memory
routing depend on the query distribution?
*(Source: AI_Memory.pdf)*

**E11.** How confident is the literature that parametric memory modification
via fine-tuning is a reliable approach to updating agent knowledge?
*(Source: 2505.00675v3.pdf, 2512.13564v2.pdf)*

**E12.** Is there evidence that coarse long/short-term memory taxonomies are
insufficient for characterising modern agent memory systems?
*(Source: 2512.13564v2.pdf)*

---

## Cross-paper synthesis queries (embedded above)

The following queries explicitly require knowledge from more than one paper
and test cross-paper anchor nodes:

| Query | Papers required |
|---|---|
| S2 | Survey_SSRN + 2505 + 2512 + 2603 |
| S3 | Survey_SSRN + 2505 |
| S10 | Survey_SSRN + 2505 |
| S11 | 2602 + Survey_SSRN |
| C2 | 2603 + AI_Memory |
| C8 | 2505 + 2602 |
| C10 | Survey_SSRN + 2512 |
| E1 | Survey_SSRN + 2602 |
| E5 | Survey_SSRN + 2512 |
| E6 | Survey_SSRN + 2512 |
| E7 | 2603 + 2502 |
| E9 | 2505 + 2602 |
| E11 | 2505 + 2512 |
| E12 | 2512 alone but contrasts with Survey_SSRN |

14 of 40 queries (35%) require cross-paper synthesis.
These are the hardest test for all baselines and the strongest demonstration
of the anchor node mechanism.

---

## Expected result pattern

| Condition | Structural | Causal | Epistemic | Time | Tokens |
|---|---|---|---|---|---|
| C0 LLM only | High | Medium | Medium | Slowest | ~150k |
| C1 Naive RAG | Medium-High | Low-Medium | Low | Fast | ~2k |
| C2 GraphRAG (local) | Medium | Medium | Low-Medium | Medium | ~5k |
| C3 GraphRAG (GPT-4) | Medium-High | Medium | Medium | Medium | ~5k |
| **C4 Our system** | Medium-High | **High** | **High** | Fast-Medium | ~3k |

*Hypothesis: C4 advantage is largest on Causal and Epistemic queries.
On Structural queries, C0 (full context) outperforms all retrieval systems.
C3 (GPT-4 GraphRAG) matches C4 on Structural but not on Causal/Epistemic,
confirming the limitation is architectural.*

---

## Implementation plan

1. Complete Run_005 (Survey_of_Memory_SSRN.pdf, post DD-021 fix)
2. Extract all 6 papers → full corpus KB
3. Implement Naive RAG harness (nomic + top-k)
4. Configure and run GraphRAG (Ollama + GPT-4 versions)
5. Implement query runner with timing + token counting
6. Define gold KU sets for MRR (manual, ~2 hours)
7. Run all 40 queries × 5 conditions = 200 LLM calls
8. Run 3 ablation conditions × 40 queries = 120 more calls
9. Score with multi-LLM judge panel
10. Run statistical tests
11. Write results section

See DD-022 through DD-027 for all governing design decisions.
