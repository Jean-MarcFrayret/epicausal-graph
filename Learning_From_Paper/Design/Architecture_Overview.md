# Architecture Overview

## The problem we are solving

Scientific papers contain three fundamentally different kinds of knowledge:

1. **Structural knowledge** — what things are, how they relate, what categories exist.
   *"Episodic memory is a type of declarative memory. It stores temporally anchored experiences."*

2. **Causal knowledge** — why things happen, what causes what, what enables or prevents what.
   *"Context window saturation causes performance degradation in long-horizon tasks."*

3. **Propositional knowledge** — empirical claims with conditions, confidence levels, and sources.
   *"RAG reduces hallucination by approximately 30% in long-horizon tasks (Smith et al. 2024,
   under controlled conditions)."*

An AI agent retrieving knowledge has a *goal*. That goal shapes the kind of answer it needs.
Mixing the three types of knowledge in one store means the agent must filter noise on every query.
Separating them means each query goes directly to the structure built for it.

---

## The three layers

```
┌─────────────────────────────────────────────────────────────┐
│                        QUERY ROUTER                         │
│          (classifies the query, picks the entry layer)      │
└──────────────┬──────────────────┬──────────────────┬────────┘
               │ WHAT?            │ WHY?             │ HOW SURE?
               ▼                  ▼                  ▼
┌──────────────────┐  ┌────────────────────┐  ┌─────────────────────┐
│    ONTOLOGY      │  │   CAUSAL GRAPH     │  │  PROPOSITION STORE  │
│                  │  │                    │  │                     │
│ Concepts linked  │  │ Events/states      │  │ Hedged claims with  │
│ by structural    │  │ linked by causes,  │  │ confidence, scope,  │
│ relations        │  │ enables, prevents  │  │ and source          │
│ (is-a, has-part, │  │                    │  │                     │
│  has-property)   │  │ Directed, acyclic  │  │                     │
└────────┬─────────┘  └────────┬───────────┘  └──────────┬──────────┘
         │                     │                          │
         └─────────────────────┴──────────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │     ANCHOR NODES      │
                    │                       │
                    │ Shared concept IDs    │
                    │ that appear in more   │
                    │ than one layer,       │
                    │ with pointers to each │
                    └───────────────────────┘
```

---

## How a query flows through the system

**Example 1 — "What is episodic memory?"**
1. Router classifies: WHAT query → enters Ontology
2. Finds node "EpisodicMemory" → returns definition, type hierarchy, properties
3. Done.

**Example 2 — "Why does context window saturation cause performance to drop?"**
1. Router classifies: WHY query → enters Causal Graph
2. Finds causal chain: ContextSaturation → causes → PerformanceDrop
3. Returns the causal path with conditions
4. Agent wants to understand "PerformanceDrop" better → looks it up in Anchor Nodes
5. Anchor node points to "PerformanceDrop" in the Ontology → pivots for definition
6. Done.

**Example 3 — "How well-established is the claim that RAG reduces hallucination?"**
1. Router classifies: HOW SURE query → enters Proposition Store
2. Finds proposition: "RAG reduces hallucination, confidence: medium, 
   source: Smith 2024, condition: long-horizon tasks only"
3. Done.

---

## What is NOT in this system

- **No vector embeddings / no RAG** — retrieval is by typed graph traversal, not similarity search
- **No parametric memory** — we are not fine-tuning any model
- **No short-term / working memory** — this system is a persistent knowledge base,
  not a session buffer

---

## Current status

| Component | Status |
|---|---|
| Three-layer architecture | Done (DD-002) |
| Anchor node layer | Done (DD-004, DD-010, DD-015) |
| Goal-driven query routing | Done (DD-003, DD-011, DD-012) |
| OKU schema | Done (DD-006) |
| CKU schema | Done (DD-007, DD-008) |
| PKU schema | Done (DD-009) |
| Anchor node schema | Done |
| Query type formalization | Done |
| Extraction process | Done (DD-013 through DD-017) |
| **Implementation** | **Next** |
