# Query Types and Routing

The retrieval system classifies every incoming query by type *before* any retrieval
happens. Classification uses rules only — no LLM involved at this stage.
The LLM is called once, after retrieval, to compose the answer.

---

## The three query types

### TYPE 1 — STRUCTURAL (WHAT)

**What it asks:** Identity, definition, classification, composition, differences.

**Trigger keywords:** what is, what are, define, describe, list the types of,
what does X consist of, what is the difference between, how is X organized

**Entry layer:** Ontology (OKU)

**Traversal strategy:**
- Match the concept → return its definition and properties
- Sub-type question → traverse downward (child concepts)
- Category question → traverse upward (parent concept)
- Composition question → traverse Parts field

**Auto-pivot:** None. After returning Ontology results, the system may *offer*
causal or propositional context if anchor nodes exist — but does not pivot automatically.

---

### TYPE 2 — CAUSAL (WHY / HOW)

**What it asks:** Causes, effects, mechanisms, dependencies, conditions.

**Trigger keywords:** why, what causes, what leads to, how does X produce Y,
what prevents, what enables, what happens if, because of, as a result of

**Entry layer:** Causal Graph (CKU)

**Traversal strategy:**
- Match the concept as a node
- Upstream question ("why?") → follow incoming edges (what caused this?)
- Downstream question ("what happens if?") → follow outgoing edges (what does this cause?)
- Multi-hop traversal is natural: A → B → C

**Auto-pivot:** When traversing a causal chain, automatically surface the
confidence level of each CKU (direction confidence field). If a node has a
PKU via anchor node, include its confidence level in the returned context.
If a node's definition is needed, offer the OKU via anchor node.

---

### TYPE 3 — EPISTEMIC (HOW SURE / HOW MUCH / IS IT TRUE THAT)

**What it asks:** Evidence quality, magnitude, contradiction, state of consensus.

**Trigger keywords:** how sure, is it established that, how much, to what extent,
does the literature agree, is there evidence that, what is the confidence,
are there contradictions about, how well-supported

**Entry layer:** Proposition Store (PKU)

**Traversal strategy:**
- Match PKUs whose Subject matches the concept
- Filter by claim type if the question is specific:
  - quantitative → return magnitude and conditions
  - contradiction → return all conflicting PKUs as a set
  - comparative → return comparison and conditions
- Always return confidence level and confidence basis

**Auto-pivot:** If the question shifts to *why* the claim holds → pivot to Causal Graph.
If the question shifts to *what the concept is* → pivot to Ontology.

---

## Handling mixed queries

A query spanning multiple types (e.g., *"What is episodic memory and why does it degrade?"*)
is decomposed into independent sub-queries, each routed separately.

```
"What is episodic memory and why does it degrade?"
    ↓ decompose
Sub-query 1: "What is episodic memory?"  → STRUCTURAL → Ontology
Sub-query 2: "Why does it degrade?"      → CAUSAL → Causal Graph
    ↓
Anchor node on [Episodic Memory] links both result sets
    ↓
Both result sets injected into LLM context together
    ↓
LLM composes unified answer
```

The LLM is smart enough to compose a coherent answer from multiple retrieved
Knowledge Units. Decomposition and composition are handled by different layers —
neither needs to know about the other.

---

## The retrieval-to-LLM prompt structure

The LLM never touches the knowledge base. It receives a structured prompt
built by the retrieval system, then either answers or requests more.

### Part A — Retrieved knowledge block (filled by the retrieval system)

```
RETRIEVED KNOWLEDGE:
[Structural]    Episodic Memory: a type of declarative memory that stores
                temporally anchored experiences...
[Causal]        Context saturation → causes → performance degradation
                (confidence: proposed | condition: tasks > 10,000 tokens)
[Proposition]   RAG reduces hallucination by ~30%
                (confidence: moderate | source: Smith 2024 |
                 condition: long-horizon tasks only)
```

### Part B — Fixed instruction template

```
Using only the knowledge provided above, answer the user's question.
If the knowledge above is insufficient to answer fully, do not guess.
Instead, end your response with one or more lines in this exact format:

  NEED_MORE: [STRUCTURAL / CAUSAL / EPISTEMIC] about [concept name]

The system will retrieve additional knowledge and give you a second chance to answer.
```

---

## The retrieval loop

When the LLM emits a `NEED_MORE:` signal, the system treats it as a new
typed query and runs another retrieval cycle. The new Knowledge Units are
appended to the context block and the LLM is called again.

```
User query
    ↓
Router (rules) → classifies query type(s)
    ↓
Retrieval → fetches matching KUs via graph traversal
    ↓
Context builder → assembles enriched prompt
    ↓
LLM called → composes answer
    │
    ├── Answer complete → return to user
    │
    └── NEED_MORE signal → new retrieval cycle → LLM called again
```

**Safeguard:** The loop runs a maximum of N iterations (to be defined during
implementation) to prevent infinite retrieval cycles.

---

## Design decisions

- Query routing uses rules only — no LLM (DD-011)
- LLM is called for composition only, never for routing or retrieval (DD-011)
- Mixed queries are decomposed into sub-queries before routing (DD-012)
- LLM signals retrieval needs via structured NEED_MORE format, not free text (DD-012)
- Retrieval loop has a maximum iteration cap (exact number TBD at implementation)
*(See DD-011, DD-012)*
