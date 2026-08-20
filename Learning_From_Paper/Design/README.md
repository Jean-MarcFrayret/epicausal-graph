# Knowledge Unit System — Design Documentation

This folder contains all design documents for the **governed knowledge extraction system**:
an architecture that lets an AI agent learn from scientific papers and store that knowledge
in a structured, retrievable form — without using RAG or vector search.

---

## Documents in this folder

| File | Purpose |
|---|---|
| [Design_Decisions.md](Design_Decisions.md) | Log of every major design choice, with rationale and rejected alternatives |
| [Architecture_Overview.md](Architecture_Overview.md) | The big picture: what the system is, how the layers fit together |
| [Schema_Knowledge_Units.md](Schema_Knowledge_Units.md) | The three types of Knowledge Units and their fields |
| [Anchor_Nodes.md](Anchor_Nodes.md) | How the three layers are connected |
| [Query_Types.md](Query_Types.md) | How goal-driven queries route to the right layer |
| [Extraction_Process.md](Extraction_Process.md) | How a paper is read and converted into Knowledge Units |
| [Benchmark.md](Benchmark.md) | Four-condition benchmark design, 20 test queries, metrics |

---

## The core idea in one paragraph

When an AI agent needs to retrieve knowledge, it has a *goal* — a question of a specific type.
"What is X?" is a structural question. "Why does X happen?" is a causal question.
"How confident are we that X is true?" is a propositional question.
Each type of question is best answered by a different kind of knowledge store.
This system maintains **three parallel knowledge layers** — an Ontology, a Causal Graph,
and a Proposition Store — linked by **anchor nodes** that allow navigation between layers
when a query evolves mid-reasoning.
