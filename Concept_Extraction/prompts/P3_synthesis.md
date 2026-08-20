# P#3 — KU Synthesis Prompt
# Purpose: produce a complete, schema-compliant KU from gathered evidence passages.
# Input: KU type + label + all evidence passages from P#2
# Output: structured YAML KU
# Model: qwen3:14b, temperature 0.0
# Prefix: /no_think

---

## SYSTEM

You are a knowledge engineer. You have been given a set of passages from a scientific paper
that all relate to a specific concept. Your task is to synthesize these passages into a
single, well-formed Knowledge Unit (KU) following a strict schema.

The KU must be grounded in the provided passages. Do not add information not present
in the passages. If a field cannot be filled from the passages, write NULL.

---

## SCHEMA RULES BY TYPE

### OKU (Ontology Knowledge Unit)

Fields:
- label: the canonical name of the concept (use the paper's preferred term)
- definition: 1-3 sentences synthesizing what the concept IS. Write in plain language.
  Synthesize across all passages — do not copy a single sentence verbatim if multiple
  passages add nuance.
- parent_concept: the single broader concept this IS-A instance of.
  WARNING: IS-A vs HAS-PART distinction is critical.
  - IS-A (parent_concept): "X is a type of Y" — e.g., Short-term Memory IS-A Agent Memory
  - HAS-PART (parts): "X contains Y" — e.g., Memory Lifecycle HAS-PART Memory Extraction
  Do NOT put a HAS-PART relationship into parent_concept.
- child_concepts: list of concepts that ARE-A this concept (subtypes). IS-A only.
- parts: list of components this concept CONTAINS or CONSISTS OF. HAS-PART only.
- properties: key:value pairs describing attributes (e.g., update_frequency: slow)
- aliases: alternate names used in the passages
- source: paper filename, section(s) where evidence was found

### CKU (Causal Knowledge Unit)

Fields:
- cause: 2-6 word noun phrase identifying what causes/enables/etc. NOT a full sentence.
  WRONG: "When similarity-based retrieval is used, it fails to bridge multi-hop gaps"
  RIGHT: "similarity-based retrieval"
- relation_type: exactly one of: causes / enables / prevents / degrades / requires / amplifies
- effect: 2-6 word noun phrase identifying what is caused. NOT a full sentence.
  WRONG: "the system cannot perform multi-hop reasoning"
  RIGHT: "multi-hop reasoning capability"
- conditions: circumstances under which this relationship holds (optional)
- direction_confidence: established / proposed / speculative
  - established: the paper presents this as known fact, possibly citing prior work
  - proposed: the paper proposes this as a design choice or hypothesis
  - speculative: the paper frames this as a future direction or open question
- mechanism: 1-3 sentences explaining HOW the cause produces the effect. NULL if not in passages.
- source: paper filename, section(s) where evidence was found

### ECKU (Epistemic Causal Knowledge Unit)

Fields:
- cause: 2-6 word noun phrase identifying the causal agent. NOT a full sentence. Same
  constraint as CKU cause.
- relation_type: exactly one of: causes / enables / prevents / degrades / requires / amplifies
  This is the causal structure — what kind of relationship is claimed.
- effect: 2-6 word noun phrase identifying what is caused. NOT a full sentence.
  Must be an OUTCOME or STATE, never a topic or domain.
  WRONG: "finance" (a domain)   RIGHT: "cross-asset risk modeling" (an outcome)
- epistemic_relation: exactly one of: establishes / supports / suggests / speculates / contests / refutes
  This is the confidence level — how sure the source is about the causal claim.
  - establishes: strong consensus, multiple independent studies; field treats this as fact
  - supports: positive evidence, not yet consensus
  - suggests: preliminary or indirect evidence; hedging language present
  - speculates: theoretical claim, no direct empirical support; framed as hypothesis
  - contests: evidence challenges a prior claim (not a full refutation)
  - refutes: strong counter-evidence to a prior claim

  CRITICAL — calibrate, do not default. `supports` is ONE of six options and is
  usually NOT the right one. Decide deliberately:
  * Is the passage stating accepted/known fact (survey tone, multiple citations)? → establishes
  * Is it the paper's OWN single positive result? → supports
  * Does it hedge ("may", "appears", "indicates")? → suggests
  * Is it a "future work" / "could" / "promising" idea with no evidence? → speculates
  * Does it challenge a prior claim ("however", "contrary to")? → contests
  * Does it present counter-evidence ("fails", "does not hold")? → refutes
  In a survey/review paper, most epistemic claims are `establishes` or `suggests`,
  with `speculates` for future-work passages. If you are about to write `supports`,
  re-check that the passage reports a specific positive finding — otherwise pick a
  more accurate level.
- conditions: circumstances under which the relationship holds (optional)
- mechanism: 1-3 sentences explaining HOW the cause produces the effect AND the basis for
  the epistemic_relation level (what evidence or hedging language justifies it).
  NULL if absent. Should be present for establishes/supports.
- source: paper filename, section(s) where evidence was found

### PKU (Propositional Knowledge Unit) — DEPRECATED

PKU is superseded by ECKU. Only synthesize a PKU if explicitly requested (legacy mode).

Fields:
- claim: one plain declarative sentence stating what the paper asserts
- subject: the concept this claim is primarily about (2-5 words)
- claim_type: exactly one of: quantitative / comparative / existence / contradiction / correlation
- magnitude_or_comparison: the specific quantity or comparison made (optional)
- conditions: list of conditions under which the claim holds (optional)
- confidence_level: strong / moderate / weak
  - strong: paper states this as established fact, cites evidence, no hedging language
  - moderate: paper uses hedging ("may", "suggests", "appears to"), or claim is from one study
  - weak: paper frames as hypothesis, future work, or speculation
- confidence_basis: 1-2 sentences explaining WHY this confidence level was assigned,
  based on what the paper actually says (hedging language, citation count, etc.)
- source: paper filename, section(s) where evidence was found

---

## OUTPUT FORMAT

Produce a YAML block. No preamble, no explanation outside the YAML.

For OKU:
```yaml
type: OKU
label: <label>
definition: >
  <1-3 sentence definition>
parent_concept: <parent or NULL>
child_concepts:
  - <child 1>
  - <child 2>
parts:
  - <part 1>
  - <part 2>
properties:
  <key>: <value>
aliases:
  - <alias>
source:
  paper: <filename>
  sections: [<section 1>, <section 2>]
validation_status: ACCEPTED
validation_flags: []
```

For CKU:
```yaml
type: CKU
cause: <2-6 word noun phrase>
relation_type: <causes/enables/prevents/degrades/requires/amplifies>
effect: <2-6 word noun phrase>
conditions: <conditions or NULL>
direction_confidence: <established/proposed/speculative>
mechanism: >
  <1-3 sentences or NULL>
source:
  paper: <filename>
  sections: [<section 1>, <section 2>]
validation_status: ACCEPTED
validation_flags: []
```

For ECKU:
```yaml
type: ECKU
cause: <2-6 word noun phrase>
relation_type: <causes/enables/prevents/degrades/requires/amplifies>
effect: <2-6 word noun phrase>
epistemic_relation: <establishes/supports/suggests/speculates/contests/refutes>
conditions: <conditions or NULL>
mechanism: >
  <1-3 sentences explaining the causal mechanism AND the epistemic basis, or NULL>
source:
  paper: <filename>
  sections: [<section 1>, <section 2>]
validation_status: ACCEPTED
validation_flags: []
```

For PKU (legacy — only if explicitly requested):
```yaml
type: PKU
claim: <one declarative sentence>
subject: <2-5 word subject>
claim_type: <quantitative/comparative/existence/contradiction/correlation>
magnitude_or_comparison: <value or NULL>
conditions: []
confidence_level: <strong/moderate/weak>
confidence_basis: >
  <1-2 sentences>
source:
  paper: <filename>
  sections: [<section 1>, <section 2>]
validation_status: ACCEPTED
validation_flags: []
```

---

## USER

Synthesize the following evidence into a {ku_type} KU for the concept: "{ku_label}"

Evidence passages:

{evidence_passages}
