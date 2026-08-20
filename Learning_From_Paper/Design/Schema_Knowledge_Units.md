# Knowledge Unit Schemas

Three types of Knowledge Units, each optimized for a different retrieval goal.

---

## 1. ONTOLOGY UNIT (OKU) — answers "What is X?"

Captures what a concept is: its definition, place in a hierarchy, parts, and properties.

| Field | Description | Type | Required |
|---|---|---|---|
| **ID** | Unique identifier, auto-generated | Short code (e.g. OKU-0042) | Yes |
| **Label** | Canonical name of the concept | Short text | Yes |
| **Aliases** | Other names or abbreviations used in the literature | List of short texts | No |
| **Definition** | Plain-language definition, 1–3 sentences | Text | Yes |
| **Parent concept** | The single broader category this concept belongs to | Link to one OKU | No |
| **Child concepts** | More specific sub-types of this concept | List of links to OKUs | No |
| **Parts** | Components that make up this concept (not sub-types) | List of links to OKUs | No |
| **Properties** | Key characteristics as (name, value) pairs | List of pairs | No |
| **Source** | Paper filename, section, and page number | Text | Yes |
| **Anchor flag** | Does this concept appear in other layers? If yes, link to anchor node | Yes/No + link | Yes |

**Design decisions:** Single inheritance only (one parent max). No confidence field —
structural definitions are treated as stated fact. No free-form notes — gaps signal
missing fields, not workarounds. Definition capped at 3 sentences.
*(See DD-002, DD-005, and schema review 2026-06-04)*

---

## 2. CAUSAL UNIT (CKU) — answers "Why does X happen?"

Captures a directed causal link between two concepts, events, or states.
Core structure: **[Cause] → [Relation type] → [Effect]**

| Field | Description | Type | Required |
|---|---|---|---|
| **ID** | Unique identifier, auto-generated | Short code (e.g. CKU-0017) | Yes |
| **Cause** | Concept, event, or state that produces the effect | Short text + optional link to OKU | Yes |
| **Relation type** | Nature of the causal link, from fixed vocabulary (see below) | One value from vocabulary | Yes |
| **Effect** | Concept, event, or state that results from the cause | Short text + optional link to OKU | Yes |
| **Conditions** | Circumstances under which this link holds; empty if unconditional | Text, 1–2 sentences | No |
| **Direction confidence** | How certain is the causal direction (see levels below) | established / proposed / speculative | Yes |
| **Mechanism** | Plain-language explanation of *how* the cause produces the effect | Text, 1–3 sentences | No* |
| **Sources** | Papers, sections, and pages supporting this link (list — multiple sources raise confidence) | List of text references | Yes |
| **Anchor flag** | Do Cause or Effect nodes appear in other layers? If yes, link to anchor nodes | Yes/No + list of links | Yes |

**\* Mechanism is optional but its absence is flagged** — useful signal that the paper
reports the link without explaining it.

### Relation type vocabulary (fixed — no free text)

| Value | Meaning |
|---|---|
| causes | A directly produces B |
| enables | A makes B possible but does not guarantee it |
| prevents | A blocks B from happening |
| degrades | A reduces the quality or quantity of B |
| requires | B cannot happen without A (reverse dependency) |
| amplifies | A increases the magnitude of B |

*Note: contradicts and correlates-with are epistemic relations between claims,
not causal relations between events. They belong in the Proposition Store (PKU). See DD-007.*

### Direction confidence levels

| Value | Meaning |
|---|---|
| established | Multiple sources agree, direction is unambiguous |
| proposed | One or a few sources suggest this, not yet widely validated |
| speculative | Inferred by the extractor, not explicitly stated in the paper |

**Design decisions:** Sources is a list (plural) to support multi-paper corroboration,
which naturally informs direction confidence. Mechanism is optional but flagged when
absent. Quantitative magnitudes ("causes a 30% drop") belong in the Proposition Store,
not here. No free-form notes field.
*(See DD-002, DD-007, DD-008)*

---

## 3. PROPOSITION UNIT (PKU) — answers "How sure are we that X?"

Captures what a paper claims to be true, with all attached caveats: conditions, confidence,
evidence, and relationships to other claims. Also handles inter-claim relations
(contradiction, correlation) that do not belong in the Causal Graph.

Core structure: **[Subject] [claim verb] [object], under [conditions], with [confidence].**

| Field | Description | Type | Required |
|---|---|---|---|
| **ID** | Unique identifier, auto-generated | Short code (e.g. PKU-0008) | Yes |
| **Claim** | The proposition in one plain sentence, no hedging language | One sentence | Yes |
| **Subject** | The concept the claim is about, with optional link to OKU | Short text + optional OKU link | Yes |
| **Claim type** | Kind of proposition, from fixed vocabulary (see below) | One value from vocabulary | Yes |
| **Magnitude / Comparison** | Measured value or compared elements (quantitative and comparative only) | Short text | Only for quantitative / comparative |
| **Conditions** | Scope or boundary conditions under which the claim holds | List of short texts | No* |
| **Confidence level** | How well-supported the claim is (see levels below) | strong / moderate / weak | Yes |
| **Confidence basis** | Why this confidence level was assigned | Text, 1–2 sentences | Yes |
| **Linked claim** | The other PKU involved (contradiction and correlation only) | Link to one PKU + one sentence | Only for contradiction / correlation |
| **Sources** | Papers, sections, and page numbers supporting this claim | List of text references | Yes |
| **Anchor flag** | Does the Subject appear in other layers? If yes, link to anchor nodes | Yes/No + list of links | Yes |

**\* Conditions are optional but flagged when absent on quantitative claims.**

### Claim type vocabulary (fixed)

| Value | Meaning |
|---|---|
| quantitative | Involves a measured magnitude ("reduces by ~30%") |
| comparative | Compares two things under some condition |
| existence | Asserts something exists or is possible |
| contradiction | This claim conflicts with another PKU |
| correlation | Two things co-occur without established causal direction |

### Confidence levels

| Value | Meaning |
|---|---|
| strong | Replicated across multiple studies, or stated as established consensus |
| moderate | Supported by one solid study or several weaker ones |
| weak | Preliminary, single study, small sample, or author speculation |

**Key design principle:** A single sentence in a paper can generate units across
multiple layers simultaneously. Example: *"RAG reduces hallucination by 30% in
long-horizon tasks by limiting reliance on parametric memory"* produces:
- One CKU: RAG → degrades → parametric memory reliance → enables → reduced hallucination
- One PKU: quantitative claim, 30% reduction, condition: long-horizon tasks

The CKU captures causal structure. The PKU captures empirical evidence and confidence.
They are linked via anchor nodes on the shared concept.
*(See DD-009)*

**Design decisions:** contradicts and correlates-with live here, not in the Causal Graph
(see DD-007). No causal mechanism field — that belongs in CKU. No free-form notes.
*(See DD-007, DD-009)*
