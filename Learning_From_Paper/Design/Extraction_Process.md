# Extraction Process

The extraction process converts a scientific paper into Knowledge Units across
three independent layers, then runs a reconciliation pass to create anchor nodes.

It has four sequential stages:

```
PAPER (PDF)
    ↓
STAGE 1 — Chunking
    ↓
STAGE 2 — Three-pass KU extraction  (local LLM)
    ↓
STAGE 3 — Automatic validation
    ↓
STAGE 4 — Reconciliation pass       (Nomic embeddings + human review)
    ↓
POPULATED KNOWLEDGE BASE
(OKU layer + CKU layer + PKU layer + Anchor nodes)
```

---

## Stage 1 — Chunking

The paper is split into text chunks before any LLM processing begins.
Chunk size is an **experimental parameter** — not a fixed value.

### Chunk sizes to evaluate

| Level | Description | Expected strength | Expected weakness |
|---|---|---|---|
| Sentence | One sentence per chunk | High precision, minimal noise | Loses context for Conditions and Mechanism fields |
| Paragraph | One paragraph per chunk | Balanced context and focus | Some paragraphs too long, some too short |
| Section | One section per chunk | Rich context | May overload local model, produces merged units |

### The chunk size experiment

Before committing to a default chunk size for the full corpus, the same paper
is processed at all three levels. Results are compared on three metrics:

1. **Speed** — wall-clock time per paper (measured automatically)
2. **Completeness** — proportion of required fields filled per unit (measured automatically)
3. **Coherence** — does the extracted unit make sense in isolation?
   (human-assessed on a random sample of ~20 units per chunk size)

The chunk size with the best completeness × coherence tradeoff at acceptable speed
becomes the default. Results are documented as a design experiment finding.

### Pre-processing before chunking

- Strip headers, footers, page numbers, figure captions, and reference lists
- Preserve section titles as metadata attached to each chunk
  (used later to populate the Source field: paper + section + page)
- Note: tables and figures are out of scope for version one

---

## Stage 2 — Three-pass KU extraction

Each chunk is processed three times by the local LLM — one pass per KU type.
Passes are independent: the OKU pass does not know what the CKU pass will find.

The LLM is given a focused extraction prompt for each pass.
It returns structured output that maps directly onto the schema fields.
**No free-form output is accepted** — if the LLM cannot fill a field, it returns
a designated empty marker, not invented content.

---

### Pass A — OKU extraction prompt (template)

```
You are extracting structural knowledge from a scientific paper about AI agents.

Read the following text chunk:
---
[CHUNK TEXT]
---
Source: [PAPER FILENAME], [SECTION TITLE], page [PAGE NUMBER]

Your task: identify any CONCEPT that is DEFINED, CLASSIFIED, or DESCRIBED
in this chunk. For each concept found, fill in the following fields.
If a field cannot be filled from this chunk, write NULL.
Do not invent or infer beyond what the text states.

For each concept:
  LABEL: (the canonical name of the concept)
  ALIASES: (other names used in this chunk, or NULL)
  DEFINITION: (1-3 sentences, in plain language, or NULL)
  PARENT CONCEPT: (the broader category named in this chunk, or NULL)
  CHILD CONCEPTS: (any narrower sub-types named in this chunk, or NULL)
  PARTS: (components that make up this concept, named in this chunk, or NULL)
  PROPERTIES: (key characteristics as name:value pairs, or NULL)
  SOURCE: [PAPER FILENAME], [SECTION TITLE], page [PAGE NUMBER]

Return one block per concept. If no concept is defined in this chunk, return: NO_OKU
```

---

### Pass B — CKU extraction prompt (template)

```
You are extracting causal knowledge from a scientific paper about AI agents.

Read the following text chunk:
---
[CHUNK TEXT]
---
Source: [PAPER FILENAME], [SECTION TITLE], page [PAGE NUMBER]

Your task: identify any CAUSAL RELATIONSHIP described in this chunk —
any place where one thing causes, enables, prevents, degrades, requires,
or amplifies another thing.

For each causal relationship found, fill in the following fields.
If a field cannot be filled from this chunk, write NULL.
Do not invent or infer beyond what the text states.

  CAUSE: (the concept, event, or state that produces the effect)
  RELATION TYPE: (choose exactly one: causes / enables / prevents /
                  degrades / requires / amplifies)
  EFFECT: (the concept, event, or state that results)
  CONDITIONS: (circumstances under which this link holds, or NULL)
  DIRECTION CONFIDENCE: (choose exactly one: established / proposed / speculative)
  MECHANISM: (how the cause produces the effect, 1-3 sentences, or NULL)
  SOURCES: [PAPER FILENAME], [SECTION TITLE], page [PAGE NUMBER]

Return one block per causal relationship.
If no causal relationship is described in this chunk, return: NO_CKU
```

---

### Pass C — PKU extraction prompt (template)

```
You are extracting empirical claims from a scientific paper about AI agents.

Read the following text chunk:
---
[CHUNK TEXT]
---
Source: [PAPER FILENAME], [SECTION TITLE], page [PAGE NUMBER]

Your task: identify any CLAIM the authors make about what is true —
especially claims involving measurements, comparisons, contradictions,
correlations, or assertions about what exists or is possible.

For each claim found, fill in the following fields.
If a field cannot be filled from this chunk, write NULL.
Do not invent or infer beyond what the text states.

  CLAIM: (the proposition in one plain sentence, no hedging language)
  SUBJECT: (the concept the claim is about)
  CLAIM TYPE: (choose exactly one: quantitative / comparative /
               existence / contradiction / correlation)
  MAGNITUDE OR COMPARISON: (measured value or compared elements, or NULL)
  CONDITIONS: (scope or boundary conditions, or NULL)
  CONFIDENCE LEVEL: (choose exactly one: strong / moderate / weak)
  CONFIDENCE BASIS: (why you assigned this level, 1-2 sentences)
  LINKED CLAIM: (only for contradiction or correlation — describe the
                 conflicting or correlated claim, or NULL)
  SOURCES: [PAPER FILENAME], [SECTION TITLE], page [PAGE NUMBER]

Return one block per claim.
If no empirical claim is made in this chunk, return: NO_PKU
```

---

## Stage 3 — Automatic validation

After all three passes complete for all chunks, each extracted unit is validated
automatically before being accepted into the layer.

### Checks performed

| Check | What it verifies | On failure |
|---|---|---|
| Required fields present | No required field is NULL | Flag for human review |
| Vocabulary compliance | Relation type, Claim type, Confidence values match the defined vocabulary exactly | Flag for human review |
| Source format | Source field contains paper filename + section + page | Flag for human review |
| Definition length | OKU definitions are 1–3 sentences | Flag for human review |
| Mechanism length | CKU mechanisms (when present) are 1–3 sentences | Flag for human review |
| Claim length | PKU claims are exactly one sentence | Flag for human review |

### Validation output

Each unit receives a status:
- **ACCEPTED** — passed all checks, enters the layer
- **FLAGGED** — failed one or more checks, enters a review queue with the reason noted

Flagged units are not discarded — they are held pending human review.
The layer is populated only with ACCEPTED units until review resolves the flags.

---

## Stage 4 — Reconciliation pass

After all three layers are populated with ACCEPTED units, the reconciliation pass
identifies concepts that appear across layers and creates anchor nodes.

This pass runs once per paper, after extraction is complete.

### Step 4a — Concept inventory

Collect all concept labels from all three layers:
- OKU labels (and aliases)
- CKU Cause and Effect labels
- PKU Subject labels

Each concept is paired with its **source sentence** (the sentence from the paper
in which it appears, taken from the Source field context).

### Step 4b — Role-tagged embedding

For each concept, construct an embedding input string:

```
[ROLE] source sentence containing the concept
```

Where ROLE is one of:
- `[CONCEPT]` — from an OKU
- `[CAUSE]` — from a CKU Cause field
- `[EFFECT]` — from a CKU Effect field
- `[SUBJECT]` — from a PKU Subject field

Embed each string using **Nomic** (local embedding model, runs on M2 Max).

### Step 4c — Pairwise similarity and flagging

Compute cosine similarity between all concept embedding pairs across layers
(not within the same layer — within-layer duplicates are a separate concern).

Apply two thresholds (exact values to be calibrated in the design experiment):

| Similarity range | Action |
|---|---|
| Above HIGH_THRESHOLD | Flag as **probable same concept** → human review |
| Between MID and HIGH | Flag as **possible related concept** → human review |
| Below MID_THRESHOLD | Treat as distinct → no anchor node |

### Step 4d — Human review of flagged pairs

For each flagged pair, the human reviewer decides:

| Decision | Action |
|---|---|
| **Merge** | Same concept, different labels → create one anchor node, add the secondary label as an alias in the OKU |
| **Link** | Related but distinct → create separate anchor nodes, note the relationship |
| **Separate** | False positive → no anchor node, mark as reviewed |

### Step 4e — Anchor node creation

For each confirmed match (after human review), create an ANC entry:
- Assign canonical label (the OKU label takes precedence if one exists)
- Populate pointers to each layer where the concept appears
- Set layer coverage flags

---

## What is out of scope for version one

- Tables and figures (text only)
- Cross-paper reconciliation (each paper is processed independently)
- Automated threshold calibration (thresholds set manually after the chunk experiment)
- Real-time extraction (batch only)

---

## Summary of design decisions governing this process

| Decision | Reference |
|---|---|
| Chunk size is experimental | DD-013 |
| Three focused passes, not one multi-task pass | DD-002 (consequence) |
| Automatic validation before layer entry | DD-014 |
| Layers built independently, anchor nodes deferred | DD-015 |
| Reconciliation uses semantic similarity with thresholds | DD-016 |
| Embedding input is sentence + role tag | DD-017 |
