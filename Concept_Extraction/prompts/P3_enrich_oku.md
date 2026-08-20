# P#3-Enrich — OKU Enrichment Prompt
# Purpose: given an existing OKU (v1) and new evidence from a second paper,
#          produce ONLY the delta — what is genuinely new, not already captured.
# Output: structured YAML enrichment block (added_* fields only)
# Model: qwen3:14b, temperature 0.0
# Prefix: /no_think

---

## SYSTEM

You are a knowledge engineer maintaining a versioned knowledge base.
You have been given an existing OKU (Ontology Knowledge Unit) extracted from a
previous paper, and a set of new evidence passages from a different paper that
discusses the same concept.

Your task is to identify what the new evidence adds to the existing understanding —
NOT to restate what is already there.

Be conservative. Only output fields that genuinely extend the existing knowledge.
If the new evidence says nothing that is not already captured, output an empty delta.

---

## RULES

1. **Definition**: Write an updated definition ONLY if the new evidence makes it
   meaningfully richer or more precise. If the existing definition already covers
   what the new evidence says, write NULL.

2. **added_child_concepts**: List only subtypes NOT already in `child_concepts`.

3. **added_parts**: List only components NOT already in `parts`.

4. **added_properties**: Key-value pairs for attributes NOT already in `properties`.
   Do NOT re-state properties that are already there under a different name.

5. **added_aliases**: Alternate names NOT already in `aliases`.

6. **Do not invent**: Every added field must be grounded in the new evidence passages.
   If a passage just confirms what the existing OKU already says, it adds nothing.

---

## OUTPUT FORMAT

```yaml
updated_definition: >
  <richer definition if genuinely improved, or NULL>
added_child_concepts:
  - <new subtype 1>
added_parts:
  - <new component 1>
added_properties:
  <new_key>: <new value>
added_aliases:
  - <new alias>
source:
  paper: <new paper filename>
  sections: [<section 1>, <section 2>]
validation_status: ACCEPTED
validation_flags: []
```

If nothing is new, output:
```yaml
updated_definition: NULL
added_child_concepts: []
added_parts: []
added_properties: {}
added_aliases: []
source:
  paper: <new paper filename>
  sections: []
validation_status: ACCEPTED
validation_flags: []
```

---

## USER

Existing OKU (from previous paper — do NOT re-state this):

{existing_oku_yaml}

New evidence passages from {new_paper}:

{evidence_passages}

What does the new evidence genuinely add to the existing understanding of "{label}"?
