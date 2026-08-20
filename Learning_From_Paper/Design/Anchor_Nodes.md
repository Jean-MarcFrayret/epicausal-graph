# Anchor Node Schema

Anchor nodes are not Knowledge Units — they contain no knowledge.
They are a cross-layer directory: a shared concept identifier with pointers
into each layer where that concept appears.

Think of an anchor node as a switchboard: you arrive with a concept name,
it tells you exactly where to go.

---

## ANCHOR NODE (ANC)

| Field | Description | Type | Required |
|---|---|---|---|
| **ID** | Unique identifier, auto-generated | Short code (e.g. ANC-0011) | Yes |
| **Canonical label** | The single agreed-upon name for this concept across all layers — the shared key | Short text | Yes |
| **Ontology pointer** | The OKU where this concept is defined structurally. Empty if not yet defined. | Link to one OKU, or empty | No |
| **Causal pointers** | All CKUs where this concept appears as Cause or Effect, with role noted | List of (CKU link, role: Cause/Effect) | No |
| **Proposition pointers** | All PKUs where this concept is the Subject of a claim | List of PKU links | No |
| **Layer coverage** | Which layers this concept currently appears in (auto-derived) | Ontology: yes/no, Causal: yes/no, Propositions: yes/no | Yes |

---

## The rule for creating an anchor node

An anchor node is created when:
1. A concept appears in **more than one layer**, OR
2. The extraction process identifies a concept **likely to appear in multiple layers**,
   even if only one layer has been populated yet

Anchor nodes can be created **speculatively** — pointer fields stay empty until
that layer is populated. This prevents orphaned units that cannot be found
by cross-layer navigation.

---

## Granularity rule

Every concept that has its own OKU gets its own anchor node — including child concepts.
`Episodic Memory` and `Short-term Episodic Memory` are separate anchor nodes because
each may independently participate in causal links or propositions.

Their relationship is already captured in the OKU hierarchy (parent/child fields),
so the anchor layer does not need to repeat it. The anchor layer only tracks
*where* a concept lives across layers, not *how* concepts relate to each other.

---

## Example

```
ANC-0011
  Canonical label:      Episodic Memory
  Ontology pointer:     OKU-0042
  Causal pointers:      CKU-0017 (as Effect), CKU-0023 (as Cause)
  Proposition pointers: PKU-0008, PKU-0015
  Layer coverage:       Ontology: yes | Causal: yes | Propositions: yes
```

```
ANC-0012
  Canonical label:      Short-term Episodic Memory
  Ontology pointer:     OKU-0043
  Causal pointers:      (empty)
  Proposition pointers: PKU-0019
  Layer coverage:       Ontology: yes | Causal: no | Propositions: yes
```

---

## Design decisions

- Each concept at each granularity level gets its own anchor node (DD-010)
- Anchor nodes are intentionally content-free — all knowledge lives in the KU layers
- Pointer fields are nullable — speculative anchor nodes are valid and useful
*(See DD-004, DD-010)*
