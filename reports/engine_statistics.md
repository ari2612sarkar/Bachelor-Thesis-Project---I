# Dataset statistics

_Generated 2026-09-12T12:36:20Z, schema `sp1.0`, resolver `r1.0`._

## Totals

- Images: **734** (0 flagged excluded)
- Claims: **5482**
- Catalogue fields: **108**, with at least one claim: **49**
- Resolved field instances: **5234**

## Field availability

Three different facts, kept apart.

| State | Fields |
|---|---:|
| resolved | 21 |
| unsupported (capability gate unmet) | 4 |
| not available (nobody has claimed it) | 55 |
| available but unresolved | 28 |

### Unsupported objectives

These fields cannot be answered by the present corpus. No value is produced for them and none is guessed.

| Field | Reason | Detail |
|---|---|---|
| `membership_category` | `CAPABILITY_GATE_MEMBERSHIP_CATEGORIES_UNPOPULATED` | needs >=5 images per category; short: CONTEMPORARY_TRADITIONAL=0, CONTEMPORARY_INNOVATION=0, TRADITION_INSPIRED_NON_MEMBER=0 |
| `artist_similarity_scores` | `CAPABILITY_GATE_ARTIST_REGISTRY_TOO_SMALL` | needs 3 artists with >=5 works, have 1 (registry names 3) |
| `artist_similarity_confidence` | `CAPABILITY_GATE_ARTIST_REGISTRY_TOO_SMALL` | needs 3 artists with >=5 works, have 1 (registry names 3) |
| `artist_consistency` | `CAPABILITY_GATE_ARTIST_REGISTRY_TOO_SMALL` | needs 3 artists with >=5 works, have 1 (registry names 3) |

## Resolution

| Status | Fields |
|---|---:|
| `ACCEPTED` | 5125 |
| `EXPERT_REVIEW_REQUIRED` | 99 |
| `HUMAN_REQUIRED` | 6 |
| `ADJUDICATION_REQUIRED` | 4 |

- Fields carrying dissent: **132**
- Unresolved: **109**
- Conflicts (adjudication or expert review): **103**
- Expert disagreements: **99**

## Claims per annotator

| Annotator | Claims |
|---|---:|
| `phase1-metadata@v1` | 4815 |
| `groq-qwen3.6-27b@v1` | 305 |
| `human-gold@v1` | 236 |
| `phase2-derived-gold@v1` | 86 |
| `phase2-derived@v1` | 40 |

## Confidence distribution

| Band | Claims |
|---|---:|
| 0.00-0.40 | 3 |
| 0.60-0.85 | 363 |
| 0.85-1.00 | 650 |
| unstated | 4466 |

## Coverage

- Traditions represented: **12**
- Named artists: **3**
- Images with a date describing the ARTWORK: **121**
- Images without one: **613**

| Tradition | Images |
|---|---:|
| mughal | 365 |
| kalighat | 100 |
| pattachitra | 61 |
| madhubani | 58 |
| kalamkari | 55 |
| warli | 36 |
| gond | 21 |
| pichwai | 17 |
| phad | 12 |
| saura | 4 |
| bhil | 3 |
| cheriyal | 2 |

| Date source | Images |
|---|---:|
| `UNKNOWN` | 333 |
| `FILE_UPLOAD_DATE` | 280 |
| `CATALOGUE_DATE` | 121 |

## Inter-annotator agreement

| Pair | Compared | Agreement |
|---|---:|---:|
| groq-qwen3.6-27b@v1 vs human-gold@v1 | 201 | 0.62 |
| phase2-derived-gold@v1 vs phase2-derived@v1 | 16 | 0.94 |
