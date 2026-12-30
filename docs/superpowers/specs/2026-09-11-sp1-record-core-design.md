# SP1 — Annotation Record Core (design)

_Status: approved 2026-09-11. Supersedes nothing; `scripts/annotate` (Phase 2) stays runnable._

## 1. Problem

Phase 2 stores one **flat record per image**: a dict of `field -> {value, source,
confidence}`. A flat record has nowhere to put disagreement. If a second
annotator judges `line_style` differently, one value overwrites the other, and
an expert label can be silently replaced by a later model run.

The research question — separating semantic content, style, tradition, artist,
historical evolution, modern innovation and visual lineage — depends on
*keeping* disagreement, weighting annotators unequally, and being able to say
"unknown" without fabricating a number. None of that is expressible in a flat
record.

## 2. Three objects

**`ImageRecord`** — immutable identity from Phase 1. Carries no annotation truth.

**`Claim`** — the atomic unit and the only source of truth. One annotator's
assertion about one field of one image. Append-only; never mutated, never
deleted.

**`ResolvedField`** — derived state, regenerable at any time from
`claims + catalogue + registry + resolver config + resolver version`.
Never the source of truth.

### 2.1 Claim identity (Modification 2)

```
claim_id = sha1(
    image_id | field | canonical_value | annotator_id | run_id | schema_version
)
```

`canonical_value` is `json.dumps(value, sort_keys=True, separators=(",",":"),
ensure_ascii=False)` over a normalised value (floats rounded to 6 dp, sets
sorted). Consequences:

- Two annotators asserting different values coexist — different `annotator_id`
  *and* different `canonical_value`.
- The same annotator re-asserting the same value in the same run yields the
  same `claim_id`, so the write is idempotent and detectable as a duplicate.
- The same annotator *changing its mind* in a later run yields a new
  `claim_id`; both claims survive.

### 2.2 Claim value typing (Modification 1)

`Claim.value` stays `Any` in Pydantic. Its type and domain are enforced by the
**field catalogue**, which is authoritative. Python does not re-declare field
domains. `validate_claim(claim, catalogue)` dispatches on the field's declared
`kind`:

| kind | domain | check |
|---|---|---|
| `enum` | inline list or `vocab://file.key` | membership |
| `enum_list` | as above | every element a member |
| `registry_ref` | `traditions` / `artists` | key exists in registry |
| `score_unit` | `[0,1]` | numeric, in range |
| `score_100` | `[0,100]` | numeric, in range |
| `int` / `float` | optional min/max | type + range |
| `bool` / `str` | — | type |
| `year` | min/max year | int in range, plus temporal-safety rule |
| `semantic_entries` | — | `list[SemanticEntry]` |
| `artist_similarities` | — | `list[ArtistSimilarity]`, artist refs valid |
| `color_entries` | — | `list[ColorEntry]` |

A claim whose value fails its declared domain is **rejected**, recorded in the
ingestion/validation report, and never written to `claims.jsonl`.

### 2.3 ResolvedField auditability (Modification 4)

```python
field, value, status, confidence,
supporting: list[claim_id], dissenting: list[claim_id],
source_claim_ids: list[claim_id],        # every claim considered
weights_used: dict[claim_id, float],
resolution_method: ResolutionMethod,
resolution_reason: str,
resolver_version: str,
resolved_at: datetime
```

`ResolutionMethod` is one of `WEIGHTED_CONSENSUS`, `EXPERT_RESOLUTION`,
`SINGLE_HIGH_CONFIDENCE`, `INSUFFICIENT_EVIDENCE`, `MODEL_CONFLICT`,
`EXPERT_CONFLICT`, `CAPABILITY_GATE`, `UNKNOWN`.

## 3. Field catalogue

`engine/catalogue/fields.yaml` + `engine/catalogue/traditions.yaml`. Data, not
code. The string "warli" does not appear in `engine/*.py`.

Each field declares `name, block, kind, domain, claimable_by,
evidence_required, unknown_policy`, and optionally `capability_gate`.

`claimable_by` is the enforcement point for provenance rules: a `MODEL` claim
on a `METADATA`-only field (e.g. `date_source`, `source_url`) is rejected.

### 3.1 Orthogonal axes

`tradition_id`, `membership_category` and `temporal_bucket` are independent
fields with independent confidence and evidence. They are never merged.
`tradition=warli, category=TRADITION_INSPIRED_NON_MEMBER` and
`tradition=unknown, category=CONTEMPORARY_INNOVATION` are both representable.

### 3.2 Semantic / visual separation

Every semantic field is a list of `SemanticEntry`:

```
identity, identity_confidence, representation_mode, representation_evidence
```

`horse + naturalistic-modelled` vs `horse + geometric-symbolic` is the core
experiment; `identity` and `representation_mode` are never collapsed.

### 3.3 Capability gates

```yaml
capability_gate:
  requires: {min_artists: 3, min_works_per_artist: 5}
  reason_code: CAPABILITY_GATE_ARTIST_REGISTRY_TOO_SMALL
```

When unmet, the field resolves to `UNKNOWN_INSUFFICIENT_EVIDENCE` with
`resolution_method = CAPABILITY_GATE` and the reason code. Statistics report it
as an unsupported objective. Nothing is fabricated.

### 3.4 Temporal safety

`date_source` is one of `CATALOGUE_DATE`, `INSCRIPTION`, `SCHOLARLY_SOURCE`,
`STYLISTIC_INFERENCE`, `FILE_UPLOAD_DATE`, `UNKNOWN`.

`FILE_UPLOAD_DATE` may never populate `estimated_year`. 192 of 369 Phase 1
records carry a Wikimedia *upload* date in `year` (values up to 2026); they
ingest as `estimated_year=None, date_source=FILE_UPLOAD_DATE,
temporal_confidence=0.0`. The record stays usable; temporal analysis is not
contaminated.

### 3.5 Authenticity safety

`authenticated`, `is_authentic`, `is_genuine` are rejected **at catalogue
load**. Only `visual_lineage_consistency`, `historical_consistency`,
`provenance_strength`, `artist_consistency` exist. No binary authenticity claim
is representable.

## 4. Reconciler

One class; all policy in `engine/reconciliation/resolver.yaml`.

Per field: gather claims, apply the capability gate, weight each claim, group by
canonical value, pick the winning group, assign a status.

**Weight** = `annotator_prior * reliability * confidence_factor *
evidence_factor`. Reliability comes from the annotator registry, calibrated
against gold; it is never hard-coded in logic.

**Expert conflict (Modification 3).** An expert *disagreeing* is not by itself
an expert conflict. `EXPERT_CONFLICT` requires all of:

1. the dissenting claim comes from a verified expert annotator type,
2. that claim's own weight exceeds `expert_conflict.min_expert_weight`,
3. its value **materially** differs from the winning value — for enums, a
   different member; for scores, a gap beyond the field's `material_delta`,
4. the expert's weighted share exceeds `min_share` of the total.

So `AI:warli@0.91` vs `expert:warli@0.60` is agreement with differing certainty
(resolves as `EXPERT_RESOLUTION`, expert value wins, no conflict).
`AI:warli@0.91` vs `expert:gond@0.95` is a substantive conflict (resolves as
`EXPERT_CONFLICT`, status `EXPERT_REVIEW_REQUIRED`). Raw claims are untouched
either way.

`MODEL_CONFLICT` is the same test between two non-human annotators, giving
`ADJUDICATION_REQUIRED`.

Confidence policy (config, not code): `>=0.85` accept candidate, `0.60-0.85`
`REVIEW`, `<0.60` `HUMAN_REQUIRED`.

## 5. Expert weighting

`engine/provenance/annotators.yaml` holds per-annotator
`annotator_type, expertise_score, historical_knowledge_score,
tradition_specific_score, consistency_score, agreement_score,
confidence_calibration, prior_weight`.

Priors ship as sensible starting values. `calibrate` measures agreement against
the gold set per field, writes measured scores to a *separate*
`annotators.calibrated.yaml`, and leaves priors and every raw claim untouched.

## 6. Ingestion

| Input | Annotator | Method |
|---|---|---|
| `metadata.csv` | `phase1-metadata@v1` | `METADATA` |
| `annotations/folk.jsonl` | `groq-qwen3.6-27b@v1` | `MODEL` / `DERIVED` |
| `annotations/gold/*_gold.jsonl` | `human-gold@v1` | `HUMAN` |

Flat records carry no disagreement, and ingestion does not invent any: each
flat field becomes exactly one claim with accurate provenance. `derived` fields
ingest as `DERIVED`, not `MODEL`. `annotations/audit/exclusions.txt` is
honoured. Rejected fields are reported, never silently dropped.

## 7. Outputs

```
annotations/engine/
  claims.jsonl            append-only source of truth
  resolved.jsonl          derived
  review_queue.jsonl      derived
  conflicts.jsonl         derived
  human_required.jsonl    derived
  statistics.json         derived
  ingestion_report.md     derived
  validation_report.md    derived
  records/<image_id>.json derived view: identity | claims | resolved | gates
```

Every derived file carries `resolver_version` and `schema_version`.

## 8. Validation

Sixteen named checks (schema, field domain, `claimable_by`, evidence, ranges,
enums, registry refs, claim-id determinism, duplicates, provenance, temporal
safety, banned authenticity vocabulary, capability gates, impossible
combinations, malformed JSON, missing mandatory metadata). Each finding has a
severity and a stable code.

## 9. Out of scope for SP1

Embeddings, CNN training, HuggingFace/Kimi/Nemotron adapters, recommendation,
hard-negative generation, agentic orchestration. Those are SP2-SP4.

## 10. Known limitation carried forward

The current dataset cannot supervise artist similarity (2 named artists) or
membership categories B/C/D (no members). SP1's job is to make that *visible
and machine-checkable* through capability gates, not to hide it.
