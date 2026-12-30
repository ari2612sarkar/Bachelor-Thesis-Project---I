# Ingestion report

- Images read: **734**
- Images written: **734**
- Images marked excluded (audit): **0**
- Claims written: **0**
- Claims already present (idempotent re-run): **5482**
- Claims rejected by validation: **0**

## Per source

| Source | Annotator | Records | Skipped | Built | Written | Dup | Rejected |
|---|---|---:|---:|---:|---:|---:|---:|
| metadata.csv | `phase1-metadata@v1` | 369 | 0 | 2953 | 0 | 2953 | 0 |
| metadata_mughal.csv | `phase1-metadata@v1` | 365 | 0 | 1862 | 0 | 1862 | 0 |
| annotations/folk.jsonl | `(from record provenance)` | 10 | 0 | 338 | 0 | 338 | 0 |
| annotations/gold/folk_gold.jsonl | `human-gold@v1` | 32 | 0 | 315 | 0 | 315 | 0 |
| annotations/gold/mughal_gold.jsonl | `human-gold@v1` | 7 | 0 | 14 | 0 | 14 | 0 |

## Fields present in the source but not in the catalogue

Not discarded silently -- listed here so the catalogue can be widened or the omission accepted deliberately.

| Field | Occurrences |
|---|---:|
| `color_count_bucket` | 49 |
| `mean_value` | 49 |
| `is_low_chroma` | 49 |
| `edge_density` | 49 |
| `aspect_ratio` | 49 |
| `line_weight_uniformity` | 18 |
| `border_present` | 18 |
| `religious_tradition (no cited evidence available on this record -- cultural interpretation must have evidence, so this value is left unclaimed rather than asserted without one)` | 2 |
| `epic_source (no cited evidence available on this record -- cultural interpretation must have evidence, so this value is left unclaimed rather than asserted without one)` | 2 |
| `(null human fields skipped: 912 -- unfilled worksheet entries, not judgements of 'cannot tell')` | 1 |
| `(null human fields skipped: 336 -- unfilled worksheet entries, not judgements of 'cannot tell')` | 1 |

## Notes

- No exclusions.txt found. Phase 2's audit flagged suspects but the exclusion list has not been written yet (`--audit-apply`), so no image is currently marked excluded.
- 3 artist(s) recognised from museum catalogue records and written to artists.generated.yaml. Attribution from upload-site 'Artist' fields is refused: that field names the photographer or uploader, not the painter.
- Flat Phase 2 records carry one opinion per field, so each field became exactly one claim. No disagreement was synthesised; where the model and the gold set differ, that disagreement was already present in two files that had no way to be compared.
