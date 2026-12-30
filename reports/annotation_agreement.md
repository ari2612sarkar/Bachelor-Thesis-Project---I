# Annotation agreement vs. gold set

- Gold records: **39**
- Model records: **10**
- Compared (overlap): **8**
- Prompt version: **v1**

## Gates

| Gate | Threshold | Actual | Pass |
|---|---|---|---|
| Weakest categorical field | >= 0.75 | 0.12 | NO |
| Deity precision | >= 0.85 | 1.00 | yes |

## Per-field agreement

Set-valued fields are scored by Jaccard overlap; numeric axes count as
agreeing when within 20% of the scale. Free-text fields are excluded —
two correct descriptions of one painting share no exact string.
Fields marked `open` have no controlled vocabulary, so low agreement
there reflects wording drift rather than disagreement about the image.

| Field | Compared | Agreement | |
|---|---:|---:|---|
| `condition_flags` | 8 | 0.12 | **below gate** |
| `flora` | 8 | 0.17 | open |
| `architecture` | 8 | 0.25 | open |
| `objects` | 8 | 0.31 | open |
| `border_style` | 8 | 0.38 | **below gate** |
| `detail_density` | 8 | 0.38 | **below gate** |
| `figure_activity` | 8 | 0.39 | **below gate** |
| `animals` | 8 | 0.48 | open |
| `pigment_type` | 8 | 0.50 | **below gate** |
| `fill_technique` | 8 | 0.50 | **below gate** |
| `background_treatment` | 8 | 0.50 | **below gate** |
| `subject_category` | 8 | 0.50 | **below gate** |
| `gender_cues` | 8 | 0.55 | **below gate** |
| `line_style` | 8 | 0.62 | **below gate** |
| `composition` | 8 | 0.62 | **below gate** |
| `human_figure_count_bucket` | 8 | 0.62 | **below gate** |
| `motif_conformity` | 8 | 0.62 | **below gate** |
| `motif_tags` | 8 | 0.72 | **below gate** |
| `support_medium` | 8 | 0.75 |  |
| `palette_family` | 8 | 0.75 |  |
| `symmetry` | 8 | 0.75 |  |
| `figure_stylisation` | 8 | 0.75 |  |
| `gender_determinable` | 8 | 0.75 |  |
| `epic_source` | 8 | 0.75 |  |
| `ritual_function` | 8 | 0.75 |  |
| `line_conformity` | 8 | 0.75 |  |
| `border_present` | 8 | 0.88 |  |
| `perspective` | 8 | 0.88 |  |
| `religious_tradition` | 8 | 0.88 |  |
| `palette_conformity` | 8 | 0.88 |  |
| `composition_conformity` | 8 | 0.88 |  |
| `style_alignment_score` | 8 | 0.88 |  |
| `line_weight_uniformity` | 8 | 1.00 |  |

## Deity identification

- True positives: **2**
- False positives (invented): **0**
- False negatives (missed): **0**
- Precision: **1.00**  (the gate)
- Recall: **1.00**  (informational — misses are cheap to fix in review)

## Action required

These fields did not clear the gate. Reword the prompt for them, or drop
them from the schema — shipping a field the model cannot judge adds
label noise while looking like data.

- `condition_flags` (0.12)
- `border_style` (0.38)
- `detail_density` (0.38)
- `figure_activity` (0.39)
- `pigment_type` (0.50)
- `fill_technique` (0.50)
- `background_treatment` (0.50)
- `subject_category` (0.50)
- `gender_cues` (0.55)
- `line_style` (0.62)
- `composition` (0.62)
- `human_figure_count_bucket` (0.62)
- `motif_conformity` (0.62)
- `motif_tags` (0.72)
