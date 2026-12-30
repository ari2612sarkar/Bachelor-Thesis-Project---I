# Label Studio review

Model output arrives here as **predictions**, so review is accept-or-correct,
not type-from-scratch.

## Setup

```bash
pip install label-studio
# Point Label Studio at the image files (adjust the path to your checkout):
$env:LOCAL_FILES_SERVING_ENABLED = "true"
$env:LOCAL_FILES_DOCUMENT_ROOT = "D:/BTP 1"
label-studio start
```

1. Create a project per style (the labelling configs are per-style because the
   motif vocabulary differs).
2. Settings -> Labeling Interface -> paste `labeling_config_<style>.xml`.
3. Import `folk_tasks.json` or `mughal_tasks.json`.
4. Review. Tasks are pre-sorted: flagged records first, then rare styles.

## What to check first

The `context` line above each image lists the flags that put it in front of you:

| Flag | What to check |
|---|---|
| `deity-weak-evidence` | The model named a deity without citing two visible attributes. Verify or clear it. |
| `palette-contradicts-derived` | The model's `palette_family` disagrees with the measured colours. |
| `alignment-midband` | Score landed in 40-60 — the model hedging. Commit to a judgement. |
| `gender-cue-missing` | It claimed gender was readable but cited no cue. |
| `rare-style-full-review` | Style has <=20 images; every one carries weight. |
| `json-repaired` | The response needed repair; treat the whole record with suspicion. |

## Export

Export as **JSON**, then merge:

```bash
python annotate_dataset.py --import-labelstudio path/to/export.json
```

Reviewer values overwrite model values and are recorded as `source: human`.
