# Indian Folk Art Dataset — Collector (Phase 1)

A modular, production-quality pipeline that builds a **research-grade dataset of
Indian folk-art images** from *trusted* museum and cultural sources, with full
provenance metadata, quality filtering, multi-algorithm de-duplication, parallel
resumable downloads, and coverage reporting.

> **Scope (Phase 1):** dataset curation only. This project **does not** train
> models, classify, run inference, or build embeddings. It focuses entirely on
> collecting authentic, high-quality images and complete metadata — because
> data quality matters far more than quantity for the downstream research
> (style recognition, authenticity scoring, recommendation, explainable AI,
> historical-evolution analysis).

---

## 1. What it collects

Eleven folk-art styles, three of them split into `historical/` and `modern/`:

| Style | Region | Era split |
|---|---|---|
| Warli | Maharashtra | ✅ historical / modern |
| Madhubani (Mithila) | Bihar | ✅ |
| Gond | Madhya Pradesh | ✅ |
| Pattachitra | Odisha / West Bengal | — |
| Kalamkari | Andhra / Telangana | — |
| Phad | Rajasthan | — |
| Bhil | MP / Rajasthan | — |
| Saura | Odisha | — |
| Cheriyal | Telangana | — |
| Kalighat | West Bengal | — |
| Pichwai | Rajasthan (Nathdwara) | — |

**Target:** 400–500 images overall, 50–100 per style. If authentic images are
scarce for a style, the pipeline collects *fewer* rather than lowering quality.

---

## 2. Sources & trust tiers

Only trusted sources are used. Priority follows the brief's star ratings:

| Source | Tier | Key needed | Authenticity | Notes |
|---|---|---|---|---|
| Metropolitan Museum of Art (Open Access) | ★★★★★ | no | High | CC0 public-domain objects only |
| Cleveland Museum of Art (Open Access) | ★★★★★ | no | High | CC0 only |
| Art Institute of Chicago | ★★★★★ | no | High | public-domain, IIIF images |
| Victoria & Albert Museum | ★★★★★ | no | High | **pre-1900 (out-of-copyright) only**; style allowlist (see below) |
| Smithsonian Open Access | ★★★★★ | **yes** (free) | High | disabled by default; add key in config |
| Wikimedia Commons | ★★☆☆☆ | no | Medium | **only** when an original source is cited; free licences only |

The **V&A** needs two guards because, unlike the Met/Cleveland/AIC, its collection
is not blanket open-access and its historical Indian holdings are mostly court
paintings: (1) it is restricted to works produced **before `public_domain_before`**
(default 1900), which are public domain by age; and (2) a `styles_allow` list
(default `kalighat, kalamkari, pattachitra, pichwai`) limits it to styles whose
pre-1900 V&A holdings are genuinely *in-style*. The excluded tribal-revival
styles (warli/gond/bhil/…) only match Mughal/Rajput paintings that *depict* those
communities — right subject, wrong style — so V&A relevance keys on an object's
identity fields (style/type/technique), never its subject description.

Sources explicitly **never** used: Pinterest, Instagram, Facebook, random
blogs, wallpaper sites, AI-generated galleries, watermarked commercial images.

Sources are queried in star-priority order, so trusted museums fill each style
first and Commons is a documented fallback for styles the museums under-cover.

> **Wikimedia access note:** Wikimedia enforces a [User-Agent policy](https://meta.wikimedia.org/wiki/User-Agent_policy)
> — a bot UA without a contact URL/email is hard-blocked with `HTTP 429` on
> *every* request (no amount of rate-limiting helps). `config.yaml` ships a
> compliant `user_agent`; replace its URL with your own project page or email
> for full compliance. Museum APIs have no such requirement.

---

## 3. Directory layout

```
dataset/
    warli/        historical/  modern/
    madhubani/    historical/  modern/
    gond/         historical/  modern/
    pattachitra/  kalamkari/  phad/  bhil/  saura/
    cheriyal/     kalighat/   pichwai/
metadata/         <style>.csv  (per style)  +  _manifest.jsonl (resume state)
logs/             collector.log  +  run_<timestamp>.log
reports/          dataset_summary.md  +  duplicates.md
scripts/          the collector package (see below)
metadata.csv      master CSV of every accepted image (project root)
config.yaml       all styles, sources, filters, targets
download_dataset.py   CLI entry point
```

Filenames follow `<style>_NNNN.<ext>` (e.g. `kalighat_0007.jpg`), numbered per
style and never reused across runs.

---

## 4. Install & run

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate     Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

python download_dataset.py                     # full collection
python download_dataset.py --styles warli gond # only some styles
python download_dataset.py --dry-run           # count candidates, download nothing
python download_dataset.py --report-only       # rebuild reports from metadata.csv
python download_dataset.py --verbose           # debug logging
```

**Requirements:** Python 3.12 (developed/tested on 3.11 too). Core deps:
requests, beautifulsoup4, pandas, Pillow, ImageHash, PyYAML, tqdm. Selenium /
Playwright are optional and only needed if you add a JS-gated portal source.

The run is **resume-safe**: every processed record (accepted, rejected, or
duplicate) is logged to `metadata/_manifest.jsonl`, and `metadata.csv` is
flushed periodically. Re-running continues where it left off and never
re-downloads or duplicates an image.

---

## 5. Metadata schema

Every accepted image produces one row in `metadata.csv` and its per-style CSV,
with these columns:

`image_id, filename, style, substyle, era, artist, artist_known, title, year,
estimated_year, century, historical_period, region, state, country, museum,
collection, source, source_type, source_url, image_url, license, authenticity,
resolution, width, height, file_size, format, sha256, phash, ahash, dhash,
download_date, local_path, notes`

`year`/`century`/`historical_period` are derived from each source's date string
(ranges are averaged; "19th century" → mid-century). `era` (historical vs
modern) applies only to era-split styles and uses the `historical_before_year`
threshold in `config.yaml`.

### Authenticity scoring

| Situation | Grade |
|---|---|
| Government / official museum collection | **High** |
| Official artist / artisan organisation | **High** |
| Research paper / academic repository | **High** |
| Wikimedia Commons *with* a cited source | **Medium** |
| Commons without a cited source / unknown site | **Low** (rejected by default) |

---

## 6. Quality filters & duplicate detection

**Rejected automatically** (algorithmic):
- resolution under **512 px** on the short side
- undecodable / corrupt files, tiny placeholders
- disallowed formats (only JPEG/PNG/TIFF/WEBP kept)
- extreme aspect ratios (banner strips / screenshots / poster crops)

**Rejected by source trust** (see *Honest limitations* below): heavy watermarks,
AI-generated images, cartoons, memes, posters. Trusted museum open-access
collections do not host such material, so source selection is the primary
guard here rather than a fragile pixel classifier.

**Duplicate detection** uses four signals:
- **SHA256** — exact byte duplicates
- **pHash** (perceptual), **aHash** (average), **dHash** (difference)

Exact matches and near-matches (pHash Hamming distance ≤ `phash_max_distance`,
default 6) are rejected and listed in `reports/duplicates.md`. The dedup index
is seeded from existing metadata on start-up, so duplicates are caught across
runs, not just within one.

---

## 7. Reports

`reports/dataset_summary.md` (regenerable via `--report-only`) covers: total
images, images per style / museum / source, average resolution, duplicate
count, missing-metadata audit, and coverage by century, region and artist.
`reports/duplicates.md` lists every rejected duplicate with the kept image and
the detection method.

---

## 8. Extending the pipeline

**Add a new style** — add a block under `styles:` in `config.yaml` (queries +
keywords + region). No code change.

**Add a new source** — create a small adapter in `scripts/sources/` subclassing
`SourceAdapter` (implement `search()` to yield `Candidate` objects), register it
in `scripts/sources/registry.py`, and enable it in `config.yaml`. Everything
downstream (download, filter, hash, dedup, metadata, reports) is reused
unchanged.

Package layout:

```
scripts/
  config_loader.py   logging_setup.py   models.py
  authenticity.py    image_filters.py   dedup.py
  downloader.py      metadata_store.py  reporting.py
  pipeline.py        sources/{base,met_museum,cleveland,art_institute,
                              smithsonian,wikimedia,registry}.py
```

---

## 9. Honest limitations

- **Watermark / AI / cartoon / meme / poster detection is trust-based, not
  pixel-based.** Reliable programmatic detection of these is an open problem;
  rather than ship a classifier that silently mislabels art, the pipeline relies
  on curated trusted sources (which don't publish such material) and records
  provenance so any item can be audited. Enabling lower-trust sources reintroduces
  this risk.
- **Coverage is uneven by style.** Western museums hold many Kalighat,
  Pattachitra, Kalamkari and Madhubani works but few Warli/Gond/Saura/Bhil/
  Cheriyal/Phad/Pichwai pieces; Wikimedia Commons (Medium authenticity) fills
  some of that gap. The summary report flags every style below the per-style
  minimum so the gaps are explicit, not hidden.
- **Style names collide with place / community names**, so the low-trust
  Commons source is filtered hard: a Commons file is accepted only if it names
  the style **and** reads as artwork (painting / art / scroll / mural …) **and**
  is not an obvious building / music / event photo (fort, temple, manuscript,
  dance …). Without this, e.g. *Khilashapur Fort* photos (the town of Cheriyal)
  or a French *"Gond d'une porte"* piano manuscript would slip in. Curated
  museum catalogues are clean and skip this extra gate.
- **Commons artist attribution is deliberately left blank.** The Commons
  "Artist" field is usually the photographer/uploader, not the artwork's
  creator, and folk works are typically anonymous or communal. Rather than
  misattribute, the uploader is recorded in `notes` as `commons_contributor`
  and `artist_known` is set False. Named artists in the dataset come from
  museum catalogues, which are reliable.
- **Highest-available vs practical resolution.** For sources offering multiple
  derivatives, a large-but-practical variant is preferred over 10 000 px+
  originals to keep the dataset a manageable size; all kept images remain well
  above the 512 px floor and the original record URL is stored for later
  re-fetch at full resolution.

---

---

## 10. Phase 2 — annotation

Phase 1's metadata is entirely **provenance** (source, museum, licence, year,
hashes). Phase 2 adds the **visual and iconographic** layer that style
recognition, alignment scoring, recommendation and evolution analysis actually
need. It reads Phase 1's CSVs and writes to `annotations/`; no Phase 1 artefact
is modified.

```bash
python annotate_dataset.py --preflight               # check before spending API calls
python annotate_dataset.py --styles warli --limit 5 --dry-run   # inspect prompts only
python annotate_dataset.py                           # full run, resumable
python annotate_dataset.py --export-labelstudio      # build human-review tasks
python annotate_dataset.py --import-labelstudio export.json
python annotate_dataset.py --agreement               # score against the gold set
python annotate_dataset.py --freeze v1               # snapshot + train/val/test splits
```

**Output:** `annotations/folk.jsonl` and `annotations/mughal.jsonl`, one JSON
object per image. Every field is wrapped as
`{value, source, confidence}` where `source` is `metadata` (copied from Phase 1),
`derived` (measured), `model` (vision model) or `human` (reviewer) — so any
claim in the table can be traced to whoever made it.

### Three design rules

**The model is never asked what style an image is.** Phase 1 established that
from the museum catalogue; the style is *injected* into the prompt and the model
observes against that style's canon. This is not precautionary. Shown a Warli
painting with no style context, `qwen/qwen3.6-27b` described the visual facts
accurately — white figures on terracotta, triangular bodies, linked dancers —
and then identified it as an East African Kanga textile. Observation is
reliable; identification is not.

**Deterministic before probabilistic.** Dominant colours, saturation, edge
density and aspect ratio are measured from the pixels, not guessed. They also
cross-check the model: if its `palette_family` contradicts the measured colours,
the record is flagged.

**Closed vocabularies.** Every categorical value comes from
`scripts/annotate/vocab/`, and deity identification is confirm-or-reject against
a per-style shortlist rather than open recall — with at least two visible,
cited attributes required before a deity may be named.

### The vocabularies

| File | Contents |
|---|---|
| `vocab/common.yaml` | Shared enums — technique, palette, composition, gender cues, review reasons |
| `vocab/styles.yaml` | Per-style canon, motif vocabulary, rubric anchors, and the *diagnostic* that separates each style from its most confusable neighbour (Warli/Saura, Gond/Bhil) |
| `vocab/deities.yaml` | Deity lexicon keyed by observable attributes, including folk deities museum catalogues never name — Pabuji, Palaghata, Idital, Pithora |

### Scoring

`style_alignment_score` (0–100) is **summed in code** from four 0–25 rubric axes
— line, palette, motif, composition. A model cannot calibrate an unanchored
0–100 scale; it can judge four anchored axes, and the decomposition is what
makes the score explainable.

### Review

Model output is exported to Label Studio as **predictions**, so review is
accept-or-correct rather than type-from-scratch. Tasks are pre-sorted so flagged
records and rare styles come first. Records are flagged when confidence is low,
a deity lacks two cited attributes, the score lands in the 40–60 hedge band, the
palette contradicts measurement, gender is claimed without a cue, the JSON
needed repair, or the style has ≤20 images.

### Contamination audit — run this before annotating

Phase 1 admitted an image if a trusted source held it and its catalogue record
named the style. That test cannot catch the two failures this dataset actually
has, both confirmed by inspection:

- **Right subject, wrong style.** `bhil_0002` is an 18th-century **Mewar court
  painting** — gouache and gold, naturalistic modelling, ruled border — that
  *depicts* a Maharana dressed as a Bhil. It is not Bhil folk art. This is the
  exact failure section 9 anticipated for the V&A; it arrived through the Met.
- **Not a painting at all.** `saura_0004` is a documentary photograph of an
  artist on his veranda. The Mughal collection contains photographs of tombs,
  forts and interiors, and one genuine **Albrecht Dürer engraving** (*The
  Crucifixion*, 1511).

```powershell
python annotate_dataset.py --audit          # rules over catalogue text, free
python annotate_dataset.py --audit-verify   # ask the model about flagged images
python annotate_dataset.py --audit-apply    # write exclusions.txt
```

Two tiers, cheapest first. Tier 1 applies the rules in
`scripts/annotate/vocab/audit_rules.yaml` to all 728 records at no API cost and
is deliberately over-inclusive. Tier 2 asks the vision model one narrow question
— *is this a reproduction of a painting, or a photograph of something else?* —
about the flagged images only. Narrow questions are what this model is reliably
good at, and restricting it to suspects keeps it affordable.

**Nothing is ever deleted.** The audit writes `annotations/audit/exclusions.txt`,
a plain list of image_ids that Phase 2 skips. Delete a line to reinstate an
image; no Phase 1 file is ever modified.

Rule precision matters and was tuned against real false positives: museums bind
folk paintings into albums of their own, so *"from a Kalighat album"* is
provenance, not a court format, while *"Folio from the Davis Album"* is a
collector's album and does signal court work. Likewise a bare "raja" is not
evidence of court origin — Kalighat painted rajas satirically. Before that
tuning the audit flagged 49% of Kalighat; after it, 0%.

### Running against Groq's free tier

Three settings in `config_annotate.yaml` are not optional — each was established
by a failure against the live API, not by guesswork:

| Setting | Why |
|---|---|
| `reasoning_effort: "none"` | `qwen/qwen3.6-27b` is reasoning-tuned. Its `<think>` block makes Groq's server-side JSON validation reject the entire generation (`HTTP 400 json_validate_failed`, empty output). `reasoning_format: "hidden"` fixes the validation but not the cost — the tokens are still generated and exhausted `max_tokens` before the JSON closed, giving the same 400. Disabling reasoning took completion tokens from ~1500 to **74**. |
| `image_max_edge: 512` | ~1.8k prompt tokens per call. Raising it multiplies run time against the token cap. |
| `min_request_interval: 14.0` | The account's limit is **8000 tokens/minute**, and that — not cost — governs the run. |

At roughly 7k tokens per image (two passes) against an 8000 TPM ceiling, a full
728-image run takes **several hours**. Runs are resumable, so work through it in
sittings with `--styles` / `--limit`; nothing is ever re-annotated.

### Honest limitations

- **The vision model is the weak link.** `qwen/qwen3.6-27b` is the only
  vision-capable model reachable on this project's Groq key — the Llama 4 models
  originally planned are not available on the account — and it is weakest
  exactly where the schema is most demanding: Indian iconography and folk-art
  terminology. Expect a higher correction rate on iconography than on visual
  form. The provider abstraction, the gold set and mandatory human review are
  what keep this from being fatal.
- **Confidence is self-reported and coarse.** The model is asked to *name* the
  fields it is unsure about (`_uncertain`) rather than score every field, because
  asking for a calibrated 0-1 value per field simply produced no confidence data
  at all. Unflagged fields get a fixed 0.85. Treat this as a triage signal for
  routing work to a reviewer, not as a calibrated probability.
- **`reasoning_effort: "none"` trades some judgement for throughput.** The rubric
  axes in particular are scored without deliberation. If gold-set agreement on
  those axes is weak, raise it to `"low"` and `max_tokens` to ~4096 — at a real
  cost in run time.
- **Gender is often genuinely undeterminable.** In Warli, Saura and Bhil work
  the human figure is reduced to triangles or sticks. The schema lets the model
  answer `gender_determinable: false`, and that is the correct answer there —
  forcing a guess would be the single largest source of silent label noise.
- **`support_medium` and `pigment_type` are inferred from a photograph** and
  should be treated as weak signals. Where a museum catalogue records the
  medium, that record is better evidence than anything read off the pixels.
- **The gold set must be built before the model runs.** Assembled afterwards, it
  is contaminated by having seen model output and will flatter the model.

---

*Phases 1–2 of a B.Tech project on AI-based folk-art style analysis. Prioritise
authenticity and metadata completeness over dataset size.*
# Bachelor-Thesis-Project---I
