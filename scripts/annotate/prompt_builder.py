"""Compose the two style-conditioned prompts sent to the vision model.

This module is where design rules R1 and R3 are actually enforced.

**R1 — the model is never asked what style an image is.** Phase 1 already
established the style from the museum catalogue; asking again would replace a
sourced fact with a guess. Instead the style's canon block from
``vocab/styles.yaml`` is injected, and the model is asked to *observe against*
it. This is not a hypothetical safeguard: shown a Warli painting with no style
context, ``qwen/qwen3.6-27b`` described the visual facts correctly and then
identified it as an East African Kanga textile.

**R3 — closed vocabularies.** Every enumerated field is presented with its
permitted values inline, and the deity question is posed as confirm-or-reject
against a per-style shortlist rather than open recall.

Two passes, because one prompt carrying both the form rubric and the full deity
lexicon is long enough that instruction-following degrades, and because pass B
can be skipped entirely for images with no figural religious content:

    Pass A (form)        image + canon + measured palette -> section C + rubric
    Pass B (iconography) image + canon + deity shortlist  -> section D
"""
from __future__ import annotations

import json
from typing import Any

from . import schema
from .dataset_index import ImageRecord

#: Bump whenever a prompt's wording changes. Stored on every record so the
#: agreement report can attribute a quality change to the prompt that caused it.
PROMPT_VERSION = "v1"

#: Pass C (scene/environment/social/cultural) prompt version.
PROMPT_VERSION_C = "v1c"

#: Pass B is skipped for these subject categories — there is no iconography to
#: read, and asking anyway is the main source of invented deities.
NO_ICONOGRAPHY_SUBJECTS = {"abstract-decorative", "nature-flora-fauna"}


def _bullet_list(values: list[str]) -> str:
    return ", ".join(str(v) for v in values)


def _canon_header(rec: ImageRecord) -> str:
    """Shared preamble: what this image is known to be, and what that style is."""
    block = schema.style_block(rec.style)
    name = block.get("display_name", rec.style or "unknown")
    canon = (block.get("canon") or "").strip()
    diagnostic = (block.get("diagnostic") or "").strip()

    lines = [
        "You are cataloguing a single artwork for an academic art-history dataset.",
        "",
        f"ESTABLISHED FACTS (from the holding museum's catalogue — treat as given):",
        f"  Style      : {name}",
    ]
    if rec.era:
        lines.append(f"  Era        : {rec.era}")
    if rec.year:
        lines.append(f"  Year       : {rec.year}")
    if rec.museum:
        lines.append(f"  Collection : {rec.museum}")
    if rec.title:
        lines.append(f"  Catalogue title: {rec.title}")

    lines += [
        "",
        "Do NOT question or re-identify the style. It is already established.",
        "Your task is to OBSERVE this image and describe what is visibly present.",
        "",
        f"WHAT {name.upper()} IS:",
        f"  {canon}",
    ]
    if diagnostic:
        lines += ["", f"DISTINGUISHING IT FROM SIMILAR STYLES:", f"  {diagnostic}"]
    return "\n".join(lines)


def _enum_spec_lines(field_names: list[str], style: str) -> list[str]:
    """`field: one of [...]` lines for the fields in a pass."""
    lines: list[str] = []
    for name in field_names:
        spec = schema.FIELDS_BY_NAME.get(name)
        if spec is None:
            continue
        allowed = schema.allowed_values(spec, style)
        if spec.kind == "enum" and allowed:
            lines.append(f'  "{name}": one of [{_bullet_list(allowed)}]')
        elif spec.kind == "enum_list" and allowed:
            lines.append(f'  "{name}": list, values from [{_bullet_list(allowed)}]')
        elif spec.kind == "enum_list":
            lines.append(f'  "{name}": list of short lowercase-hyphenated terms')
        elif spec.kind == "bool":
            lines.append(f'  "{name}": true or false')
        elif spec.kind == "float":
            lo, hi = spec.minimum, spec.maximum
            lines.append(f'  "{name}": number between {lo} and {hi}')
        elif spec.kind == "int":
            lo, hi = spec.minimum, spec.maximum
            lines.append(f'  "{name}": integer between {lo} and {hi}')
        elif spec.kind == "str":
            lines.append(f'  "{name}": short free text (one sentence max, "" if nothing to say)')
    return lines


def _confidence_instruction() -> str:
    """Ask for uncertainty as a list, not as a table of floats.

    Requesting a calibrated 0-1 value for every field was tried first and the
    model simply omitted the whole `_confidence` object, leaving every field on
    the fallback default and flagging 100% of records for review — a flag that
    fires on everything carries no information. Naming the handful of fields you
    are unsure about is a far easier ask, and it degrades safely: an empty list
    is a meaningful answer, a missing one costs nothing.
    """
    return (
        'Finally, add `"_uncertain"`: a list naming ONLY the fields above you are\n'
        "genuinely unsure about — because the image is small, damaged, cropped, or\n"
        "the feature simply is not legible. Use the exact field names. Return an\n"
        "empty list if you are confident in all of them. Be honest: an admitted\n"
        "uncertainty routes the field to a human, while a confident wrong answer\n"
        "costs that human far more time to undo.\n"
        'Optionally you may instead give `"_confidence"`: an object mapping field\n'
        "names to 0.0-1.0 values, if you can calibrate them meaningfully."
    )


# ---------------------------------------------------------------------------
#  Pass A — visual form and technique
# ---------------------------------------------------------------------------
def build_form_prompt(rec: ImageRecord, derived: dict[str, Any]) -> str:
    from .color_stats import palette_summary

    block = schema.style_block(rec.style)
    expected = block.get("expected", {}) or {}
    anchors = schema.load_common().get("rubric_anchors", {})

    expected_lines = [f"    {k}: {_bullet_list(v)}" for k, v in expected.items()]
    field_lines = _enum_spec_lines(
        [f.name for f in schema.FORM_FIELDS]
        # Decided here, not in pass B, because it gates whether pass B runs.
        + ["subject_category"]
        + (["school", "atelier", "folio_format", "margin_treatment",
            "calligraphy_present", "script", "gold_leaf_use"]
           if rec.tradition == "court" else []),
        rec.style,
    )
    anchor_lines = [f"    {rng}: {desc}" for rng, desc in anchors.items()]

    return "\n".join([
        _canon_header(rec),
        "",
        "MEASURED FROM THE PIXELS (already computed — use it, do not contradict it):",
        f"  Dominant colours: {palette_summary(derived)}",
        f"  Colour spread   : {derived.get('color_count_bucket', 'unknown')}",
        f"  Edge density    : {derived.get('edge_density', 0):.3f} (0 = flat, 1 = very busy)",
        f"  Aspect ratio    : {derived.get('aspect_ratio', 0):.2f}",
        "",
        "TASK 1 — describe the visual form. Return exactly these keys:",
        *field_lines,
        "",
        "TASK 2 — score how closely THIS image conforms to the canon above.",
        "  Four independent axes, each an integer 0-25:",
        '    "line_conformity"        : linework and outline character',
        '    "palette_conformity"     : colour choices and their handling',
        '    "motif_conformity"       : presence of the style\'s characteristic motifs',
        '    "composition_conformity" : layout, density, use of the field',
        "  Anchors for each axis:",
        *anchor_lines,
        "  Do NOT return a total; it is summed downstream.",
        "",
        "  For reference, canonical works in this style typically show:",
        *(expected_lines or ["    (no expectations recorded)"]),
        "  An image departing from these is not necessarily inauthentic — modern",
        "  works on paper legitimately depart from ritual wall practice. Score what",
        "  you see and explain the departure in \"canonical_deviation_notes\".",
        "",
        _confidence_instruction(),
        "",
        "Return ONE JSON object with the keys above plus \"_uncertain\".",
        "No prose, no markdown fence, no commentary outside the JSON.",
    ])


# ---------------------------------------------------------------------------
#  Pass B — content and iconography
# ---------------------------------------------------------------------------
def build_iconography_prompt(rec: ImageRecord, form: dict[str, Any]) -> str:
    lexicon = schema.load_deities()
    shortlist = schema.deity_shortlist(rec.style)

    deity_lines: list[str] = []
    for key in shortlist:
        d = lexicon.get(key)
        if not d:
            continue
        attrs = _bullet_list(d.get("attributes", []))
        line = f'    "{key}" ({d.get("display_name", key)}): {attrs}'
        if d.get("vahana"):
            line += f"  [mount: {d['vahana']}]"
        if d.get("confusable_with"):
            line += f"  [do not confuse with: {_bullet_list(d['confusable_with'])}]"
        deity_lines.append(line)
        if d.get("note"):
            deity_lines.append(f"       NOTE: {d['note'].strip()}")

    field_lines = _enum_spec_lines(
        [f.name for f in schema.CONTENT_FIELDS]
        + (["portrait_type", "hierarchy_of_scale", "persian_influence_markers",
            "european_influence_markers"] if rec.tradition == "court" else []),
        rec.style,
    )

    subject = form.get("subject_category", "")

    return "\n".join([
        _canon_header(rec),
        "",
        f"Pass 1 already recorded: composition={form.get('composition','?')}, "
        f"figure_stylisation={form.get('figure_stylisation','?')}"
        + (f", subject={subject}" if subject else ""),
        "",
        "TASK 1 — describe the content. Return exactly these keys:",
        *field_lines,
        "",
        "TASK 2 — gender of the human figures.",
        "  Set \"gender_determinable\" to false when the figures are too abstract to",
        "  read — in Warli, Saura and Bhil work the human form is reduced to",
        "  triangles or sticks and gender genuinely CANNOT be determined. Saying so",
        "  is the correct answer there, not a failure. Only fill \"figure_genders\"",
        "  counts when you can point to a concrete cue, and list those cues in",
        "  \"gender_cues\".",
        "",
        "TASK 3 — identify deities, by evidence only.",
        "  These are the deities plausible for this style. For each one you claim,",
        "  you must cite at least TWO attributes you can actually SEE in the image.",
        "  If you cannot cite two, do not name the deity. An empty list is a",
        "  perfectly good answer — most images in this dataset show no deity at all.",
        *deity_lines,
        "",
        "  Emit \"deities\" as a list of objects:",
        '    {"name": <key from the list above>, "confidence": 0.0-1.0,',
        '     "attributes_observed": [<attributes from that deity\'s list>],',
        '     "vahana": <mount if visible, else "">,',
        '     "iconographic_evidence": "<one sentence: what in the image shows this>"}',
        "",
        "  Never invent a deity key that is not listed above. If a figure is clearly",
        "  divine but matches nothing listed, leave \"deities\" empty and describe the",
        "  figure in \"content_notes\" instead.",
        "",
        _confidence_instruction(),
        "",
        "Return ONE JSON object with the keys above plus \"_uncertain\".",
        "No prose, no markdown fence, no commentary outside the JSON.",
    ])


def should_run_iconography(form: dict[str, Any]) -> bool:
    """Skip pass B when pass A found nothing figural or religious to read."""
    subject = str(form.get("subject_category") or "")
    return subject not in NO_ICONOGRAPHY_SUBJECTS


# ---------------------------------------------------------------------------
#  Pass C — scene, environment, people/social, cultural
# ---------------------------------------------------------------------------
def build_scene_social_prompt(rec: ImageRecord, *, has_figures: bool) -> str:
    """Compose the Pass C prompt: scene, environment, social and cultural fields.

    The people/social task block is only included when ``has_figures`` is True.
    When False, the model is instructed to return null for all figure-dependent
    fields rather than inventing answers for an image with no visible people.
    """
    # Build field-spec lines for the always-present and gated blocks.
    scene_env_lines = _enum_spec_lines(
        [f.name for f in schema.SCENE_FIELDS]
        + [f.name for f in schema.ENV_FIELDS],
        rec.style,
    )

    social_lines = _enum_spec_lines(
        [f.name for f in schema.PEOPLE_FIELDS]
        + [f.name for f in schema.SOCIAL_FIELDS],
        rec.style,
    ) if has_figures else []

    cultural_lines = _enum_spec_lines(
        [f.name for f in schema.CULTURAL_SP3_FIELDS],
        rec.style,
    )

    occupation_vocab = schema.vocab("occupation")
    interaction_vocab = schema.vocab("interaction_type")
    context_vocab = schema.vocab("context_scope")

    lines = [
        _canon_header(rec),
        "",
        "This is Pass C: scene, environment, social, and cultural analysis.",
        "Passes A and B already recorded visual form and iconography.",
        "",
        "TASK 1 — describe the SCENE and ENVIRONMENT. Return exactly these keys:",
        *scene_env_lines,
        "",
        "TASK 3 — CULTURAL CONTEXT. Return exactly these keys:",
        *cultural_lines,
        "",
    ]

    if has_figures:
        lines += [
            "TASK 2 — PEOPLE and SOCIAL CONTEXT (figures are present). "
            "Return exactly these keys:",
            *social_lines,
            "",
            "EVIDENCE REQUIREMENTS for social fields:",
            "  occupations_functions: list ONLY occupations with a CONCRETE visible cue.",
            f"    Allowed values: [{_bullet_list(occupation_vocab)}]",
            "    Example of acceptable evidence: a person visibly holding a",
            "    plough-like agricultural tool while performing a field-working action.",
            "    Do NOT infer occupation from:",
            "      - clothing or costume alone",
            "      - visual appearance, presumed caste, or social class",
            "      - tradition conventions or cultural knowledge",
            "    If no concrete cue: return []",
            "",
            f"  interpersonal_interaction: allowed: [{_bullet_list(interaction_vocab)}]",
            "    Use only when the relationship between figures is directly visible.",
            "    If uncertain: return \"unclear\"",
            "",
            f"  domestic_or_public_context: allowed: [{_bullet_list(context_vocab)}]",
            "    Use only when the context is directly inferable from the scene.",
            "    If uncertain: return \"unclear\"",
            "",
            "GENDER ROLE — gender_role_interpretation:",
            "  This is the most sensitive field in the schema.",
            "  Return null UNLESS you have a specific, concrete visual observation.",
            "  DO NOT infer gender from:",
            "    - clothing or costume",
            "    - hairstyle or body shape",
            "    - pose or spatial position",
            "    - colour or ornamentation",
            "    - group composition",
            "    - tradition conventions",
            "    - any assumption about the tradition or culture",
            "  DO NOT infer social role from assumed gender.",
            "  If you have a direct, specific, non-inferential visual basis,",
            "  describe it in one sentence. Otherwise: return null.",
            "",
        ]
    else:
        lines += [
            "TASK 2 — PEOPLE and SOCIAL CONTEXT:",
            "  This image was identified as NON-FIGURAL in Pass A.",
            "  Return null for ALL of these fields:",
            *[f'  "{n}": null' for n in
              [f.name for f in schema.PEOPLE_FIELDS]
              + [f.name for f in schema.SOCIAL_FIELDS]],
            "  Do NOT invent figures that are not present.",
            "",
        ]

    lines += [
        "GENERAL RULES:",
        "  1. Only report what you can directly observe in the image.",
        "  2. Distinguish: direct observation vs structured classification vs inference.",
        "  3. Return null or 'unclear' when evidence is insufficient.",
        "  4. NEVER guess simply to fill a field.",
        "  5. Do NOT emit any of these fields (they are from a dropped plan):",
        "     scene_type, composition_layout, foreground_elements,",
        "     background_elements, social_role_tags",
        "",
        _confidence_instruction(),
        "",
        "Return ONE JSON object with the keys above plus \"_uncertain\".",
        "No prose, no markdown fence, no commentary outside the JSON.",
    ]

    return "\n".join(lines)


def expected_keys(pass_name: str, tradition: str) -> list[str]:
    """Keys a well-formed response should carry, for the repair prompt."""
    if pass_name == "form":
        keys = list(schema.PASS_A_FIELDS)
        if tradition == "court":
            keys += ["school", "atelier", "folio_format", "margin_treatment",
                     "calligraphy_present", "script", "gold_leaf_use"]
    elif pass_name == "scene_social":
        keys = list(schema.PASS_C_FIELDS)
    else:
        keys = list(schema.PASS_B_FIELDS)
        if tradition == "court":
            keys += ["portrait_type", "hierarchy_of_scale",
                     "persian_influence_markers", "european_influence_markers"]
    return keys


def dump_prompt(prompt: str, path) -> None:
    """Write a composed prompt to disk — used by ``--dry-run``."""
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(prompt, encoding="utf-8")


def as_json_hint(keys: list[str]) -> str:
    """A skeleton object, appended when a response needs repairing."""
    return json.dumps({k: None for k in keys}, indent=2)
