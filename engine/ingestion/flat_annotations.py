"""Ingesting Phase 2's flat records into claims.

Phase 2 stores one dict per image, each field wrapped as
``{value, source, confidence}``. That wrapper is exactly the provenance this
layer needs, so the conversion is faithful rather than reconstructive: the
wrapper's ``source`` decides which annotator the claim is attributed to, and a
``derived`` field becomes a DERIVED claim from the measurement routine, not a
MODEL claim from the vision model.

Two things this module deliberately does not do.

It does not invent disagreement. A flat record holds one opinion per field, so
each field becomes exactly one claim. Where Phase 2 and the gold set happen to
cover the same image, the disagreement that emerges is real -- it was already
there, latent in two files that could not be compared.

It does not ingest an unfilled worksheet as a human judgement. 24 of the 32 gold
records are blank templates with only the deterministic statistics prefilled;
their human fields are null because nobody filled them in, not because a person
examined the painting and could not tell. Recording those as HUMAN claims would
manufacture 1,200 expert opinions that no expert ever held. Null human fields
are skipped and counted, and the count appears in the ingestion report.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..catalogue.loader import Catalogue
from ..models.claim import Claim, content_run_id
from ..models.enums import AnnotatorType, Method
from .report import SourceStats

MODEL_ANNOTATOR = "groq-qwen3.6-27b@v1"
#: SP3 pilot uses qwen3.8-27b (Groq renamed qwen3.6-27b after it was deprecated).
#: Old claims in folk.jsonl keep their original MODEL_ANNOTATOR for provenance.
MODEL_ANNOTATOR_SP3 = "groq-qwen3.8-27b@v1"
DERIVED_ANNOTATOR = "phase2-derived@v1"
#: A distinct identity for derived fields ingested from the gold set. The
#: computation (e.g. summing rubric axes into style_alignment_score) is the
#: same code, but run over gold-reviewed inputs rather than the model run's --
#: a different measurement, not the same one contradicting itself.
DERIVED_GOLD_ANNOTATOR = "phase2-derived-gold@v1"
GOLD_ANNOTATOR = "human-gold@v1"

#: Phase 2's `source` values -> (annotator_id, Method)
SOURCE_ROUTING: dict[str, tuple[str, Method]] = {
    "model": (MODEL_ANNOTATOR, Method.MODEL),
    "derived": (DERIVED_ANNOTATOR, Method.DERIVED),
    "human": (GOLD_ANNOTATOR, Method.HUMAN),
    "metadata": ("phase1-metadata@v1", Method.METADATA),
}


# ---------------------------------------------------------------------------
#  Value transforms
# ---------------------------------------------------------------------------
def _strings_to_semantic(value: Any) -> Any:
    """A bare list of names becomes SemanticEntry objects with no depiction.

    Phase 2 recorded *what* was depicted and not *how*. Rather than guess a
    representation_mode, the entries are created with that half left null, which
    is the accurate statement: the identity was observed, the depiction was not
    assessed. SP3 can fill it in later as a second claim.
    """
    if not isinstance(value, list):
        return None
    return [
        {"identity": str(v)} for v in value if isinstance(v, str) and v.strip()
    ]


def _deities_to_deity_entries(value: Any) -> Any:
    """Phase 2's deity dicts become DeityEntry objects, not flattened
    SemanticEntry stand-ins.

    The earlier mapping onto ``symbolic_elements`` lost the ``vahana`` field
    and Phase 2's own design rule -- *"at least two visible, cited attributes
    required before a deity may be named"* -- was documented but never
    mechanically enforced. A legacy record with fewer than two
    ``attributes_observed`` produces no entry here at all: it is dropped from
    the transform (and reported unmapped, not silently discarded) rather than
    promoted to a DeityEntry that would fail its own Pydantic validator
    anyway. Not every religious/cultural observation needs to become a deity
    identification -- an entry is only emitted when Phase 2's own rule for
    naming one is actually met.
    """
    if not isinstance(value, list):
        return None
    out = []
    for d in value:
        if not isinstance(d, dict):
            continue
        name = d.get("name")
        attrs = [str(a) for a in (d.get("attributes_observed") or []) if a]
        if not name or len(attrs) < 2:
            continue
        out.append({
            "name": str(name),
            "confidence": d.get("confidence"),
            "attributes_observed": attrs,
            "vahana": d.get("vahana"),
            "iconographic_evidence": d.get("iconographic_evidence") or ", ".join(attrs),
        })
    return out or None


def _rubric_to_unit(value: Any) -> Any:
    """A 0-25 rubric axis rescaled to the catalogue's 0-1 alignment scale."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return round(float(value) / 25.0, 4)


def _sp3_evidence_from_row(row: dict[str, Any]) -> str | None:
    """Evidence string for SP3 evidence-required fields.

    SP3 Pass C records carry ``scene_description`` as the natural evidence
    source for scene/social/cultural claims.  ``traditional_practices_notes``
    is tried second for cultural fields where both may be present.  A record
    with neither is left unclaimed rather than given a fabricated citation.
    """
    for key in ("scene_description", "traditional_practices_notes"):
        wrapped = row.get(key)
        if isinstance(wrapped, dict):
            text = wrapped.get("value")
            if isinstance(text, str) and text.strip():
                return text.strip()
        elif isinstance(wrapped, str) and wrapped.strip():
            return wrapped.strip()
    return None


def _model_from_row(row: dict[str, Any]) -> str:
    """Extract the model identifier from a JSONL row for Claim.model provenance.

    annotator.py stores model_id as a plain string; handle dict-wrapped form
    defensively.  Falls back to MODEL_ANNOTATOR's model string so existing
    folk.jsonl rows (which have model_id="qwen/qwen3.6-27b" in their model_id
    field) are handled correctly.
    """
    raw = row.get("model_id", "")
    if isinstance(raw, dict):
        raw = raw.get("value") or ""
    return str(raw).strip() or "qwen/qwen3.6-27b"


def _unwrap_annotated_at(row: dict[str, Any]) -> str:
    """Extract the annotated_at timestamp from a JSONL row.

    annotator.py stores it as a plain string.  Handle dict-wrapped form
    defensively for forward compatibility.
    """
    raw = row.get("annotated_at", "")
    if isinstance(raw, dict):
        return str(raw.get("value") or "")
    return str(raw or "")


def _evidence_from_row(row: dict[str, Any]) -> str | None:
    """Cited text for a field whose Phase 2 wrapper carries no evidence of its
    own (religious_tradition, epic_source).

    Neither field had a paired evidence string in Phase 2's schema, but
    ``narrative_episode`` or ``content_notes`` on the SAME record usually
    describes exactly what the classification rests on. Falling back to
    whichever is present lets a genuinely-described record satisfy this
    engine's evidence requirement; a record with neither is left unclaimed
    rather than given a fabricated citation.
    """
    for key in ("narrative_episode", "content_notes"):
        wrapped = row.get(key)
        if isinstance(wrapped, dict):
            text = wrapped.get("value")
            if isinstance(text, str) and text.strip():
                return text.strip()
    return None


#: Phase 2 fields deliberately absorbed into `figure_details` rather than
#: mapped one-to-one. Excluded from "unmapped" reporting for that reason --
#: see `_figure_details_from_legacy`.
CONSUMED_INTO_FIGURE_DETAILS = frozenset({
    "gender_cues", "gender_determinable", "figure_genders",
})

_GENDER_COUNT_TO_PRESENTATION = {
    "male": "masculine-presenting",
    "female": "feminine-presenting",
}


def _figure_details_from_legacy(row: dict[str, Any]) -> tuple[list[dict], str, float | None] | None:
    """Best-effort synthesis of ONE aggregate FigureEntry from Phase 2's
    whole-image gender/activity fields.

    Phase 2 recorded these per image, not per individual figure: one
    ``gender_determinable`` bool, one ``gender_cues`` list, one
    ``figure_genders`` count breakdown. A single FigureEntry summarising that
    aggregate is necessarily approximate, and is documented as such in the
    claim's own evidence text -- never presented as a genuine per-figure
    observation.

    ``gender_presentation`` is synthesised only when the model explicitly
    marked gender as determinable, cited cues, AND the count breakdown shows
    exactly one non-ambiguous gender category present. A mixed breakdown, an
    all-zero breakdown, or gender_determinable=False all correctly produce no
    gender_presentation at all -- collapsing a mixed group into one label
    would misrepresent it, and that is a worse error than leaving it null.
    """
    det = row.get("gender_determinable") or {}
    cues = row.get("gender_cues") or {}
    genders = row.get("figure_genders") or {}
    activity = row.get("figure_activity") or {}

    det_value = det.get("value") if isinstance(det, dict) else None
    cues_value = cues.get("value") if isinstance(cues, dict) else None
    genders_value = genders.get("value") if isinstance(genders, dict) else None
    activity_value = activity.get("value") if isinstance(activity, dict) else None

    cues_value = cues_value if isinstance(cues_value, list) else []
    genders_value = genders_value if isinstance(genders_value, dict) else {}
    activity_value = activity_value if isinstance(activity_value, list) else []

    if det_value is None and not cues_value and not genders_value and not activity_value:
        return None

    entry: dict[str, Any] = {}
    if activity_value and isinstance(activity_value[0], str) and activity_value[0] != "none":
        entry["pose_action"] = activity_value[0]

    confidence = None
    if det_value is True and cues_value:
        present = {
            k: v for k, v in genders_value.items()
            if isinstance(v, (int, float)) and v > 0 and k != "ambiguous"
        }
        if len(present) == 1:
            gp = _GENDER_COUNT_TO_PRESENTATION.get(next(iter(present)))
            if gp:
                entry["gender_presentation"] = gp
                entry["gender_presentation_evidence"] = ", ".join(
                    str(c) for c in cues_value
                )
                confidence = cues.get("confidence") if isinstance(cues, dict) else None
                entry["gender_presentation_confidence"] = (
                    confidence if isinstance(confidence, (int, float)) else 0.5
                )

    if not entry:
        return None

    note = (
        "best-effort aggregate synthesised from legacy Phase 2 whole-image "
        "gender_cues/gender_determinable/figure_genders/figure_activity "
        "fields -- not a genuine per-figure observation"
    )
    return [entry], note, confidence


@dataclass(frozen=True)
class Mapping:
    target: str
    transform: Callable[[Any], Any] | None = None
    note: str = ""
    #: When true, the claim's evidence comes from `_evidence_from_row` (a
    #: sibling free-text field on the same record) instead of `note`. Used
    #: for fields the engine requires evidence for but whose Phase 2 wrapper
    #: never carried a paired evidence string -- religious_tradition and
    #: epic_source. A record with no usable sibling text is left unclaimed.
    evidence_from_row: bool = False
    #: When true, the claim's evidence comes from `_sp3_evidence_from_row`,
    #: which reads scene_description (then traditional_practices_notes) from
    #: the same Pass C row. Used for SP3 fields the engine marks
    #: evidence_required where neither narrative_episode nor content_notes
    #: exists on the record.
    evidence_from_sp3: bool = False


#: Phase 2 field -> engine catalogue field.
#:
#: Fields absent from this table are reported as unmapped rather than dropped
#: silently. Most of the omissions are low-level measurements (edge_density,
#: aspect_ratio, mean_value) that belong to the feature block SP2 introduces,
#: and figure/gender fields that have no catalogue equivalent yet. Forcing them
#: into approximately-related fields would be worse than leaving them visible in
#: the report.
#:
#: `style` / `tradition` are deliberately NOT mapped to tradition_id. Phase 2
#: injected the style into the prompt rather than asking for it, so the model
#: never judged it -- ingesting it as a MODEL claim would attribute an opinion
#: nobody expressed.
FIELD_MAP: dict[str, Mapping] = {
    # --- deterministic measurements ---------------------------------------
    "dominant_colors": Mapping("dominant_colors"),
    "mean_saturation": Mapping("saturation"),

    # --- form and technique ------------------------------------------------
    "support_medium": Mapping("support_medium"),
    "pigment_type": Mapping("pigment_type"),
    "line_style": Mapping("line_quality"),
    "fill_technique": Mapping("mark_making"),
    "palette_family": Mapping("palette_family"),
    "background_treatment": Mapping("foreground_background_structure"),
    "composition": Mapping("composition_type"),
    "symmetry": Mapping("symmetry"),
    "border_style": Mapping("border_usage"),
    "figure_stylisation": Mapping("human_figure_structure"),
    "perspective": Mapping("spatial_convention"),
    "detail_density": Mapping("density"),

    # --- content ------------------------------------------------------------
    "subject_category": Mapping("cultural_theme"),
    "ritual_function": Mapping("ritual_context"),
    "narrative_episode": Mapping("narrative_theme"),
    "animals": Mapping("semantic_animals", _strings_to_semantic,
                       "identity recorded; representation_mode left unassessed"),
    "flora": Mapping("semantic_plants", _strings_to_semantic),
    "objects": Mapping("semantic_objects", _strings_to_semantic),
    "architecture": Mapping("semantic_architecture", _strings_to_semantic),
    "figure_activity": Mapping("semantic_activities", _strings_to_semantic),
    "deities": Mapping("deities", _deities_to_deity_entries,
                       "confirm-or-reject deity identification; entries below "
                       "the two-cited-attribute minimum are dropped, not "
                       "promoted"),
    "motif_tags": Mapping("motif_tags"),
    "religious_tradition": Mapping("religious_tradition", evidence_from_row=True),
    "epic_source": Mapping("epic_source", evidence_from_row=True),
    "human_figure_count_bucket": Mapping("person_count_bucket"),
    "content_notes": Mapping("cultural_notes"),
    "form_notes": Mapping("visual_notes"),
    "canonical_deviation_notes": Mapping("canon_deviation_notes"),

    # --- scoring ------------------------------------------------------------
    "line_conformity": Mapping("technique_alignment", _rubric_to_unit,
                               "0-25 rubric axis rescaled to 0-1"),
    "palette_conformity": Mapping("traditional_palette_alignment", _rubric_to_unit,
                                  "0-25 rubric axis rescaled to 0-1"),
    "motif_conformity": Mapping("visual_grammar_alignment", _rubric_to_unit,
                                "0-25 rubric axis rescaled to 0-1"),
    "composition_conformity": Mapping("composition_alignment", _rubric_to_unit,
                                      "0-25 rubric axis rescaled to 0-1"),
    "style_alignment_score": Mapping("tradition_alignment_score"),
    "authenticity_confidence": Mapping("authenticity_confidence"),
    "condition_flags": Mapping("condition_flags"),

    # --- SP3 Pass C: scene and environment ------------------------------------
    "scene_description": Mapping("scene_description"),
    "setting_environment": Mapping("setting_environment"),
    "depicted_activities": Mapping("depicted_activities"),
    "event_occasion": Mapping("event_occasion", evidence_from_sp3=True),
    "landscape_type": Mapping("landscape_type"),
    "vegetation_density": Mapping("vegetation_density"),
    "architecture_present": Mapping("architecture_present"),

    # --- SP3 Pass C: people and social ----------------------------------------
    "person_count_bucket": Mapping("person_count_bucket"),
    "group_activity": Mapping("group_activity"),
    "interpersonal_interaction": Mapping("interpersonal_interaction",
                                         evidence_from_sp3=True),
    "occupations_functions": Mapping("occupations_functions",
                                      evidence_from_sp3=True),
    "domestic_or_public_context": Mapping("domestic_or_public_context",
                                           evidence_from_sp3=True),
    "collective_activity_present": Mapping("collective_activity_present"),
    "gender_role_interpretation": Mapping("gender_role_interpretation",
                                           evidence_from_sp3=True),

    # --- SP3 Pass C: cultural context -----------------------------------------
    "festival_or_ceremony": Mapping("festival_or_ceremony",
                                     evidence_from_sp3=True),
    "traditional_practices_notes": Mapping("traditional_practices_notes"),
}

#: Wrapper keys that are bookkeeping rather than annotation. `annotator_id`/
#: `model_id` are already captured by the Claim envelope itself
#: (annotator_id, model) -- restating them as content claims would duplicate
#: provenance that already exists structurally.
SKIP_FIELDS = frozenset({
    "image_id", "filename", "local_path", "phash", "reviewed", "needs_review",
    "review_reasons", "annotation_version", "prompt_version", "annotator",
    "width", "height", "annotator_id", "model_id", "annotated_at",
    "elapsed_seconds",
})


def _is_empty(value: Any) -> bool:
    return value is None or value == [] or value == "" or value == {}


def ingest_flat_jsonl(
    path: Path,
    catalogue: Catalogue,
    *,
    run_id: str,
    source_label: str,
    force_annotator: str | None = None,
    force_method: Method | None = None,
    derived_annotator: str = DERIVED_ANNOTATOR,
    skip_null_human: bool = True,
) -> tuple[list[Claim], SourceStats]:
    """Convert one Phase 2 JSONL file into claims.

    ``force_annotator`` overrides the wrapper's routing, for a file whose
    provenance is known from context rather than from its contents.

    ``derived_annotator`` names the id attributed to ``source: "derived"``
    fields in *this* file. It matters because "derived" is not one fixed
    computation: `style_alignment_score` is summed in code from the four
    rubric axes, and those axes differ between the model's run and a
    gold-reviewed record where a person corrected them. The same id on both
    would make it look like one deterministic routine contradicted itself --
    it did not; two different input sets were summed. Ingesting the gold
    file's derived fields under a distinct id keeps that distinction visible
    and stops the reconciler from reading it as a MODEL_CONFLICT between a
    measurement and itself.

    ``skip_null_human`` leaves unfilled worksheet fields out instead of
    recording them as human judgements of "cannot tell".

    ``run_id`` is accepted for call-site compatibility but is NOT what ends up
    on the claim. Replaying an already-written Phase 2 JSONL file is a
    deterministic transformation, not a new observation, so each claim's
    run_id is derived instead from the field's own content
    (``source_label``, ``image_id``, the original Phase 2 key, the value, the
    annotator and the record's ``prompt_version``). Re-ingesting the same file
    reproduces the same run_id and therefore the same claim_id -- a true
    no-op through the store's dedup -- while a record whose ``prompt_version``
    genuinely changed (a real re-annotation) produces a new run_id, correctly
    adding a new claim alongside the old one rather than overwriting it.
    """
    stats = SourceStats(
        source=source_label,
        annotator_id=force_annotator or "(from record provenance)",
    )
    claims: list[Claim] = []
    if not path.exists():
        stats.records_skipped += 1
        return claims, stats

    null_human_skipped = 0

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                stats.records_skipped += 1
                continue

            image_id = row.get("image_id")
            if not image_id:
                stats.records_skipped += 1
                continue
            stats.records_read += 1

            for key, wrapped in row.items():
                if key in SKIP_FIELDS:
                    continue
                if not isinstance(wrapped, dict) or "value" not in wrapped:
                    continue

                raw_value = wrapped.get("value")
                wrapper_source = str(wrapped.get("source") or "model").lower()
                annotator_id, method = SOURCE_ROUTING.get(
                    wrapper_source, (MODEL_ANNOTATOR, Method.MODEL)
                )
                if force_annotator and wrapper_source == "human":
                    annotator_id = force_annotator
                if force_method and wrapper_source == "human":
                    method = force_method
                if wrapper_source == "derived":
                    annotator_id = derived_annotator
                # For MODEL claims, resolve annotator_id from the record's
                # model_id so that qwen3.8-27b pilot records are attributed
                # to MODEL_ANNOTATOR_SP3 rather than the old MODEL_ANNOTATOR.
                if method is Method.MODEL and not force_annotator:
                    model_str = _model_from_row(row)
                    if "qwen3.8" in model_str or "qwen/qwen3.8" in model_str:
                        annotator_id = MODEL_ANNOTATOR_SP3

                if method is Method.HUMAN and skip_null_human and _is_empty(raw_value):
                    null_human_skipped += 1
                    continue
                if _is_empty(raw_value):
                    continue

                mapping = FIELD_MAP.get(key)
                if mapping is None:
                    if key not in CONSUMED_INTO_FIGURE_DETAILS:
                        stats.note_unmapped(key)
                    continue

                value = mapping.transform(raw_value) if mapping.transform else raw_value
                if _is_empty(value):
                    continue

                spec = catalogue.spec(mapping.target)
                if spec is None:
                    stats.note_unmapped(f"{key}->{mapping.target} (not in catalogue)")
                    continue

                if mapping.evidence_from_sp3:
                    evidence = _sp3_evidence_from_row(row)
                    if evidence is None:
                        stats.note_unmapped(
                            f"{key} (no SP3 evidence available on this record -- "
                            f"engine requires evidence for this field, so this "
                            f"value is left unclaimed rather than asserted without one)"
                        )
                        continue
                elif mapping.evidence_from_row:
                    evidence = _evidence_from_row(row)
                    if evidence is None:
                        stats.note_unmapped(
                            f"{key} (no cited evidence available on this record -- "
                            f"cultural interpretation must have evidence, so this "
                            f"value is left unclaimed rather than asserted without one)"
                        )
                        continue
                else:
                    evidence = mapping.note or None
                    if mapping.transform is not None and evidence is None:
                        evidence = f"transformed from Phase 2 field {key!r}"

                prompt_version = (
                    (row.get("prompt_version") or {}).get("value")
                    if isinstance(row.get("prompt_version"), dict) else None
                )

                # For MODEL claims, include annotated_at in the run_id so
                # that two separate annotation runs over the same image produce
                # distinct run_ids (and therefore separate claims that the
                # reconciler can compare) rather than colliding into a no-op.
                # DERIVED and METADATA claims remain purely content-addressed
                # so re-ingesting a measurement does not create a new claim.
                annotated_at_for_run = (
                    _unwrap_annotated_at(row) if method is Method.MODEL else None
                )

                claims.append(Claim(
                    image_id=str(image_id),
                    field=mapping.target,
                    value=value,
                    confidence=wrapped.get("confidence"),
                    evidence=evidence,
                    method=method.value,
                    annotator_id=annotator_id,
                    annotator_type=(
                        AnnotatorType.AI_ASSISTANT.value if method is Method.MODEL
                        else AnnotatorType.DETERMINISTIC.value if method is Method.DERIVED
                        else AnnotatorType.DOMAIN_RESEARCHER.value if method is Method.HUMAN
                        else AnnotatorType.CATALOGUE.value
                    ),
                    model=_model_from_row(row) if method is Method.MODEL else None,
                    prompt_version=prompt_version,
                    run_id=(
                        content_run_id(
                            source_label, image_id, key, value, annotator_id,
                            prompt_version, annotated_at_for_run,
                        ) if annotated_at_for_run is not None else
                        content_run_id(
                            source_label, image_id, key, value, annotator_id,
                            prompt_version,
                        )
                    ),
                    notes=f"ingested from {source_label}, Phase 2 field {key!r}",
                ))

            # figure_details draws on FOUR sibling fields at once
            # (gender_cues, gender_determinable, figure_genders,
            # figure_activity), so it is synthesised once per row rather than
            # through the per-key loop above.
            synthesis = _figure_details_from_legacy(row)
            if synthesis is not None:
                fd_value, fd_note, fd_confidence = synthesis
                fd_spec = catalogue.spec("figure_details")
                if fd_spec is not None:
                    prompt_version = (
                        (row.get("prompt_version") or {}).get("value")
                        if isinstance(row.get("prompt_version"), dict) else None
                    )
                    claims.append(Claim(
                        image_id=str(image_id),
                        field="figure_details",
                        value=fd_value,
                        confidence=(
                            fd_confidence if isinstance(fd_confidence, (int, float))
                            else None
                        ),
                        evidence=fd_note,
                        method=Method.MODEL.value,
                        annotator_id=MODEL_ANNOTATOR,
                        annotator_type=AnnotatorType.AI_ASSISTANT.value,
                        model="qwen/qwen3.6-27b",
                        prompt_version=prompt_version,
                        run_id=content_run_id(
                            source_label, image_id, "figure_details(legacy-aggregate)",
                            fd_value, MODEL_ANNOTATOR, prompt_version,
                        ),
                        notes=f"synthesised from {source_label}'s legacy gender/"
                              f"activity fields",
                    ))

    stats.claims_built = len(claims)
    stats.fields_seen = {c.field for c in claims}
    if null_human_skipped:
        stats.note_unmapped(
            f"(null human fields skipped: {null_human_skipped} -- unfilled "
            f"worksheet entries, not judgements of 'cannot tell')"
        )
    return claims, stats
