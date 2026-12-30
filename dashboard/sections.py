"""UI section groupings for the single-image detail page.

This is presentation organisation, not resolution logic: it says which
already-resolved fields to show under which heading, in the order the brief
asked for. It never decides a field's value, status or confidence -- every
field named here is looked up in the image's own ``resolved`` dict and
rendered exactly as the engine produced it.

Sections whose fields hold lists of composite entries (semantic_animals,
semantic_objects, figure_details, deities) are rendered generically by
`render.py`, which walks each entry's own keys -- so a new optional sub-field
added to `SemanticEntry`/`FigureEntry`/`DeityEntry` shows up automatically,
without a template change.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    heading: str
    #: Plain scalar/enum fields, shown as a label/value/status row each.
    fields: tuple[str, ...] = ()
    #: Fields whose value is a list of composite entries (SemanticEntry,
    #: FigureEntry, DeityEntry), shown as an expandable card per entry.
    entry_fields: tuple[str, ...] = ()


SECTIONS: tuple[Section, ...] = (
    Section(
        "What it depicts",
        fields=("scene_description", "setting_environment", "narrative_theme",
                "depicted_activities", "event_occasion"),
    ),
    Section(
        "People / characters",
        fields=("person_count_bucket",),
        entry_fields=("figure_details",),
    ),
    Section(
        "Animals",
        entry_fields=("semantic_animals",),
    ),
    Section(
        "Objects",
        entry_fields=("semantic_objects",),
    ),
    Section(
        "Environment",
        fields=("landscape_type", "vegetation_density", "architecture_present"),
        entry_fields=("semantic_plants", "semantic_architecture"),
    ),
    Section(
        "Colour & visual",
        fields=("dominant_colors", "secondary_colors", "palette_family",
                "saturation", "contrast", "density", "symmetry",
                "foreground_background_structure", "spatial_convention"),
    ),
    Section(
        "Social",
        fields=("group_activity", "interpersonal_interaction",
                "occupations_functions", "domestic_or_public_context",
                "collective_activity_present", "gender_role_interpretation"),
    ),
    Section(
        "Cultural",
        fields=("cultural_theme", "festival_or_ceremony", "motif_tags",
                "traditional_practices_notes", "religious_tradition",
                "epic_source", "cultural_notes"),
        entry_fields=("deities",),
    ),
    Section(
        "Artistic",
        fields=("composition_type", "line_quality", "mark_making",
                "shape_language", "motif_tags", "brush_characteristics",
                "support_medium", "pigment_type", "human_figure_structure",
                "body_geometry", "contour_characteristics", "visual_notes"),
    ),
    Section(
        "Tradition / style",
        fields=("claimed_tradition", "visual_grammar_alignment",
                "traditional_palette_alignment", "technique_alignment",
                "tradition_alignment_score", "authenticity_assessment",
                "authenticity_confidence", "visual_lineage_consistency",
                "canon_deviation_notes"),
    ),
)

#: Fields shown once, in the header/artwork panels, so they are not repeated
#: inside a body section even where a section's field list would also match.
HEADER_FIELDS = frozenset({"tradition_id", "claimed_tradition"})
