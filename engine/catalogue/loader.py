"""Loading and resolving the field catalogue.

The catalogue is the single authority on what a claim may contain. Python never
restates a field's domain; it reads one from here. That is what keeps the schema
widenable by editing YAML, and what keeps the engine free of any particular
tradition's name.

Domains are written in one of three forms:

* an inline list                -- ``domain: [a, b, c]``
* ``vocab://common.<key>``      -- Phase 2's shared vocabularies, reused rather
                                   than copied, so the two layers cannot drift
* ``local://<key>``             -- ``engine/catalogue/vocabularies.yaml``
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any

import yaml

from ..models.enums import Method
from ..models.values import COMPOSITE_KINDS

CATALOGUE_DIR = Path(__file__).parent
#: Phase 2's vocabularies. The engine reads them; it never writes them, and
#: scripts/annotate has no knowledge of the engine.
PHASE2_VOCAB_DIR = Path(__file__).resolve().parents[2] / "scripts" / "annotate" / "vocab"

SCALAR_KINDS = {
    "enum", "enum_list", "bool", "int", "float", "str", "year",
    "score_unit", "score_100", "registry_ref",
}
VALID_KINDS = SCALAR_KINDS | set(COMPOSITE_KINDS)

VALID_REGISTRIES = {"traditions", "artists"}
VALID_UNKNOWN_POLICIES = {"allow", "forbid"}


class CatalogueError(ValueError):
    """The catalogue itself is malformed. Raised at load, never at claim time."""


@dataclass(frozen=True)
class CapabilityGate:
    """A precondition on the dataset, not on the image.

    When the corpus cannot support a field -- too few artists to rank artist
    similarity, no members of a membership category to contrast -- the honest
    answer is UNKNOWN with a reason, not a number with no basis. The gate makes
    that machine-checkable and reportable instead of a caveat in a README.
    """

    requires: dict[str, Any]
    reason_code: str
    note: str = ""


@dataclass(frozen=True)
class FieldSpec:
    name: str
    block: str
    kind: str
    domain: tuple[str, ...] | None = None
    domain_ref: str | None = None
    #: Name of a dynamic-domain resolver (see catalogue/dynamic_domains.py),
    #: for a field whose valid values depend on the image being validated --
    #: currently only `motif_tags`, whose vocabulary is per-tradition. Mutually
    #: exclusive with `domain`: a field is either statically or dynamically
    #: validated, never both, so there is one place to look for "what can this
    #: field contain".
    dynamic_domain: str | None = None
    registry: str | None = None
    claimable_by: frozenset[Method] = dc_field(default_factory=frozenset)
    evidence_required: bool = False
    unknown_policy: str = "allow"
    minimum: float | None = None
    maximum: float | None = None
    material_delta: float | None = None
    capability_gate: CapabilityGate | None = None
    description: str = ""

    @property
    def is_numeric(self) -> bool:
        return self.kind in {"int", "float", "year", "score_unit", "score_100"}

    @property
    def is_composite(self) -> bool:
        return self.kind in COMPOSITE_KINDS

    def allows(self, method: Method | str) -> bool:
        m = Method(method) if not isinstance(method, Method) else method
        return m in self.claimable_by


@dataclass(frozen=True)
class Catalogue:
    schema_version: str
    fields: dict[str, FieldSpec]
    traditions: dict[str, dict[str, Any]]
    artists: dict[str, dict[str, Any]]
    banned_field_names: frozenset[str]

    def spec(self, name: str) -> FieldSpec | None:
        return self.fields.get(name)

    def blocks(self) -> dict[str, list[FieldSpec]]:
        out: dict[str, list[FieldSpec]] = {}
        for spec in self.fields.values():
            out.setdefault(spec.block, []).append(spec)
        return out

    def registry(self, name: str) -> dict[str, dict[str, Any]]:
        if name == "traditions":
            return self.traditions
        if name == "artists":
            return self.artists
        raise CatalogueError(f"Unknown registry {name!r}")

    def with_artists(self, extra: dict[str, dict[str, Any]]) -> "Catalogue":
        """A copy whose artist registry also contains `extra`.

        Artists are the one registry that cannot be fully hand-authored: they
        come out of the catalogue records themselves. Hand-written entries win
        on conflict, so curating an artist here overrides whatever the CSV said.
        """
        merged = {**extra, **self.artists}
        return Catalogue(
            schema_version=self.schema_version,
            fields=self.fields,
            traditions=self.traditions,
            artists=merged,
            banned_field_names=self.banned_field_names,
        )

    def gated_fields(self) -> dict[str, CapabilityGate]:
        return {
            n: s.capability_gate
            for n, s in self.fields.items()
            if s.capability_gate is not None
        }


# ---------------------------------------------------------------------------
#  Vocabulary resolution
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=8)
def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise CatalogueError(f"Missing vocabulary file: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def resolve_domain(ref: Any, *, field_name: str) -> tuple[str, ...]:
    if isinstance(ref, list):
        return tuple(str(v) for v in ref)
    if not isinstance(ref, str):
        raise CatalogueError(f"{field_name}: domain must be a list or a vocab reference")

    if ref.startswith("local://"):
        key = ref[len("local://"):]
        data = _load_yaml(CATALOGUE_DIR / "vocabularies.yaml")
        if key not in data:
            raise CatalogueError(f"{field_name}: local vocabulary {key!r} not found")
        return tuple(str(v) for v in data[key])

    if ref.startswith("vocab://"):
        rest = ref[len("vocab://"):]
        if "." not in rest:
            raise CatalogueError(f"{field_name}: expected vocab://<file>.<key>, got {ref!r}")
        fname, key = rest.split(".", 1)
        data = _load_yaml(PHASE2_VOCAB_DIR / f"{fname}.yaml")
        if key not in data:
            raise CatalogueError(
                f"{field_name}: key {key!r} not found in {fname}.yaml"
            )
        return tuple(str(v) for v in data[key])

    raise CatalogueError(f"{field_name}: unrecognised domain reference {ref!r}")


# ---------------------------------------------------------------------------
#  Loading
# ---------------------------------------------------------------------------
def _parse_field(raw: dict[str, Any], banned: frozenset[str]) -> FieldSpec:
    name = raw.get("name")
    if not name:
        raise CatalogueError(f"Field entry without a name: {raw!r}")

    # Enforced here rather than at claim time: a binary authenticity field must
    # be impossible to define, not merely discouraged.
    if name.lower() in banned:
        raise CatalogueError(
            f"Field {name!r} is a banned authenticity field name. This system "
            f"does not represent authenticity as a boolean; use "
            f"visual_lineage_consistency, historical_consistency, "
            f"artist_consistency or provenance_strength."
        )

    kind = raw.get("kind")
    if kind not in VALID_KINDS:
        raise CatalogueError(f"{name}: unknown kind {kind!r}")

    domain_raw = raw.get("domain")
    dynamic_domain = raw.get("dynamic_domain")
    domain: tuple[str, ...] | None = None
    if kind in {"enum", "enum_list"}:
        if domain_raw is None and dynamic_domain is None:
            raise CatalogueError(
                f"{name}: kind {kind} requires either a domain or a dynamic_domain"
            )
        if domain_raw is not None and dynamic_domain is not None:
            raise CatalogueError(
                f"{name}: domain and dynamic_domain are mutually exclusive"
            )
        if domain_raw is not None:
            domain = resolve_domain(domain_raw, field_name=name)
    elif domain_raw is not None:
        domain = resolve_domain(domain_raw, field_name=name)
    elif dynamic_domain is not None:
        raise CatalogueError(f"{name}: dynamic_domain is only meaningful for enum/enum_list")

    registry = raw.get("registry")
    if kind == "registry_ref":
        if registry not in VALID_REGISTRIES:
            raise CatalogueError(f"{name}: registry_ref needs a valid registry")
    elif registry is not None:
        raise CatalogueError(f"{name}: registry is only meaningful for registry_ref")

    claimable_raw = raw.get("claimable_by")
    if not claimable_raw:
        raise CatalogueError(f"{name}: claimable_by is required")
    try:
        claimable = frozenset(Method(m) for m in claimable_raw)
    except ValueError as exc:
        raise CatalogueError(f"{name}: bad claimable_by entry -- {exc}") from exc

    policy = raw.get("unknown_policy", "allow")
    if policy not in VALID_UNKNOWN_POLICIES:
        raise CatalogueError(f"{name}: unknown_policy must be one of {VALID_UNKNOWN_POLICIES}")

    gate_raw = raw.get("capability_gate")
    gate = None
    if gate_raw:
        if "reason_code" not in gate_raw:
            raise CatalogueError(f"{name}: capability_gate needs a reason_code")
        gate = CapabilityGate(
            requires=dict(gate_raw.get("requires") or {}),
            reason_code=str(gate_raw["reason_code"]),
            note=str(gate_raw.get("note", "")).strip(),
        )

    minimum, maximum = raw.get("minimum"), raw.get("maximum")
    if kind == "score_unit":
        minimum, maximum = 0.0, 1.0
    elif kind == "score_100":
        minimum, maximum = 0.0, 100.0

    return FieldSpec(
        name=name,
        block=raw.get("block", "UNSORTED"),
        kind=kind,
        domain=domain,
        domain_ref=domain_raw if isinstance(domain_raw, str) else None,
        dynamic_domain=dynamic_domain,
        registry=registry,
        claimable_by=claimable,
        evidence_required=bool(raw.get("evidence_required", False)),
        unknown_policy=policy,
        minimum=minimum,
        maximum=maximum,
        material_delta=raw.get("material_delta"),
        capability_gate=gate,
        description=str(raw.get("description", "")).strip(),
    )


def load_catalogue(
    fields_path: Path | None = None,
    traditions_path: Path | None = None,
) -> Catalogue:
    """Load and fully resolve the catalogue. Raises CatalogueError if malformed."""
    fields_path = fields_path or CATALOGUE_DIR / "fields.yaml"
    traditions_path = traditions_path or CATALOGUE_DIR / "traditions.yaml"

    raw = yaml.safe_load(fields_path.read_text(encoding="utf-8")) or {}
    banned = frozenset(str(n).lower() for n in raw.get("banned_field_names", []))

    specs: dict[str, FieldSpec] = {}
    for entry in raw.get("fields", []):
        spec = _parse_field(entry, banned)
        if spec.name in specs:
            raise CatalogueError(f"Duplicate field definition: {spec.name}")
        specs[spec.name] = spec

    if not specs:
        raise CatalogueError(f"No fields defined in {fields_path}")

    reg = yaml.safe_load(traditions_path.read_text(encoding="utf-8")) or {}
    traditions = reg.get("traditions") or {}
    artists = reg.get("artists") or {}
    if not traditions:
        raise CatalogueError(f"No traditions defined in {traditions_path}")

    for spec in specs.values():
        if spec.kind == "registry_ref":
            target = traditions if spec.registry == "traditions" else artists
            if not target:
                raise CatalogueError(
                    f"{spec.name}: registry {spec.registry!r} is empty"
                )

    return Catalogue(
        schema_version=str(raw.get("schema_version", "sp1.0")),
        fields=specs,
        traditions=traditions,
        artists=artists,
        banned_field_names=banned,
    )


@functools.lru_cache(maxsize=1)
def default_catalogue() -> Catalogue:
    return load_catalogue()
