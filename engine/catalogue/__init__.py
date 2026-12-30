"""Field catalogue: the authoritative source of field domains and gates."""
from .dynamic_domains import DynamicDomainError, resolve_dynamic_domain
from .gates import (
    DatasetCapabilities,
    GateResult,
    build_capabilities,
    evaluate_all,
    evaluate_gate,
    unsupported_objectives,
)
from .loader import (
    CapabilityGate,
    Catalogue,
    CatalogueError,
    FieldSpec,
    default_catalogue,
    load_catalogue,
)

__all__ = [
    "CapabilityGate",
    "Catalogue",
    "CatalogueError",
    "DatasetCapabilities",
    "DynamicDomainError",
    "FieldSpec",
    "GateResult",
    "build_capabilities",
    "default_catalogue",
    "evaluate_all",
    "evaluate_gate",
    "load_catalogue",
    "resolve_dynamic_domain",
    "unsupported_objectives",
]
