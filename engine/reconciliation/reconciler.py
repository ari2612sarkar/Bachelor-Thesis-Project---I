"""The Reconciler: claims in, a resolved view out.

This module holds the mechanism. Every threshold lives in ``resolver.yaml``, so
the policy can change without touching logic and each resolved field records the
``resolver_version`` that produced it.

The central judgement here is what counts as a conflict. Naively, any
disagreement between an expert and a model is an expert conflict -- but that
would fire on the common and uninteresting case where both name the same value
and merely differ in how sure they are. A conflict has to be about the *value*.
So dissent is measured materially: a different enum member, or a numeric gap
wider than the field's declared ``material_delta``. Certainty that differs
without the value differing is not a conflict, and the expert's reading simply
carries.

What the resolver never does is change a claim. It reads them, weighs them,
writes a separate derived record, and leaves the originals exactly as found --
including, permanently, the ones it disagreed with.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from ..catalogue.gates import DatasetCapabilities, GateResult, evaluate_gate
from ..catalogue.loader import Catalogue, FieldSpec
from ..models.annotator import AnnotatorProfile
from ..models.claim import SCHEMA_VERSION, Claim, canonical_value
from ..models.enums import Method, ResolutionMethod, Status
from ..models.resolved import ResolvedField, ResolvedRecord
from ..provenance.registry import AnnotatorRegistry

CONFIG_PATH = Path(__file__).parent / "resolver.yaml"


def load_config(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or CONFIG_PATH).read_text(encoding="utf-8")) or {}


@dataclass
class _Conflict:
    """A disagreement about a value, with both sides named.

    ``expert`` holds the expert (or, for a model conflict, the stronger machine)
    and ``opposing`` the strongest claim standing against it, so the resolution
    reason can name who disagreed with whom rather than merely reporting that
    something was contested.
    """

    kind: str | None = None          # "expert" | "model" | "ordinary" | None
    expert: "_WeightedClaim | None" = None
    opposing: "_WeightedClaim | None" = None
    opposing_share: float = 0.0


@dataclass
class _WeightedClaim:
    claim: Claim
    profile: AnnotatorProfile
    weight: float

    @property
    def is_expert(self) -> bool:
        return self.profile.is_expert

    @property
    def is_human(self) -> bool:
        """Whether a person made this claim.

        Read from the claim's method rather than the annotator's registry type.
        The method is recorded on every claim and cannot be absent; the type can
        be missing or wrong for an unregistered annotator, and guessing "human"
        there would quietly exempt an unknown model from conflict detection.
        """
        return self.claim.method == Method.HUMAN.value

    @property
    def is_machine(self) -> bool:
        return self.claim.method in {Method.MODEL.value, Method.DERIVED.value}

    @property
    def canonical(self) -> str:
        return self.claim.canonical


class Reconciler:
    def __init__(
        self,
        catalogue: Catalogue,
        registry: AnnotatorRegistry,
        *,
        config: dict[str, Any] | None = None,
        capabilities: DatasetCapabilities | None = None,
    ):
        self.catalogue = catalogue
        self.registry = registry
        self.config = config if config is not None else load_config()
        self.capabilities = capabilities
        self.version = str(self.config.get("resolver_version", "r0"))
        self._gate_cache: dict[str, GateResult] = {}

    # -- gates --------------------------------------------------------------
    def gate_for(self, field: str) -> GateResult | None:
        spec = self.catalogue.spec(field)
        if spec is None or spec.capability_gate is None or self.capabilities is None:
            return None
        if field not in self._gate_cache:
            self._gate_cache[field] = evaluate_gate(spec.capability_gate, self.capabilities)
        return self._gate_cache[field]

    def gate_results(self) -> dict[str, GateResult]:
        if self.capabilities is None:
            return {}
        return {
            name: evaluate_gate(gate, self.capabilities)
            for name, gate in self.catalogue.gated_fields().items()
        }

    # -- weighting ----------------------------------------------------------
    def _weigh(self, claim: Claim, tradition: str | None) -> _WeightedClaim:
        w = self.config.get("weighting", {})
        conf_cfg = self.config.get("confidence", {})
        profile = self.registry.get(claim.annotator_id)

        base = profile.weight(tradition=tradition, field=claim.field)

        stated = claim.confidence
        effective_conf = (
            stated if stated is not None
            else float(conf_cfg.get("unstated_confidence", 0.5))
        )
        influence = float(w.get("confidence_influence", 0.5))
        conf_factor = (1.0 - influence) + influence * effective_conf

        ev_factor = (
            float(w.get("evidence_bonus", 1.0))
            if (claim.evidence or "").strip()
            else float(w.get("no_evidence_penalty", 1.0))
        )

        weight = max(base * conf_factor * ev_factor, float(w.get("min_weight", 0.01)))
        return _WeightedClaim(claim=claim, profile=profile, weight=weight)

    # -- material difference ------------------------------------------------
    def _materially_differs(self, spec: FieldSpec, a: Any, b: Any) -> bool:
        """Whether two values disagree about the world, not merely in encoding.

        Numeric fields get a tolerance because two annotators scoring 0.70 and
        0.72 are agreeing; treating that as a conflict would bury real
        disagreement in noise.
        """
        if a is None or b is None:
            return a is not b
        if spec.is_numeric and isinstance(a, (int, float)) and isinstance(b, (int, float)):
            delta = spec.material_delta
            if delta is None:
                delta = float(
                    self.config.get("conflict", {}).get("default_material_delta", 0.2)
                )
            return abs(float(a) - float(b)) > float(delta)
        return canonical_value(a) != canonical_value(b)

    # -- the main entry point ------------------------------------------------
    def resolve_field(
        self, field: str, claims: list[Claim], *, tradition: str | None = None
    ) -> ResolvedField | None:
        spec = self.catalogue.spec(field)
        if spec is None:
            return None

        unknown_cfg = self.config.get("unknown", {})
        if not claims:
            if not unknown_cfg.get("emit_field_with_no_claims", False):
                return None
            return self._unknown(
                field, [], ResolutionMethod.INSUFFICIENT_EVIDENCE,
                "no claims were made on this field",
            )

        all_ids = [c.claim_id for c in claims]

        # A capability gate outranks every claim. If the corpus cannot support
        # the field, a value produced from it would be an artefact of the
        # schema rather than a finding about the data.
        gate = self.gate_for(field)
        if gate is not None and not gate.met:
            return ResolvedField(
                field=field,
                value=None,
                status=Status.UNKNOWN_INSUFFICIENT_EVIDENCE,
                confidence=None,
                supporting=[],
                dissenting=[],
                source_claim_ids=all_ids,
                weights_used={},
                resolution_method=ResolutionMethod.CAPABILITY_GATE,
                resolution_reason=(
                    f"the dataset cannot support this field: {gate.detail}. "
                    f"{len(claims)} claim(s) are retained and unmodified."
                ),
                reason_code=gate.reason_code,
                resolver_version=self.version,
            )

        if all(c.value is None for c in claims) and unknown_cfg.get("all_null_is_unknown", True):
            return self._unknown(
                field, all_ids, ResolutionMethod.INSUFFICIENT_EVIDENCE,
                f"all {len(claims)} claim(s) on this field are null -- annotators "
                f"looked and could not determine a value",
            )

        weighted = [self._weigh(c, tradition) for c in claims if c.value is not None]
        weights = {wc.claim.claim_id: round(wc.weight, 6) for wc in weighted}

        groups: dict[str, list[_WeightedClaim]] = defaultdict(list)
        for wc in weighted:
            groups[wc.canonical].append(wc)

        group_weight = {k: sum(wc.weight for wc in v) for k, v in groups.items()}
        total_weight = sum(group_weight.values()) or 1.0

        # The weighted consensus comes first and is what conflict is measured
        # against. Applying expert preference before this step would make the
        # expert the winner and so hide the very disagreement worth catching.
        consensus_key = max(group_weight, key=lambda k: group_weight[k])
        consensus_value = groups[consensus_key][0].claim.value

        conflict = self._classify_conflict(
            spec, weighted, consensus_key, consensus_value, total_weight
        )

        winner_key, winner_value = consensus_key, consensus_value
        experts = [wc for wc in weighted if wc.is_expert]
        if experts and self.config.get("expert", {}).get("prefer_expert_value", True):
            best_expert = max(experts, key=lambda wc: wc.weight)
            winner_key = best_expert.canonical
            winner_value = best_expert.claim.value

        winner_group = groups[winner_key]
        supporting = [wc.claim.claim_id for wc in winner_group]
        dissenting = [
            wc.claim.claim_id for wc in weighted if wc.canonical != winner_key
        ]

        confidence = self._aggregate_confidence(winner_group)
        method, status, reason = self._decide(
            spec, weighted, winner_group, confidence, conflict, total_weight
        )
        status, reason = self._cap_sensitive_status(field, winner_value, status, reason)

        return ResolvedField(
            field=field,
            value=winner_value,
            status=status,
            confidence=confidence,
            supporting=supporting,
            dissenting=dissenting,
            source_claim_ids=all_ids,
            weights_used=weights,
            resolution_method=method,
            resolution_reason=reason,
            resolver_version=self.version,
        )

    # -- conflict classification (Modification 3) ---------------------------
    def _classify_conflict(
        self,
        spec: FieldSpec,
        weighted: list[_WeightedClaim],
        consensus_key: str,
        consensus_value: Any,
        total_weight: float,
    ) -> _Conflict:
        """Classify disagreement about the *value*, not about certainty.

        Conflict is judged symmetrically: it is a property of two readings
        standing against each other, not of which one happens to outweigh the
        other. That matters because a verified expert usually outweighs a model,
        so a test phrased as "does the expert dissent from the winner" would
        find nothing precisely when the expert and the model contradict each
        other -- the case that most needs a human.

        An expert asserting the same value with lower confidence is agreement
        and produces no conflict at all.
        """
        cfg = self.config.get("conflict", {})

        # Expert conflict: a sufficiently weighted expert on one side, and
        # meaningful weight asserting something materially different on the other.
        exp_cfg = cfg.get("expert_conflict", {})
        if exp_cfg.get("enabled", True):
            min_expert_weight = float(exp_cfg.get("min_expert_weight", 0.3))
            min_opposing = float(exp_cfg.get("min_opposing_share", 0.10))
            cancels = bool(exp_cfg.get("corroboration_cancels", True))
            experts = [
                wc for wc in weighted
                if wc.is_expert and wc.weight >= min_expert_weight
            ]
            for expert in sorted(experts, key=lambda wc: -wc.weight):
                opposing = [
                    wc for wc in weighted
                    if self._materially_differs(spec, wc.claim.value, expert.claim.value)
                ]
                if not opposing:
                    continue
                share = sum(wc.weight for wc in opposing) / total_weight
                if share < min_opposing:
                    continue

                # Corroboration cancels the escalation. An expert standing alone
                # against a contradicting claim has nothing but their own
                # authority behind them, and that is what a human needs to
                # adjudicate. An expert whose reading is independently supported
                # by someone else is not in that position: the minority dissent
                # is worth recording and reviewing, but calling it an expert
                # conflict would flood the queue with cases the evidence has
                # already settled.
                corroborators = {
                    wc.claim.annotator_id for wc in weighted
                    if wc.canonical == expert.canonical
                } - {expert.claim.annotator_id}
                if cancels and corroborators:
                    continue

                return _Conflict(
                    kind="expert",
                    expert=expert,
                    opposing=max(opposing, key=lambda wc: wc.weight),
                    opposing_share=share,
                )

        # Model conflict: two machine annotators materially at odds, with no
        # human claim already siding with either of them. If a human -- expert
        # or not -- has weighed in on one side, the disagreement is no longer
        # an unadjudicated machine dispute: a person has already looked at it.
        # That case is handled above (expert siding with one side is
        # EXPERT_RESOLUTION or, per corroboration_cancels, an ordinary review)
        # or falls through to the ordinary-disagreement path below.
        mod_cfg = cfg.get("model_conflict", {})
        if mod_cfg.get("enabled", True):
            min_weight = float(mod_cfg.get("min_weight", 0.15))
            machines = [
                wc for wc in weighted if wc.is_machine and wc.weight >= min_weight
            ]
            humans = [wc for wc in weighted if wc.is_human]
            for a in sorted(machines, key=lambda wc: -wc.weight):
                opposing = [
                    wc for wc in machines
                    if self._materially_differs(spec, wc.claim.value, a.claim.value)
                ]
                if not opposing:
                    continue
                best = max(opposing, key=lambda wc: wc.weight)
                human_sided = any(
                    not self._materially_differs(spec, h.claim.value, a.claim.value)
                    or not self._materially_differs(spec, h.claim.value, best.claim.value)
                    for h in humans
                )
                if human_sided:
                    continue
                return _Conflict(
                    kind="model",
                    expert=a,
                    opposing=best,
                    opposing_share=sum(wc.weight for wc in opposing) / total_weight,
                )

        # Ordinary disagreement: recorded, routed to REVIEW, never an error.
        min_share = float(cfg.get("min_dissent_share", 0.25))
        dissenters = [
            wc for wc in weighted
            if self._materially_differs(spec, wc.claim.value, consensus_value)
        ]
        if dissenters:
            best = max(dissenters, key=lambda wc: wc.weight)
            share = sum(wc.weight for wc in dissenters) / total_weight
            if share >= min_share:
                return _Conflict(kind="ordinary", opposing=best, opposing_share=share)

        return _Conflict(kind=None)

    # -- status decision ----------------------------------------------------
    def _decide(
        self,
        spec: FieldSpec,
        weighted: list[_WeightedClaim],
        winner_group: list[_WeightedClaim],
        confidence: float | None,
        conflict: _Conflict,
        total_weight: float,
    ) -> tuple[ResolutionMethod, Status, str]:
        kind = conflict.kind
        dissenter = conflict.opposing
        conf_cfg = self.config.get("confidence", {})
        accept_at = float(conf_cfg.get("accept_at", 0.85))
        review_at = float(conf_cfg.get("review_at", 0.60))

        if kind == "expert":
            exp, opp = conflict.expert, conflict.opposing
            return (
                ResolutionMethod.EXPERT_CONFLICT,
                Status.EXPERT_REVIEW_REQUIRED,
                f"verified expert {exp.profile.annotator_id} asserts "
                f"{exp.claim.value!r} (weight {exp.weight:.3f}) while "
                f"{opp.profile.annotator_id} asserts {opp.claim.value!r} "
                f"(weight {opp.weight:.3f}, {conflict.opposing_share:.0%} of "
                f"total). These differ materially, not merely in certainty. The "
                f"expert's reading is reported because it carries more weight, "
                f"but the field is NOT settled: both claims are preserved and a "
                f"human must decide.",
            )
        if kind == "model":
            a, b = conflict.expert, conflict.opposing
            return (
                ResolutionMethod.MODEL_CONFLICT,
                Status.ADJUDICATION_REQUIRED,
                f"machine annotators disagree materially: "
                f"{a.profile.annotator_id} asserts {a.claim.value!r} and "
                f"{b.profile.annotator_id} asserts {b.claim.value!r}. No human "
                f"claim is present to break the tie. Adjudication required; "
                f"neither claim is discarded.",
            )

        experts_agreeing = [wc for wc in winner_group if wc.is_expert]
        if experts_agreeing:
            expert = max(experts_agreeing, key=lambda wc: wc.weight)
            status = Status.ACCEPTED
            note = ""
            outweighed = [wc for wc in weighted if wc not in winner_group]
            if kind == "ordinary" and dissenter is not None:
                status = Status.REVIEW
                note = (
                    f" A non-expert dissent from "
                    f"{dissenter.profile.annotator_id} is recorded."
                )
            elif outweighed:
                # The dissent didn't cross the conflict threshold, so it does
                # not change the status -- but it is real disagreement and
                # `dissenting` names it structurally. The prose should too,
                # rather than making a reader cross-reference that list to
                # discover a materially different value was asserted.
                names = ", ".join(sorted({wc.profile.annotator_id for wc in outweighed}))
                note = (
                    f" A minority reading from {names} did not carry enough "
                    f"weight to affect the status; it is preserved in "
                    f"`dissenting`."
                )
            return (
                ResolutionMethod.EXPERT_RESOLUTION,
                status,
                f"resolved on the authority of {expert.profile.annotator_id} "
                f"(verified expert, weight {expert.weight:.3f}), who is among "
                f"{len(winner_group)} claim(s) supporting this value.{note}",
            )

        single_cfg = self.config.get("single_claim", {})
        self_sufficient = {
            Method(m) for m in single_cfg.get("self_sufficient_methods", [])
        }
        if len(weighted) == 1:
            only = weighted[0]
            try:
                method_enum = Method(only.claim.method)
            except ValueError:
                method_enum = None
            if method_enum in self_sufficient:
                return (
                    ResolutionMethod.SINGLE_HIGH_CONFIDENCE,
                    Status.ACCEPTED,
                    f"a single {method_enum.value} claim from "
                    f"{only.profile.annotator_id}; this method is trusted to "
                    f"resolve alone for the fields the catalogue lets it claim.",
                )
            if (confidence or 0.0) >= float(single_cfg.get("high_confidence_at", 0.85)):
                return (
                    ResolutionMethod.SINGLE_HIGH_CONFIDENCE,
                    Status.ACCEPTED,
                    f"a single claim from {only.profile.annotator_id} at "
                    f"confidence {confidence:.2f}, above the single-claim "
                    f"threshold. No corroboration exists.",
                )

        if kind == "ordinary" and dissenter is not None:
            return (
                ResolutionMethod.WEIGHTED_CONSENSUS,
                Status.REVIEW,
                f"weighted consensus, but {dissenter.profile.annotator_id} "
                f"dissents materially with {conflict.opposing_share:.0%} of the "
                f"weight. Value stands provisionally; the dissent is preserved.",
            )

        if confidence is None:
            return (
                ResolutionMethod.WEIGHTED_CONSENSUS,
                Status.HUMAN_REQUIRED,
                f"{len(winner_group)} claim(s) agree but none states a "
                f"confidence, so the result cannot be routed automatically.",
            )
        if confidence >= accept_at:
            status = Status.ACCEPTED
        elif confidence >= review_at:
            status = Status.REVIEW
        else:
            status = Status.HUMAN_REQUIRED
        return (
            ResolutionMethod.WEIGHTED_CONSENSUS,
            status,
            f"weighted consensus of {len(winner_group)} agreeing claim(s) at "
            f"confidence {confidence:.2f} (accept >= {accept_at}, "
            f"review >= {review_at}).",
        )

    # -- never-auto-accept policy (Phase B, approved decision 3 of the
    #    2026-09-12 canonical-schema follow-up) ------------------------------
    def _cap_sensitive_status(
        self, field: str, value: Any, status: Status, reason: str
    ) -> tuple[Status, str]:
        """Gender presentation, age group and gender-role interpretation never
        clear REVIEW automatically, however well corroborated.

        This is a named, auditable policy read from resolver.yaml's
        ``never_auto_accept`` block, not a hardcoded special case: widening or
        narrowing which fields it covers is a config change, and every capped
        ResolvedField's reason says so, so the cap is visible to anyone
        reading the record rather than a silent floor.

        Applies in two shapes. A plain field (``gender_role_interpretation``)
        is capped directly. A composite field (``figure_details``) is capped
        only when at least one entry in the winning value actually sets one of
        the named sensitive sub-fields -- a figure_details claim with every
        gender_presentation/age_group left null (the ordinary case for an
        abstracted figure) is not penalised for a sensitivity it never
        exercised.
        """
        if status is not Status.ACCEPTED:
            return status, reason

        cfg = self.config.get("never_auto_accept", {})
        note = (
            " Capped below ACCEPTED by policy: this field never auto-resolves "
            "above REVIEW, however well corroborated -- see resolver.yaml's "
            "never_auto_accept."
        )

        if field in set(cfg.get("fields", [])):
            return Status.REVIEW, reason + note

        sub_fields = (cfg.get("composite_fields", {}) or {}).get(field)
        if sub_fields and isinstance(value, list):
            for entry in value:
                if isinstance(entry, dict) and any(
                    entry.get(sf) is not None for sf in sub_fields
                ):
                    return Status.REVIEW, reason + note

        return status, reason

    def _aggregate_confidence(self, group: list[_WeightedClaim]) -> float | None:
        stated = [
            (wc.weight, wc.claim.confidence)
            for wc in group if wc.claim.confidence is not None
        ]
        if not stated:
            return None
        total = sum(w for w, _ in stated) or 1.0
        return round(sum(w * c for w, c in stated) / total, 4)

    def _unknown(
        self, field: str, ids: list[str], method: ResolutionMethod, reason: str
    ) -> ResolvedField:
        return ResolvedField(
            field=field,
            value=None,
            status=Status.UNKNOWN_INSUFFICIENT_EVIDENCE,
            confidence=None,
            supporting=[],
            dissenting=[],
            source_claim_ids=ids,
            weights_used={},
            resolution_method=method,
            resolution_reason=reason,
            resolver_version=self.version,
        )

    # -- per-image ----------------------------------------------------------
    def resolve_image(
        self, image_id: str, claims: Iterable[Claim], *, tradition: str | None = None
    ) -> ResolvedRecord:
        by_field: dict[str, list[Claim]] = defaultdict(list)
        for c in claims:
            by_field[c.field].append(c)

        # The tradition used for reliability lookup comes from the claims
        # themselves when the caller does not supply one.
        if tradition is None:
            trad_claims = by_field.get("tradition_id", [])
            meta = [c for c in trad_claims if c.method == Method.METADATA.value]
            pick = meta or trad_claims
            if pick:
                tradition = pick[0].value

        resolved: dict[str, ResolvedField] = {}
        for field, field_claims in by_field.items():
            rf = self.resolve_field(field, field_claims, tradition=tradition)
            if rf is not None:
                resolved[field] = rf

        return ResolvedRecord(
            image_id=image_id,
            fields=resolved,
            resolver_version=self.version,
            schema_version=SCHEMA_VERSION,
        )

    def resolve_all(
        self,
        claims_by_image: dict[str, list[Claim]],
        *,
        tradition_of: dict[str, str] | None = None,
    ) -> dict[str, ResolvedRecord]:
        tradition_of = tradition_of or {}
        return {
            image_id: self.resolve_image(
                image_id, cs, tradition=tradition_of.get(image_id)
            )
            for image_id, cs in claims_by_image.items()
        }
