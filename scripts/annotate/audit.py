"""Contamination audit: find images that do not belong to the class they sit in.

Phase 1 admitted an image if a trusted source held it and its catalogue record
mentioned the style. That test cannot catch the two failures this dataset
actually has:

* **Right subject, wrong style.** A Mewar court painting depicting a Bhil is
  catalogued "Bhil" because the word is in the title. Confirmed on bhil_0002.
* **Not a painting.** Photographs of tombs and forts, and documentary shots of
  artists at work. Confirmed on saura_0004 and across the Mughal collection.

Two tiers, cheapest first:

1. **Rules** (`vocab/audit_rules.yaml`) over catalogue text — free, deterministic,
   covers all 728 images, deliberately over-inclusive.
2. **Verification** (`--audit-verify`) — asks the vision model a single narrow
   question about the flagged images only: is this a reproduction of a painting,
   or a photograph of something else? Narrow questions are what this model is
   good at, and running it only on suspects keeps it affordable.

Nothing is ever deleted. The audit writes a review list; acting on it is a
separate, explicit step that produces an exclusion file Phase 2 can honour.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from ..logging_setup import get_logger
from .config import AnnotateConfig
from .dataset_index import ImageRecord, IndexReport

log = get_logger("annotate.audit")

RULES_PATH = Path(__file__).parent / "vocab" / "audit_rules.yaml"

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


@dataclass
class Flag:
    rule_id: str
    category: str
    severity: str
    matched: str
    explain: str


@dataclass
class Suspect:
    record: ImageRecord
    flags: list[Flag] = field(default_factory=list)
    verdict: str = ""          # filled by --audit-verify
    verdict_reason: str = ""

    @property
    def worst(self) -> str:
        return min((f.severity for f in self.flags),
                   key=lambda s: SEVERITY_ORDER.get(s, 9), default="low")


def load_rules() -> list[dict[str, Any]]:
    data = yaml.safe_load(RULES_PATH.read_text(encoding="utf-8")) or {}
    return list(data.get("rules", []))


def _haystack(rec: ImageRecord, match_field: str | None) -> str:
    if match_field:
        return str(getattr(rec, match_field, "") or "").lower()
    # Strip the HTML that some Met records carry in their title field.
    parts = [rec.title, rec.collection, rec.substyle]
    text = " ".join(str(p or "") for p in parts)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).lower()


def check(rec: ImageRecord, rules: list[dict[str, Any]]) -> list[Flag]:
    flags: list[Flag] = []
    for rule in rules:
        applies = rule.get("applies_to") or ["folk", "court"]
        if rec.tradition not in applies:
            continue

        text = _haystack(rec, rule.get("match_field"))
        if not text:
            continue

        hit = next((p for p in (rule.get("any") or []) if re.search(p, text)), None)
        if not hit:
            continue

        # `unless` rescues legitimate cases the broad pattern would catch.
        if any(re.search(p, text) for p in (rule.get("unless") or [])):
            continue

        # Museums bind folk paintings into albums of their own: "from a Kalighat
        # album" is a provenance note, not a court format. But "Folio from the
        # Davis Album" is a collector's album and genuinely signals court work.
        # The discriminator is whether the album is named after THIS style.
        if rule.get("unless_style_album") and rec.style:
            if re.search(rf"\b{re.escape(rec.style)}\s+(album|series|set|scroll)\b", text):
                continue

        flags.append(Flag(
            rule_id=str(rule.get("id", "?")),
            category=str(rule.get("category", "other")),
            severity=str(rule.get("severity", "medium")),
            matched=re.search(hit, text).group(0),
            explain=str(rule.get("explain", "")).strip(),
        ))
    return flags


def audit(reports: dict[str, IndexReport]) -> list[Suspect]:
    rules = load_rules()
    suspects: list[Suspect] = []
    for rep in reports.values():
        for rec in rep.records:
            flags = check(rec, rules)
            if flags:
                suspects.append(Suspect(record=rec, flags=flags))
    suspects.sort(key=lambda s: (SEVERITY_ORDER.get(s.worst, 9),
                                 s.record.style, s.record.image_id))
    return suspects


# ---------------------------------------------------------------------------
#  Tier 2 — narrow visual verification of flagged images only
# ---------------------------------------------------------------------------
VERIFY_PROMPT = """Look at this image and answer ONE narrow question.

Is this a reproduction of a PAINTING or drawing (a flat painted or drawn
artwork, photographed or scanned straight-on), or is it a photograph of
something else?

Return ONLY this JSON:
{"kind": "<one of: painting, architecture-photo, object-photo, person-photo,
           installation-photo, textile-object, print-engraving, unclear>",
 "confidence": 0.0-1.0,
 "reason": "<one short sentence describing what you actually see>"}

Guidance:
- "painting" means the whole frame is essentially the artwork surface.
- "architecture-photo" means a building, wall, tomb or interior.
- "person-photo" means people are the subject, e.g. an artist at work.
- "installation-photo" means an artwork displayed in a gallery with the room,
  frame, plinth or lighting clearly in shot.
- A mural painted on a wall and filling the frame is "painting", NOT
  architecture."""

#: Verdicts that mean "this is not a usable painting reproduction".
BAD_KINDS = {"architecture-photo", "object-photo", "person-photo", "textile-object"}


def verify(suspects: list[Suspect], provider, *, max_tokens: int = 400,
           limit: int = 0) -> int:
    """Ask the vision model to confirm the flagged images. Returns count checked."""
    from .providers.base import extract_json

    todo = [s for s in suspects if s.worst in ("high", "medium")]
    if limit > 0:
        todo = todo[:limit]

    checked = 0
    for s in todo:
        resp = provider.complete(VERIFY_PROMPT, s.record.abs_path, max_tokens=max_tokens)
        if not resp.ok:
            s.verdict = "error"
            s.verdict_reason = resp.error[:160]
            log.warning("%s: verification failed (%s)", s.record.image_id, resp.error)
            continue
        data = resp.data if isinstance(resp.data, dict) else (extract_json(resp.raw_text) or {})
        s.verdict = str(data.get("kind", "unclear"))
        s.verdict_reason = str(data.get("reason", ""))[:200]
        checked += 1
        log.info("%-18s -> %-20s %s", s.record.image_id, s.verdict, s.verdict_reason[:70])
    return checked


# ---------------------------------------------------------------------------
#  Reporting
# ---------------------------------------------------------------------------
def write_report(cfg: AnnotateConfig, suspects: list[Suspect],
                 reports: dict[str, IndexReport]) -> Path:
    out = cfg.reports_dir / "contamination_audit.md"
    out.parent.mkdir(parents=True, exist_ok=True)

    total = sum(len(r.records) for r in reports.values())
    # Low-severity provenance notes are an aggregate signal, not a to-do list.
    # Counting them in the headline made 90% of the dataset look "flagged" and
    # buried the 30-odd images that actually need a decision.
    actionable = [s for s in suspects if s.worst in ("high", "medium")]
    by_cat: dict[str, list[Suspect]] = defaultdict(list)
    for s in suspects:
        by_cat[s.flags[0].category].append(s)

    # Per-style exposure: a style with 3 images and 2 flags is in real trouble;
    # one with 100 and 5 is not.
    style_totals = Counter()
    for rep in reports.values():
        for style, n in rep.counts_by_style().items():
            style_totals[style] += n
    style_flagged = Counter(s.record.style for s in suspects
                            if s.worst in ("high", "medium"))

    lines = [
        "# Contamination audit",
        "",
        f"_Generated {date.today().isoformat()}_",
        "",
        "Phase 1 admitted an image if a trusted source held it and its catalogue",
        "record named the style. That cannot catch a court painting that *depicts*",
        "a tribal subject, nor a photograph of a building. This audit reads the",
        "catalogue text for both. **Flags are requests for a human glance, not",
        "verdicts, and nothing here has been deleted.**",
        "",
        "## Summary",
        "",
        f"- Images audited: **{total}**",
        f"- **Needing a decision: {len(actionable)}** ({100*len(actionable)/total:.1f}%)",
        f"  - High severity: **{sum(1 for s in suspects if s.worst == 'high')}**",
        f"  - Medium severity: **{sum(1 for s in suspects if s.worst == 'medium')}**",
        f"- Low-severity provenance notes: {sum(1 for s in suspects if s.worst == 'low')}"
        " (aggregate signal, no action implied)",
        "",
        "### Exposure by style",
        "",
        "Percentage matters more than count: a style with three images cannot",
        "absorb two bad ones.",
        "",
        "| Style | Images | Flagged (high+med) | % |",
        "|---|---:|---:|---:|",
    ]
    for style, n in sorted(style_totals.items(), key=lambda kv: -(style_flagged[kv[0]] / max(kv[1], 1))):
        f = style_flagged.get(style, 0)
        pct = 100 * f / n if n else 0
        warn = "  **<- critical**" if pct >= 25 and n <= 25 else ""
        lines.append(f"| {style} | {n} | {f} | {pct:.0f}%{warn} |")

    for category in ("wrong-tradition", "wrong-style", "not-artwork", "provenance"):
        items = by_cat.get(category)
        if not items:
            continue
        lines += ["", f"## {category} ({len(items)})", ""]
        if category == "provenance":
            lines += ["Aggregate signal only — listing suppressed.", ""]
            continue
        lines += ["| Image | Style | Rule | Matched | Verdict | Title |",
                  "|---|---|---|---|---|---|"]
        for s in items[:120]:
            r = s.record
            title = re.sub(r"<[^>]+>", " ", r.title or "")[:70].replace("|", "/")
            verdict = s.verdict or "-"
            lines.append(
                f"| `{r.image_id}` | {r.style} | {s.flags[0].rule_id} | "
                f"`{s.flags[0].matched}` | {verdict} | {title} |"
            )

    lines += ["", "## What the rules mean", ""]
    seen: set[str] = set()
    for s in suspects:
        for f in s.flags:
            if f.rule_id in seen:
                continue
            seen.add(f.rule_id)
            lines += [f"**`{f.rule_id}`** ({f.severity}) — {f.explain}", ""]

    verified = [s for s in suspects if s.verdict]
    if verified:
        confirmed = [s for s in verified if s.verdict in BAD_KINDS]
        lines += [
            "## Visual verification",
            "",
            f"- Checked: **{len(verified)}**",
            f"- Confirmed not a painting: **{len(confirmed)}**",
            f"- Cleared as paintings: **{sum(1 for s in verified if s.verdict == 'painting')}**",
            "",
        ]

    lines += [
        "## Next step",
        "",
        "Review the tables above and delete the lines you disagree with from",
        "`annotations/audit/exclusions.txt`. Phase 2 skips every image_id listed",
        "there, so nothing is lost — an exclusion can be undone by deleting a line.",
        "",
        "```powershell",
        "python annotate_dataset.py --audit-verify   # ask the model about flagged images",
        "python annotate_dataset.py --audit-apply    # write exclusions.txt",
        "```",
    ]

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Wrote %s", out)
    return out


def write_suspects(cfg: AnnotateConfig, suspects: list[Suspect]) -> Path:
    out_dir = cfg.annotations_dir / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "suspects.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for s in suspects:
            fh.write(json.dumps({
                "image_id": s.record.image_id,
                "style": s.record.style,
                "tradition": s.record.tradition,
                "local_path": s.record.abs_path.as_posix(),
                "title": re.sub(r"<[^>]+>", " ", s.record.title or "").strip(),
                "museum": s.record.museum,
                "severity": s.worst,
                "verdict": s.verdict,
                "verdict_reason": s.verdict_reason,
                "flags": [{"rule": f.rule_id, "category": f.category,
                           "severity": f.severity, "matched": f.matched}
                          for f in s.flags],
            }, ensure_ascii=False) + "\n")
    return path


def write_exclusions(cfg: AnnotateConfig, suspects: list[Suspect]) -> Path:
    """Write the exclusion list. High severity, plus anything verification
    confirmed is not a painting."""
    out_dir = cfg.annotations_dir / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "exclusions.txt"

    chosen = [s for s in suspects
              if s.worst == "high" or s.verdict in BAD_KINDS]

    lines = [
        "# Images excluded from Phase 2 annotation.",
        "# One image_id per line; blank lines and # comments ignored.",
        "# Delete a line to put that image back in — nothing has been deleted",
        "# from disk and no Phase 1 file has been modified.",
        "",
    ]
    for s in sorted(chosen, key=lambda s: (s.record.style, s.record.image_id)):
        reason = s.verdict or s.flags[0].rule_id
        title = re.sub(r"<[^>]+>", " ", s.record.title or "")[:60]
        lines.append(f"{s.record.image_id}    # {s.record.style}: {reason} — {title}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Wrote %s (%d exclusions)", path, len(chosen))
    return path


def load_exclusions(cfg: AnnotateConfig) -> set[str]:
    path = cfg.annotations_dir / "audit" / "exclusions.txt"
    if not path.exists():
        return set()
    out: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(line)
    return out
