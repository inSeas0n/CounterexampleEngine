"""Opt-in sanitized NDJSON failure-trace emitter for the Wave 10 Proof-Canon Flywheel.

Schema: ``ce-flywheel-trace-v1``

Invariants:
- Strictly opt-in: ``trace_path is None`` performs ``0`` filesystem operations.
- Failure-only: ``result.passed is True`` emits ``0`` records.
- Fail-closed post-scrub redaction: scrubs Windows drive paths (including
  JSON-escaped double-backslash paths), POSIX ``/Users/`` & ``/home/`` & ``/tmp/``
  paths, API/token secrets, and every ``T2_EMBARGOED_COORDINATED_DISCLOSURE``
  repository identifier dynamically loaded from ``constellation_freeze_ledger.json``.
  Verifies zero surviving leak tokens *after* JSON serialization before writing.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ce_engine.certify.snap_and_certify import CertifyResult
    from ce_engine.spec.spec import ConjectureSpec, ExactWitness

FLYWHEEL_TRACE_SCHEMA: str = "ce-flywheel-trace-v1"
MAX_TRACE_LINE_BYTES: int = 16 * 1024
EMBARGOED_LEDGER_STATUS: str = "T2_EMBARGOED_COORDINATED_DISCLOSURE"

_WIN_DRIVE_PATH_RE = re.compile(r"(?i)[A-Za-z]:[/\\]+[^\s\"'<>|,;)}\]]+")
_POSIX_PATH_RE = re.compile(r"(?:/Users/|/home/|/tmp/)[^\s\"'<>|,;)}\]]+")
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(?<![A-Za-z0-9])bearer\s+[A-Za-z0-9._~+/=-]{6,}"),
    re.compile(r"(?<![A-Za-z0-9])(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{10,}\b"),
    re.compile(r"(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{12,}\b"),
    re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{10,}\b"),
    re.compile(r"(?<![A-Za-z0-9])sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(
        r"(?i)(?<![A-Za-z0-9])(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key|password)\s*[:=]\s*\S{8,}"
    ),
)
_LEAK_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("win_drive_path", re.compile(r"(?i)[A-Za-z]:[/\\]+")),
    ("posix_home_or_tmp", re.compile(r"(?:/Users/|/home/|/tmp/)")),
)


@dataclass(slots=True)
class FlywheelFailureRecord:
    """Sanitized failure-trace record serialized as one NDJSON line."""

    schema_version: str
    conjecture_id: str
    domain: str
    stage_reached: str
    passed: bool
    witness_kind: str
    witness_n: int
    manifold: str | None = None
    kill_codes: list[str] = field(default_factory=list)
    is_valid_in_X: bool = False
    margin_lo: float | None = None
    margin_hi: float | None = None
    pos_axioms: list[str] = field(default_factory=list)
    neg_rejected: bool = False
    wall_sec: float = 0.0
    exact_reason: str = ""
    notes: str = ""
    record_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_freeze_ledger_path() -> Path:
    """Return the default optional freeze-ledger path (via `CE_FREEZE_LEDGER_PATH`)."""
    env_override = os.environ.get("CE_FREEZE_LEDGER_PATH", "").strip()
    if env_override:
        return Path(env_override)
    return Path(__file__).resolve().parents[3] / "data" / "freeze_ledger.json"


def load_embargoed_repo_names(
    freeze_ledger_path: Path | str | None = None,
) -> tuple[str, ...]:
    """Load ``T2_EMBARGOED_COORDINATED_DISCLOSURE`` repo names dynamically (0 hardcoded names).

    Fails closed (raises ``FileNotFoundError`` / ``ValueError``) if an explicit
    ``freeze_ledger_path`` is supplied and missing or malformed. When ``None``,
    uses the default workspace ledger if present on disk.
    """
    explicit = freeze_ledger_path is not None
    ledger_path = Path(freeze_ledger_path) if explicit else default_freeze_ledger_path()
    if not ledger_path.is_file():
        if explicit:
            raise FileNotFoundError(f"Freeze ledger not found: {ledger_path}")
        return ()

    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("repos"), list):
        raise ValueError("Invalid freeze ledger JSON: expected object with 'repos' list")

    names: set[str] = set()
    for entry in raw["repos"]:
        if not isinstance(entry, dict):
            continue
        if str(entry.get("status", "")).strip() == EMBARGOED_LEDGER_STATUS:
            name = str(entry.get("name", "")).strip()
            if name:
                names.add(name)
                alt_under = name.replace("-", "_")
                alt_dash = name.replace("_", "-")
                names.add(alt_under)
                names.add(alt_dash)
    return tuple(sorted(names, key=lambda s: (-len(s), s.lower())))


def _compile_embargo_patterns(embargoed_names: Sequence[str]) -> tuple[re.Pattern[str], ...]:
    pats: list[re.Pattern[str]] = []
    seen: set[str] = set()
    for raw_name in embargoed_names:
        name = str(raw_name).strip()
        if not name:
            continue
        low = name.lower()
        if low in seen:
            continue
        seen.add(low)
        pats.append(re.compile(re.escape(name), re.IGNORECASE))
    return tuple(pats)


def sanitize_trace_text(
    text: str,
    embargoed_names: Sequence[str] = (),
    *,
    max_chars: int = 1024,
) -> str:
    """Scrub host paths, secret tokens, and embargoed identifiers from trace text."""
    if not text:
        return ""
    cleaned = _WIN_DRIVE_PATH_RE.sub("[REDACTED_PATH]", str(text))
    cleaned = _POSIX_PATH_RE.sub("[REDACTED_PATH]", cleaned)
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED_SECRET]", cleaned)
    for emb_pat in _compile_embargo_patterns(embargoed_names):
        cleaned = emb_pat.sub("[REDACTED_EMBARGO]", cleaned)
    cleaned = " ".join(cleaned.splitlines()).strip()
    if max_chars > 3 and len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def has_unsanitized_leak(
    payload_json: str,
    embargoed_names: Sequence[str] = (),
) -> list[str]:
    """Return non-empty leak categories if any path, secret, or embargo survived serialization."""
    leaks: list[str] = []
    if not payload_json:
        return leaks
    for label, pat in _LEAK_PATH_PATTERNS:
        if pat.search(payload_json) is not None:
            leaks.append(label)
    for idx, pat in enumerate(_SECRET_PATTERNS):
        if pat.search(payload_json) is not None:
            leaks.append(f"secret_pattern_{idx}")
    for emb_pat in _compile_embargo_patterns(embargoed_names):
        if emb_pat.search(payload_json) is not None:
            leaks.append("embargoed_identifier")
            break
    return leaks


def _safe_finite_float(value: Any) -> float | None:
    try:
        f = float(value)
    except TypeError, ValueError:
        return None
    if not math.isfinite(f):
        return None
    return round(f, 12)


def _serialize_checked_record(
    rec: FlywheelFailureRecord,
    embargoed_names: Sequence[str],
) -> tuple[dict[str, Any], str]:
    core = rec.to_dict()
    core.pop("record_sha256", None)
    core_json = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    rec.record_sha256 = sha256(core_json.encode("utf-8")).hexdigest()
    payload = rec.to_dict()
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    leaks = has_unsanitized_leak(serialized, embargoed_names)
    if leaks:
        raise ValueError(f"Fail-closed trace redaction rejected unsanitized leak(s): {leaks}")
    return payload, serialized


def emit_flywheel_failure_record(
    trace_path: Path | str | None,
    *,
    spec: ConjectureSpec,
    witness: ExactWitness,
    result: CertifyResult,
    manifold: str | None = None,
    kill_codes: Sequence[str] = (),
    freeze_ledger_path: Path | str | None = None,
    extra_embargoed_names: Sequence[str] = (),
) -> dict[str, Any] | None:
    """Append one sanitized ``ce-flywheel-trace-v1`` NDJSON failure record when opted in.

    Returns ``None`` with zero disk writes whenever ``trace_path is None`` or
    ``result.passed is True``.
    """
    if trace_path is None or result.passed:
        return None

    loaded_embargo = load_embargoed_repo_names(freeze_ledger_path)
    embargoed_names = tuple(dict.fromkeys([*loaded_embargo, *extra_embargoed_names]))

    raw_domain = str(getattr(spec.meta.provenance, "domain", "unknown") or "unknown")
    clean_conjecture_id = sanitize_trace_text(
        str(spec.meta.conjecture_id), embargoed_names, max_chars=160
    )
    clean_domain = sanitize_trace_text(raw_domain, embargoed_names, max_chars=80)
    clean_stage = sanitize_trace_text(str(result.stage_reached), embargoed_names, max_chars=80)
    clean_kind = sanitize_trace_text(str(witness.kind), embargoed_names, max_chars=80)
    clean_manifold = (
        sanitize_trace_text(str(manifold), embargoed_names, max_chars=80)
        if manifold is not None
        else None
    )
    clean_kill_codes = [
        sanitize_trace_text(str(code), embargoed_names, max_chars=80) for code in kill_codes
    ]
    clean_axioms = [
        sanitize_trace_text(str(ax), embargoed_names, max_chars=80) for ax in result.pos_axioms
    ]
    clean_reason = sanitize_trace_text(
        str(getattr(result.exact_result, "reason", "") or ""),
        embargoed_names,
        max_chars=1024,
    )
    clean_notes = sanitize_trace_text(str(result.notes or ""), embargoed_names, max_chars=2048)

    rec = FlywheelFailureRecord(
        schema_version=FLYWHEEL_TRACE_SCHEMA,
        conjecture_id=clean_conjecture_id,
        domain=clean_domain,
        stage_reached=clean_stage,
        passed=False,
        witness_kind=clean_kind,
        witness_n=int(witness.n),
        manifold=clean_manifold,
        kill_codes=clean_kill_codes,
        is_valid_in_X=bool(getattr(result.exact_result, "is_valid_in_X", False)),
        margin_lo=_safe_finite_float(getattr(result.exact_result, "margin_lo", None)),
        margin_hi=_safe_finite_float(getattr(result.exact_result, "margin_hi", None)),
        pos_axioms=clean_axioms,
        neg_rejected=bool(result.neg_rejected),
        wall_sec=round(max(0.0, float(result.wall_sec)), 6),
        exact_reason=clean_reason,
        notes=clean_notes,
    )

    payload, serialized = _serialize_checked_record(rec, embargoed_names)
    if len(serialized.encode("utf-8")) > MAX_TRACE_LINE_BYTES:
        rec.notes = sanitize_trace_text(rec.notes, embargoed_names, max_chars=512)
        rec.exact_reason = sanitize_trace_text(rec.exact_reason, embargoed_names, max_chars=256)
        payload, serialized = _serialize_checked_record(rec, embargoed_names)
        if len(serialized.encode("utf-8")) > MAX_TRACE_LINE_BYTES:
            raise ValueError(f"Serialized trace record exceeds {MAX_TRACE_LINE_BYTES} byte limit")

    out_path = Path(trace_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(serialized + "\n")
    return payload


__all__ = [
    "EMBARGOED_LEDGER_STATUS",
    "FLYWHEEL_TRACE_SCHEMA",
    "MAX_TRACE_LINE_BYTES",
    "FlywheelFailureRecord",
    "default_freeze_ledger_path",
    "emit_flywheel_failure_record",
    "has_unsanitized_leak",
    "load_embargoed_repo_names",
    "sanitize_trace_text",
]
