"""Hard-capped localhost OpenAI-compatible Gemini 4 proxy for AlphaEvolve / OpenEvolve.

Implements every billing & reliability invariant from `python-agents/references/genai_live_deltas.md`:
  - Exact Gemini 4 Standard pricing:
      * `gemini-4-hydrogen`: $1.50 / 1M input, $7.50 / 1M output+thoughts, 0.05x ($0.075 / 1M) cached input
      * `gemini-4-neon`:     $3.00 / 1M input, $15.00 / 1M output+thoughts, 0.05x ($0.15 / 1M) cached input
  - Passes `http_options=HttpOptions(timeout=900_000, retry_options=HttpRetryOptions(attempts=1))`
    so `interactions.create()` NEVER triggers Speakeasy's implicit 5-attempt retry multiplication.
  - Sets `store=False` and `automatic_continuation=False`, and strips deprecated Gemini 4 params
    (`temperature`, `top_p`, `top_k`, `seed`).
  - Catches BOTH `google.genai.errors.APIError` AND `google.genai._interactions_errors.APIError`
    alongside `ContinuationInterruptedError` (if present) and `httpx2.HTTPError`.
  - Non-completed billing accounting: inspects usage on EVERY response (including `incomplete`,
    `failed`, `cancelled`, and `ContinuationInterruptedError.partial_interaction`), always debits
    billed tokens from the atomic JSONL spend ledger, and ONLY returns assistant text when
    `interaction.status == "completed"`.
  - Strictly enforces `--max-usd` (default `$30.00`) via pre-call conservative reservation +
    persistent atomic JSONL reload (restarts NEVER reset cumulative spend). On exhaustion, writes
    a stop-signal file, invokes `on_budget_exhausted`, and returns HTTP `402 Payment Required`
    (never `429`) so clients fail fast with zero retry storms.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

try:
    from google.genai import _interactions_errors as genai_interaction_errors

    _INTERACTIONS_API_ERROR: type[BaseException] = getattr(
        genai_interaction_errors, "APIError", Exception
    )
except ImportError:
    _INTERACTIONS_API_ERROR = RuntimeError

_CONTINUATION_INTERRUPTED_ERROR: type[BaseException] = getattr(
    genai_errors, "ContinuationInterruptedError", RuntimeError
)

DEFAULT_MAX_USD = 30.0
DEFAULT_TIMEOUT_SEC = 300.0
DEPRECATED_GEMINI4_KEYS: frozenset[str] = frozenset({"temperature", "top_p", "top_k", "seed"})


@dataclass(frozen=True, slots=True)
class GeminiModelPolicy:
    """Verified Gemini 4 & Anthropic Claude 5.5/4.6 pricing and thinking policy."""

    model: str
    default_thinking_level: str
    allowed_thinking_levels: frozenset[str]
    input_usd_per_1m: float
    output_usd_per_1m: float  # Output tokens INCLUDING thought tokens
    cached_input_multiplier: float = 0.05
    cache_write_multiplier: float = 1.0
    max_output_tokens: int = 65_536
    reserve_output_tokens: int = 16_384
    provider: str = "gemini"  # "gemini" | "anthropic"


GEMINI4_POLICIES: dict[str, GeminiModelPolicy] = {
    "gemini-4-hydrogen": GeminiModelPolicy(
        model="gemini-4-hydrogen",
        default_thinking_level="xhigh",
        allowed_thinking_levels=frozenset({"low", "medium", "high", "xhigh"}),
        input_usd_per_1m=1.50,
        output_usd_per_1m=7.50,
        cached_input_multiplier=0.05,
        max_output_tokens=65_536,
        reserve_output_tokens=16_384,
        provider="gemini",
    ),
    "gemini-4-neon": GeminiModelPolicy(
        model="gemini-4-neon",
        default_thinking_level="xhigh",
        allowed_thinking_levels=frozenset({"low", "medium", "high", "xhigh"}),
        input_usd_per_1m=3.00,
        output_usd_per_1m=15.00,
        cached_input_multiplier=0.05,
        max_output_tokens=65_536,
        reserve_output_tokens=16_384,
        provider="gemini",
    ),
    # Conservative upper-bound Anthropic Claude 5.5 / 4.6 rates (guarantees strict <= max_usd!)
    "claude-sonnet-5-5": GeminiModelPolicy(
        model="claude-sonnet-5-5",
        default_thinking_level="xhigh",
        allowed_thinking_levels=frozenset({"low", "medium", "high", "xhigh", "max"}),
        input_usd_per_1m=3.00,  # Published $2.00; priced conservatively at $3.00
        output_usd_per_1m=15.00,  # Published $10.00; priced conservatively at $15.00
        cached_input_multiplier=0.10,
        cache_write_multiplier=1.25,
        max_output_tokens=32_768,
        reserve_output_tokens=16_384,
        provider="anthropic",
    ),
    "claude-opus-5-5": GeminiModelPolicy(
        model="claude-opus-5-5",
        default_thinking_level="xhigh",
        allowed_thinking_levels=frozenset({"low", "medium", "high", "xhigh", "max"}),
        input_usd_per_1m=5.00,  # Published $4.00; priced conservatively at $5.00
        output_usd_per_1m=25.00,  # Published $20.00; priced conservatively at $25.00
        cached_input_multiplier=0.10,
        cache_write_multiplier=1.25,
        max_output_tokens=32_768,
        reserve_output_tokens=16_384,
        provider="anthropic",
    ),
    "claude-sonnet-4-6": GeminiModelPolicy(
        model="claude-sonnet-4-6",
        default_thinking_level="high",
        allowed_thinking_levels=frozenset({"low", "medium", "high", "max"}),
        input_usd_per_1m=3.00,
        output_usd_per_1m=15.00,
        cached_input_multiplier=0.10,
        cache_write_multiplier=1.25,
        max_output_tokens=32_768,
        reserve_output_tokens=16_384,
        provider="anthropic",
    ),
    "claude-opus-4-6": GeminiModelPolicy(
        model="claude-opus-4-6",
        default_thinking_level="high",
        allowed_thinking_levels=frozenset({"low", "medium", "high", "max"}),
        input_usd_per_1m=5.00,
        output_usd_per_1m=25.00,
        cached_input_multiplier=0.10,
        cache_write_multiplier=1.25,
        max_output_tokens=32_768,
        reserve_output_tokens=16_384,
        provider="anthropic",
    ),
}

_FATAL_UPSTREAM_QUOTA_PATTERNS: tuple[str, ...] = (
    "exceeded its monthly spending cap",
    "credit balance is too low",
    "insufficient_quota",
    "billing hard limit",
    "spending limit reached",
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AQ\.[A-Za-z0-9._-]{12,}"), "[REDACTED_KEY]"),
    (re.compile(r"AIza[A-Za-z0-9._-]{12,}"), "[REDACTED_KEY]"),
    (re.compile(r"sk-ant-[A-Za-z0-9._-]{12,}"), "[REDACTED_KEY]"),
    (re.compile(r"([?&](?:key|api_key)=)[^&\s\"'`]+", re.IGNORECASE), r"\1[REDACTED_KEY]"),
)


def redact_secrets(text: str, *secrets: str | None) -> str:
    """Scrub API keys and query-string credentials from error messages and ledger logs."""
    out = str(text)
    for sec in secrets:
        if sec and len(sec) >= 8:
            out = out.replace(sec, "[REDACTED_KEY]")
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


@dataclass(frozen=True, slots=True)
class SpendReservation:
    """Pre-call reservation held until commit or release."""

    reservation_id: str
    model: str
    reserved_usd: float
    est_input_tokens: int
    est_output_tokens: int


def compute_gemini_cost_usd(
    policy: GeminiModelPolicy,
    *,
    input_tokens: int,
    billable_output_tokens: int,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    """Compute exact USD cost with provider-accurate cache read/write multipliers."""
    total_in = max(0, int(input_tokens))
    write_in = max(0, int(cache_write_tokens))
    if policy.provider == "anthropic":
        # Anthropic reports uncached `input_tokens`, `cache_read_input_tokens`, and
        # `cache_creation_input_tokens` separately (disjoint counts — NEVER clamp cached to total_in!).
        cached_in = max(0, int(cached_tokens))
        in_cost = (
            (
                total_in
                + cached_in * float(policy.cached_input_multiplier)
                + write_in * float(policy.cache_write_multiplier)
            )
            / 1_000_000.0
        ) * policy.input_usd_per_1m
    else:
        cached_in = min(total_in, max(0, int(cached_tokens)))
        uncached_in = max(0, total_in - cached_in)
        in_cost = (
            (uncached_in + cached_in * float(policy.cached_input_multiplier)) / 1_000_000.0
        ) * policy.input_usd_per_1m
    out_cost = (max(0, int(billable_output_tokens)) / 1_000_000.0) * policy.output_usd_per_1m
    return float(in_cost + out_cost)


def estimate_call_reservation_usd(
    policy: GeminiModelPolicy,
    *,
    prompt_chars: int,
    max_output_tokens: int | None,
) -> tuple[float, int, int]:
    """Strict upper-bound pre-call reservation guaranteeing zero spend overshoot past `max_usd`.

    Reserves the FULL `max_output_tokens` sent upstream (never clamping down to a smaller
    constant below what the provider is authorized to generate) plus a conservative
    2.0 chars/token + 1024-token input estimate.
    """
    est_in = max(1, math.ceil(max(0, int(prompt_chars)) / 2.0) + 1024)
    if max_output_tokens is not None and int(max_output_tokens) > 0:
        est_out = min(int(max_output_tokens), policy.max_output_tokens)
    else:
        est_out = policy.max_output_tokens
    est_usd = compute_gemini_cost_usd(
        policy,
        input_tokens=est_in,
        billable_output_tokens=est_out,
        cached_tokens=0,
    )
    return est_usd, est_in, est_out


class StrictSpendLedger:
    """Thread-safe, restart-persistent, hard-capped USD spend ledger."""

    def __init__(
        self,
        *,
        max_usd: float = DEFAULT_MAX_USD,
        ledger_path: Path | None = None,
        stop_signal_path: Path | None = None,
        on_exhausted: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if max_usd <= 0.0 or not math.isfinite(max_usd):
            raise ValueError(f"max_usd must be finite and > 0, got {max_usd!r}")
        self.max_usd = float(max_usd)
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self.stop_signal_path = Path(stop_signal_path) if stop_signal_path is not None else None
        self._on_exhausted = on_exhausted
        self._lock = threading.Lock()
        self._spent_usd = 0.0
        self._reservations: dict[str, SpendReservation] = {}
        self._calls_completed = 0
        self._calls_non_completed_billed = 0
        self._calls_rejected = 0
        self._calls_errored = 0
        self._by_model: dict[str, dict[str, Any]] = {}
        self._exhausted_signaled = False

        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            self._reload_existing_locked()

    def _reload_existing_locked(self) -> None:
        if self.ledger_path is None or not self.ledger_path.exists():
            return
        for raw in self.ledger_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = str(rec.get("event") or "")
            if ev in {"completed", "non_completed_billed"}:
                cost = float(rec.get("cost_usd") or 0.0)
                self._spent_usd += max(0.0, cost)
                if ev == "completed":
                    self._calls_completed += 1
                else:
                    self._calls_non_completed_billed += 1
                m = str(rec.get("model") or "unknown")
                b = self._by_model.setdefault(
                    m,
                    {
                        "calls": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "thought_tokens": 0,
                        "cached_tokens": 0,
                        "billable_output_tokens": 0,
                        "cost_usd": 0.0,
                    },
                )
                b["calls"] += 1
                b["input_tokens"] += int(rec.get("input_tokens") or 0)
                b["output_tokens"] += int(rec.get("output_tokens") or 0)
                b["thought_tokens"] += int(rec.get("thought_tokens") or 0)
                b["cached_tokens"] += int(rec.get("cached_tokens") or 0)
                b["billable_output_tokens"] += int(rec.get("billable_output_tokens") or 0)
                b["cost_usd"] = round(float(b["cost_usd"]) + max(0.0, cost), 8)
            elif ev == "rejected_budget":
                self._calls_rejected += 1
            elif ev == "error":
                self._calls_errored += 1

    def _append_locked(self, record: Mapping[str, Any]) -> None:
        if self.ledger_path is None:
            return
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")
            fh.flush()

    def _reserved_total_locked(self) -> float:
        return sum(r.reserved_usd for r in self._reservations.values())

    def _signal_exhausted_if_needed(self, snap: dict[str, Any]) -> None:
        should_fire = False
        with self._lock:
            if not self._exhausted_signaled:
                self._exhausted_signaled = True
                should_fire = True
        if not should_fire:
            return
        if self.stop_signal_path is not None:
            self.stop_signal_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.stop_signal_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(snap, indent=2), encoding="utf-8")
            os.replace(tmp, self.stop_signal_path)
        if self._on_exhausted is not None:
            with contextlib.suppress(Exception):
                self._on_exhausted(snap)

    def reserve(
        self,
        policy: GeminiModelPolicy,
        *,
        prompt_chars: int,
        max_output_tokens: int | None,
    ) -> tuple[SpendReservation | None, str | None]:
        """Atomically reserve conservative worst-case spend or fail-fast on cap exhaustion."""
        est_usd, est_in, est_out = estimate_call_reservation_usd(
            policy,
            prompt_chars=prompt_chars,
            max_output_tokens=max_output_tokens,
        )
        snap_on_reject: dict[str, Any] | None = None
        reason: str | None = None

        with self._lock:
            reserved_now = self._reserved_total_locked()
            projected = self._spent_usd + reserved_now + est_usd
            if self._spent_usd >= self.max_usd or projected > self.max_usd + 1e-12:
                self._calls_rejected += 1
                reason = (
                    f"Hard cap ${self.max_usd:.2f} reached "
                    f"(spent=${self._spent_usd:.4f}, reserved=${reserved_now:.4f}, "
                    f"est_call=${est_usd:.4f}, projected=${projected:.4f})."
                )
                self._append_locked(
                    {
                        "ts": datetime.now(UTC).isoformat(),
                        "event": "rejected_budget",
                        "model": policy.model,
                        "spent_usd": round(self._spent_usd, 8),
                        "reserved_usd": round(reserved_now, 8),
                        "est_call_usd": round(est_usd, 8),
                        "max_usd": self.max_usd,
                        "reason": reason,
                    }
                )
                snap_on_reject = self._snapshot_locked()
            else:
                rid = uuid.uuid4().hex[:16]
                res = SpendReservation(
                    reservation_id=rid,
                    model=policy.model,
                    reserved_usd=est_usd,
                    est_input_tokens=est_in,
                    est_output_tokens=est_out,
                )
                self._reservations[rid] = res
                return res, None

        if snap_on_reject is not None:
            self._signal_exhausted_if_needed(snap_on_reject)
        return None, reason

    def commit(
        self,
        reservation: SpendReservation,
        policy: GeminiModelPolicy,
        *,
        status: str,
        input_tokens: int,
        output_tokens: int,
        thought_tokens: int,
        cached_tokens: int,
        billable_output_tokens: int,
        thinking_level: str,
        interaction_id: str | None = None,
        note: str = "",
        cache_write_tokens: int = 0,
    ) -> dict[str, Any]:
        """Commit billed usage for BOTH completed AND non-completed interactions."""
        cost_usd = compute_gemini_cost_usd(
            policy,
            input_tokens=input_tokens,
            billable_output_tokens=billable_output_tokens,
            cached_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
        )
        is_completed = status == "completed"
        event_name = "completed" if is_completed else "non_completed_billed"
        snap_if_exhausted: dict[str, Any] | None = None

        with self._lock:
            self._reservations.pop(reservation.reservation_id, None)
            self._spent_usd += cost_usd
            if is_completed:
                self._calls_completed += 1
            else:
                self._calls_non_completed_billed += 1
            b = self._by_model.setdefault(
                policy.model,
                {
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "thought_tokens": 0,
                    "cached_tokens": 0,
                    "billable_output_tokens": 0,
                    "cost_usd": 0.0,
                },
            )
            b["calls"] += 1
            b["input_tokens"] += int(input_tokens)
            b["output_tokens"] += int(output_tokens)
            b["thought_tokens"] += int(thought_tokens)
            b["cached_tokens"] += int(cached_tokens)
            b["billable_output_tokens"] += int(billable_output_tokens)
            b["cost_usd"] = round(float(b["cost_usd"]) + cost_usd, 8)
            remaining = max(0.0, self.max_usd - self._spent_usd)
            self._append_locked(
                {
                    "ts": datetime.now(UTC).isoformat(),
                    "event": event_name,
                    "status": status,
                    "model": policy.model,
                    "thinking_level": thinking_level,
                    "interaction_id": interaction_id,
                    "input_tokens": int(input_tokens),
                    "output_tokens": int(output_tokens),
                    "thought_tokens": int(thought_tokens),
                    "cached_tokens": int(cached_tokens),
                    "billable_output_tokens": int(billable_output_tokens),
                    "cost_usd": round(cost_usd, 8),
                    "cumulative_spent_usd": round(self._spent_usd, 8),
                    "remaining_usd": round(remaining, 8),
                    "max_usd": self.max_usd,
                    "note": note[:300] if note else "",
                }
            )
            result = {
                "call_usd": round(cost_usd, 8),
                "spent_usd": round(self._spent_usd, 8),
                "remaining_usd": round(remaining, 8),
                "max_usd": self.max_usd,
                "status": status,
            }
            if self._spent_usd >= self.max_usd:
                snap_if_exhausted = self._snapshot_locked()

        if snap_if_exhausted is not None:
            self._signal_exhausted_if_needed(snap_if_exhausted)
        return result

    def release(self, reservation: SpendReservation, *, error: str) -> None:
        """Release reservation on zero-billed transport/API failure."""
        with self._lock:
            self._reservations.pop(reservation.reservation_id, None)
            self._calls_errored += 1
            self._append_locked(
                {
                    "ts": datetime.now(UTC).isoformat(),
                    "event": "error",
                    "model": reservation.model,
                    "released_reserved_usd": round(reservation.reserved_usd, 8),
                    "spent_usd": round(self._spent_usd, 8),
                    "max_usd": self.max_usd,
                    "error": error[:500],
                }
            )

    def trigger_upstream_quota_halt(self, reason: str) -> dict[str, Any]:
        """Immediately halt the campaign when upstream billing quota is exhausted."""
        with self._lock:
            self._calls_rejected += 1
            self._append_locked(
                {
                    "ts": datetime.now(UTC).isoformat(),
                    "event": "upstream_quota_halt",
                    "spent_usd": round(self._spent_usd, 8),
                    "max_usd": self.max_usd,
                    "reason": reason[:500],
                }
            )
            snap = self._snapshot_locked()
        self._signal_exhausted_if_needed(snap)
        return snap

    def _snapshot_locked(self) -> dict[str, Any]:
        reserved_now = self._reserved_total_locked()
        remaining = max(0.0, self.max_usd - self._spent_usd - reserved_now)
        return {
            "max_usd": self.max_usd,
            "spent_usd": round(self._spent_usd, 8),
            "reserved_usd": round(reserved_now, 8),
            "remaining_usd": round(remaining, 8),
            "budget_exhausted": (self._spent_usd + reserved_now) >= self.max_usd,
            "calls_completed": self._calls_completed,
            "calls_non_completed_billed": self._calls_non_completed_billed,
            "calls_rejected": self._calls_rejected,
            "calls_errored": self._calls_errored,
            "in_flight": len(self._reservations),
            "by_model": {k: dict(v) for k, v in sorted(self._by_model.items())},
            "ledger_path": str(self.ledger_path) if self.ledger_path is not None else None,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()


# ---------------------------------------------------------------------------
# Interactions API Translation & Usage Extraction
# ---------------------------------------------------------------------------


def _billable_output_tokens(
    prompt_tokens: int,
    output_tokens: int,
    thought_tokens: int,
    total_tokens: int,
) -> int:
    if (
        total_tokens > 0
        and thought_tokens > 0
        and total_tokens <= prompt_tokens + output_tokens
    ):
        return output_tokens
    return output_tokens + thought_tokens


def extract_interaction_usage(interaction: Any) -> tuple[int, int, int, int, int]:
    """Extract (in_tok, out_tok, thought_tok, cached_tok, billable_out_tok) from an Interaction."""
    if interaction is None:
        return 0, 0, 0, 0, 0
    usage = getattr(interaction, "usage", None) or getattr(interaction, "usage_metadata", None)
    if usage is None:
        return 0, 0, 0, 0, 0

    def _get(k: str) -> int:
        val = usage.get(k) if isinstance(usage, Mapping) else getattr(usage, k, None)
        return int(val) if val is not None else 0

    in_tok = _get("total_input_tokens") or _get("prompt_token_count") or _get("promptTokenCount")
    out_tok = (
        _get("total_output_tokens")
        or _get("candidates_token_count")
        or _get("candidatesTokenCount")
    )
    thought_tok = (
        _get("total_thought_tokens")
        or _get("thoughts_token_count")
        or _get("thoughtsTokenCount")
    )
    cached_tok = (
        _get("cached_content_token_count")
        or _get("cachedContentTokenCount")
        or _get("total_cached_tokens")
    )
    total_tok = _get("total_tokens") or _get("total_token_count") or _get("totalTokenCount")
    billable = _billable_output_tokens(in_tok, out_tok, thought_tok, total_tok)
    return in_tok, out_tok, thought_tok, cached_tok, billable


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def extract_interaction_text(interaction: Any) -> str:
    """Prefer `interaction.output_text` per google-genai 3.x overlay, with dict/object fallback."""
    out_txt = _field(interaction, "output_text")
    if isinstance(out_txt, str) and out_txt:
        return out_txt
    outputs = _field(interaction, "outputs")
    if isinstance(outputs, list):
        parts: list[str] = []
        for item in outputs:
            if _field(item, "type") == "text":
                txt = _field(item, "text")
                if isinstance(txt, str) and txt:
                    parts.append(txt)
        if parts:
            return "".join(parts)
    steps = _field(interaction, "steps")
    if isinstance(steps, list):
        parts = []
        for step in steps:
            if _field(step, "type") != "model_output":
                continue
            content = _field(step, "content")
            if isinstance(content, list):
                for item in content:
                    if _field(item, "type") == "text":
                        txt = _field(item, "text")
                        if isinstance(txt, str) and txt:
                            parts.append(txt)
        if parts:
            return "".join(parts)
    return ""


def describe_interaction_diagnostics(interaction: Any) -> str:
    """Compact secret-redacted diagnostic string explaining empty/unexpected interactions."""
    step_types: list[str] = []
    step_errors: list[str] = []
    steps = _field(interaction, "steps")
    if isinstance(steps, list):
        for step in steps[:12]:
            st = str(_field(step, "type") or type(step).__name__)
            content = _field(step, "content")
            if isinstance(content, list):
                c_types = [str(_field(c, "type") or type(c).__name__) for c in content[:6]]
                step_types.append(f"{st}[{','.join(c_types)}]")
            else:
                step_types.append(st)
            err = _field(step, "error")
            if err:
                step_errors.append(str(err))
    top_errors = _field(interaction, "errors")
    if top_errors:
        step_errors.append(str(top_errors))
    summary = f"steps={step_types}"
    if step_errors:
        summary += f" errors={'; '.join(step_errors)}"
    return redact_secrets(
        summary[:300],
        os.environ.get("GEMINI_API_KEY"),
        os.environ.get("GOOGLE_API_KEY"),
        os.environ.get("GOOGLE_CLOUD_API_KEY"),
    )


def _extract_msg_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str] = []
        for item in content:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, Mapping):
                txt = item.get("text")
                if isinstance(txt, str):
                    out.append(txt)
        return "\n".join(out)
    return str(content or "")


def translate_chat_messages(messages: list[Mapping[str, Any]]) -> tuple[str | None, Any, int]:
    """Translate OpenAI chat messages to Interactions API `(system_instruction, input, prompt_chars)`."""
    sys_parts: list[str] = []
    turns: list[tuple[str, str]] = []
    total_chars = 0

    for msg in messages:
        role = str(msg.get("role") or "user").strip().lower()
        text = _extract_msg_text(msg.get("content"))
        total_chars += len(text)
        if role in {"system", "developer"}:
            if text:
                sys_parts.append(text)
        elif role == "assistant":
            turns.append(("model", text))
        else:
            turns.append(("user", text))

    system_instruction = "\n\n".join(sys_parts) if sys_parts else None
    if len(turns) == 1 and turns[0][0] == "user":
        return system_instruction, turns[0][1], total_chars
    formatted = [{"role": r, "content": t} for r, t in turns]
    return system_instruction, formatted, total_chars


def build_strict_genai_client(
    *,
    api_key: str | None = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    vertexai: bool = False,
) -> genai.Client:
    """Create a `google-genai 3.x` client with `retry_options.attempts = 1` (zero SDK retry storms).

    Explicitly defaults to `vertexai=False` (`generativelanguage.googleapis.com`), which is the
    verified HTTP 200 Interactions API endpoint for both `AIza*` and `AQ.*` Gemini API keys
    (avoiding accidental misrouting if `GOOGLE_GENAI_USE_VERTEXAI` is present in the environment).
    """
    resolved_key = (
        api_key
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("GOOGLE_CLOUD_API_KEY")
        or ""
    ).strip() or None
    http_opts = genai_types.HttpOptions(
        timeout=int(max(10.0, float(timeout_sec)) * 1000.0),
        retry_options=genai_types.HttpRetryOptions(attempts=1),
    )
    return genai.Client(vertexai=vertexai, api_key=resolved_key, http_options=http_opts)


class HardCappedGeminiEngine:
    """Core OpenAI-to-Gemini-4 engine with strict spend cap and non-completed billing accounting."""

    def __init__(
        self,
        *,
        ledger: StrictSpendLedger,
        policies: Mapping[str, GeminiModelPolicy] = GEMINI4_POLICIES,
        client: Any | None = None,
        client_factory: Callable[[], Any] | None = None,
        anthropic_http_client: Any | None = None,
        anthropic_api_key: str | None = None,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        on_call_logged: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.ledger = ledger
        self.policies = dict(policies)
        self._client = client
        self._owns_client = client is None
        self._client_factory = client_factory or (
            lambda: build_strict_genai_client(timeout_sec=timeout_sec)
        )
        self._client_lock = threading.Lock()
        self._anthropic_http = anthropic_http_client
        self._owns_anthropic_http = anthropic_http_client is None
        self._anthropic_api_key = anthropic_api_key
        self.timeout_sec = float(timeout_sec)
        self._on_call_logged = on_call_logged

    def _emit_call_log(self, event: dict[str, Any]) -> None:
        if self._on_call_logged is not None:
            with contextlib.suppress(Exception):
                self._on_call_logged(event)

    def _get_anthropic_http(self) -> Any:
        if self._anthropic_http is not None:
            return self._anthropic_http
        with self._client_lock:
            if self._anthropic_http is None:
                self._anthropic_http = httpx.Client(timeout=self.timeout_sec)
            return self._anthropic_http

    def _get_anthropic_key(self) -> str:
        return (
            self._anthropic_api_key
            or os.environ.get("ANTHROPIC_API_KEY")
            or ""
        ).strip()

    def _handle_anthropic_messages(
        self,
        policy: GeminiModelPolicy,
        raw_messages: list[Mapping[str, Any]],
        *,
        thinking_level: str,
        eff_max_out: int,
        reservation: SpendReservation,
    ) -> tuple[int, dict[str, Any]]:
        api_key = self._get_anthropic_key()
        if not api_key:
            self.ledger.release(reservation, error="ANTHROPIC_API_KEY is missing")
            return int(HTTPStatus.BAD_GATEWAY), {
                "error": {"code": 502, "message": "ANTHROPIC_API_KEY missing."}
            }

        sys_parts: list[str] = []
        anth_msgs: list[dict[str, Any]] = []
        for msg in raw_messages:
            role = str(msg.get("role") or "user").strip().lower()
            text = _extract_msg_text(msg.get("content"))
            if role in {"system", "developer"}:
                if text:
                    sys_parts.append(text)
            else:
                a_role = "assistant" if role == "assistant" else "user"
                if anth_msgs and anth_msgs[-1]["role"] == a_role:
                    anth_msgs[-1]["content"] += "\n\n" + text
                else:
                    anth_msgs.append({"role": a_role, "content": text})
        if not anth_msgs or anth_msgs[0]["role"] != "user":
            anth_msgs.insert(0, {"role": "user", "content": "Proceed."})

        body: dict[str, Any] = {
            "model": policy.model,
            "max_tokens": min(policy.max_output_tokens, eff_max_out),
            "messages": anth_msgs,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": thinking_level},
        }
        if sys_parts:
            body["system"] = [
                {
                    "type": "text",
                    "text": "\n\n".join(sys_parts),
                    "cache_control": {"type": "ephemeral"},
                }
            ]

        try:
            http = self._get_anthropic_http()
            resp = http.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json=body,
            )
        except Exception as exc:
            safe_err = redact_secrets(f"{type(exc).__name__}: {exc}", api_key)
            self.ledger.release(reservation, error=f"Anthropic transport: {safe_err}")
            self._emit_call_log(
                {"http_status": 502, "model": policy.model, "event": "error", "error": safe_err[:200]}
            )
            return int(HTTPStatus.BAD_GATEWAY), {
                "error": {
                    "code": 502,
                    "message": f"Anthropic transport error: {safe_err}",
                    "type": "upstream_error",
                }
            }

        if resp.status_code != 200:
            err_txt = redact_secrets(resp.text[:600], api_key)
            self.ledger.release(reservation, error=f"HTTP {resp.status_code}: {err_txt}")
            low_err = err_txt.lower()
            if any(pat in low_err for pat in _FATAL_UPSTREAM_QUOTA_PATTERNS):
                snap = self.ledger.trigger_upstream_quota_halt(
                    f"Anthropic fatal quota HTTP {resp.status_code}: {err_txt}"
                )
                self._emit_call_log(
                    {"http_status": 402, "model": policy.model, "event": "upstream_quota_halt"}
                )
                return int(HTTPStatus.PAYMENT_REQUIRED), {
                    "error": {
                        "code": 402,
                        "message": "upstream_quota_exhausted",
                        "detail": err_txt,
                    },
                    "budget": snap,
                }
            self._emit_call_log(
                {
                    "http_status": 502,
                    "model": policy.model,
                    "event": "error",
                    "error": f"HTTP {resp.status_code}: {err_txt[:160]}",
                }
            )
            return int(HTTPStatus.BAD_GATEWAY), {
                "error": {
                    "code": 502,
                    "message": f"Anthropic HTTP {resp.status_code}: {err_txt}",
                    "type": "upstream_error",
                }
            }

        data = resp.json()
        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        cache_read = int(usage.get("cache_read_input_tokens") or 0)
        cache_write = int(usage.get("cache_creation_input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        stop_reason = str(data.get("stop_reason") or "end_turn")
        status = "completed" if stop_reason in {"end_turn", "stop_sequence"} else stop_reason

        budget_meta = self.ledger.commit(
            reservation,
            policy,
            status=status,
            input_tokens=in_tok,
            output_tokens=out_tok,
            thought_tokens=0,  # Anthropic already includes thinking tokens inside `output_tokens`
            cached_tokens=cache_read,
            cache_write_tokens=cache_write,
            billable_output_tokens=out_tok,
            thinking_level=thinking_level,
            interaction_id=str(data.get("id") or ""),
        )

        text_parts: list[str] = []
        for blk in data.get("content") or []:
            if isinstance(blk, Mapping) and blk.get("type") == "text":
                t = blk.get("text")
                if isinstance(t, str):
                    text_parts.append(t)
        text = "".join(text_parts)

        if not text.strip():
            return int(HTTPStatus.BAD_GATEWAY), {
                "error": {
                    "code": 502,
                    "message": f"Anthropic returned empty text (stop_reason={stop_reason!r}; billed usage recorded).",
                    "type": "incomplete_interaction_error",
                },
                "budget": budget_meta,
            }

        return int(HTTPStatus.OK), {
            "id": str(data.get("id") or f"chatcmpl-{uuid.uuid4().hex[:24]}"),
            "object": "chat.completion",
            "created": int(datetime.now(UTC).timestamp()),
            "model": policy.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": int(in_tok + cache_read + cache_write),
                "completion_tokens": int(out_tok),
                "total_tokens": int(in_tok + cache_read + cache_write + out_tok),
                "prompt_tokens_details": {"cached_tokens": int(cache_read)},
            },
            "budget": budget_meta,
        }

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is None:
                self._client = self._client_factory()
            return self._client

    def close(self) -> None:
        """Close both sync and async httpx2 clients cleanly (preventing socket leaks)."""
        with self._client_lock:
            client = self._client
            self._client = None
            anth_http = self._anthropic_http
            self._anthropic_http = None
        if anth_http is not None and self._owns_anthropic_http:
            with contextlib.suppress(Exception):
                anth_http.close()
        if client is None or not self._owns_client:
            return
        with contextlib.suppress(Exception):
            client.close()
        # Also close eager async httpx2 client if instantiated on genai.Client
        api_client = getattr(client, "_api_client", None)
        async_http = getattr(api_client, "_async_httpx_client", None) if api_client else None
        if async_http is not None:
            close_fn = getattr(async_http, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    close_fn()

    def handle_chat_completions(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        """Handle OpenAI `POST /v1/chat/completions` -> `(status_code, response_dict)`."""
        model = str(payload.get("model") or "").strip()
        policy = self.policies.get(model)
        if policy is None:
            allowed = ", ".join(sorted(self.policies))
            return int(HTTPStatus.BAD_REQUEST), {
                "error": {
                    "code": 400,
                    "message": f"Unsupported model '{model}'. Allowed: {allowed}.",
                    "type": "invalid_request_error",
                }
            }

        raw_messages = payload.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            return int(HTTPStatus.BAD_REQUEST), {
                "error": {
                    "code": 400,
                    "message": "'messages' must be a non-empty list.",
                    "type": "invalid_request_error",
                }
            }

        req_effort = str(payload.get("reasoning_effort") or "").strip().lower()
        if req_effort == "extra_high":
            req_effort = "xhigh"
        if req_effort == "minimal":
            return int(HTTPStatus.BAD_REQUEST), {
                "error": {
                    "code": 400,
                    "message": "Thinking level 'minimal' is disallowed on Gemini 4.",
                    "type": "invalid_request_error",
                }
            }
        if req_effort and req_effort not in policy.allowed_thinking_levels:
            return int(HTTPStatus.BAD_REQUEST), {
                "error": {
                    "code": 400,
                    "message": f"Thinking level '{req_effort}' disallowed for {policy.model}.",
                    "type": "invalid_request_error",
                }
            }
        thinking_level = req_effort or policy.default_thinking_level

        system_instruction, interaction_input, prompt_chars = translate_chat_messages(raw_messages)
        raw_max = payload.get("max_completion_tokens")
        if raw_max is None:
            raw_max = payload.get("max_tokens")
        req_max_out = int(raw_max) if raw_max is not None else None
        floor = (
            65_536
            if thinking_level in {"high", "xhigh"}
            else (32_768 if thinking_level == "medium" else 16_384)
        )
        eff_max_out = min(policy.max_output_tokens, max(floor, req_max_out or floor))

        reservation, reject_reason = self.ledger.reserve(
            policy,
            prompt_chars=prompt_chars,
            max_output_tokens=eff_max_out,
        )
        if reservation is None:
            return int(HTTPStatus.PAYMENT_REQUIRED), {
                "error": {
                    "code": 402,
                    "message": "budget_limit_exceeded",
                    "detail": reject_reason or "Hard USD cap reached.",
                    "type": "budget_exhausted_error",
                },
                "budget": self.ledger.snapshot(),
            }

        if policy.provider == "anthropic":
            return self._handle_anthropic_messages(
                policy,
                raw_messages,
                thinking_level=thinking_level,
                eff_max_out=eff_max_out,
                reservation=reservation,
            )

        # Strip deprecated Gemini 4 params unconditionally (temperature, top_p, top_k, seed)
        gen_config: dict[str, Any] = {
            "thinking_level": thinking_level,
            "max_output_tokens": eff_max_out,
        }
        raw_stop = payload.get("stop")
        if isinstance(raw_stop, str) and raw_stop:
            gen_config["stop_sequences"] = [raw_stop]
        elif isinstance(raw_stop, list) and raw_stop:
            gen_config["stop_sequences"] = [str(s) for s in raw_stop if s]

        create_kwargs: dict[str, Any] = {
            "model": policy.model,
            "input": interaction_input,
            "store": False,
            "automatic_continuation": False,
            "generation_config": gen_config,
            "timeout": self.timeout_sec,
        }
        if system_instruction:
            create_kwargs["system_instruction"] = system_instruction

        try:
            client = self._get_client()
            interaction = client.interactions.create(**create_kwargs)
        except (
            genai_errors.APIError,
            _INTERACTIONS_API_ERROR,
            _CONTINUATION_INTERRUPTED_ERROR,
            httpx2.HTTPError,
            Exception,
        ) as exc:
            # Always account for billed tokens on partial_interaction (e.g. ContinuationInterruptedError)!
            err_msg = redact_secrets(
                f"{type(exc).__name__}: {exc}",
                os.environ.get("GEMINI_API_KEY"),
                os.environ.get("GOOGLE_API_KEY"),
                os.environ.get("GOOGLE_CLOUD_API_KEY"),
            )
            partial = getattr(exc, "partial_interaction", None)
            in_t, out_t, th_t, ca_t, bill_t = extract_interaction_usage(partial)
            if in_t > 0 or bill_t > 0:
                p_status = str(getattr(partial, "status", "interrupted") or "interrupted")
                self.ledger.commit(
                    reservation,
                    policy,
                    status=p_status,
                    input_tokens=in_t,
                    output_tokens=out_t,
                    thought_tokens=th_t,
                    cached_tokens=ca_t,
                    billable_output_tokens=bill_t,
                    thinking_level=thinking_level,
                    interaction_id=getattr(partial, "id", None),
                    note=err_msg,
                )
            else:
                self.ledger.release(reservation, error=err_msg)
            if any(pat in err_msg.lower() for pat in _FATAL_UPSTREAM_QUOTA_PATTERNS):
                snap = self.ledger.trigger_upstream_quota_halt(
                    f"Gemini fatal quota error: {err_msg}"
                )
                self._emit_call_log(
                    {"http_status": 402, "model": policy.model, "event": "upstream_quota_halt"}
                )
                return int(HTTPStatus.PAYMENT_REQUIRED), {
                    "error": {
                        "code": 402,
                        "message": "upstream_quota_exhausted",
                        "detail": err_msg[:500],
                        "type": "budget_exhausted_error",
                    },
                    "budget": snap,
                }
            self._emit_call_log(
                {"http_status": 502, "model": policy.model, "event": "error", "error": err_msg[:200]}
            )
            return int(HTTPStatus.BAD_GATEWAY), {
                "error": {
                    "code": 502,
                    "message": f"Gemini upstream error: {err_msg}",
                    "type": "upstream_error",
                }
            }

        status = str(getattr(interaction, "status", "completed") or "completed").strip().lower()
        in_tok, out_tok, thought_tok, cached_tok, billable_out = extract_interaction_usage(
            interaction
        )
        budget_meta = self.ledger.commit(
            reservation,
            policy,
            status=status,
            input_tokens=in_tok,
            output_tokens=out_tok,
            thought_tokens=thought_tok,
            cached_tokens=cached_tok,
            billable_output_tokens=billable_out,
            thinking_level=thinking_level,
            interaction_id=getattr(interaction, "id", None),
        )

        # Assert completed before returning generated code/text to OpenEvolve!
        if status != "completed":
            self._emit_call_log(
                {
                    "http_status": 502,
                    "model": policy.model,
                    "event": "non_completed_billed",
                    "status": status,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "thought_tokens": thought_tok,
                    "cached_tokens": cached_tok,
                    "budget": budget_meta,
                }
            )
            return int(HTTPStatus.BAD_GATEWAY), {
                "error": {
                    "code": 502,
                    "message": f"Gemini interaction returned non-completed status={status!r} (billed usage recorded).",
                    "type": "incomplete_interaction_error",
                },
                "budget": budget_meta,
            }

        text = extract_interaction_text(interaction)
        if not text.strip():
            diag = describe_interaction_diagnostics(interaction)
            self._emit_call_log(
                {
                    "http_status": 502,
                    "model": policy.model,
                    "event": "empty_output_billed",
                    "status": status,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "thought_tokens": thought_tok,
                    "cached_tokens": cached_tok,
                    "budget": budget_meta,
                    "diagnostics": diag,
                }
            )
            return int(HTTPStatus.BAD_GATEWAY), {
                "error": {
                    "code": 502,
                    "message": f"Gemini interaction returned empty text (billed usage recorded; {diag}).",
                    "type": "incomplete_interaction_error",
                },
                "budget": budget_meta,
            }

        self._emit_call_log(
            {
                "http_status": 200,
                "model": policy.model,
                "event": "completed",
                "status": status,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "thought_tokens": thought_tok,
                "cached_tokens": cached_tok,
                "budget": budget_meta,
            }
        )
        return int(HTTPStatus.OK), {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(datetime.now(UTC).timestamp()),
            "model": policy.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": int(in_tok),
                "completion_tokens": int(billable_out),
                "total_tokens": int(in_tok + billable_out),
                "prompt_tokens_details": {"cached_tokens": int(cached_tok)},
                "completion_tokens_details": {"reasoning_tokens": int(thought_tok)},
            },
            "budget": budget_meta,
        }


class HardCappedGeminiProxyServer:
    """Thread-safe localhost HTTP server wrapping `HardCappedGeminiEngine`."""

    def __init__(
        self,
        engine: HardCappedGeminiEngine,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.engine = engine
        self.host = host
        self._server = ThreadingHTTPServer((host, port), self._make_handler())
        self.port = int(self._server.server_address[1])
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        engine = self.engine

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, body: Mapping[str, Any]) -> None:
                raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.rstrip("/") in {"/health", "/budget", "/v1/budget"}:
                    self._send_json(int(HTTPStatus.OK), engine.ledger.snapshot())
                else:
                    self._send_json(int(HTTPStatus.NOT_FOUND), {"error": "not_found"})

            def do_POST(self) -> None:
                if self.path.rstrip("/") != "/v1/chat/completions":
                    self._send_json(int(HTTPStatus.NOT_FOUND), {"error": "not_found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    length = 0
                raw_body = self.rfile.read(max(0, length))
                try:
                    payload = json.loads(raw_body.decode("utf-8"))
                except Exception as exc:
                    self._send_json(
                        int(HTTPStatus.BAD_REQUEST),
                        {"error": {"code": 400, "message": f"Invalid JSON: {exc}"}},
                    )
                    return
                if not isinstance(payload, Mapping):
                    self._send_json(
                        int(HTTPStatus.BAD_REQUEST),
                        {"error": {"code": 400, "message": "Payload must be a JSON object."}},
                    )
                    return
                status, resp = engine.handle_chat_completions(payload)
                self._send_json(status, resp)

        return _Handler

    def start(self) -> str:
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.25},
            daemon=True,
            name="HardCappedGeminiProxy",
        )
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        try:
            self._server.shutdown()
            self._server.server_close()
        finally:
            self.engine.close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def __enter__(self) -> HardCappedGeminiProxyServer:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()
