"""Read-only E8 Proof-Canon Motif Bridge for CounterexampleEngine.

Consumes sanitized `e8_motif_catalog.json` bundles produced by an external CPU
proof-canon flywheel, verifies `lean/E8MotifBridge.lean` (+ failing negative control
`lean/E8MotifBridge_Neg.lean`) live in Pure-`Init` Lean 4 (`0` Mathlib, `0` `sorryAx`,
`0` `Classical.choice`, `0` `Lean.ofReduceBool`), and maps CounterexampleEngine proof
symbols (`normSqL`, `qf`, `diagProd`, `cauchy_schwarz_list`, `int_sq_nonneg`, etc.) to
verified `E8MotifBridge` theorem entries.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

EXPECTED_CATALOG_SCHEMA: str = "e8_proof_canon_flywheel_v1"
EXPECTED_CONSTELLATION_CORE_SHA256: str = (
    "b17074225f7f1801c95fa673a6e5383490ef1e4df7ee68d5443efc2cff6737d0"
)
ALLOWED_BRIDGE_AXIOMS: frozenset[str] = frozenset({"propext", "Quot.sound"})
FORBIDDEN_BRIDGE_AXIOMS: frozenset[str] = frozenset(
    {
        "sorryAx",
        "Classical.choice",
        "Lean.ofReduceBool",
        "Lean.trustCompiler",
    }
)
BRIDGE_THEOREMS: tuple[str, ...] = (
    "E8MotifBridge.int_sq_nonneg",
    "E8MotifBridge.int_sq_pos_of_pos",
    "E8MotifBridge.int_le_of_mul_le_mul_pos",
    "E8MotifBridge.minInt_le_left",
    "E8MotifBridge.minInt_le_right",
    "E8MotifBridge.normSqL_nonneg",
    "E8MotifBridge.dotPair_comm",
    "E8MotifBridge.dotInt_scale_left",
    "E8MotifBridge.diagProd_nonneg_of_nonneg",
    "E8MotifBridge.quadForm_expand",
    "E8MotifBridge.cauchy_schwarz_pair",
    "E8MotifBridge.cauchy_schwarz_list",
    "E8MotifBridge.checkOneNatPair_sound",
    "E8MotifBridge.checkAllNatPairs_sound",
    "E8MotifBridge.checkAllValid_sound",
)

SYMBOL_TO_BRIDGE_THEOREM: dict[str, str] = {
    "normsql": "E8MotifBridge.normSqL_nonneg",
    "normsqr": "E8MotifBridge.normSqL_nonneg",
    "qf": "E8MotifBridge.quadForm_expand",
    "quadform": "E8MotifBridge.quadForm_expand",
    "quadform_expand": "E8MotifBridge.quadForm_expand",
    "diagprod": "E8MotifBridge.diagProd_nonneg_of_nonneg",
    "dotpair": "E8MotifBridge.dotPair_comm",
    "dotint": "E8MotifBridge.dotInt_scale_left",
    "minint": "E8MotifBridge.minInt_le_left",
    "int_sq_nonneg": "E8MotifBridge.int_sq_nonneg",
    "int_sq_pos_of_pos": "E8MotifBridge.int_sq_pos_of_pos",
    "int_le_of_mul_le_mul_pos": "E8MotifBridge.int_le_of_mul_le_mul_pos",
    "cauchy_schwarz_list": "E8MotifBridge.cauchy_schwarz_list",
    "cauchy_schwarz_pair": "E8MotifBridge.cauchy_schwarz_pair",
    "checkonenatpair_sound": "E8MotifBridge.checkOneNatPair_sound",
    "checkallnatpairs_sound": "E8MotifBridge.checkAllNatPairs_sound",
    "checkallvalid_sound": "E8MotifBridge.checkAllValid_sound",
}

_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(?:[A-Za-z]:[/\\]+Users[/\\]+[^/\\\s\"'<>|]+|/home/[^/\s\"'<>|]+)"),
    re.compile(r"(?i)[A-Za-z]:[/\\]+(?:workspace|private)[/\\]+"),
    re.compile(r"(?i)(?<![A-Za-z0-9])(?:ghp|gho|ghu|ghs|ghr|hf)_[A-Za-z0-9]{10,}\b"),
    re.compile(r"(?i)(?<![A-Za-z0-9])sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}\b"),
)
_AXIOM_LINE_RE = re.compile(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]")
_NO_AXIOM_LINE_RE = re.compile(r"'([^']+)'\s+does not depend on any axioms")


@dataclass(frozen=True)
class E8BridgeVerificationResult:
    """Verification result for `E8MotifBridge.lean` and failing `E8MotifBridge_Neg.lean`."""

    positive_passed: bool
    negative_rejected: bool
    passed: bool
    positive_rc: int
    negative_rc: int
    theorems_checked: tuple[str, ...]
    observed_axioms: dict[str, list[str]]
    forbidden_axioms_found: tuple[str, ...]
    bridge_sha256: str
    error_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["theorems_checked"] = list(self.theorems_checked)
        raw["forbidden_axioms_found"] = list(self.forbidden_axioms_found)
        return raw


def default_e8_catalog_path() -> Path:
    """Default read-only path to an exported `e8_motif_catalog.json` (via `CE_E8_CATALOG_PATH`)."""
    env_override = os.environ.get("CE_E8_CATALOG_PATH", "").strip()
    if env_override:
        return Path(env_override)
    return Path(__file__).resolve().parents[3] / "data" / "e8_motif_catalog.json"


def default_ce_lean_dir() -> Path:
    """Path to `CounterexampleEngine/lean`."""
    return Path(__file__).resolve().parents[3] / "lean"


def load_e8_motif_catalog(catalog_path: Path) -> dict[str, Any]:
    """Load and fail-closed validate an `e8_motif_catalog.json` bundle."""
    resolved = Path(catalog_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"E8 motif catalog not found: {resolved.name}")
    raw_text = resolved.read_text(encoding="utf-8")
    if any(p.search(raw_text) for p in _LEAK_PATTERNS):
        raise ValueError("Fail-closed hygiene violation: host path or secret token in E8 catalog")

    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("Invalid E8 catalog JSON: expected object")
    if data.get("schema_version") != EXPECTED_CATALOG_SCHEMA:
        raise ValueError(f"Unsupported E8 catalog schema_version: {data.get('schema_version')!r}")
    if data.get("proposal_only") is not True or data.get("auto_mutated_files", 1) != 0:
        raise ValueError("E8 catalog violated proposal-only / auto_mutated_files == 0 invariant")
    if data.get("clean_taint_leaks", 1) != 0 or data.get("taint_contained") is not True:
        raise ValueError("Fail-closed taint rejection: E8 catalog reports clean_taint_leaks > 0")

    motifs = data.get("motifs_admitted")
    if not isinstance(motifs, list):
        raise ValueError("Invalid E8 catalog: missing motifs_admitted list")
    for item in motifs:
        if not isinstance(item, Mapping) or item.get("critic_verdict") != "PASS":
            raise ValueError("Fail-closed critic rejection: non-PASS motif found in E8 catalog")
        receipt = str(item.get("critic_receipt_sha256") or "")
        if len(receipt) != 64:
            raise ValueError("Fail-closed critic rejection: invalid 64-hex critic receipt")

    return data


def lookup_reusable_motifs(
    symbols: Sequence[str],
    catalog: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Resolve CounterexampleEngine proof symbols to verified E8MotifBridge theorems & provenance."""
    motifs_by_stem: dict[str, Mapping[str, Any]] = {}
    for m in catalog.get("motifs_admitted", []):
        if isinstance(m, Mapping):
            stem = str(m.get("pre_stem") or "").strip().lower()
            if stem:
                motifs_by_stem[stem] = m

    core_pin = catalog.get("constellation_core_pin")
    core_sha = (
        str(core_pin.get("observed_sha256") or EXPECTED_CONSTELLATION_CORE_SHA256)
        if isinstance(core_pin, Mapping)
        else EXPECTED_CONSTELLATION_CORE_SHA256
    )

    resolved: list[dict[str, Any]] = []
    for sym in symbols:
        key = str(sym or "").strip()
        low = key.lower()
        bridge_thm = SYMBOL_TO_BRIDGE_THEOREM.get(low)
        if bridge_thm is None:
            continue
        meta = motifs_by_stem.get(low)
        resolved.append(
            {
                "symbol": key,
                "bridge_theorem": bridge_thm,
                "in_live_catalog": meta is not None,
                "clean_proof_support": int(meta.get("clean_proof_support", 0)) if meta else 0,
                "mdl_gain_chars": float(meta.get("mdl_gain_chars", 0.0)) if meta else 0.0,
                "repos": list(meta.get("repos", [])) if meta else [],
                "critic_receipt_sha256": str(meta.get("critic_receipt_sha256", "")) if meta else "",
                "constellation_core_sha256": core_sha,
            }
        )
    return resolved


def verify_e8_motif_bridge_lean(
    lean_dir: Path | None = None,
    *,
    lean_exe: str | None = None,
    timeout_sec: float = 45.0,
) -> E8BridgeVerificationResult:
    """Compile `E8MotifBridge.lean` + axiom audit (PASS) and `E8MotifBridge_Neg.lean` (FAIL)."""
    ldir = Path(lean_dir) if lean_dir is not None else default_ce_lean_dir()
    pos_src = ldir / "E8MotifBridge.lean"
    neg_src = ldir / "E8MotifBridge_Neg.lean"
    if not pos_src.is_file() or not neg_src.is_file():
        raise FileNotFoundError(f"Missing E8MotifBridge Lean files in {ldir}")

    exe = lean_exe or shutil.which("lean") or ""
    if not exe:
        raise FileNotFoundError("Lean executable not found on PATH")

    pos_bytes = pos_src.read_bytes()
    bridge_digest = sha256(pos_bytes).hexdigest()

    env = dict(os.environ)
    env["ELAN_NO_UPDATE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["CONNECTOME_DISABLE_LEDGER"] = "1"
    tc_file = ldir / "lean-toolchain"
    if tc_file.is_file():
        tc_val = tc_file.read_text(encoding="utf-8").strip()
        if tc_val:
            env["ELAN_TOOLCHAIN"] = tc_val

    with tempfile.TemporaryDirectory(prefix="ce-e8-bridge-") as td:
        tmp = Path(td)
        olean_path = tmp / "E8MotifBridge.olean"
        audit_path = tmp / "E8MotifBridgeAudit.lean"

        # 1. Compile E8MotifBridge.lean into disposable .olean under strict flags (CWD-independent)
        pos_proc = subprocess.run(
            [
                exe,
                "-R",
                str(ldir),
                "-DwarningAsError=true",
                "-Dwarn.sorry=true",
                "-DautoImplicit=false",
                "-DrelaxedAutoImplicit=false",
                "-o",
                str(olean_path),
                str(pos_src),
            ],
            cwd=str(ldir),
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_sec,
        )

        # 2. Run dynamic #print axioms audit importing the compiled .olean
        audit_lines = ["import E8MotifBridge"] + [f"#print axioms {t}" for t in BRIDGE_THEOREMS]
        audit_path.write_text("\n".join(audit_lines) + "\n", encoding="utf-8", newline="\n")
        env_with_path = dict(env)
        env_with_path["LEAN_PATH"] = str(tmp)

        audit_proc = subprocess.run(
            [exe, str(audit_path)],
            cwd=str(tmp),
            capture_output=True,
            text=True,
            env=env_with_path,
            timeout=timeout_sec,
        )

        # 3. Compile negative control against the compiled .olean — MUST fail non-zero!
        neg_proc = subprocess.run(
            [exe, str(neg_src)],
            cwd=str(ldir),
            capture_output=True,
            text=True,
            env=env_with_path,
            timeout=timeout_sec,
        )

        olean_exists = olean_path.is_file()

    combined = f"{audit_proc.stdout}\n{audit_proc.stderr}"
    observed: dict[str, list[str]] = {}
    for m in _AXIOM_LINE_RE.finditer(combined):
        observed[m.group(1).strip()] = [a.strip() for a in m.group(2).split(",") if a.strip()]
    for m in _NO_AXIOM_LINE_RE.finditer(combined):
        observed.setdefault(m.group(1).strip(), [])

    forbidden: set[str] = set()
    for axioms in observed.values():
        for ax in axioms:
            if ax in FORBIDDEN_BRIDGE_AXIOMS or ax not in ALLOWED_BRIDGE_AXIOMS:
                forbidden.add(ax)

    all_seen = all(t in observed for t in BRIDGE_THEOREMS)
    pos_ok = (
        pos_proc.returncode == 0
        and olean_exists
        and audit_proc.returncode == 0
        and all_seen
        and not forbidden
    )
    neg_ok = pos_proc.returncode == 0 and olean_exists and neg_proc.returncode != 0
    err = ""
    if not pos_ok:
        err = (pos_proc.stderr or audit_proc.stderr or f"forbidden={sorted(forbidden)}").strip()[
            :400
        ]
    elif not neg_ok:
        err = "negative_control_unexpectedly_passed"

    return E8BridgeVerificationResult(
        positive_passed=pos_ok,
        negative_rejected=neg_ok,
        passed=pos_ok and neg_ok,
        positive_rc=pos_proc.returncode,
        negative_rc=neg_proc.returncode,
        theorems_checked=BRIDGE_THEOREMS,
        observed_axioms=observed,
        forbidden_axioms_found=tuple(sorted(forbidden)),
        bridge_sha256=bridge_digest,
        error_summary=err,
    )


__all__ = [
    "ALLOWED_BRIDGE_AXIOMS",
    "BRIDGE_THEOREMS",
    "EXPECTED_CATALOG_SCHEMA",
    "EXPECTED_CONSTELLATION_CORE_SHA256",
    "FORBIDDEN_BRIDGE_AXIOMS",
    "SYMBOL_TO_BRIDGE_THEOREM",
    "E8BridgeVerificationResult",
    "default_ce_lean_dir",
    "default_e8_catalog_path",
    "load_e8_motif_catalog",
    "lookup_reusable_motifs",
    "verify_e8_motif_bridge_lean",
]
