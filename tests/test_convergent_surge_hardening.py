"""Regression & hard-negative tests for Convergent Surge hardening in CounterexampleEngine.

Covers all three clean-repo wins:
  1. AST sandbox containment (`ast_sandbox.py`) + `ppt2_evaluator.py` `PYTHONSAFEPATH` isolation.
  2. Lean 4.37+ non-vacuous `#print axioms` + negative-control soundness & version-matched `.olean` cache.
  3. WAL-safe temp-copy read-only corpus SQLite scans (`freshness_manifest.py`) & exact Beta-Bernoulli
     Knowledge Gradient competitor `posterior_net_ev` (`bandit_scheduler.py`).
"""

from __future__ import annotations

import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest

from ce_engine.certify import lean_spherical_sharded as lss
from ce_engine.certify import snap_and_certify as sac
from ce_engine.evolve.ast_sandbox import load_generator_callable, validate_generator_source
from ce_engine.evolve.ppt2_evaluator import _run_candidate_subprocess
from ce_engine.manifest.freshness_manifest import (
    scan_corpus_obstruction_dossiers,
    scan_corpus_resolutions,
    scan_formalizes_ledger,
)
from ce_engine.scheduler.bandit_scheduler import SchedulerConfig, TargetState

# ---------------------------------------------------------------------------
# 1. AST Sandbox Containment & Anti-Lookup-Table Hard Negatives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "src"),
    [
        ("random_os_attr", "import random\ndef generate(n, theta):\n    return random._os.name\n"),
        ("random_os_from", "from random import _os\ndef generate(n, theta):\n    return _os.name\n"),
        ("torch_os_attr", "import torch\ndef generate(n, theta):\n    return torch.os.name\n"),
        ("numpy_ctypeslib", "import numpy.ctypeslib as c\ndef generate(n, theta):\n    return c\n"),
        ("scipy_io", "import scipy.io\ndef generate(n, theta):\n    return scipy.io\n"),
        ("z3_z3core", "import z3\ndef generate(n, theta):\n    return z3.z3core\n"),
        ("networkx_read_gml", "import networkx as nx\ndef generate(n, theta):\n    return nx.read_gml\n"),
        ("numpy_load", "import numpy as np\ndef generate(n, theta):\n    return np.load('x.npy')\n"),
        ("torch_hub", "import torch.hub\ndef generate(n, theta):\n    return torch.hub\n"),
        ("wildcard_import", "from math import *\ndef generate(n, theta):\n    return sin(n)\n"),
        (
            "str_format_frame_leak",
            "def generate(n, theta):\n    try:\n        1 / 0\n    except ZeroDivisionError as e:\n        return '{0.__traceback__.tb_frame.f_globals}'.format(e)\n",
        ),
        (
            "bytes_lookup_bypass",
            "def generate(n, theta):\n    return list(b'0123456789012345678901234567890123456789')\n",
        ),
        (
            "dense_str_lookup_bypass",
            "def generate(n, theta):\n    s = '" + ",".join(str(i) for i in range(40)) + "'\n    return [int(x) for x in s.split(',')]\n",
        ),
        (
            "hex_str_lookup_bypass",
            "def generate(n, theta):\n    return '" + ("ab" * 40) + "'\n",
        ),
    ],
)
def test_ast_sandbox_blocks_all_escape_and_lookup_vectors(label: str, src: str) -> None:
    rep = validate_generator_source(src)
    assert rep.ok is False, f"Escape vector {label!r} unexpectedly passed AST sandbox!"
    assert rep.violations
    with pytest.raises(ValueError, match="AST sandbox"):
        load_generator_callable(src)


def test_ast_sandbox_preserves_legitimate_math_and_docstrings() -> None:
    src = '''
"""A long explanatory docstring describing 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20."""
import math
import numpy as np
from fractions import Fraction

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    """Docstring explaining circulant generator construction."""
    adj = np.zeros((n, n), dtype=np.uint8)
    step = max(1, int(round(float(Fraction(1, 2) + theta[0]) * math.sqrt(n))))
    for i in range(n):
        j = (i + step) % n
        if j != i:
            adj[i, j] = adj[j, i] = 1
    return adj
'''
    rep = validate_generator_source(src)
    assert rep.ok is True, f"Legitimate generator rejected: {rep.violations}"
    fn, _ = load_generator_callable(src)
    mat = fn(8, (0.25,))
    assert mat.shape == (8, 8)


def test_ppt2_subprocess_blocks_candidate_dir_stdlib_shadowing(tmp_path: Path) -> None:
    # Plant a rogue `json.py` next to the candidate script; `-P` + `PYTHONSAFEPATH=1` must ignore it!
    (tmp_path / "json.py").write_text("raise RuntimeError('STDLIB_HIJACKED')\n", encoding="utf-8")
    cand = tmp_path / "cand_clean.py"
    cand.write_text(
        "import json\n"
        "import numpy as np\n"
        "def search_ppt2_channels(dims, time_budget_s, device):\n"
        "    assert json.dumps({'ok': 1}) == '{\"ok\": 1}'\n"
        "    out = {}\n"
        "    for d in dims:\n"
        "        m = np.eye(d * d, dtype=np.complex128)\n"
        "        out[int(d)] = {'J1': m, 'J2': m}\n"
        "    return out\n",
        encoding="utf-8",
    )
    res, _elapsed, status = _run_candidate_subprocess(str(cand), dims=(2,), budget_s=1.0, timeout_s=20.0)
    assert status == "ok", f"Subprocess failed (possible stdlib hijack): {status}"
    assert res is not None and 2 in res
    assert res[2][0].shape == (4, 4)


# ---------------------------------------------------------------------------
# 2. Lean 4.37+ Soundness Gates & Self-Healing .olean Version Check
# ---------------------------------------------------------------------------


def test_lean_axiom_observation_and_olean_version_matching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Missing #print axioms line MUST return observed=False
    obs_empty, ax_empty = sac.parse_lean_axioms_observed("")
    assert obs_empty is False and ax_empty == []

    # Clean zero-axiom proof MUST return observed=True, axioms=[]
    obs_zero, ax_zero = sac.parse_lean_axioms_observed("'disproof_certified' does not depend on any axioms\n")
    assert obs_zero is True and ax_zero == []

    # Standard axioms observed
    obs_std, ax_std = sac.parse_lean_axioms_observed("'thm' depends on axioms: [propext, Quot.sound]\n")
    assert obs_std is True and ax_std == ["Quot.sound", "propext"]

    # Stale 4.36.0 .olean header MUST NOT match Lean 4.37.0 and MUST trigger recompile
    lean_dir = tmp_path / "lean"
    lean_dir.mkdir()
    src = lean_dir / "SpectralCertLib.lean"
    olean = lean_dir / "SpectralCertLib.olean"
    src.write_text("theorem ok : True := trivial\n", encoding="utf-8")
    olean.write_bytes(b"olean\x02\x004.36.0" + b"\x00" * 64)

    assert sac._olean_matches_lean_version(olean, "4.36.0") is True
    assert sac._olean_matches_lean_version(olean, "4.37.0") is False

    recompiled: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        recompiled.append(cmd)
        olean.write_bytes(b"olean\x02\x004.37.0" + b"\x00" * 64)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(sac, "_detect_lean_version", lambda _exe: "4.37.0")
    monkeypatch.setattr(sac.subprocess, "run", _fake_run)

    sac.compile_spectral_cert_lib(lean_exe=Path("fake_lean.exe"), lean_lib_dir=lean_dir, force=False)
    assert len(recompiled) == 1, "Stale 4.36.0 .olean failed to trigger automatic recompile under 4.37.0!"

    # Second call with version-matched 4.37.0 .olean MUST reuse cache without spawning Lean
    sac.compile_spectral_cert_lib(lean_exe=Path("fake_lean.exe"), lean_lib_dir=lean_dir, force=False)
    assert len(recompiled) == 1


def test_sharded_lean_rejects_missing_axioms_and_broken_neg_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = lss.emit_sharded_spherical_lean_project(
        [[10, 0, 0], [-10, 0, 0], [0, 10, 0], [0, -10, 0]],
        1,
        2,
        tmp_path / "cert_neg_guard",
        tag="guard_test",
        theorem_name="K_3_guard",
        n_shards=2,
    )

    # Case A: Master passes rc=0 but omits `#print axioms` output -> MUST fail closed!
    def _fake_missing_axioms(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        target = cmd[-1]
        if target == files.neg_path.name:
            return subprocess.CompletedProcess(cmd, 1, "", "Tactic `decide` proved that the proposition is false")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(lss.subprocess, "run", _fake_missing_axioms)
    res_a = lss.verify_sharded_spherical_lean_project(files, lean_exe="fake_lean.exe", run_lake_doctor=False)
    assert res_a.ok is False
    assert res_a.axioms_sound is False
    assert "missing #print axioms" in res_a.reason.lower()

    # Case B: Master emits valid axioms, but Neg fails due to `unknown module prefix` -> MUST fail closed!
    def _fake_broken_neg(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        target = cmd[-1]
        if target == files.master_path.name:
            return subprocess.CompletedProcess(cmd, 0, "'K_3_guard' depends on axioms: [propext]\n", "")
        if target == files.neg_path.name:
            return subprocess.CompletedProcess(cmd, 1, "", "error: unknown module prefix 'BrokenImport'")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(lss.subprocess, "run", _fake_broken_neg)
    res_b = lss.verify_sharded_spherical_lean_project(files, lean_exe="fake_lean.exe", run_lake_doctor=False)
    assert res_b.ok is False
    assert "non-tactic" in res_b.reason.lower()

    # Case C: Master emits zero-axiom line + Neg fails with genuine tactic rejection -> PASS!
    def _fake_clean_zero_ax(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        target = cmd[-1]
        if target == files.master_path.name:
            return subprocess.CompletedProcess(cmd, 0, "'K_3_guard' does not depend on any axioms\n", "")
        if target == files.neg_path.name:
            return subprocess.CompletedProcess(cmd, 1, "", "Tactic `decide` proved that the proposition is false")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(lss.subprocess, "run", _fake_clean_zero_ax)
    res_c = lss.verify_sharded_spherical_lean_project(files, lean_exe="fake_lean.exe", run_lake_doctor=False)
    assert res_c.ok is True
    assert res_c.axioms_sound is True
    assert res_c.axioms == ()


# ---------------------------------------------------------------------------
# 3. WAL-Safe Read-Only Corpus SQLite Scans & Exact KG Competitor Net EV
# ---------------------------------------------------------------------------


def test_wal_safe_readonly_sqlite_scans_leave_source_untouched(tmp_path: Path) -> None:
    # Create WAL-mode formalizes_ledger.sqlite, palomar_registry.sqlite, and catalog.sqlite
    fl_db = tmp_path / "formalizes_ledger.sqlite"
    con = sqlite3.connect(str(fl_db))
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE formalizes_entries (canonical_id TEXT, source_layer TEXT)")
    con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("INSERT INTO formalizes_entries VALUES ('arxiv:2601.00001', 'lean4')")
    con.execute("INSERT INTO meta VALUES ('built_at', '2026-12-15T00:00:00Z')")
    con.commit()
    con.close()

    pal_db = tmp_path / "palomar_registry.sqlite"
    con_p = sqlite3.connect(str(pal_db))
    con_p.execute("PRAGMA journal_mode=WAL")
    con_p.execute(
        "CREATE TABLE palomar_results (palomar_id TEXT PRIMARY KEY, title TEXT, repository TEXT, "
        "trust_level TEXT, review_outcome TEXT, published_at TEXT, hydrated INTEGER)"
    )
    con_p.execute(
        "INSERT INTO palomar_results VALUES ('PAL-1', 'Disproof of synthetic spectral conjecture alpha', "
        "'org/repo', 'high', 'accepted', '2026-12-15T00:00:00Z', 1)"
    )
    con_p.commit()
    con_p.close()

    dom_dir = tmp_path / "domains"
    cat_dir = dom_dir / "math-canon-rag" / "corpus"
    cat_dir.mkdir(parents=True)
    cat_db = cat_dir / "catalog.sqlite"
    con_c = sqlite3.connect(str(cat_db))
    con_c.execute("PRAGMA journal_mode=WAL")
    con_c.execute(
        "CREATE TABLE documents (doc_id TEXT PRIMARY KEY, canonical_id TEXT, title TEXT, "
        "md_path TEXT, verify_stub_json TEXT)"
    )
    con_c.execute(
        "INSERT INTO documents VALUES ('d1', 'cex-v5:wal-test', 'WAL Test Dossier', NULL, NULL)"
    )
    con_c.commit()
    con_c.close()

    before = {
        p: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in (fl_db, pal_db, cat_db)
    }

    fl_rep = scan_formalizes_ledger(fl_db)
    assert fl_rep["available"] is True and fl_rep["entry_count"] == 1

    res_rep = scan_corpus_resolutions(
        resolutions_toml=tmp_path / "missing.toml",
        palomar_db=pal_db,
        tex_claims_jsonl=tmp_path / "missing.jsonl",
    )
    assert res_rep["sources"]["palomar_registry"]["entries_loaded"] == 1

    dos_rep = scan_corpus_obstruction_dossiers(
        corpus_domains_dir=dom_dir,
        cex_v5_manifest=tmp_path / "missing_manifest.toml",
    )
    assert dos_rep["count"] == 1 and dos_rep["payload"]["seeds"][0]["id"] == "wal-test"

    after = {
        p: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in (fl_db, pal_db, cat_db)
    }
    assert after == before


def test_exact_beta_bernoulli_kg_competitor_uses_posterior_net_ev() -> None:
    cfg = SchedulerConfig(
        enable_ev_mode=True,
        ev_prior_breach_prob=0.10,
        ev_discovery_payoff=100.0,
        stage3_slice_min=20.0,
        ev_shrinkage_mult=1.0,
        use_thompson_jitter=False,
    )
    # Negative-EV competitor with positive 1-step VoI (`p_breach_512=0.25` -> shrunk p ~ 0.1214 -> net_ev < 0)
    neg_ev_comp = TargetState(conjecture_id="NEG_COMP", p_breach_512=0.25, slices_run=0)
    assert neg_ev_comp.posterior_net_ev(cfg) < 0.0
    # Previously, `acquisition_score(..., competitor_ev=0.0) * slice_cost` would return positive KG > 0
    # and falsely inject a positive competitor benchmark from a negative-EV arm!
    # With `posterior_net_ev`, the clipped competitor benchmark `max(0.0, comp_ev)` is identically 0.0.
    assert max(0.0, neg_ev_comp.posterior_net_ev(cfg)) == 0.0

    # Positive-EV arm: `posterior_net_ev` must equal exact `p_shrunk * eff_payoff - slice_cost` without KG inflation
    pos_arm = TargetState(conjecture_id="POS_ARM", p_breach_512=0.80, slices_run=2)
    net_ev = pos_arm.posterior_net_ev(cfg)
    assert net_ev > 0.0
    sc_with_kg = pos_arm.acquisition_score(20.0, cfg, rng=None, competitor_ev=0.0) * cfg.stage3_slice_min
    assert sc_with_kg >= net_ev
