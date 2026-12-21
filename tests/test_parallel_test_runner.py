"""Unit tests for CounterexampleEngine duration-aware LPT parallel pytest runner."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_runner_mod():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_tests_parallel.py"
    spec = importlib.util.spec_from_file_location("ce_run_tests_parallel_mod", script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_tier_classification_separates_fast_heavy_and_gpu() -> None:
    mod = _load_runner_mod()
    root = mod.repo_root()
    fast_files = mod.discover_test_files(root, tier="fast")
    heavy_files = mod.discover_test_files(root, tier="heavy")
    gpu_files = mod.discover_test_files(root, tier="gpu")
    cpu_files = mod.discover_test_files(root, tier="cpu")
    full_files = mod.discover_test_files(root, tier="full")

    assert "tests/test_gpu_manifolds.py" in gpu_files
    assert "tests/test_gpu_manifolds.py" not in cpu_files
    assert "tests/test_ppt2_alphaevolve.py" in heavy_files
    assert "tests/test_lean_certs.py" in heavy_files
    assert "tests/test_m0_foundation.py" in fast_files
    assert "tests/test_parallel_test_runner.py" in fast_files
    assert sorted(fast_files + heavy_files) == cpu_files
    assert sorted(cpu_files + gpu_files) == full_files


def test_lpt_node_splitting_and_solo_gpu_isolation(tmp_path: Path) -> None:
    mod = _load_runner_mod()
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir(parents=True)
    for nm in (
        "test_ppt2_alphaevolve.py",
        "test_fast_a.py",
        "test_fast_b.py",
        "test_gpu_manifolds.py",
    ):
        (tests_dir / nm).write_text("def test_ok(): assert True\n", encoding="utf-8")

    fake_store = {
        "files": {
            "tests/test_ppt2_alphaevolve.py": 60.0,
            "tests/test_fast_a.py": 3.0,
            "tests/test_fast_b.py": 4.0,
            "tests/test_gpu_manifolds.py": 25.0,
        },
        "nodes": {
            "tests/test_ppt2_alphaevolve.py::test_1": 25.0,
            "tests/test_ppt2_alphaevolve.py::test_2": 20.0,
            "tests/test_ppt2_alphaevolve.py::test_3": 15.0,
        },
    }
    shards = mod.build_lpt_shards(
        tmp_path,
        [
            "tests/test_ppt2_alphaevolve.py",
            "tests/test_fast_a.py",
            "tests/test_fast_b.py",
            "tests/test_gpu_manifolds.py",
        ],
        fake_store,
        workers=4,
        split_threshold_sec=20.0,
        subshard_target_sec=15.0,
        node_collector=lambda rel: [f"{rel}::test_1", f"{rel}::test_2", f"{rel}::test_3"],
    )
    gpu_only = [s for s in shards if s.solo_gpu]
    assert len(gpu_only) == 1
    assert gpu_only[0].targets == ("tests/test_gpu_manifolds.py",)
    # GPU shard stays at the tail after CPU shards.
    assert shards[-1].solo_gpu is True

    ppt_subs = [s for s in shards if s.shard_id.startswith("test_ppt2_alphaevolve#p")]
    assert len(ppt_subs) >= 2
    assert sorted(t for s in ppt_subs for t in s.targets) == [
        "tests/test_ppt2_alphaevolve.py::test_1",
        "tests/test_ppt2_alphaevolve.py::test_2",
        "tests/test_ppt2_alphaevolve.py::test_3",
    ]


def test_junit_parser_skips_failing_files_and_persists_ema(tmp_path: Path) -> None:
    mod = _load_runner_mod()
    (tmp_path / "tests").mkdir(parents=True)
    (tmp_path / "tests" / "test_good.py").write_text("def test_a(): pass\n", encoding="utf-8")
    (tmp_path / "tests" / "test_bad.py").write_text("def test_b(): pass\n", encoding="utf-8")

    junit = tmp_path / "junit.xml"
    junit.write_text(
        '<testsuite tests="2">'
        '<testcase classname="tests.test_good" name="test_a" time="2.5"/>'
        '<testcase classname="tests.test_bad" name="test_b" time="1.2"><failure message="boom"/></testcase>'
        "</testsuite>",
        encoding="utf-8",
    )
    file_secs, node_secs = mod.parse_junit_durations(junit, tmp_path)
    assert file_secs == {"tests/test_good.py": pytest.approx(2.5)}
    assert node_secs == {"tests/test_good.py::test_a": pytest.approx(2.5)}

    store_path = tmp_path / "ema.json"
    saved = mod.update_and_save_duration_store(
        store_path,
        {"files": {"tests/test_good.py": 4.5}, "nodes": {}},
        file_secs,
        node_secs,
        alpha=0.5,
    )
    assert saved["files"]["tests/test_good.py"] == pytest.approx(3.5)
    assert mod.load_duration_store(store_path)["nodes"][
        "tests/test_good.py::test_a"
    ] == pytest.approx(2.5)


def test_ast_dag_incremental_invalidation_gpu_never_cached_and_node_cache(tmp_path: Path) -> None:
    """Verify AST reverse-import invalidation, fail-closed globals, GPU exclusion, and node cache."""
    import sys

    mod = _load_runner_mod()
    (tmp_path / "src" / "ce_demo").mkdir(parents=True)
    (tmp_path / "tests").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text('[project]\nname="ce-demo"\n', encoding="utf-8")
    (tmp_path / "src" / "ce_demo" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "ce_demo" / "core.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "src" / "ce_demo" / "aux.py").write_text("Y = 2\n", encoding="utf-8")
    (tmp_path / "tests" / "test_core.py").write_text(
        "from ce_demo.core import X\ndef test_x(): assert X == 1\n", encoding="utf-8"
    )
    (tmp_path / "tests" / "test_aux.py").write_text(
        "from ce_demo.aux import Y\ndef test_y(): assert Y == 2\n", encoding="utf-8"
    )
    (tmp_path / "tests" / "test_gpu_demo.py").write_text(
        "def test_g(): pass\n", encoding="utf-8"
    )

    rels = ["tests/test_aux.py", "tests/test_core.py", "tests/test_gpu_demo.py"]
    d0 = mod.compute_test_dependency_digests(tmp_path, rels, py_exe=sys.executable)
    cache = {"schema_version": 1, "passes": dict(d0), "collected_nodes": {}}

    # GPU test is NEVER skipped even when its digest is present in passes.
    to_run, skipped = mod.filter_uncached_test_files(tmp_path, rels, d0, cache, incremental=True)
    assert to_run == ["tests/test_gpu_demo.py"]
    assert skipped == ["tests/test_aux.py", "tests/test_core.py"]

    # Mutating `core.py` invalidates `test_core.py` while keeping `test_aux.py` cached.
    (tmp_path / "src" / "ce_demo" / "core.py").write_text("X = 2\n", encoding="utf-8")
    d1 = mod.compute_test_dependency_digests(tmp_path, rels, py_exe=sys.executable)
    to_run1, skipped1 = mod.filter_uncached_test_files(tmp_path, rels, d1, cache, incremental=True)
    assert to_run1 == ["tests/test_core.py", "tests/test_gpu_demo.py"]
    assert skipped1 == ["tests/test_aux.py"]

    # Mutating `pyproject.toml` invalidates 100% of files fail-closed.
    (tmp_path / "pyproject.toml").write_text('[project]\nname="ce-demo2"\n', encoding="utf-8")
    d2 = mod.compute_test_dependency_digests(tmp_path, rels, py_exe=sys.executable)
    to_run2, skipped2 = mod.filter_uncached_test_files(tmp_path, rels, d2, cache, incremental=True)
    assert to_run2 == rels
    assert skipped2 == []

    # Stat-keyed node collection cache serves cached node IDs without spawning pytest.
    tpath = tmp_path / "tests" / "test_core.py"
    st = tpath.stat()
    node_cache = {
        "tests/test_core.py": {
            "sig": f"{st.st_size}:{st.st_mtime_ns}",
            "nodes": ["tests/test_core.py::test_x"],
        }
    }
    assert mod.collect_file_node_ids("nonexistent-python", tmp_path, "tests/test_core.py", node_cache=node_cache) == [
        "tests/test_core.py::test_x"
    ]
