"""Duration-aware LPT parallel pytest runner with heavy-file node splitting & GPU isolation.

Accelerates CounterexampleEngine verification by:
  1. Tiering tests into:
       - `fast` : pure unit, exact-lane, scheduler, mirage, manifest, and sharded-Lean checks (~10-14s).
       - `heavy`: slow CPU evolution/Lean/conjecture suites (`test_ppt2_alphaevolve`, `test_lean_certs`,
                  `test_conjectures`, `test_breakthrough_evolve_patternboost`), auto-split by node ID.
       - `cpu`  : all non-GPU tests (`fast` + `heavy`) in parallel LPT shards (`0 B` GPU).
       - `gpu`  : CUDA/NVRTC suites (`test_gpu_manifolds.py`) executed solo.
       - `full` : parallel `cpu` tier followed by solo `gpu` tier (zero VRAM thrashing).
  2. Persisting per-file and per-node EMA timings (`out/.pytest_durations_ema.json`) from JUnit XML
     so monolithic 40-60s+ files automatically split into balanced node-ID sub-shards.
  3. Pinning BLAS/OpenMP single-threaded + setting `ELAN_NO_UPDATE=1` and
     telemetry-isolation flags across every worker subprocess.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence

TierName = Literal["fast", "heavy", "cpu", "gpu", "full"]

DEFAULT_SPLIT_THRESHOLD_SEC = 20.0
DEFAULT_SUBSHARD_TARGET_SEC = 15.0
DEFAULT_EMA_ALPHA = 0.35
DEFAULT_TIMEOUT_SEC = 180.0

_GPU_FILE_PATTERNS = (
    re.compile(r"(?:^|/)test_.*gpu.*\.py$"),
    re.compile(r"\bnvrtc_runner\b|\bgpu_solver\b"),
)
_HEAVY_CPU_FILENAMES = frozenset(
    {
        "test_ppt2_alphaevolve.py",
        "test_lean_certs.py",
        "test_conjectures.py",
        "test_breakthrough_evolve_patternboost.py",
    }
)


@dataclass(frozen=True)
class TestShard:
    """Single parallel pytest invocation unit (whole files or collected node IDs)."""

    shard_id: str
    targets: tuple[str, ...]
    estimated_sec: float
    source_files: tuple[str, ...]
    solo_gpu: bool = False


@dataclass
class ShardResult:
    """Captured result from executing one `TestShard` subprocess."""

    shard_id: str
    returncode: int
    wall_sec: float
    summary: str
    stdout_tail: str = ""
    stderr_tail: str = ""
    file_secs: dict[str, float] = field(default_factory=dict)
    node_secs: dict[str, float] = field(default_factory=dict)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def classify_test_file(path: Path) -> Literal["fast", "heavy", "gpu"]:
    """Classify a CounterexampleEngine test file into `fast`, `heavy`, or `gpu`."""
    rel_name = path.name
    if _GPU_FILE_PATTERNS[0].search(rel_name):
        return "gpu"
    if rel_name in _HEAVY_CPU_FILENAMES:
        return "heavy"
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "fast"
    if _GPU_FILE_PATTERNS[1].search(text):
        return "gpu"
    return "fast"


_CONSERVATIVE_FANOUT_RE = re.compile(
    r"\b(?:importlib|__import__|spec_from_file_location|exec_module)\b"
)
_EXTERNAL_STATE_RE = re.compile(
    r"\b(?:LOCALAPPDATA|USERPROFILE|127\.0\.0\.1|localhost|ollama|CE_CORPUS_ROOT)\b"
)


def _sha256_file_bytes(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return "MISSING"


def build_python_import_graph(
    root: Path, *, src_dir: str = "src"
) -> tuple[dict[str, set[str]], set[str]]:
    """Build static repo-local Python import graph and fail-closed conservative fan-out set."""
    src_root = root / src_dir
    tests_root = root / "tests"
    mod_to_rel: dict[str, str] = {}
    all_py_rels: list[str] = []

    if src_root.is_dir():
        for py_path in sorted(src_root.rglob("*.py")):
            if "__pycache__" in py_path.parts:
                continue
            rel = py_path.relative_to(root).as_posix()
            all_py_rels.append(rel)
            sub = py_path.relative_to(src_root).with_suffix("")
            parts = list(sub.parts)
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            if parts:
                mod_to_rel[".".join(parts)] = rel

    if tests_root.is_dir():
        for py_path in sorted(tests_root.rglob("*.py")):
            if "__pycache__" in py_path.parts:
                continue
            rel = py_path.relative_to(root).as_posix()
            all_py_rels.append(rel)
            sub = py_path.relative_to(root).with_suffix("")
            parts = list(sub.parts)
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            if parts:
                mod_to_rel[".".join(parts)] = rel

    rel_to_mod = {rel: mod for mod, rel in mod_to_rel.items()}
    graph: dict[str, set[str]] = {rel: set() for rel in all_py_rels}
    conservative: set[str] = set()

    def _resolve_dotted(dotted: str) -> set[str]:
        out: set[str] = set()
        if dotted in mod_to_rel:
            out.add(mod_to_rel[dotted])
        parts = dotted.split(".")
        for i in range(1, len(parts)):
            prefix = ".".join(parts[:i])
            if prefix in mod_to_rel:
                out.add(mod_to_rel[prefix])
        return out

    for rel in all_py_rels:
        fpath = root / rel
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            conservative.add(rel)
            continue
        if _CONSERVATIVE_FANOUT_RE.search(text):
            conservative.add(rel)
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError:
            conservative.add(rel)
            continue

        cur_mod = rel_to_mod.get(rel, "")
        is_pkg_init = rel.endswith("/__init__.py")
        cur_pkg_parts = cur_mod.split(".") if is_pkg_init else cur_mod.split(".")[:-1]
        deps = graph[rel]

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    deps.update(_resolve_dotted(alias.name))
            elif isinstance(node, ast.ImportFrom):
                base_mod = node.module or ""
                if node.level > 0:
                    up = node.level - 1
                    anchor = cur_pkg_parts[: len(cur_pkg_parts) - up] if up <= len(cur_pkg_parts) else []
                    full_base = ".".join([*anchor, base_mod]) if base_mod else ".".join(anchor)
                else:
                    full_base = base_mod
                if full_base:
                    deps.update(_resolve_dotted(full_base))
                    for alias in node.names:
                        if alias.name != "*":
                            deps.update(_resolve_dotted(f"{full_base}.{alias.name}"))
        deps.discard(rel)

    return graph, conservative


def compute_test_dependency_digests(
    root: Path,
    rel_test_files: Sequence[str],
    *,
    py_exe: str,
) -> dict[str, str]:
    """Compute fail-closed content digests per test file via transitive AST import closure."""
    graph, conservative = build_python_import_graph(root)
    file_hashes: dict[str, str] = {}

    def _fhash(rel: str) -> str:
        h = file_hashes.get(rel)
        if h is None:
            h = _sha256_file_bytes(root / rel)
            file_hashes[rel] = h
        return h

    global_paths: list[str] = [
        "pyproject.toml",
        "uv.lock",
        "pytest.ini",
        "setup.cfg",
        "scripts/run_tests_parallel.py",
    ]
    global_paths.extend(
        cfg.relative_to(root).as_posix()
        for cfg in sorted(root.rglob("conftest.py"))
        if ".venv" not in cfg.parts and "__pycache__" not in cfg.parts
    )
    src_dir = root / "src"
    if src_dir.is_dir():
        global_paths.extend(
            pkg_init.relative_to(root).as_posix()
            for pkg_init in sorted(src_dir.glob("*/__init__.py"))
        )

    py_path = Path(py_exe)
    try:
        py_st = py_path.stat()
        py_sig = f"{py_path.resolve()}|{py_st.st_size}|{py_st.st_mtime_ns}"
    except OSError:
        py_sig = str(py_exe)

    g_hasher = hashlib.sha256()
    g_hasher.update(py_sig.encode())
    for gp in sorted(set(global_paths)):
        fp = root / gp
        if fp.is_file():
            g_hasher.update(f"\0{gp}:{_fhash(gp)}".encode())
    global_digest = g_hasher.hexdigest()

    all_src_rels = sorted(r for r in graph if r.startswith("src/"))
    src_hasher = hashlib.sha256()
    for sr in all_src_rels:
        src_hasher.update(f"\0{sr}:{_fhash(sr)}".encode())
    all_src_digest = src_hasher.hexdigest()

    digests: dict[str, str] = {}
    for rel_test in rel_test_files:
        visited: set[str] = {rel_test}
        q: deque[str] = deque([rel_test])
        needs_all_src = rel_test in conservative or rel_test not in graph
        while q:
            cur = q.popleft()
            if cur in conservative:
                needs_all_src = True
            for nxt in graph.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        h = hashlib.sha256()
        h.update(global_digest.encode())
        if needs_all_src:
            h.update(b"\0ALL_SRC:")
            h.update(all_src_digest.encode())
        for dep in sorted(visited):
            if needs_all_src and dep.startswith("src/"):
                continue
            h.update(f"\0{dep}:{_fhash(dep)}".encode())
        digests[rel_test] = h.hexdigest()
    return digests


def is_cacheable_test_file(root: Path, rel_path: str) -> bool:
    """Return False for GPU or host-state-dependent tests so external state never serves stale PASS."""
    p = root / rel_path
    if classify_test_file(p) == "gpu":
        return False
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return _EXTERNAL_STATE_RE.search(text) is None


def load_pass_cache(path: Path) -> dict[str, Any]:
    """Load persisted incremental pass + collected-nodes cache (fail-open empty)."""
    empty: dict[str, Any] = {"schema_version": 1, "passes": {}, "collected_nodes": {}}
    if not path.is_file():
        return empty
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return empty
    if not isinstance(raw, dict):
        return empty
    passes = raw.get("passes") if isinstance(raw.get("passes"), dict) else {}
    cnodes = raw.get("collected_nodes") if isinstance(raw.get("collected_nodes"), dict) else {}
    return {"schema_version": 1, "passes": dict(passes), "collected_nodes": dict(cnodes)}


def save_pass_cache(path: Path, cache: dict[str, Any]) -> None:
    """Atomically persist incremental pass + collected-nodes cache."""
    payload = {
        "schema_version": 1,
        "passes": dict(cache.get("passes") or {}),
        "collected_nodes": dict(cache.get("collected_nodes") or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def filter_uncached_test_files(
    root: Path,
    rel_files: Sequence[str],
    digests: dict[str, str],
    pass_cache: dict[str, Any],
    *,
    incremental: bool,
) -> tuple[list[str], list[str]]:
    """Split ``rel_files`` into ``(to_run, cached_skips)`` under fail-closed AST-DAG rules."""
    if not incremental:
        return list(rel_files), []
    passes = pass_cache.get("passes") or {}
    to_run: list[str] = []
    skipped: list[str] = []
    for rel in rel_files:
        dig = digests.get(rel)
        if dig and is_cacheable_test_file(root, rel) and passes.get(rel) == dig:
            skipped.append(rel)
        else:
            to_run.append(rel)
    return to_run, skipped


def discover_test_files(root: Path, *, tier: TierName = "fast") -> list[str]:
    """Return sorted repo-relative POSIX test file paths matching ``tier``."""
    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        return []
    out: list[str] = []
    for path in sorted(tests_dir.glob("test_*.py")):
        rel = path.relative_to(root).as_posix()
        kind = classify_test_file(path)
        if tier == "full" or (tier == "cpu" and kind in ("fast", "heavy")) or tier == kind:
            out.append(rel)
    return out


def load_duration_store(path: Path) -> dict[str, dict[str, float]]:
    """Load persisted EMA file/node duration tables (fail-open empty on missing/corrupt)."""
    empty: dict[str, dict[str, float]] = {"files": {}, "nodes": {}}
    if not path.is_file():
        return empty
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return empty
    if not isinstance(raw, dict):
        return empty
    files_raw = raw.get("files")
    nodes_raw = raw.get("nodes")
    files = (
        {str(k): float(v) for k, v in files_raw.items() if isinstance(v, (int, float))}
        if isinstance(files_raw, dict)
        else {}
    )
    nodes = (
        {str(k): float(v) for k, v in nodes_raw.items() if isinstance(v, (int, float))}
        if isinstance(nodes_raw, dict)
        else {}
    )
    return {"files": files, "nodes": nodes}


def update_and_save_duration_store(
    path: Path,
    store: dict[str, dict[str, float]],
    file_obs: dict[str, float],
    node_obs: dict[str, float],
    *,
    alpha: float = DEFAULT_EMA_ALPHA,
) -> dict[str, dict[str, float]]:
    """Update EMA tables with newly observed passing durations and persist atomically."""
    files = dict(store.get("files", {}))
    nodes = dict(store.get("nodes", {}))
    for k, val in file_obs.items():
        prev = files.get(k)
        files[k] = round(val if prev is None else (alpha * val + (1.0 - alpha) * prev), 4)
    for k, val in node_obs.items():
        prev = nodes.get(k)
        nodes[k] = round(val if prev is None else (alpha * val + (1.0 - alpha) * prev), 4)
    updated = {"schema_version": 1, "alpha": alpha, "files": files, "nodes": nodes}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(updated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return {"files": files, "nodes": nodes}


def estimate_file_weight(root: Path, rel_path: str, store: dict[str, dict[str, float]]) -> float:
    """Return EMA seconds when known, else tier/size heuristic estimate."""
    ema = store.get("files", {}).get(rel_path)
    if ema is not None and ema > 0.0:
        return float(ema)
    p = root / rel_path
    if p.name in _HEAVY_CPU_FILENAMES:
        return 40.0
    try:
        size_kb = p.stat().st_size / 1024.0
    except OSError:
        size_kb = 8.0
    return max(1.5, round(size_kb / 4.0, 2))


def collect_file_node_ids(
    py_exe: str,
    root: Path,
    rel_path: str,
    *,
    node_cache: dict[str, Any] | None = None,
) -> list[str]:
    """Collect pytest node IDs for one heavy test file, reusing stat-keyed cache when fresh."""
    fpath = root / rel_path
    sig = ""
    try:
        st = fpath.stat()
        sig = f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        sig = ""
    if node_cache is not None and sig:
        entry = node_cache.get(rel_path)
        if isinstance(entry, dict) and entry.get("sig") == sig and isinstance(entry.get("nodes"), list):
            return [str(x) for x in entry["nodes"]]

    proc = subprocess.run(
        [py_exe, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", rel_path],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        return []
    nodes: list[str] = []
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if "::" in line and not line.startswith(("=", "-", "<")):
            nodes.append(line.replace("\\", "/"))
    if node_cache is not None and sig and nodes:
        node_cache[rel_path] = {"sig": sig, "nodes": nodes}
    return nodes


def build_lpt_shards(
    root: Path,
    rel_files: list[str],
    store: dict[str, dict[str, float]],
    *,
    workers: int,
    split_threshold_sec: float = DEFAULT_SPLIT_THRESHOLD_SEC,
    subshard_target_sec: float = DEFAULT_SUBSHARD_TARGET_SEC,
    node_collector: Any | None = None,
) -> list[TestShard]:
    """Build duration-balanced LPT CPU shards + solo GPU shards."""
    if not rel_files:
        return []
    n_workers = max(1, int(workers))
    unit_items: list[tuple[str, tuple[str, ...], float, tuple[str, ...]]] = []
    gpu_shards: list[TestShard] = []
    node_ema = store.get("nodes", {})

    non_gpu_rels: list[str] = []
    for rel in rel_files:
        p = root / rel
        if classify_test_file(p) == "gpu":
            gpu_shards.append(
                TestShard(
                    shard_id=p.stem,
                    targets=(rel,),
                    estimated_sec=estimate_file_weight(root, rel, store),
                    source_files=(rel,),
                    solo_gpu=True,
                )
            )
        else:
            non_gpu_rels.append(rel)

    weights = {rel: estimate_file_weight(root, rel, store) for rel in non_gpu_rels}
    collected_map: dict[str, list[str]] = {}
    if n_workers > 1 and node_collector is not None:
        heavy_rels = [rel for rel in non_gpu_rels if weights[rel] >= split_threshold_sec]
        if len(heavy_rels) >= 2:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(n_workers, len(heavy_rels))
            ) as ex:
                fut_map = {ex.submit(node_collector, rel): rel for rel in heavy_rels}
                for fut, rel in fut_map.items():
                    collected_map[rel] = list(fut.result())
        elif len(heavy_rels) == 1:
            collected_map[heavy_rels[0]] = list(node_collector(heavy_rels[0]))

    for rel in non_gpu_rels:
        p = root / rel
        w = weights[rel]
        if n_workers > 1 and node_collector is not None and w >= split_threshold_sec:
            collected = collected_map.get(rel, [])
            if len(collected) >= 2:
                k_sub = min(len(collected), max(2, min(n_workers, round(w / subshard_target_sec))))
                per_node_default = w / len(collected)
                weighted_nodes = sorted(
                    ((float(node_ema.get(nid, per_node_default)), nid) for nid in collected),
                    key=lambda item: (-item[0], item[1]),
                )
                sub_bins: list[list[str]] = [[] for _ in range(k_sub)]
                sub_loads = [0.0] * k_sub
                for nw, nid in weighted_nodes:
                    best = min(range(k_sub), key=lambda idx: (sub_loads[idx], idx))
                    sub_bins[best].append(nid)
                    sub_loads[best] += nw
                stem = Path(rel).stem
                for sub_i, (targets, load) in enumerate(zip(sub_bins, sub_loads, strict=True)):
                    if targets:
                        unit_items.append(
                            (f"{stem}#p{sub_i + 1}", tuple(targets), round(load, 2), (rel,))
                        )
                continue
        unit_items.append((Path(rel).stem, (rel,), round(w, 2), (rel,)))

    unit_items.sort(key=lambda item: (-item[2], item[0]))
    heavy_shards: list[TestShard] = []
    light_units: list[tuple[str, tuple[str, ...], float, tuple[str, ...]]] = []
    for name, targets, weight, srcs in unit_items:
        if weight >= subshard_target_sec or "#" in name:
            heavy_shards.append(
                TestShard(shard_id=name, targets=targets, estimated_sec=weight, source_files=srcs)
            )
        else:
            light_units.append((name, targets, weight, srcs))

    shards = list(heavy_shards)
    if light_units:
        n_light_bins = min(len(light_units), max(1, n_workers))
        bins: list[list[str]] = [[] for _ in range(n_light_bins)]
        bin_srcs: list[list[str]] = [[] for _ in range(n_light_bins)]
        bin_loads = [0.0] * n_light_bins
        for _name, targets, weight, srcs in light_units:
            best = min(range(n_light_bins), key=lambda idx: (bin_loads[idx], idx))
            bins[best].extend(targets)
            bin_srcs[best].extend(srcs)
            bin_loads[best] += weight
        for idx, (targets, srcs, load) in enumerate(zip(bins, bin_srcs, bin_loads, strict=True)):
            if targets:
                shards.append(
                    TestShard(
                        shard_id=f"batch-{idx + 1}",
                        targets=tuple(targets),
                        estimated_sec=round(load, 2),
                        source_files=tuple(sorted(set(srcs))),
                    )
                )

    shards.sort(key=lambda s: (-s.estimated_sec, s.shard_id))
    gpu_shards.sort(key=lambda s: (-s.estimated_sec, s.shard_id))
    return shards + gpu_shards


def parse_junit_durations(
    junit_path: Path, root: Path
) -> tuple[dict[str, float], dict[str, float]]:
    """Extract per-file and per-node durations for passing files from a pytest JUnit XML report."""
    if not junit_path.is_file():
        return {}, {}
    try:
        tree = ET.parse(junit_path)
    except OSError, ET.ParseError:
        return {}, {}
    file_secs: dict[str, float] = {}
    node_secs: dict[str, float] = {}
    failed_files: set[str] = set()
    for tc in tree.iter("testcase"):
        classname = str(tc.attrib.get("classname", "")).strip()
        name = str(tc.attrib.get("name", "")).strip()
        try:
            dur = float(tc.attrib.get("time", "0") or 0.0)
        except ValueError:
            dur = 0.0
        parts = [p for p in classname.split(".") if p]
        rel = ""
        if len(parts) >= 2 and parts[0] == "tests":
            candidate = f"tests/{parts[1]}.py"
            if (root / candidate).is_file():
                rel = candidate
        if not rel:
            continue
        if tc.find("failure") is not None or tc.find("error") is not None:
            failed_files.add(rel)
            continue
        file_secs[rel] = file_secs.get(rel, 0.0) + dur
        if name:
            nid = f"{rel}::{parts[2]}::{name}" if len(parts) >= 3 else f"{rel}::{name}"
            node_secs[nid] = node_secs.get(nid, 0.0) + dur
    if failed_files:
        file_secs = {k: v for k, v in file_secs.items() if k not in failed_files}
        node_secs = {k: v for k, v in node_secs.items() if k.split("::", 1)[0] not in failed_files}
    return file_secs, node_secs


def build_worker_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return BLAS-pinned, telemetry-isolated worker environment."""
    env = dict(os.environ if base_env is None else base_env)
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "PYTHONUTF8": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "ELAN_NO_UPDATE": "1",
            "CONNECTOME_DISABLE_LEDGER": "1",
        }
    )
    return env


def execute_shard(
    py_exe: str,
    root: Path,
    shard: TestShard,
    tmp_dir: Path,
    *,
    env: dict[str, str],
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> ShardResult:
    """Execute one `TestShard` as an isolated pytest subprocess and parse JUnit durations."""
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", shard.shard_id)
    junit_path = tmp_dir / f"junit_{safe_name}.xml"
    cmd = [
        py_exe,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        f"--junitxml={junit_path}",
        *shard.targets,
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
        wall = time.perf_counter() - t0
        out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        summary = out_lines[-1] if out_lines else f"exit={proc.returncode}"
        file_secs, node_secs = parse_junit_durations(junit_path, root)
        return ShardResult(
            shard_id=shard.shard_id,
            returncode=proc.returncode,
            wall_sec=round(wall, 3),
            summary=summary,
            stdout_tail="\n".join(out_lines[-20:]) if proc.returncode != 0 else "",
            stderr_tail="\n".join(proc.stderr.splitlines()[-10:]) if proc.returncode != 0 else "",
            file_secs=file_secs,
            node_secs=node_secs,
        )
    except subprocess.TimeoutExpired:
        wall = time.perf_counter() - t0
        return ShardResult(
            shard_id=shard.shard_id,
            returncode=124,
            wall_sec=round(wall, 3),
            summary=f"TIMEOUT>{timeout_sec:.0f}s",
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Duration-aware LPT parallel pytest runner for CounterexampleEngine."
    )
    parser.add_argument(
        "--tier",
        choices=("fast", "heavy", "cpu", "gpu", "full"),
        default="fast",
        help="Test tier: fast, heavy, cpu (all non-GPU), gpu (solo CUDA), or full (cpu + solo gpu).",
    )
    parser.add_argument(
        "-j",
        "--workers",
        type=int,
        default=min(6, max(2, os.cpu_count() or 4)),
        help="Max concurrent CPU pytest workers (default: min(6, cpu_count)).",
    )
    parser.add_argument(
        "--split-threshold",
        type=float,
        default=DEFAULT_SPLIT_THRESHOLD_SEC,
        help="Split CPU files whose EMA exceeds this duration (seconds) into node sub-shards.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help="Per-shard wall-clock timeout in seconds.",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Skip pure non-GPU test files whose fail-closed AST reverse-import closure already passed.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable incremental pass skipping and force full execution of all discovered tests.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print LPT shard plan without running."
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON summary.")
    args = parser.parse_args(argv)

    root = repo_root()
    venv_py = root / ".venv" / "Scripts" / "python.exe"
    py_exe = str(venv_py if venv_py.is_file() else Path(sys.executable))
    store_path = root / "out" / ".pytest_durations_ema.json"
    pass_cache_path = root / "out" / ".pytest_pass_cache.json"
    store = load_duration_store(store_path)
    pass_cache = load_pass_cache(pass_cache_path)
    node_cache: dict[str, Any] = pass_cache.setdefault("collected_nodes", {})

    rel_files = discover_test_files(root, tier=args.tier)
    use_incremental = bool(args.incremental) and not bool(args.no_cache)
    digests = compute_test_dependency_digests(root, rel_files, py_exe=py_exe)
    run_files, cached_skips = filter_uncached_test_files(
        root, rel_files, digests, pass_cache, incremental=use_incremental
    )
    shards = build_lpt_shards(
        root,
        run_files,
        store,
        workers=args.workers,
        split_threshold_sec=args.split_threshold,
        node_collector=lambda rel: collect_file_node_ids(py_exe, root, rel, node_cache=node_cache),
    )

    if args.dry_run:
        save_pass_cache(pass_cache_path, pass_cache)
        plan = {
            "tier": args.tier,
            "workers": args.workers,
            "incremental": use_incremental,
            "files_count": len(rel_files),
            "cached_skipped_count": len(cached_skips),
            "to_run_files_count": len(run_files),
            "shards_count": len(shards),
            "shards": [
                {
                    "shard_id": s.shard_id,
                    "estimated_sec": s.estimated_sec,
                    "solo_gpu": s.solo_gpu,
                    "targets_count": len(s.targets),
                    "source_files": list(s.source_files),
                }
                for s in shards
            ],
        }
        print(json.dumps(plan, indent=2))
        return 0

    cpu_shards = [s for s in shards if not s.solo_gpu]
    gpu_shards = [s for s in shards if s.solo_gpu]
    worker_env = build_worker_env()
    t_wall0 = time.perf_counter()
    results: list[ShardResult] = []
    if shards:
        with tempfile.TemporaryDirectory(prefix="ce_pytest_lpt_") as td:
            tmp_path = Path(td)
            if cpu_shards:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=max(1, args.workers)
                ) as ex:
                    futs = [
                        ex.submit(
                            execute_shard,
                            py_exe,
                            root,
                            sh,
                            tmp_path,
                            env=worker_env,
                            timeout_sec=args.timeout,
                        )
                        for sh in cpu_shards
                    ]
                    results.extend(fut.result() for fut in concurrent.futures.as_completed(futs))
            results.extend(
                execute_shard(
                    py_exe,
                    root,
                    sh,
                    tmp_path,
                    env=worker_env,
                    timeout_sec=args.timeout,
                )
                for sh in gpu_shards
            )
    wall_sec = round(time.perf_counter() - t_wall0, 3)

    failed_files: set[str] = set()
    by_id = {sh.shard_id: sh for sh in shards}
    for res in results:
        if res.returncode != 0:
            sh = by_id.get(res.shard_id)
            if sh is not None:
                failed_files.update(sh.source_files)

    passes_map: dict[str, str] = pass_cache.setdefault("passes", {})
    for rf in run_files:
        if rf in failed_files:
            passes_map.pop(rf, None)
        elif rf in digests and is_cacheable_test_file(root, rf):
            passes_map[rf] = digests[rf]
    save_pass_cache(pass_cache_path, pass_cache)

    agg_files: dict[str, float] = {}
    agg_nodes: dict[str, float] = {}
    for res in results:
        if res.returncode != 0:
            continue
        for rk, sec in res.file_secs.items():
            if rk not in failed_files:
                agg_files[rk] = agg_files.get(rk, 0.0) + sec
        for nk, sec in res.node_secs.items():
            fk = nk.split("::", 1)[0]
            if fk not in failed_files:
                agg_nodes[nk] = agg_nodes.get(nk, 0.0) + sec
    if agg_files or agg_nodes:
        update_and_save_duration_store(store_path, store, agg_files, agg_nodes)

    results.sort(key=lambda r: (-r.wall_sec, r.shard_id))
    failures = [r for r in results if r.returncode != 0]
    serial_sum = round(sum(r.wall_sec for r in results), 3)
    payload = {
        "ok": len(failures) == 0,
        "tier": args.tier,
        "workers": args.workers,
        "incremental": use_incremental,
        "files_count": len(rel_files),
        "cached_skipped_count": len(cached_skips),
        "to_run_files_count": len(run_files),
        "shards_count": len(shards),
        "wall_sec": wall_sec,
        "serial_sum_sec": serial_sum,
        "speedup_x": round(serial_sum / max(wall_sec, 0.001), 2),
        "failed_shards": len(failures),
        "slowest_shards": [
            {
                "shard_id": r.shard_id,
                "wall_sec": r.wall_sec,
                "rc": r.returncode,
                "summary": r.summary,
            }
            for r in results[:10]
        ],
    }
    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"[CounterexampleEngine LPT tier={args.tier}] ok={payload['ok']} "
            f"files={len(rel_files)} cached={len(cached_skips)} ran={len(run_files)} "
            f"shards={len(shards)} workers={args.workers} "
            f"wall={wall_sec:.2f}s serial_sum={serial_sum:.2f}s ({payload['speedup_x']:.2f}x)"
        )
        for r in results[:8]:
            status = "PASS" if r.returncode == 0 else f"FAIL(rc={r.returncode})"
            print(f"  {r.wall_sec:6.2f}s | {status:12s} | {r.shard_id:34s} | {r.summary}")
        for f in failures:
            print(f"\n--- FAILURE [{f.shard_id}] rc={f.returncode} ---")
            if f.stdout_tail:
                print(f.stdout_tail)
            if f.stderr_tail:
                print(f.stderr_tail)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
