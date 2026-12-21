"""9800X3D AVX-512 bitset graph invariants and exact combinatorial/SDP solvers (CP-SAT, PySAT, HiGHS, CVXPY/Clarabel, Z3)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from ce_engine.exact_lane.avx512_wrapper import (
    bfs_distances,
    count_k4,
    count_triangles,
    dll_loaded,
    max_clique,
    max_independent_set,
    pack_adj_bits,
    zero_forcing_number,
)

if TYPE_CHECKING:
    from ce_engine.exact_lane.exact_solvers import (
        ExactSearchResult,
        project_to_exact_d_regular_milp,
        run_exact_lane,
        solve_alternating_ppt_bell_sdp,
        solve_cvxpy_sdp,
        solve_graph_cpsat_lns,
        solve_graph_pysat,
        solve_milp_highs,
        solve_small_algebraic_z3,
    )

_LAZY_EXACT_SOLVER_EXPORTS: frozenset[str] = frozenset(
    {
        "ExactSearchResult",
        "project_to_exact_d_regular_milp",
        "run_exact_lane",
        "solve_alternating_ppt_bell_sdp",
        "solve_cvxpy_sdp",
        "solve_graph_cpsat_lns",
        "solve_graph_pysat",
        "solve_milp_highs",
        "solve_small_algebraic_z3",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXACT_SOLVER_EXPORTS:
        mod = importlib.import_module("ce_engine.exact_lane.exact_solvers")
        return getattr(mod, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


__all__ = [
    "ExactSearchResult",
    "bfs_distances",
    "count_k4",
    "count_triangles",
    "dll_loaded",
    "max_clique",
    "max_independent_set",
    "pack_adj_bits",
    "project_to_exact_d_regular_milp",
    "run_exact_lane",
    "solve_alternating_ppt_bell_sdp",
    "solve_cvxpy_sdp",
    "solve_graph_cpsat_lns",
    "solve_graph_pysat",
    "solve_milp_highs",
    "solve_small_algebraic_z3",
    "zero_forcing_number",
]
