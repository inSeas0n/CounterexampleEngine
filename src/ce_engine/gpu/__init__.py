"""Adaptive GPU/CPU spectral solver and native sm_89 NVRTC bit-packed Tabu kernels."""

from ce_engine.gpu.gpu_solver import (
    SolveConfig,
    SolveResult,
    adaptive_top_eigs,
    enumerate_abelian_groups,
    paterson_stockmeyer_poly_trace,
    rank1_edge_perturbation_screen,
    rayleigh_joint_min_step,
    select_compute_device,
    solve_conjecture,
)
from ce_engine.gpu.nvrtc_runner import (
    SMEM_LIMIT_BYTES,
    NvrtcCompileResult,
    NvrtcTabuResult,
    compile_cu_to_ptx,
    compile_tabu_kernels_ptx,
    compute_tabu_smem_bytes,
    find_ollama_nvrtc_dir,
    run_nvrtc_tabu,
)

__all__ = [
    "SMEM_LIMIT_BYTES",
    "NvrtcCompileResult",
    "NvrtcTabuResult",
    "SolveConfig",
    "SolveResult",
    "adaptive_top_eigs",
    "compile_cu_to_ptx",
    "compile_tabu_kernels_ptx",
    "compute_tabu_smem_bytes",
    "enumerate_abelian_groups",
    "find_ollama_nvrtc_dir",
    "paterson_stockmeyer_poly_trace",
    "rank1_edge_perturbation_screen",
    "rayleigh_joint_min_step",
    "run_nvrtc_tabu",
    "select_compute_device",
    "solve_conjecture",
]
