<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="CounterexampleEngine v1.0.0 — RTX sm_89 NVRTC + AVX-512 Discovery, 80 Pure-Init Lean 4.37.0 Theorems, Palomar 5/5 KERNEL_PARANOID" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25492833"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25492833-3085ff?style=flat-square" alt="Zenodo DOI 10.5281/zenodo.25492833"></a>
  <a href="https://github.com/inSeas0n/CounterexampleEngine/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/CounterexampleEngine/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-30b89b?style=flat-square" alt="License: MIT"></a>
  <a href="lean/lean-toolchain"><img src="https://img.shields.io/badge/Lean-4.37.0_Pure--Init-7472fe?style=flat-square" alt="Lean 4.37.0 Pure-Init"></a>
  <a href="comparator.json"><img src="https://img.shields.io/badge/Palomar-5%2F5_KERNEL__PARANOID-0f9d58?style=flat-square" alt="Palomar 5/5"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & Hardware Search](https://jordanendres.com) · [Agent Index](llms.txt) · [All Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# CounterexampleEngine (`v1.0.0`)

Silicon-accelerated counterexample discovery and Pure-`Init` Lean `4.37.0` disproof certification engine for universal quantitative mathematical conjectures.

## Architecture & Verified `v1.0.0` Headline

| Layer | Component | Verified `v1.0.0` Receipt |
| :--- | :--- | :--- |
| **Lean `4.37.0` Tower** | `SpectralCertLib` (`50`) + `E8MotifBridge` (`15`, `0` Choice) + `SnapGateSoundness` (`15`, `0` Choice) | **`80` Pure-`Init` theorems**, `0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `grind` |
| **Palomar `5/5` Replay** | `formalization.yaml` (`v0.4`), `comparator.json`, `lean/Challenge.lean`, `lean/VerifyAxioms.lean` | **`5/5` `KERNEL_PARANOID`** (`lean-kernel-challenge`, `leanchecker-paranoid`, `nanoda_bin`, `con-leche`, `con-ron`) in `< 3 s` |
| **Non-Vacuity & Parity** | `lean/neg/neg_01..neg_08.lean`, `lean/EmitGoldenVectors.lean`, `tests/test_lean_palomar_and_golden_vectors.py` | **`8/8` negs rejected** (`rc = 1`) + **`20/20` golden vectors** (`artifacts/golden_vectors.json`) + `Z3` soundness/tightness |
| **Dual-Rail Silicon** | `src/ce_engine/gpu/tabu_sm89_kernels.cu` + `nvrtc_runner.py` + `exact_lane/avx512_graph_bits.cpp` | **RTX 4070 Ti SUPER `sm_89`** NVRTC + **`8/10` blind Tier-0 certified**, **`0/5` decoy phantoms** (`0.63 s`), **AVX-512 `0` bit mismatches** (`r = 1.0`) |

## Three-Module Pure-`Init` Lean `4.37.0` Soundness Tower

All formal proofs live under `lean/` (`lake_dir = "lean"`, `leanprover/lean4:v4.37.0`) and compile with `-DwarningAsError=true -Dwarn.sorry=true`:

1. **[SpectralCertLib.lean](lean/SpectralCertLib.lean)** (`50` theorems, `<= {propext, Classical.choice, Quot.sound}`): Universal spectral soundness over any `LinearOrderedCommRing` (Collatz-Wielandt upper bounds, shifted Cholesky + Gershgorin SOS positive-definiteness, Rayleigh quotient bounds, Gram PSD) and structural-recursion integer checkers.
2. **[E8MotifBridge.lean](lean/E8MotifBridge.lean)** (`15` theorems, `<= {propext}`, **`0` `Classical.choice`**): Constructive integer square, quadratic-form expansion, arbitrary-length `List Int` Cauchy-Schwarz inequality, and pair-checker soundness.
3. **[SnapGateSoundness.lean](lean/SnapGateSoundness.lean)** (`15` theorems, `<= {propext}`, **`0` `Classical.choice`**): Unscaled exact integer `2×2` and arbitrary-dimension recursive `n×n` Schur/`LDL^T` PSD soundness (`checkRecLDLTPsd_sound`), exact/scaled Lipschitz snap-margin separation, and zero-phantom decoy quarantine soundness.

Umbrella **[CounterexampleCert.lean](lean/CounterexampleCert.lean)** unifies all three modules for **[Challenge.lean](lean/Challenge.lean)** (`20` `#guard_msgs`-pinned headline theorems), **[VerifyAxioms.lean](lean/VerifyAxioms.lean)**, and **[EmitGoldenVectors.lean](lean/EmitGoldenVectors.lean)**.

## Quick Verification

### 1. Pure-`Init` Lean `4.37.0` Tower, Axiom Audit, Golden Vectors & Negative Controls

```bash
cd lean
lake build
lake env lean -D warningAsError=true -D warn.sorry=true Challenge.lean
lake env lean -D warningAsError=true -D warn.sorry=true VerifyAxioms.lean
lake env lean -D warningAsError=true -D warn.sorry=true --run EmitGoldenVectors.lean
for f in neg/neg_*.lean; do
  ! lake env lean -D warningAsError=true -D warn.sorry=true "$f"
done
```

### 2. Fast CPU Parity, Z3 Laws & Zero-PII Audit (No GPU Required)

```bash
ruff check .
PYTHONPATH=src:. pytest -v tests/test_lean_palomar_and_golden_vectors.py
```

### 3. Full Calibration & Open-Conjecture CLI (GPU/Full Environment)

```bash
python -m ce_engine.cli status
python -m ce_engine.cli manifest --out data/manifest_dec2026.json
python -m ce_engine.cli calibrate --min-pass 8 --max-decoy-min 10 --out out/calibration
python -m ce_engine.cli hunt --mode vanguard --budget-min 12 --out out/vanguard
```

Optional environment overrides (all fail open gracefully when unset): `CE_LEAN_EXE`, `CE_NVRTC_DIR`, `CE_CORPUS_ROOT`, `CE_DUALITY_CATALOG`, `CE_E8_CATALOG_PATH`, `CE_FREEZE_LEDGER_PATH`.

## Author, License & Affiliation Disclaimer

- **Author:** Jordan D. Endres (`Independent Researcher`, `Madison, WI`, `jdendres93@gmail.com`, ORCID [`0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X), [`jordanendres.com`](https://jordanendres.com)).
- **Archival DOIs:** Version `v1.0.0` [`10.5281/zenodo.25492833`](https://doi.org/10.5281/zenodo.25492833) · Concept [`10.5281/zenodo.25492832`](https://doi.org/10.5281/zenodo.25492832).
- **License:** [MIT License](LICENSE).
- **AI Assistance Disclosure:** Gemini 4 Neon xHigh assisted with formalization structuring, hardware parity harnesses, and verification scaffolding; all proofs, golden vectors, and empirical runs are independently machine-verified and human-reviewed.
- **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, Alphabet Inc., NVIDIA Corporation, AMD, or Springer Nature / Nature Portfolio. Any references to third-party hardware, toolchains, or models denote tools evaluated or executed; all trademarks belong to their respective owners.
