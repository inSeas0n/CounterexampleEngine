<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="CounterexampleEngine v2.1.0 — RTX sm_89 NVRTC + AVX-512 Discovery, Complete Unbroken QIT-04 K_G(3..9) World Records, 238 Pure-Init Lean 4.37.0 Core Theorems, Palomar 5/5 KERNEL_PARANOID" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25824983"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25824983-3085ff?style=flat-square" alt="Zenodo Version DOI 10.5281/zenodo.25824983"></a>
  <a href="https://github.com/inSeas0n/CounterexampleEngine/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/CounterexampleEngine/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-30b89b?style=flat-square" alt="License: MIT"></a>
  <a href="lean/lean-toolchain"><img src="https://img.shields.io/badge/Lean-4.37.0_Pure--Init-7472fe?style=flat-square" alt="Lean 4.37.0 Pure-Init"></a>
  <a href="comparator.json"><img src="https://img.shields.io/badge/Palomar-5%2F5_KERNEL__PARANOID-0f9d58?style=flat-square" alt="Palomar 5/5"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & Hardware Search](https://jordanendres.com) · [Agent Index](llms.txt) · [All Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# CounterexampleEngine (`v2.1.0`)

Silicon-accelerated counterexample discovery and Pure-`Init` Lean `4.37.0` disproof certification engine for universal quantitative mathematical conjectures.

## Architecture & Verified `v2.1.0` Headline

| Layer | Component | Verified `v2.1.0` Receipt |
| :--- | :--- | :--- |
| **`QIT-04` Part I (`K_G(3)`)** | `Qit04Kg3RecordCert.lean` + `artifacts/qit04_kg3_record/` + `scripts/qit04_kg3_record/verify_record_standalone.py` | **`K_G(3) >= 1.437226923371 > 1.43670`** (`+0.00052692` vs PRA 2026, `v_W^(3) <= 0.695784349`, `76×241` `I_h`-invariant witness, `beta_cl = 283,936`, triple-certified AVX-512 + standalone 55-digit outward `Decimal` + Lean `4.37.0`) |
| **`QIT-04` Part II (`K_G(4)`)** | `Qit04Kg4RecordCert.lean` + `artifacts/qit04_kg4_record/` + `scripts/qit04_kg4_record/verify_record_standalone.py` | **`K_G(4) >= 1.486089529687 > 1.48579`** (`+0.00029953` vs PRA 2026, `60×720` `H_4/{+-I}`-invariant 600-cell witness, `beta_cl = 167,916` across `9,436` prefix-21 orbits, triple-certified int16/int32 AVX-512 + standalone 140/55-digit `Decimal` + Lean `4.37.0`) |
| **`QIT-04` Part III (`K_G(5)`)** | `Qit04Kg5RecordCert.lean` + `artifacts/qit04_kg5_record/` + `scripts/qit04_kg5_record/verify_record_standalone.py` + `src/ce_engine/gpu/kg5_shifted_bnb_sm89.cu` | **`K_G(5) >= 1.497696750267 > 1.49339`** (`+0.00430675` vs PRA 2026 Table 2b, `v_W^(5) <= 0.667691908`, `65×641` `B_5`-invariant witness, exact global `beta_exact = 129,704` across `8,784` prefix-25 orbits, dual exact int16/int32 RTX `sm_89` NVRTC Shifted 2-Way Gray-Code Split BnB + standalone 140/55-digit `Decimal` + Lean `4.37.0`) |
| **`QIT-04` Part V (`K_G(6..9) > 3/2`)** | `Qit04Kg6RecordCert.lean` + `artifacts/qit04_kg6_record/` + `scripts/qit04_kg6_record/verify_record_standalone.py` | **`K_G(6..9) >= 1.501075710016 > 3/2 > 1.49339`** (`+0.00107571` above `3/2`, `+0.00768571` vs PRA 2026 Table 2b across `d=6,7,8,9`, `v_W^(6) <= 0.666188916 < 2/3`, `63×468` `Aut(E_6)/{+-I} ≅ W(E_6)`-invariant witness, `beta_cl = 68,862` across `2,743` prefix-27 orbits, dual exact int16/int32 AVX-512 + standalone 140/55-digit `Decimal` + Lean `4.37.0`) |
| **Lean `4.37.0` Tower** | `SpectralCertLib` (`53`) + `E8MotifBridge` (`15`, `0` Choice) + `SnapGateSoundness` (`15`, `0` Choice) + `Qit04Kg3RecordCert` (`30`) + `Qit04Kg4RecordCert` (`46`) + `Qit04Kg5RecordCert` (`44`) + `Qit04Kg6RecordCert` (`35`) + `NonVacuity` (`8`) | **`238` core (`246` incl. NonVacuity) Pure-`Init` theorems**, `0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `grind` |
| **Palomar `5/5` Replay** | `formalization.yaml` (`v0.4`), `comparator.json`, `lean/Challenge.lean`, `lean/VerifyAxioms.lean`, `lean/NonVacuity.lean` | **`41` headline theorems · `5/5` `KERNEL_PARANOID`** (`lean-kernel-challenge`, `leanchecker-paranoid`, `nanoda_bin`, `con-leche`, `con-ron`) |
| **Non-Vacuity & Parity** | `lean/neg/neg_01..16.lean`, `EmitGoldenVectors.lean`, `tests/test_{lean_palomar_and_golden_vectors,diffo_golden_parity,qit04_kg{3,4,5,6}_record,kg5_sm89_bnb}.py` | **`16/16` negs** (`rc = 1`) + **`20/20` golden** + **`C3/A` Diffo** + `Z3` |
| **Dual-Rail Silicon** | `src/ce_engine/gpu/{tabu_sm89_kernels,kg5_shifted_bnb_sm89}.cu` + `{nvrtc_runner,kg5_sm89_runner}.py` + `exact_lane/avx512_graph_bits.cpp` + `exact_beta_rect_w69_avx512.cpp` | **RTX 4070 Ti SUPER `sm_89`** NVRTC (`int16`/`int32` exact BnB + bit-packed Tabu) + **`8/10` blind Tier-0 certified**, **`0/5` decoy phantoms** (`0.63 s`), **AVX-512 `0` bit mismatches** (`r = 1.0`) |

## Seven-Module Pure-`Init` Lean `4.37.0` Soundness Tower

All formal proofs live under `lean/` (`lake_dir = "lean"`, `leanprover/lean4:v4.37.0`) and compile with `-DwarningAsError=true -Dwarn.sorry=true`:

1. **[SpectralCertLib.lean](lean/SpectralCertLib.lean)** (`53` theorems, `<= {propext, Classical.choice, Quot.sound}`): Universal spectral soundness over any `LinearOrderedCommRing` (Collatz-Wielandt upper bounds, shifted Cholesky + Gershgorin SOS positive-definiteness, Rayleigh quotient bounds, Gram PSD) and structural-recursion integer checkers.
2. **[E8MotifBridge.lean](lean/E8MotifBridge.lean)** (`15` theorems, `<= {propext}`, **`0` `Classical.choice`**): Constructive integer square, quadratic-form expansion, arbitrary-length `List Int` Cauchy-Schwarz inequality, and pair-checker soundness.
3. **[SnapGateSoundness.lean](lean/SnapGateSoundness.lean)** (`15` theorems, `<= {propext}`, **`0` `Classical.choice`**): Unscaled exact integer `2×2` and arbitrary-dimension recursive `n×n` Schur/`LDL^T` PSD soundness (`checkRecLDLTPsd_sound`), exact/scaled Lipschitz snap-margin separation, and zero-phantom decoy quarantine soundness.
4. **[Qit04Kg3RecordCert.lean](lean/Qit04Kg3RecordCert.lean)** (`30` theorems, `<= {propext, Classical.choice, Quot.sound}`): Universal algebraic Branch-and-Bound soundness (`l1Norm_zipAdd_le`, locked-column sign invariance, `int16` non-overflow, `ratio_transitivity`) plus kernel-checked `76×241` `I_h`-invariant Bell witness proving `K_G(3) > 1.437226 > 1.43670` (`kg3_exceeds_1437226` zero-axiom!).
5. **[Qit04Kg4RecordCert.lean](lean/Qit04Kg4RecordCert.lean)** (`46` theorems, `<= {propext, Classical.choice, Quot.sound}`): Kernel-checked `60×720` projective `H_4/{+-I}`-invariant 600-cell Bell witness (`beta_exact = 167,916`) proving `K_G(4) > 1.486089 > 1.48579` (`xOpt_valid`, `uVecs_norm_bound`, and `kg4_exceeds_1486089` literally zero-axiom `[]`!).
6. **[Qit04Kg5RecordCert.lean](lean/Qit04Kg5RecordCert.lean)** (`44` theorems, `<= {propext, Classical.choice, Quot.sound}`): Kernel-checked `65×641` `B_5`-invariant Bell witness (`V5 + E20 + F4_40`, exact global `beta_exact = 129,704` certified via dual `int16`/`int32` RTX `sm_89` NVRTC BnB) proving `K_G(5) > 1.497696 > 1.49339` and `v_W^(5) <= 0.667691908` (`xOpt_valid`, `uVecs_norm_bound`, and `kg5_exceeds_1497696` literally zero-axiom `[]`!).
7. **[Qit04Kg6RecordCert.lean](lean/Qit04Kg6RecordCert.lean)** (`35` theorems, `<= {propext, Classical.choice, Quot.sound}`): Kernel-checked `63×468` projective `Aut(E_6)/{+-I} ≅ W(E_6)`-invariant Bell witness (`27` Schläfli lines + `36` `E_6` roots, `beta_exact = 68,862`) proving `K_G(6..9) > 1.501075 > 3/2 > 1.49339` and `v_W^(6) <= 0.666188916 < 2/3` (`xOpt_valid`, `uVecs_norm_bound`, `kg6_exceeds_1501075`, and `kg6_exceeds_three_halves` literally zero-axiom `[]`!).

Umbrella **[CounterexampleCert.lean](lean/CounterexampleCert.lean)** unifies all seven modules for **[Challenge.lean](lean/Challenge.lean)** (`41` `#guard_msgs`-pinned headline theorems), **[VerifyAxioms.lean](lean/VerifyAxioms.lean)**, **[NonVacuity.lean](lean/NonVacuity.lean)**, and **[EmitGoldenVectors.lean](lean/EmitGoldenVectors.lean)**.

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

### 2. Fast CPU Parity, QIT-04 Standalone Verifiers, C3/A Diffo & Z3 Laws (No GPU Required)

```bash
ruff check .
python scripts/qit04_kg3_record/verify_record_standalone.py
python scripts/qit04_kg4_record/verify_record_standalone.py
python scripts/qit04_kg5_record/verify_record_standalone.py
python scripts/qit04_kg6_record/verify_record_standalone.py
PYTHONPATH=src:. pytest -v tests/test_lean_palomar_and_golden_vectors.py tests/test_diffo_golden_parity.py tests/test_qit04_kg3_record.py tests/test_qit04_kg4_record.py tests/test_qit04_kg5_record.py tests/test_qit04_kg6_record.py tests/test_kg5_sm89_bnb.py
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
- **Archival DOIs:** `v2.1.0` [`10.5281/zenodo.25824983`](https://doi.org/10.5281/zenodo.25824983) · Concept [`10.5281/zenodo.25492832`](https://doi.org/10.5281/zenodo.25492832) · Prior `v1.0.0` [`10.5281/zenodo.25492833`](https://doi.org/10.5281/zenodo.25492833).
- **License:** [MIT License](LICENSE).
- **AI Assistance Disclosure:** Gemini 4 Neon xHigh assisted with formalization structuring, hardware parity harnesses, and verification scaffolding; all proofs, golden vectors, and empirical runs are independently machine-verified and human-reviewed.
- **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, Alphabet Inc., NVIDIA Corporation, AMD, or Springer Nature / Nature Portfolio. Any references to third-party hardware, toolchains, or models denote tools evaluated or executed; all trademarks belong to their respective owners.
