# CounterexampleEngine `v2.0.0` — Release Verification Packet

- **Release Target:** `CounterexampleEngine` `v2.0.0` (`2026-12-30`, MIT License)
- **Public Branch:** `public/v2.0.0` (single clean commit directly atop `origin/main` = `25ced8ff6980c770ec1a795ae012a4b912dc6cf7`; exact source snapshot from internal `main` = `babf4a7ed48298df8e77e664e5886d059ae25bd4` with private `.agents/` excluded)
- **Archival DOI Provenance:** Primary Concept DOI [`10.5281/zenodo.25492832`](https://doi.org/10.5281/zenodo.25492832) (`v2.0.0` pending Zenodo version mint); retained prior `v1.0.0` archival DOI [`10.5281/zenodo.25492833`](https://doi.org/10.5281/zenodo.25492833)
- **Author:** Jordan D. Endres (`Independent Researcher`, `Madison, WI`, ORCID [`0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X), [`jordanendres.com`](https://jordanendres.com))
- **Affiliation Disclaimer:** Independent research by Jordan D. Endres; not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, Alphabet Inc., NVIDIA Corporation, AMD, or Springer Nature / Nature Portfolio.

## 1. Verified `v2.0.0` Scientific & Formal Summary

| Dimension / Layer | Witness / Module | Certified Bound / Receipt | Verification Status |
| :--- | :--- | :--- | :--- |
| **`QIT-04` Part I (`K_G(3)`)** | `76×241` `I_h` (`|G| = 120`), `beta_exact = 283,936`, `688` prefix-16 orbits | **`K_G(3) >= 1.437226923371 > 1.43670`** (`+0.000526923371` vs PRA 2026; `v_W^(3) <= 0.695784349`) | PASS (`rc=0` standalone + `Qit04Kg3RecordCert.lean` `30` thms, zero-axiom `kg3_exceeds_1437226`) |
| **`QIT-04` Part II (`K_G(4)`)** | `60×720` `H_4/{+-I}` (`|G| = 7,200`, `|H_v| = 120`), `beta_exact = 167,916`, `9,436` prefix-21 orbits | **`K_G(4) >= 1.486089529687 > 1.48579`** (`+0.000299529687` vs PRA 2026) | PASS (`rc=0` standalone + `Qit04Kg4RecordCert.lean` `46` thms, zero-axiom `kg4_exceeds_1486089`) |
| **`QIT-04` Part V (`K_G(6..9) > 3/2`)** | `63×468` `Aut(E_6)/{+-I} ~= W(E_6)` (`|G| = 51,840`, `|Stab| = 1,920`), `beta_exact = 68,862`, `2,743` prefix-27 orbits | **`K_G(6..9) >= 1.501075710016 > 3/2 > 1.49339`** (`+0.001075710016` above `3/2`, `+0.007685710016` vs PRA 2026 Table 2b; `v_W^(6) <= 0.666188916 < 2/3`) | PASS (`rc=0` standalone + `Qit04Kg6RecordCert.lean` `35` thms, zero-axiom `kg6_exceeds_1501075` & `kg6_exceeds_three_halves`) |
| **Pure-`Init` Lean `4.37.0` Tower** | `SpectralCertLib` (`53`) + `E8MotifBridge` (`15`, `0` Choice) + `SnapGateSoundness` (`15`, `0` Choice) + `Qit04Kg{3,4,6}RecordCert` (`111`) + `NonVacuity` (`7`) | **`194` core (`201` incl. NonVacuity)**, `0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `Lean.ofReduceBool`, `0` `grind` | PASS (`5/5` positive replay `rc=0`, `85` audited `#print axioms` lines) |
| **Palomar `5/5` Replay** | `lean/Challenge.lean`, `formalization.yaml` (`v0.4`), `comparator.json`, `artifacts/paranoid_audit_receipt.json` | **`37` `#guard_msgs` headline pins · `5/5` `KERNEL_PARANOID`** (`lean-kernel-challenge`, `leanchecker-paranoid`, `nanoda_bin`, `con-leche`, `con-ron`) | PASS (`comparator_hash = 31ab1df434fc2b8ed4b93d8d6210e04328d65f92107bc10935999583606b94c4`) |
| **Negative Controls** | `lean/neg/neg_01.lean`..`neg_08.lean` + `neg_09_qit04_overclaim_143723.lean`..`neg_14_qit04_kg6_corrupted_beta_68861.lean` | **`14/14` kernel rejections** (`rc=1` on all `6` QIT-04 and `8` core controls) | PASS (`0` false accepts) |
| **CPU Parity, Diffo & Hygiene** | `tests/test_{qit04_kg{3,4,6}_record,diffo_golden_parity,lean_palomar_and_golden_vectors}.py`, `ruff check .` | **`14 passed, 0 failed, 0 skipped`**, `C3/A` Diffo parity, `20/20` golden vectors, `Z3` laws, `0` CR bytes, `0` host-path leaks | PASS (`llms.txt = 2,537 B <= 2,560 B`; `AGENTS.md = 1,411 B <= 2,048 B`) |
| **Blind `regression-verifier`** | Independent read-only audit across Oracles T1–T5 | **5/5 Oracles Green — Zero Defects** | PASS |

## 2. Certified Witness & Lean SHA-256 Lock (H2)

All 8 H2 witness certificates and Lean proof modules are byte-identical between `main` (`babf4a7e`) and `public/v2.0.0`:

| File | SHA-256 Digest |
| :--- | :--- |
| `lean/Qit04Kg3RecordCert.lean` | `e4aaf8369145d783f343a0bd0db0d656e048bdd3824ca33b961e0ad1dbfee92c` |
| `lean/Qit04Kg4RecordCert.lean` | `ca62d63b1002003bac43757a30ff13fc3d826881c17565acf0767e830c815879` |
| `lean/Qit04Kg6RecordCert.lean` | `71913d6a08f00a6271bf09eaa7bd9a8ba2803a0111c7cffc78bb86b825f966c4` |
| `lean/VerifyAxioms.lean` | `8c6e92d459037ec309c05f7028ac15f74f7f531b2215bd03230de18398a964d5` |
| `lean/Challenge.lean` | `d58def3f7fde18408fdfc5bfc3f7c304958e40cbf786d272a7e108d68f6a23cc` |
| `artifacts/qit04_kg3_record/record_certificate.json` | `f9a77280fc67c3c08d2ea799a9fa85803ed26ea08cdd8f8a6a86d9a90a4aa010` |
| `artifacts/qit04_kg4_record/record_certificate.json` | `709ef63e1503eb535599e199bc301b1a28595f534f545f0b75605e281b20acbf` |
| `artifacts/qit04_kg6_record/record_certificate.json` | `1184cba2083ca351a4792a08547e863eb9e3730beb516eff24f68f36409266a8` |

## 3. Archive Zip Size & Zenodo Routing Decision

- **Measured Archive Size:** `git -c core.autocrlf=false archive --format=zip public/v2.0.0` = **`1,158,530` bytes (`1,131.38 KiB`)** pre-packet (`~1,135 KiB` with this packet).
- **Routing Decision (`> 950 KiB`):** Strictly **exceeds the `950 KiB` direct-PUT threshold** (TLS proxy rejects Zenodo REST `PUT >= 1 MiB` with `HTTP 500`/`10054`).
- **Required Mint Path:** Route `v2.0.0` strictly via **`gh.exe release create v2.0.0` + GitHub–Zenodo webhook** under Concept DOI `10.5281/zenodo.25492832` (confirm `inSeas0n/CounterexampleEngine` is toggled ON at `https://zenodo.org/account/settings/github/` before Phase 3). Do **not** run direct `PUT` archive uploads or re-tag `v2.0.0` once created.

## 4. Manual Tier-A Release Block (`pwsh`, Native `gh.exe`)

Run from the `CounterexampleEngine` repository root on `public/v2.0.0` after verifying `inSeas0n/CounterexampleEngine` is enabled in Zenodo GitHub settings:

```powershell
& {
  $ErrorActionPreference = 'Stop'
  $env:CUDA_VISIBLE_DEVICES = '-1'
  $env:PYTHONUTF8 = '1'
  $gh = 'C:\Program Files\GitHub CLI\gh.exe'
  $repo = 'inSeas0n/CounterexampleEngine'
  $tag = 'v2.0.0'
  $conceptId = '25492832'

  # Phase 0: Pre-flight invariants (native gh keyring, clean tree, 1 commit atop origin/main, no v2.0.0 tag)
  & $gh auth status
  if ($LASTEXITCODE -ne 0) { throw 'gh auth status failed' }
  if ((git status --porcelain)) { throw 'Working tree is dirty; aborting.' }
  if ((git rev-parse --abbrev-ref HEAD).Trim() -ne 'public/v2.0.0') { throw 'Checkout public/v2.0.0 first.' }
  if ((git rev-list --count origin/main..public/v2.0.0).Trim() -ne '1') { throw 'Expected exactly 1 commit atop origin/main.' }
  $existing = (& $gh release list --repo $repo --limit 10) | Select-String -SimpleMatch $tag
  if ($existing) { throw "Release $tag already exists on GitHub; do not re-tag." }
  $headSha = (git rev-parse HEAD).Trim()
  Write-Host "Pre-flight OK: public/v2.0.0 @ $headSha"

  # Phase 1: Fast-forward push public/v2.0.0 -> origin/main (no tags yet)
  git -c http.sslBackend=openssl push origin public/v2.0.0:main
  if ($LASTEXITCODE -ne 0) { throw 'git push origin public/v2.0.0:main failed' }

  # Phase 2: Two-Phase exact-headSha green-CI gate (never fall back to runs[0])
  $runId = $null
  $prefix = $headSha.Substring(0, 10)
  for ($i = 0; $i -lt 24; $i++) {
    $runsJson = & $gh run list -R $repo --limit 5 --json databaseId,headSha,status,conclusion
    if ($LASTEXITCODE -ne 0) { throw 'gh run list failed' }
    $runs = $runsJson | ConvertFrom-Json
    $match = $runs | Where-Object { $_.headSha -and $_.headSha.StartsWith($prefix) } | Select-Object -First 1
    if ($match) { $runId = $match.databaseId; break }
    Start-Sleep -Seconds 5
  }
  if (-not $runId) { throw "Timed out waiting for GitHub Actions run for $headSha" }
  Write-Host "Watching CI run $runId for exact headSha $headSha..."
  & $gh run watch $runId -R $repo --exit-status
  if ($LASTEXITCODE -ne 0) { throw "CI run $runId failed; aborting tag/release." }

  # Phase 3: Re-verify clean tree + origin/main parity, tag v2.0.0, and publish GitHub Release (triggers Zenodo webhook)
  git -c http.sslBackend=openssl fetch origin
  if ((git status --porcelain)) { throw 'Working tree became dirty before tagging.' }
  if ((git rev-parse origin/main).Trim() -ne $headSha) { throw 'origin/main diverged from expected headSha.' }

  git tag -a $tag $headSha -m 'CounterexampleEngine v2.0.0: Triple QIT-04 K_G(3)/K_G(4)/K_G(6..9) > 3/2 Records & C3/A Diffo Parity'
  if ($LASTEXITCODE -ne 0) { throw 'git tag failed' }
  git -c http.sslBackend=openssl push origin $tag
  if ($LASTEXITCODE -ne 0) { throw 'git push tag failed' }

  $notes = @'
## CounterexampleEngine v2.0.0

Three independently triple-certified **QIT-04 Grothendieck constant** world records improving Table 2 / Table 2b of Designolle, Vertesi & Pokutta (*Phys. Rev. A* 113, 022401, 2026; `arXiv:2409.03739v2`), unified in a **6-module Pure-`Init` Lean `4.37.0` Palomar `5/5` `KERNEL_PARANOID` tower** (`194` public core theorems + `7` `NonVacuity.lean` witnesses, `37` `#guard_msgs` pins, `14/14` kernel-failing negative controls, `20` golden vectors, and `C3/A` Diffo parity):

- **Real 3D (`K_G(3)`):** `K_G(3) >= 1.437226923371 > 1.43670` (`+0.000526923371`, `v_W^(3) <= 0.695784349`, `76x241` `I_h`-invariant witness, `beta_exact = 283,936`, `Qit04Kg3RecordCert.lean`)
- **Real 4D (`K_G(4)`):** `K_G(4) >= 1.486089529687 > 1.48579` (`+0.000299529687`, `60x720` `H_4/{+-I}` 600-cell witness, `beta_exact = 167,916`, `Qit04Kg4RecordCert.lean`)
- **Real 6D-9D (`K_G(6..9) > 3/2`):** `K_G(6..9) >= 1.501075710016 > 3/2 > 1.49339` (`+0.001075710016` above `3/2`, `+0.007685710016` vs PRA 2026 Table 2b, `v_W^(6) <= 0.666188916 < 2/3`, `63x468` `Aut(E_6)/{+-I} ~= W(E_6)` witness, `beta_exact = 68,862`, `Qit04Kg6RecordCert.lean`)

**Concept DOI:** `https://doi.org/10.5281/zenodo.25492832` (Prior `v1.0.0`: `https://doi.org/10.5281/zenodo.25492833`)
'@
  & $gh release create $tag --repo $repo --title 'CounterexampleEngine v2.0.0' --notes $notes
  if ($LASTEXITCODE -ne 0) { throw 'gh release create failed' }

  # Phase 4: Poll GitHub-Zenodo webhook mint under Concept 25492832 + verify DataCite + queue Software Heritage
  @'
import json, time, urllib.request

concept_url = "https://zenodo.org/api/records?q=conceptrecid:25492832&allversions=true"
ua = {"User-Agent": "CounterexampleEngine-Release/2.0 (mailto:jdendres93@gmail.com)"}
minted = None
for attempt in range(20):
    req = urllib.request.Request(concept_url, headers=ua)
    with urllib.request.urlopen(req, timeout=30) as r:
        hits = json.loads(r.read().decode("utf-8")).get("hits", {}).get("hits", [])
    for h in hits:
        md = h.get("metadata", {})
        if str(md.get("version", "")).lstrip("v") == "2.0.0":
            creators = md.get("creators", [])
            assert all(not c.get("affiliation") for c in creators), f"Unexpected affiliation: {creators}"
            minted = h.get("doi")
            print(f"MINTED v2.0.0 DOI: {minted} (record_id={h.get('id')})")
            break
    if minted:
        break
    print(f"Waiting for Zenodo webhook ({attempt + 1}/20)...")
    time.sleep(15)

if not minted:
    raise SystemExit("Zenodo v2.0.0 webhook did not appear within 5 min; check zenodo.org/account/settings/github/")

dc_req = urllib.request.Request(f"https://api.datacite.org/dois/{minted}", headers=ua)
try:
    with urllib.request.urlopen(dc_req, timeout=30) as r:
        st = json.loads(r.read().decode("utf-8")).get("data", {}).get("attributes", {}).get("state")
        print(f"DataCite state for {minted}: {st}")
except Exception as exc:
    print(f"DataCite probe pending propagation: {exc}")

swh_req = urllib.request.Request(
    "https://archive.softwareheritage.org/api/1/origin/save/git/url/https://github.com/inSeas0n/CounterexampleEngine/",
    data=b"",
    headers=ua,
    method="POST",
)
try:
    with urllib.request.urlopen(swh_req, timeout=30) as r:
        print("Software Heritage save:", r.status, r.read().decode("utf-8")[:200])
except Exception as exc:
    print(f"Software Heritage save note: {exc}")
'@ | uv run --no-sync python -
  if ($LASTEXITCODE -ne 0) { throw 'Zenodo post-mint verification failed' }

  Write-Host 'Next (Post-Mint): stamp the minted v2.0.0 DOI on main (without re-tagging), then sync jordanendres.com/src/data/registry.ts (#counterexample-engine) & Archive Deploy.'
}
```
