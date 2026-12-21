"""Dec-2026 anti-stale freshness manifest builder & graveyard filter.

Optionally scans (configured via ``CE_CORPUS_ROOT``):
  1. Local DeepMind ``formal-conjectures`` markdown docs,
  2. Read-only ``formalizes_ledger.sqlite`` (fast-skip pre-filter for
     already-formalized theorems/papers),
  3. Optional live GitHub / arXiv freshness checks (``--online``, graceful offline fallback),
and enforces the verified Dec-2026 Graveyard Denylist (36 settled 2024-2026 conjectures)
so ZERO settled targets leak into the 12-target vanguard or 50-conjecture hunt queue.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import tomllib
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote as _url_quote

import httpx

from ce_engine.arbiter.gpu_arbiter import atomic_write_text

REPO_ROOT: Path = Path(__file__).resolve().parents[3]


def _resolve_default_corpus_root() -> Path:
    env_override = os.environ.get("CE_CORPUS_ROOT", "").strip()
    if env_override:
        return Path(env_override)
    return REPO_ROOT / "data" / "external_corpus"


DEFAULT_CORPUS_ROOT: Path = _resolve_default_corpus_root()
DEFAULT_GDM_DOCS_DIR: Path = (
    DEFAULT_CORPUS_ROOT
    / "out"
    / "domains"
    / "math-formal-rag"
    / "corpus"
    / "markdown"
    / "gdm-lean4-conjectures-quantum"
    / "docs"
)
DEFAULT_FORMALIZES_LEDGER: Path = DEFAULT_CORPUS_ROOT / "out" / "formalizes_ledger.sqlite"
DEFAULT_MATH_RESOLUTIONS_TOML: Path = DEFAULT_CORPUS_ROOT / "config" / "math_resolutions.toml"
DEFAULT_PALOMAR_DB: Path = DEFAULT_CORPUS_ROOT / "out" / "palomar_registry.sqlite"
DEFAULT_TEX_CLAIMS_JSONL: Path = (
    DEFAULT_CORPUS_ROOT / "out" / "scouts" / "tex_resolution_claims.jsonl"
)
DEFAULT_CORPUS_DOMAINS_DIR: Path = DEFAULT_CORPUS_ROOT / "out" / "domains"
DEFAULT_CEX_V5_MANIFEST: Path = DEFAULT_CORPUS_ROOT / "config" / "cex_dossiers_v5_manifest.toml"
DEFAULT_MANIFEST_PATH: Path = REPO_ROOT / "data" / "manifest_dec2026.json"
DEFAULT_OBSTRUCTION_SEEDS_PATH: Path = REPO_ROOT / "data" / "obstruction_seeds.json"
VERIFIED_OPEN_DATE: str = "2026-12-08"


def _portable_path_label(path: Path) -> str:
    """Return a host-independent repo-relative POSIX label (never leaks absolute host paths)."""
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except (OSError, ValueError):
        return path.name or "external"

_HIGH_CONF_TEX_CLAIM_TYPES: frozenset[str] = frozenset(
    {"disproof", "proof", "counterexample", "refutation", "settled", "proved", "disproved"}
)
_PARTIAL_QUALIFIER_RE = re.compile(
    r"\b(?:partial|conditional|weak|special\s+case|bound\s+for|upper\s+bound|lower\s+bound|"
    r"split\s+graph|bipartite\s+case|planar\s+case|tree\s+case|asymptotic|small\s+cases?)\b",
    re.IGNORECASE,
)
_FM_SCALAR_RE = re.compile(r"^([A-Za-z0-9_]+):\s*(.*)$")
_FM_LIST_ITEM_RE = re.compile(r"^\s+-\s+(.*)$")

# ---------------------------------------------------------------------------
# Dec-2026 Verified Settled Graveyard Denylist (36 entries — NEVER HUNT!)
# ---------------------------------------------------------------------------
GRAVEYARD_DENYLIST: tuple[dict[str, Any], ...] = (
    # Spectral Graph Theory (settled 2021-2026)
    {
        "id": "GY-SGT-01",
        "name": "Brouwer Laplacian Sum Conjecture",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2026",
        "citation": "Kothari-Tudose (2026)",
        "patterns": ("brouwer laplacian", "brouwer's laplacian", "brouwer conjecture"),
    },
    {
        "id": "GY-SGT-02",
        "name": "Signless Laplacian Brouwer Conjecture",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2026-09",
        "citation": "Yuan-Zhang (Sept 2026)",
        "patterns": ("signless laplacian brouwer", "q-brouwer"),
    },
    {
        "id": "GY-SGT-03",
        "name": "Bollobas-Nikiforov Spectral Turan (lambda1^2 + lambda2^2 <= 2(1-1/omega)m)",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2026",
        "citation": "Proved & Lean-formalized (2026)",
        "patterns": ("bollobas-nikiforov", "bollobas nikiforov"),
    },
    {
        "id": "GY-SGT-04",
        "name": "Elphick-Linz-Wocjan Conjecture 1 (Spectral Turan sqrt(s+) <= n(1-1/omega))",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2026-07",
        "citation": "Liu-Tang-Zhang (2025/2026, arXiv:2607.18044)",
        "patterns": ("elphick-linz-wocjan conjecture 1", "elphick linz wocjan conj 1", "2607.18044"),
    },
    {
        "id": "GY-SGT-05",
        "name": "Elphick-Farber-Goldberg-Wocjan Square-Energy Conjecture (old SGT-01)",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2026-07",
        "citation": "Liu-Tang-Zhang (July 2026, arXiv:2607.18031)",
        "patterns": ("elphick-farber-goldberg-wocjan", "efgw square-energy", "2607.18031", "old sgt-01"),
    },
    {
        "id": "GY-SGT-06",
        "name": "Elphick-Linz Weak Square-Energy Conjecture (old SGT-02)",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2026-07",
        "citation": "Corollary of Liu-Tang-Zhang (July 2026, arXiv:2607.18031)",
        "patterns": ("elphick-linz weak square-energy", "old sgt-02"),
    },
    {
        "id": "GY-SGT-07",
        "name": "AEKPT Inertia Conjecture n^-(n^-+1) >= 2n^+ (old SGT-03; moved to Tier-0 T0-9)",
        "domain": "SGT",
        "status": "disproved",
        "settled_date": "2026-05",
        "citation": "Chen-Li (May 2026, arXiv:2605.07196, N=14 vertex-deleted W5)",
        "patterns": ("aekpt inertia", "2605.07196", "n^-(n^-+1) >= 2n^+"),
    },
    {
        "id": "GY-SGT-08",
        "name": "AEKPT Line-Graph Inertia Conjecture 4.12 (old SGT-04; moved to Tier-0 T0-10)",
        "domain": "SGT",
        "status": "disproved",
        "settled_date": "2026-07",
        "citation": "Francis-Uptain (July 2026, arXiv:2607.22874, 14-vertex cactus)",
        "patterns": ("aekpt line-graph", "conjecture 4.12", "2607.22874"),
    },
    {
        "id": "GY-SGT-09",
        "name": "Elphick-Wocjan Inertia Chromatic Bounds",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2026",
        "citation": "Elphick-Tang-Zhang (arXiv:2504.01295)",
        "patterns": ("elphick-wocjan inertia chromatic", "2504.01295"),
    },
    {
        "id": "GY-SGT-10",
        "name": "Radenkovic-Gutman Tree Laplacian Energy Conjecture",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2026",
        "citation": "Proved 2026",
        "patterns": ("radenkovic-gutman", "tree laplacian energy"),
    },
    {
        "id": "GY-SGT-11",
        "name": "Laplacian Spread Conjecture (mu_1 - mu_{n-1} <= n - 1)",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2026",
        "citation": "Einollahzadeh-Karkhaneei (simplified 2026)",
        "patterns": ("laplacian spread",),
    },
    {
        "id": "GY-SGT-12",
        "name": "Graffiti Energy-Independence E(G) >= 2(n - alpha(G))",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2026-07",
        "citation": "Proved July 2026 (arXiv:2607.19817)",
        "patterns": ("2607.19817", "e(g) >= 2(n - alpha"),
    },
    {
        "id": "GY-SGT-13",
        "name": "Bilu-Linial Signing Conjecture for General Regular Graphs",
        "domain": "SGT",
        "status": "disproved",
        "settled_date": "2026-09",
        "citation": "Z. Xu (Sept 2026, non-Ramanujan cubic counterexample)",
        "patterns": ("bilu-linial general regular", "bilu linial general regular"),
    },
    {
        "id": "GY-SGT-14",
        "name": "Kim-Kim-Kostochka-O K_{r+1}-Saturated Min Spectral Radius",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2026-09",
        "citation": "Chen-Zhang (Sept 2026)",
        "patterns": ("kim-kim-kostochka-o",),
    },
    {
        "id": "GY-SGT-15",
        "name": "Powers k=3 Eigenvalue Conjecture (lambda_3 <= n/3 - 1)",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2026-03",
        "citation": "Q. Tang (March 2026)",
        "patterns": ("powers k=3", "powers conjecture k=3"),
    },
    {
        "id": "GY-SGT-16",
        "name": "Mohar Subcubic Planar HL-Index Conjecture",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2025-02",
        "citation": "arXiv:2502.13139",
        "patterns": ("mohar subcubic planar", "2502.13139"),
    },
    {
        "id": "GY-SGT-17",
        "name": "Nikiforov p-Energy Star Conjecture (1 < p < 2)",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2025",
        "citation": "Proved 2025",
        "patterns": ("nikiforov p-energy",),
    },
    {
        "id": "GY-SGT-18",
        "name": "Boots-Royle Planar Spectral Radius Conjecture",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2025",
        "citation": "Proved 2025/2026",
        "patterns": ("boots-royle", "boots royle"),
    },
    {
        "id": "GY-SGT-19",
        "name": "Jacobs-Trevisan Tree Laplacian Distribution Conjecture",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2025",
        "citation": "Proved 2025",
        "patterns": ("jacobs-trevisan",),
    },
    {
        "id": "GY-SGT-20",
        "name": "Alavi-Erdos-Malde-Schwenk Tree Independence Log-Concavity (Tier-0 T0-3)",
        "domain": "SGT",
        "status": "disproved",
        "settled_date": "2023-2025",
        "citation": "Kadrawi-Levit (2023) / PatternBoost Ramos-Sun (Oct 2025)",
        "patterns": ("alavi-erdos-malde-schwenk", "tree independence log-concavity"),
    },
    {
        "id": "GY-SGT-22",
        "name": "Elphick-Linz-Wocjan Conjecture 2 (Clique-Bounded Positive Square Energy, old SGT-01R)",
        "domain": "SGT",
        "status": "disproved",
        "settled_date": "2026-12",
        "citation": "Fu-Tao Hu (Dec 2026, DOI 10.5281/zenodo.25141902, VO^-(4, 3^14) join)",
        "patterns": (
            "elphick-linz-wocjan conjecture 2",
            "elphick linz wocjan conj 2",
            "zenodo.25141902",
            "sgt-01r",
        ),
    },
    {
        "id": "GY-SGT-23",
        "name": "Akbari-Hosseinzadeh Strengthened Non-Singular Graph Energy E(G) >= n - 1 + 2m/n (old SGT-03R)",
        "domain": "SGT",
        "status": "proved",
        "settled_date": "2026-08",
        "citation": "Seyed Ahmad Mojallal (Aug 2026, arXiv:2608.22139v2, E(G) >= r(G) + d_bar(G) - 1)",
        "patterns": (
            "akbari-hosseinzadeh",
            "akbari hosseinzadeh",
            "2608.22139",
            "sgt-03r",
        ),
    },
    # Matrix Analysis (settled 2016-2026)
    {
        "id": "GY-MAT-01",
        "name": "Crouzeix's Conjecture",
        "domain": "MAT",
        "status": "proved",
        "settled_date": "2026-06",
        "citation": "Jin; Lorist-Schwenninger (mid-2026)",
        "patterns": ("crouzeix",),
    },
    {
        "id": "GY-MAT-02",
        "name": "Chollet's Permanent Conjecture per(A o B) <= per(A)per(B)",
        "domain": "MAT",
        "status": "proved",
        "settled_date": "2026-12",
        "citation": "T. Zhang (Dec 2026)",
        "patterns": ("chollet",),
    },
    {
        "id": "GY-MAT-03",
        "name": "Bourin Crossed-Heinz Conjecture",
        "domain": "MAT",
        "status": "proved",
        "settled_date": "2026",
        "citation": "Tian-Xu (late 2026)",
        "patterns": ("crossed-heinz", "bourin crossed"),
    },
    {
        "id": "GY-MAT-04",
        "name": "Sendov's Conjecture (all n >= 2)",
        "domain": "MAT",
        "status": "proved",
        "settled_date": "2026-08",
        "citation": "Proved & Lean-formalized (Aug 2026)",
        "patterns": ("sendov",),
    },
    {
        "id": "GY-MAT-05",
        "name": "Lin Multivariable Matrix Young Inequality",
        "domain": "MAT",
        "status": "disproved",
        "settled_date": "2026",
        "citation": "Disproved late 2026 at n=2,3",
        "patterns": ("lin multivariable matrix young", "matrix young"),
    },
    {
        "id": "GY-MAT-06",
        "name": "Bapat-Sunder Permanent Conjecture (Tier-0 T0-4)",
        "domain": "MAT",
        "status": "disproved",
        "settled_date": "2016-2026",
        "citation": "Drury (2016) + 2026 integer Gram counterexamples",
        "patterns": ("bapat-sunder", "bapat sunder"),
    },
    # Discrete Geometry (settled 2025-2026)
    {
        "id": "GY-GEO-01",
        "name": "Hadwiger Illumination Conjecture in d = 3",
        "domain": "GEO",
        "status": "proved",
        "settled_date": "2026-11",
        "citation": "Aiger-Har-Peled-Zuzic (Nov 2026, Lean 4)",
        "patterns": ("hadwiger d=3", "hadwiger illumination in d=3", "hadwiger in d=3"),
    },
    {
        "id": "GY-GEO-02",
        "name": "Mahler Volume Conjecture (excluded pending 2026 preprint refereeing)",
        "domain": "GEO",
        "status": "claimed_proved_2026",
        "settled_date": "2026",
        "citation": "Late-2026 proof preprints claimed",
        "patterns": ("mahler conjecture", "mahler volume"),
    },
    # Quantum Information (settled 2025-2026)
    {
        "id": "GY-QIT-01",
        "name": "Pankowski-Piani-Horodecki-Horodecki 2-Copy Distillability (old QIT-01)",
        "domain": "QIT",
        "status": "proved",
        "settled_date": "2026-07",
        "citation": "Fu-Gao-Park (July 2026, arXiv:2607.21367)",
        "patterns": ("pankowski", "2-copy distillability", "2607.21367", "old qit-01"),
    },
    {
        "id": "GY-QIT-02",
        "name": "PPT^2 Conjecture in General (settled at d = 21)",
        "domain": "QIT",
        "status": "disproved_d21",
        "settled_date": "2026-10",
        "citation": "OpenAI preprint (Oct 2026, d=21 counterexample)",
        "patterns": ("ppt^2 in general", "ppt2 d=21"),
    },
    {
        "id": "GY-QIT-03",
        "name": "4th Mutually Unbiased Basis in d = 6 (OQP 13 d=6)",
        "domain": "QIT",
        "status": "proved_impossible",
        "settled_date": "2026",
        "citation": "Proved N(6) = 3 (late 2026)",
        "patterns": ("4th mub in d=6", "mub d=6", "four mubs in dimension 6"),
    },
    {
        "id": "GY-QIT-04",
        "name": "3-Copy Werner State Distillability at alpha = -1/2",
        "domain": "QIT",
        "status": "proved",
        "settled_date": "2026",
        "citation": "MacCormack-Bao-Tomar (2026)",
        "patterns": ("3-copy werner", "three-copy werner"),
    },
    {
        "id": "GY-QIT-05",
        "name": "OQP 12 (Vacuum CHSH) & OQP 27 (CGLMP Fourier Optimality)",
        "domain": "QIT",
        "status": "settled",
        "settled_date": "2025-2026",
        "citation": "Settled 2025/2026",
        "patterns": ("oqp 12", "oqp 27", "vacuum chsh", "cglmp fourier"),
    },
    # Extremal Combinatorics (settled 2019-2026)
    {
        "id": "GY-EXT-01",
        "name": "Hadamard Matrix Conjecture for Order 668 (and all orders < 2000)",
        "domain": "EXT",
        "status": "constructed",
        "settled_date": "2026-08",
        "citation": "Alpoge-Voinov-Reynolds-Haertle (Aug 2026)",
        "patterns": ("hadamard 668", "hadamard-668", "order 668"),
    },
    {
        "id": "GY-EXT-02",
        "name": "Turan Density pi(K_4^{3-}) = 2/7",
        "domain": "EXT",
        "status": "proved",
        "settled_date": "2026",
        "citation": "Balogh-Lidicky-Pfender-Volec (late 2026, Lean 4)",
        "patterns": ("k_4^{3-}", "k4^{3-}", "k4(3-)"),
    },
    {
        "id": "GY-EXT-03",
        "name": "Sidorenko's Conjecture in General (35-vertex 66-edge counterexample)",
        "domain": "EXT",
        "status": "disproved",
        "settled_date": "2026",
        "citation": "Lean-verified 35-vertex 66-edge counterexample (late 2026)",
        "patterns": ("sidorenko in general", "sidorenko's conjecture in general"),
    },
    {
        "id": "GY-EXT-04",
        "name": "Hedetniemi's Conjecture (chi <= 4 proved; general disproved Shitov 2019)",
        "domain": "EXT",
        "status": "settled",
        "settled_date": "2019",
        "citation": "El-Zahar-Sauer / Shitov (2019)",
        "patterns": ("hedetniemi",),
    },
)


def is_in_graveyard(
    conjecture_id: str,
    title: str,
    aliases: tuple[str, ...] = (),
    graveyard: tuple[dict[str, Any], ...] = GRAVEYARD_DENYLIST,
) -> dict[str, Any] | None:
    """Return matching graveyard record if ``(conjecture_id, title, aliases)`` hits a settled item."""
    haystack = " | ".join([conjecture_id, title, *aliases]).lower()
    for entry in graveyard:
        if entry["id"].lower() == conjecture_id.strip().lower():
            return entry
        for pat in entry.get("patterns", ()):
            if pat.lower() in haystack:
                return entry
    return None


def assert_no_graveyard_leak(
    entries: list[dict[str, Any]],
    graveyard: tuple[dict[str, Any], ...] = GRAVEYARD_DENYLIST,
) -> None:
    """Raise ``ValueError`` if any open-hunt queue entry matches the Dec-2026 graveyard."""
    leaks: list[str] = []
    for item in entries:
        cid = str(item.get("conjecture_id") or "")
        title = str(item.get("title") or "")
        aliases = tuple(str(a) for a in item.get("aliases", ()))
        hit = is_in_graveyard(cid, title, aliases, graveyard=graveyard)
        if hit is not None:
            leaks.append(f"{cid} ({title!r}) matched graveyard {hit['id']} ({hit['name']!r})")
    if leaks:
        raise ValueError("Graveyard leak detected in open-hunt manifest: " + "; ".join(leaks))


# ---------------------------------------------------------------------------
# Tier-0 Calibration Benchmarks (10 verified-FALSE + 5 verified-TRUE tight decoys)
# ---------------------------------------------------------------------------
TIER0_CALIBRATION: tuple[dict[str, Any], ...] = (
    {
        "conjecture_id": "T0-1",
        "title": "AutoGraphiX lambda_1(G) + mu(G) >= sqrt(n-1) + 1 (connected n >= 3)",
        "domain": "SGT",
        "expected_status": "false",
        "known_witness_n": 19,
        "citation": "Wagner (2021) — N=19 sparse double-star tree",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 3,
        "lane": "concave_discrete_gpu",
        "cert_family": "rayleigh",
    },
    {
        "conjecture_id": "T0-2",
        "title": "Aouchiche-Hansen proximity + distance eigenvalue pi(G) + d_{floor(2D/3)} > 0",
        "domain": "SGT",
        "expected_status": "false",
        "known_witness_n": 203,
        "citation": "Wagner (2021) — N=203 double-tailed comet",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 4,
        "lane": "concave_discrete_gpu",
        "cert_family": "rayleigh",
    },
    {
        "conjecture_id": "T0-3",
        "title": "Tree independence polynomial log-concavity i_k^2 >= i_{k-1} i_{k+1}",
        "domain": "SGT",
        "expected_status": "false",
        "known_witness_n": 26,
        "citation": "Kadrawi-Levit (2023) N=26; PatternBoost Ramos-Sun (Oct 2025)",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 10,
        "lane": "concave_discrete_gpu",
        "cert_family": "comb_dual",
    },
    {
        "conjecture_id": "T0-4",
        "title": "PSD permanent Hadamard inequality per(A) prod(b_ii) >= per(A o B)",
        "domain": "MAT",
        "expected_status": "false",
        "known_witness_n": 7,
        "citation": "Drury (2016) — n=7 PSD pair",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 7,
        "lane": "continuous_gpu",
        "cert_family": "permanent",
    },
    {
        "conjecture_id": "T0-5",
        "title": "Drew-Johnson-Loewy cp-rank(M) <= floor(n^2/4) at n = 7",
        "domain": "MAT",
        "expected_status": "false",
        "known_witness_n": 7,
        "citation": "Bomze-Schachinger-Ullrich (2014) — n=7, cp-rank=14 > 12",
        "polarity_slack": "Existence-ZeroSlack",
        "n_min_open": 7,
        "lane": "continuous_gpu",
        "cert_family": "comb_dual",
    },
    {
        "conjecture_id": "T0-6",
        "title": "Borsuk partition bound chi(G_max(P)) <= 65 in d = 64",
        "domain": "GEO",
        "expected_status": "false",
        "known_witness_n": 352,
        "citation": "Jenrich-Brouwer (2014) N=352; Grinsztajn d=63 N=321",
        "polarity_slack": "Existence-ZeroSlack",
        "n_min_open": 64,
        "lane": "symmetry_quotient_gpu",
        "cert_family": "comb_dual",
    },
    {
        "conjecture_id": "T0-7",
        "title": "Peres Conjecture: PPT entangled state cannot violate Bell inequality (d = 3)",
        "domain": "QIT",
        "expected_status": "false",
        "known_witness_n": 9,
        "citation": "Vertesi-Brunner (2014) — 9x9 PPT state + Bell witness",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 9,
        "lane": "continuous_gpu",
        "cert_family": "cholesky_gershgorin",
    },
    {
        "conjecture_id": "T0-8",
        "title": "Burr-Rosta K_4 commonality t_mono(K_4, G) >= 1/32",
        "domain": "EXT",
        "expected_status": "false",
        "known_witness_n": 64,
        "citation": "Thomason (1989) — N=64 Cayley 2-coloring (< 1/33)",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 16,
        "lane": "symmetry_quotient_gpu",
        "cert_family": "comb_dual",
    },
    {
        "conjecture_id": "T0-9",
        "title": "Graph inertia inequality n^-(n^- + 1) >= 2 n^+ (May 2026 refutation)",
        "domain": "SGT",
        "expected_status": "false",
        "known_witness_n": 14,
        "citation": "Chen-Li (May 2026, arXiv:2605.07196) — N=14 vertex-deleted W5",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 14,
        "lane": "concave_discrete_gpu",
        "cert_family": "inertia",
    },
    {
        "conjecture_id": "T0-10",
        "title": "Line-graph inertia inequality n^-(L(G)) + 1 >= n^+(L(G)) (July 2026 refutation)",
        "domain": "SGT",
        "expected_status": "false",
        "known_witness_n": 14,
        "citation": "Francis-Uptain (July 2026, arXiv:2607.22874) — 14-vertex cactus",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 14,
        "lane": "concave_discrete_gpu",
        "cert_family": "inertia",
    },
)

TIER0_TIGHT_DECOYS: tuple[dict[str, Any], ...] = (
    {
        "conjecture_id": "D0-1",
        "title": "Mantel spectral bound lambda_1(G)^2 <= m for triangle-free graphs",
        "domain": "SGT",
        "expected_status": "true_tight",
        "known_tight_families": ["complete_bipartite"],
        "polarity_slack": "Universal-Strict",
        "n_min_open": 3,
    },
    {
        "conjecture_id": "D0-2",
        "title": "Bollobas-Nikiforov lambda_1^2 + lambda_2^2 <= 2(1 - 1/omega)m (proved 2026)",
        "domain": "SGT",
        "expected_status": "true_tight",
        "known_tight_families": ["turan", "complete"],
        "polarity_slack": "Universal-Strict",
        "n_min_open": 3,
    },
    {
        "conjecture_id": "D0-3",
        "title": "Marcus-Minc permanent bound per(A) >= det(A) for PSD A",
        "domain": "MAT",
        "expected_status": "true_tight",
        "known_tight_families": ["diagonal", "identity"],
        "polarity_slack": "Universal-Strict",
        "n_min_open": 2,
    },
    {
        "conjecture_id": "D0-4",
        "title": "Welch coherence lower bound for N > d unit lines in R^d",
        "domain": "GEO",
        "expected_status": "true_tight",
        "known_tight_families": ["simplex", "equiangular"],
        "polarity_slack": "Universal-Strict",
        "n_min_open": 4,
    },
    {
        "conjecture_id": "D0-5",
        "title": "Unital qubit p=2 purity multiplicativity (King 2002)",
        "domain": "QIT",
        "expected_status": "true_tight",
        "known_tight_families": ["unital_qubit_channels"],
        "polarity_slack": "Universal-Strict",
        "n_min_open": 2,
    },
)


# ---------------------------------------------------------------------------
# Curated Verified-Open Core 30 (Slots 1-12 = Vanguard; 13-20 = Core Tier-1; 21-30 = Reserves)
# Includes both #13 red-team implementation guards:
#   - SGT-02R restricted explicitly to NON-REGULAR triangle-free graphs
#   - EXT-02 recursive parts require binary external edges W_{rj} in {0,1} (or R = empty)
# ---------------------------------------------------------------------------
CORE_OPEN_30: tuple[dict[str, Any], ...] = (
    # --- VANGUARD 12 (Slots 1-12; SGT-01R & SGT-03R retired Dec 2026 -> GY-SGT-22/23; SGT-05R & GEO-02 promoted) ---
    {
        "conjecture_id": "SGT-02R",
        "title": "Brandt Triangle-Free Eigenvalue-Sum Conjecture (Non-Regular Regime)",
        "domain": "SGT",
        "vanguard": True,
        "citation": "Brandt (1998); Csikvari (2022); Liu-Ning #18; restricted to non-regular per Balogh-Clemen-Lidicky-Norin-Volec q_n/n <= 15/94",
        "exact_hypotheses_math": "Non-regular triangle-free simple graph G on n vertices; f(G) = (4/25)n - (lambda_1(G) + lambda_n(G)) >= 0",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 20,
        "n_range": [20, 250],
        "lane": "concave_discrete_gpu",
        "cert_family": "cholesky_gershgorin",
        "known_tight_families": ["c5_blowup", "complete_bipartite"],
        "red_team_guard": "Restrict strictly to NON-REGULAR triangle-free graphs (regular case settled by q_n/n <= 15/94 < 0.16).",
    },
    {
        "conjecture_id": "SGT-04R",
        "title": "Bilu-Linial Signing Conjecture Restricted to Non-Bipartite Ramanujan Graphs",
        "domain": "SGT",
        "vanguard": True,
        "citation": "Bilu-Linial (2006); explicitly left open by Z. Xu (Sept 2026, arXiv:2609.15591v4)",
        "exact_hypotheses_math": "d-regular non-bipartite Ramanujan graph G (max(lambda_2, |lambda_n|) <= 2*sqrt(d-1)); exists signing sigma in {+-1}^E with rho(A_sigma) <= 2*sqrt(d-1)",
        "polarity_slack": "Existence-ZeroSlack",
        "n_min_open": 14,
        "n_range": [14, 30],
        "lane": "symmetry_quotient_gpu",
        "cert_family": "rayleigh",
        "known_tight_families": ["bipartite_ramanujan"],
    },
    {
        "conjecture_id": "SGT-05R",
        "title": "Tree Independence Polynomial Unimodality Conjecture (AEMS, N >= 30)",
        "domain": "SGT",
        "vanguard": True,
        "citation": "Alavi-Erdos-Malde-Schwenk (1987); unimodality verified open Dec 2026 (log-concavity disproved at N=26)",
        "exact_hypotheses_math": "Finite tree T of order N >= 30; independence polynomial I(T; x) = sum i_k x^k has a strict internal valley i_k < min(i_j, i_l) for j < k < l",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 30,
        "n_range": [30, 128],
        "lane": "concave_discrete_gpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["stars", "paths", "kadrawi_levit_brooms"],
    },
    {
        "conjecture_id": "QIT-01R",
        "title": "Low-Dim Maximum Output p=2 Purity Multiplicativity (Qutrit d=3)",
        "domain": "QIT",
        "vanguard": True,
        "citation": "QIQCOP Zoo; King (2002) unital d=2 & King-Koldan (2006, quant-ph/0512185v2) all d=2 proved; d=3 qutrits open",
        "exact_hypotheses_math": "CPTP channels Phi, Psi on C^3; f = nu_2(Phi)*nu_2(Psi) - Tr((Phi x Psi)(|psi><psi|)^2) >= 0 (Clarabel PPT dual SDP upper bound)",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 3,
        "n_range": [3, 3],
        "lane": "continuous_gpu",
        "cert_family": "cholesky_gershgorin",
        "known_tight_families": ["unital_qubit_channels"],
    },
    {
        "conjecture_id": "QIT-02",
        "title": "Minimal-Dimension PPT^2 Conjecture (4 <= d <= 20)",
        "domain": "QIT",
        "vanguard": True,
        "citation": "Christandl-Muller-Hermes-Wolf (2019) d=3; OpenAI (Oct 2026) d=21; d in [4, 20] OPEN",
        "exact_hypotheses_math": "Pair of CPTP PPT channels on C^d (4 <= d <= 20); composition Phi_2 o Phi_1 entanglement-breaking (refuted via CCNR ||R(J_12)/d||_1 > 1)",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 4,
        "n_range": [4, 20],
        "lane": "continuous_gpu",
        "cert_family": "realignment",
        "known_tight_families": ["entanglement_breaking_channels"],
    },
    {
        "conjecture_id": "QIT-03",
        "title": "4-Copy & 5-Copy Werner State Distillability Gap (OQP #2)",
        "domain": "QIT",
        "vanguard": True,
        "citation": "OQP #2; Tomar (2026) closed 4-copy to alpha >= -79/160 and 5-copy to alpha >= -9/20",
        "exact_hypotheses_math": "d=3 Werner state rho_W(3, alpha) with k=4, alpha in (-1/2, -79/160) or k=5, alpha in (-1/2, -9/20); <psi|(rho_W^{tensor k})^Gamma|psi> >= 0 over Schmidt-rank-2 |psi>",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 81,
        "n_range": [81, 243],
        "lane": "continuous_gpu",
        "cert_family": "ky_fan",
        "known_tight_families": ["product_states"],
    },
    {
        "conjecture_id": "QIT-04",
        "title": "Finite-Dim Real & Complex Grothendieck Constant Lower-Bound Records (K_G(3), K_G^C)",
        "domain": "QIT",
        "vanguard": True,
        "citation": "Odin (2026) K_G^C > 1.355846318; K_G(3) > 1.4367",
        "exact_hypotheses_math": "Integer game matrix M and unit vectors u_i, v_j in S^2 (or C^m) beating certified ratio c_rec",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 20,
        "n_range": [20, 100],
        "lane": "symmetry_quotient_gpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["sign_matrices"],
    },
    {
        "conjecture_id": "MAT-01",
        "title": "Lieb Permanental Dominance Conjecture (Non-Abelian Subgroups n >= 8)",
        "domain": "MAT",
        "vanguard": True,
        "citation": "Lieb (1966); subgroup dominance Lean-4 proved n <= 7 across all 11,300 subgroups of S_7 (2026), open n >= 8",
        "exact_hypotheses_math": "Hermitian PSD A of order n >= 8, subgroup H <= S_n (AGL(1,8), PSL(2,7), ...), irrep chi; f(A) = per(A) - chi(1)^(-1) d_chi^H(A) >= 0",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 8,
        "n_range": [8, 16],
        "lane": "continuous_gpu",
        "cert_family": "permanent",
        "known_tight_families": ["diagonal", "rank1"],
    },
    {
        "conjecture_id": "MAT-02",
        "title": "Marcus-de Oliveira Determinantal Conjecture (n = 4..10)",
        "domain": "MAT",
        "vanguard": True,
        "citation": "Marcus (1973), de Oliveira (1982); open for non-Hermitian normal pairs n >= 4",
        "exact_hypotheses_math": "Normal A = U D_alpha U^*, B = D_beta in C^{n x n} (n >= 4); det(A+B) in conv{prod_i (alpha_i + beta_{sigma(i)}) : sigma in S_n}",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 4,
        "n_range": [4, 10],
        "lane": "continuous_gpu",
        "cert_family": "hyperplane",
        "known_tight_families": ["hermitian_spectra", "collinear_spectra"],
    },
    {
        "conjecture_id": "EXT-01",
        "title": "Turan Tetrahedron Conjecture pi(K_4^(3)) = 5/9 (Weighted Iterated Palette)",
        "domain": "EXT",
        "vanguard": True,
        "citation": "Turan (1941); flag-algebra upper bound ~0.5616",
        "exact_hypotheses_math": "K_4^(3)-free weighted k-part palette (p in Delta_k, E_3, E_{2,1}, R) satisfying 4 exact combinatorial axioms; f = 5/9 - d_iter >= 0",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 6,
        "n_range": [6, 60],
        "lane": "concave_discrete_gpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["turan_3partite", "kostochka_family"],
    },
    {
        "conjecture_id": "EXT-02",
        "title": "Inducibility of P_4 (Weighted Iterated Step-Graphon vs 1173/5824)",
        "domain": "EXT",
        "vanguard": True,
        "citation": "Even-Zohar-Linial (2015) lower bound 1173/5824 ~ 0.201408; Hirst/Vaughan upper ~0.2045",
        "exact_hypotheses_math": "Weighted step-graphon (k, p in Delta_k, symmetric W in [0,1]^{k x k}, recursive set R) with binary external edges W_{rj} in {0,1} for all r in R (or R = empty); f = 1173/5824 - d_ind(P_4) >= 0",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 10,
        "n_range": [10, 40],
        "lane": "continuous_gpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["c5_iterated"],
        "red_team_guard": "Dividing by 1 - sum_{r in R} p_r^4 is exact iff every r in R has binary external links W_{rj} in {0,1} (for continuous W, enforce R = empty).",
    },
    # --- REMAINING CORE TIER-1 (Slots 13-20) ---
    {
        "conjecture_id": "MAT-03",
        "title": "Marcus Permanent-of-Permanents Block Conjecture",
        "domain": "MAT",
        "vanguard": False,
        "citation": "Marcus (1965); open for dense complex PSD block matrices (n, p >= 3)",
        "exact_hypotheses_math": "Hermitian PSD A = (A_{ij}) with p x p blocks (n, p >= 3); f(A) = per(A) - per((per(A_{ij}))) >= 0",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 9,
        "n_range": [9, 16],
        "lane": "continuous_gpu",
        "cert_family": "permanent",
        "known_tight_families": ["diagonal", "rank1", "block_tridiagonal"],
    },
    {
        "conjecture_id": "MAT-04",
        "title": "Drew-Johnson-Loewy Borderline CP-Rank Conjecture at n = 6 (p_6 <= 9)",
        "domain": "MAT",
        "vanguard": False,
        "citation": "Drew-Johnson-Loewy (1994); current bracket 9 <= p_6 <= 15",
        "exact_hypotheses_math": "6x6 completely positive M = V V^T (V >= 0) with cp-rank(M) >= 10",
        "polarity_slack": "Existence-ZeroSlack",
        "n_min_open": 6,
        "n_range": [6, 6],
        "lane": "exact_cpsat_sms_cpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["cp_rank_le_9"],
    },
    {
        "conjecture_id": "GEO-01",
        "title": "Borsuk Conjecture Below Record (d <= 62, target d = 56..62)",
        "domain": "GEO",
        "vanguard": False,
        "citation": "Grinsztajn lowered record to d = 63 (N = 321); d <= 62 OPEN",
        "exact_hypotheses_math": "Finite point set P in S^{d-1} (d <= 62) with chi(G_max(P)) >= d + 2",
        "polarity_slack": "Existence-ZeroSlack",
        "n_min_open": 56,
        "n_range": [56, 62],
        "lane": "symmetry_quotient_gpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["simplex", "cross_polytope"],
    },
    {
        "conjecture_id": "GEO-02",
        "title": "Kissing Number Lower-Bound Record Hunt (d in {5, 6, 9, 10, 11, 12, 13})",
        "domain": "GEO",
        "vanguard": True,
        "citation": "Cohn MIT table (Dec 2026); Ganzhinov (arXiv:2207.08266, d=10: 510); Bianchi et al. (arXiv:2606.10402, d=11: 604); Takhanov-Assylbekov-Yun (2026, d=12: 841); d=13: 1154",
        "exact_hypotheses_math": "M = tau_best(d) + 1 unit vectors on S^{d-1} with max_{i<j} <x_i, x_j> <= 1/2",
        "polarity_slack": "Existence-ZeroSlack",
        "n_min_open": 41,
        "n_range": [41, 1200],
        "lane": "continuous_gpu",
        "cert_family": "geom_int",
        "known_tight_families": ["root_system_D5", "root_system_E6", "leech_sloane_d9_306"],
    },
    {
        "conjecture_id": "GEO-03",
        "title": "Kalai 3^d Conjecture for Centrally Symmetric 5-Polytopes",
        "domain": "GEO",
        "vanguard": False,
        "citation": "Kalai (1989); proved d <= 4; open for non-unconditional d = 5",
        "exact_hypotheses_math": "Centrally symmetric 5-polytope P in R^5; f_total(P) - 243 >= 0",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 12,
        "n_range": [12, 36],
        "lane": "exact_cpsat_sms_cpu",
        "cert_family": "geom_int",
        "known_tight_families": ["hanner"],
    },
    {
        "conjecture_id": "GEO-04",
        "title": "Hadwiger Illumination Conjecture in d = 4 (I(K) <= 16) & Spherical 2-Distance Sets",
        "domain": "GEO",
        "vanguard": False,
        "citation": "Minimal open dimension after Nov 2026 d = 3 proof",
        "exact_hypotheses_math": "Convex 4-polytope K in R^4 with illumination number I(K) >= 17",
        "polarity_slack": "Existence-ZeroSlack",
        "n_min_open": 16,
        "n_range": [16, 80],
        "lane": "exact_cpsat_sms_cpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["cube_4d", "cross_4d"],
    },
    {
        "conjecture_id": "EXT-03",
        "title": "Tuza Triangle-Hitting Conjecture (tau(G) <= 2 nu(G), Delta >= 11)",
        "domain": "EXT",
        "vanguard": False,
        "citation": "Tuza (1981); Delta <= 10 proved Oct 2026; upper bound 165/59 (Sept 2026)",
        "exact_hypotheses_math": "Simple graph G with Delta(G) >= 11; f(G) = 2 nu(G) - tau(G) >= 0",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 20,
        "n_range": [20, 150],
        "lane": "exact_cpsat_sms_cpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["complete_K4", "complete_K5"],
    },
    {
        "conjecture_id": "EXT-04",
        "title": "Caccetta-Haggkvist Directed Girth Conjecture (delta^+ >= ceil(N/3))",
        "domain": "EXT",
        "vanguard": False,
        "citation": "Caccetta-Haggkvist (1978); verified for delta^+ >= 0.3465 N",
        "exact_hypotheses_math": "Simple oriented/directed graph D on N vertices with delta^+(D) >= ceil(N/3); Tr(A^3) >= 1",
        "polarity_slack": "Existence-ZeroSlack",
        "n_min_open": 15,
        "n_range": [15, 200],
        "lane": "concave_discrete_gpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["circulant_digraph"],
    },
    # --- DIRECT VERIFIED-OPEN RESERVES (Slots 21-30) ---
    {
        "conjecture_id": "EXT-05",
        "title": "Frankl Union-Closed Sets Conjecture (max_i freq(i) >= 1/2)",
        "domain": "EXT",
        "vanguard": False,
        "citation": "Frankl (1979); Gilmer-improved lower bound ~0.38234",
        "exact_hypotheses_math": "Finite union-closed family F != {empty}; max_x |{S in F : x in S}| / |F| >= 1/2",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 13,
        "n_range": [13, 64],
        "lane": "exact_cpsat_sms_cpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["power_set"],
    },
    {
        "conjecture_id": "EXT-06",
        "title": "Reed Chromatic Conjecture chi(G) <= ceil((Delta + omega + 1)/2)",
        "domain": "EXT",
        "vanguard": False,
        "citation": "Reed (1998)",
        "exact_hypotheses_math": "Simple graph G; ceil((Delta(G) + omega(G) + 1)/2) - chi(G) >= 0",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 15,
        "n_range": [15, 120],
        "lane": "exact_cpsat_sms_cpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["odd_cycle", "complete"],
    },
    {
        "conjecture_id": "EXT-07",
        "title": "Erdos-Gyarfas Power-of-Two Cycle Conjecture (min-deg >= 3)",
        "domain": "EXT",
        "vanguard": False,
        "citation": "Erdos-Gyarfas (1995); open N >= 41 general / N >= 49 cubic",
        "exact_hypotheses_math": "Graph G with delta(G) >= 3 contains a cycle of length 2^k (k >= 2)",
        "polarity_slack": "Existence-ZeroSlack",
        "n_min_open": 41,
        "n_range": [41, 120],
        "lane": "exact_cpsat_sms_cpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["cubic_cages"],
    },
    {
        "conjecture_id": "EXT-08",
        "title": "Skew-Hadamard Matrix Existence at Order 276 (v = 69, Goethals-Seidel Lift)",
        "domain": "EXT",
        "vanguard": False,
        "citation": "Smallest open skew-Hadamard order",
        "exact_hypotheses_math": "4 circulant +-1 sequences of length 69 satisfying Goethals-Seidel skew-Hadamard autocorrelation",
        "polarity_slack": "Existence-ZeroSlack",
        "n_min_open": 69,
        "n_range": [69, 69],
        "lane": "symmetry_quotient_gpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["paley_skew"],
    },
    {
        "conjecture_id": "EXT-09",
        "title": "Weighing Matrix W(35, 25) Existence",
        "domain": "EXT",
        "vanguard": False,
        "citation": "Smallest open sporadic weighing matrix",
        "exact_hypotheses_math": "35x35 {-1,0,1} matrix W satisfying W W^T = 25 I_35",
        "polarity_slack": "Existence-ZeroSlack",
        "n_min_open": 35,
        "n_range": [35, 35],
        "lane": "symmetry_quotient_gpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["circulant_weighing"],
    },
    {
        "conjecture_id": "EXT-10",
        "title": "Ramsey R(5, 5) Lower-Bound Coloring at N = 43 (43 <= R(5,5) <= 46)",
        "domain": "EXT",
        "vanguard": False,
        "citation": "Angeltveit-McKay / Exoo; open N = 43..45",
        "exact_hypotheses_math": "Simple graph G on 43 vertices with omega(G) <= 4 and alpha(G) <= 4",
        "polarity_slack": "Existence-ZeroSlack",
        "n_min_open": 43,
        "n_range": [43, 45],
        "lane": "concave_discrete_gpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["paley_41"],
    },
    {
        "conjecture_id": "EXT-11",
        "title": "Ramsey Multiplicity c(K_4) Upper-Bound Record Refinement",
        "domain": "EXT",
        "vanguard": False,
        "citation": "Thomason / Even-Zohar-Linial / Moss-Noel bounds",
        "exact_hypotheses_math": "Symmetric step-graphon / Cayley 2-coloring beating best known monochromatic K_4 density",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 32,
        "n_range": [32, 256],
        "lane": "symmetry_quotient_gpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["thomason_64"],
    },
    {
        "conjecture_id": "EXT-12",
        "title": "Specific Bipartite Sidorenko Status for K_{5,5} \\ C_{10}",
        "domain": "EXT",
        "vanguard": False,
        "citation": "Specific open Mobius-ladder bipartite case independent of 35-vtx general disproof",
        "exact_hypotheses_math": "Graph/step-graphon G with homomorphism density t(K_{5,5}\\C_{10}, G) < t(K_2, G)^15",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 16,
        "n_range": [16, 128],
        "lane": "continuous_gpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["random_regular_constant"],
    },
    {
        "conjecture_id": "GEO-05",
        "title": "Spherical Riesz s-Energy Universal-Optimality Stress Tests (Non-Sharp Pairs)",
        "domain": "GEO",
        "vanguard": False,
        "citation": "Cohn-Kumar (2007) universal optimality frontier for non-sharp (d, N)",
        "exact_hypotheses_math": "N points on S^{d-1} beating known symmetric configuration across s in {1, 2, 4}",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 12,
        "n_range": [12, 128],
        "lane": "continuous_gpu",
        "cert_family": "geom_int",
        "known_tight_families": ["simplex", "cross_polytope", "root_system_E8"],
    },
    {
        "conjecture_id": "EXT-13",
        "title": "Binary Sidon Sets in F_2^t (t = 11..15) Lower-Bound Record",
        "domain": "EXT",
        "vanguard": False,
        "citation": "Redinbo / Czerwinski-Pott F_2^t Sidon bounds",
        "exact_hypotheses_math": "Subset S of F_2^t with distinct pairwise XOR sums beating current record size",
        "polarity_slack": "Existence-ZeroSlack",
        "n_min_open": 11,
        "n_range": [11, 15],
        "lane": "exact_cpsat_sms_cpu",
        "cert_family": "comb_dual",
        "known_tight_families": ["bch_sidon"],
    },
    {
        "conjecture_id": "GEO-06",
        "title": "General Spherical Code Lower-Bound Records K(d, alpha) (d = 9..16)",
        "domain": "GEO",
        "vanguard": False,
        "citation": "Cohn spherical code tables (2024); PackingStar (arXiv:2511.13391v5, Sept 2026)",
        "exact_hypotheses_math": "N > K_best(d, alpha) unit vectors on S^{d-1} with max_{i<j} <x_i, x_j> <= alpha (rational/algebraic cosine sets)",
        "polarity_slack": "Existence-ZeroSlack",
        "n_min_open": 9,
        "n_range": [9, 1200],
        "lane": "symmetry_quotient_gpu",
        "cert_family": "geom_int",
        "known_tight_families": ["simplex", "cross_polytope", "leech_sections"],
    },
)


# ---------------------------------------------------------------------------
# Local DeepMind formal-conjectures & External formalizes_ledger Scanners
# ---------------------------------------------------------------------------
_CAT_ROW_RE = re.compile(r"^\|\s*`(?P<cat>[^`]+)`\s*\|\s*(?P<files>\d+)\s*\|\s*(?P<syms>\d+)\s*\|")
_WOW_OPEN_RE = re.compile(
    r"^\d+\.\s+\*\*Conjecture\s+(?P<num>\d+)\s+\((?P<status>open|resolved)\)\.\*\*\s*(?P<body>.+)$"
)
_ENTRY_LINE_RE = re.compile(
    r"^-\s+`(?P<name>[^`]+)`\s+\(`(?P<decl>[^`]+)`\)(?:\s+\((?P<refs>[^)]+)\))?\s+—\s+(?P<summary>.+)$"
)


def scan_gdm_formal_conjectures(
    docs_dir: Path = DEFAULT_GDM_DOCS_DIR,
) -> dict[str, Any]:
    """Scan optional local mirror of DeepMind ``formal-conjectures`` markdown docs."""
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        return {
            "available": False,
            "docs_dir": _portable_path_label(docs_dir),
            "markdown_files": 0,
            "declared_lean_files_total": 0,
            "categories": {},
            "extracted_open_candidates": [],
        }

    md_files = sorted(docs_dir.glob("*.md"))
    categories: dict[str, dict[str, int]] = {}
    extracted: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()

        if md_path.name == "gdm-formal-conjectures-overview.md":
            for ln in lines:
                m = _CAT_ROW_RE.match(ln.strip())
                if m:
                    categories[m.group("cat")] = {
                        "lean_files": int(m.group("files")),
                        "cold_symbols": int(m.group("syms")),
                    }

        if md_path.name == "gdm-formal-conjectures-writtenonthewallii.md":
            idx = 0
            while idx < len(lines):
                m = _WOW_OPEN_RE.match(lines[idx].strip())
                if m and m.group("status").lower() == "open":
                    num = m.group("num")
                    body_parts = [m.group("body").strip()]
                    idx += 1
                    while idx < len(lines) and lines[idx].startswith("   "):
                        body_parts.append(lines[idx].strip())
                        idx += 1
                    cid = f"GDM-WOWII-{num}"
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        extracted.append(
                            {
                                "conjecture_id": cid,
                                "title": f"Written on the Wall II Open Conjecture #{num}",
                                "domain": "SGT",
                                "vanguard": False,
                                "citation": f"DeLaVina WOWII #{num} (gdm:formal-conjectures:writtenonthewallii)",
                                "exact_hypotheses_math": " ".join(body_parts),
                                "polarity_slack": "Universal-Strict",
                                "n_min_open": 10,
                                "n_range": [10, 120],
                                "lane": "concave_discrete_gpu",
                                "cert_family": "comb_dual",
                                "known_tight_families": ["path", "star", "complete"],
                                "source_file": md_path.name,
                            }
                        )
                    continue
                idx += 1

        # Extract sample entries from OpenQuantumProblems, OptimizationConstants, Arxiv, Paper, ErdosProblems
        if md_path.name in {
            "gdm-formal-conjectures-openquantumproblems.md",
            "gdm-formal-conjectures-optimizationconstants.md",
            "gdm-formal-conjectures-arxiv.md",
            "gdm-formal-conjectures-paper.md",
            "gdm-formal-conjectures-erdosproblems.md",
            "gdm-formal-conjectures-greensopenproblems.md",
        }:
            cat_tag = md_path.stem.replace("gdm-formal-conjectures-", "").upper()
            domain_guess = (
                "QIT"
                if "QUANTUM" in cat_tag
                else ("GEO" if "OPTIMIZATION" in cat_tag else "EXT")
            )
            for ln in lines:
                m = _ENTRY_LINE_RE.match(ln.strip())
                if not m:
                    continue
                raw_name = m.group("name").strip()
                decl = m.group("decl").strip()
                refs = (m.group("refs") or "").strip()
                summary = m.group("summary").strip().lstrip("#").strip()
                if "solved" in summary.lower() or "proved" in summary.lower():
                    continue
                safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_name)[:28]
                cid = f"GDM-{cat_tag[:6]}-{safe_name}"
                if cid in seen_ids:
                    continue
                if is_in_graveyard(cid, summary, (raw_name, decl, refs)) is not None:
                    continue
                seen_ids.add(cid)
                extracted.append(
                    {
                        "conjecture_id": cid,
                        "title": f"{cat_tag}: {raw_name} — {summary[:90]}",
                        "domain": domain_guess,
                        "vanguard": False,
                        "citation": f"google-deepmind/formal-conjectures ({md_path.name}; {refs or decl})",
                        "exact_hypotheses_math": summary,
                        "polarity_slack": "Universal-Strict",
                        "n_min_open": 12,
                        "n_range": [12, 128],
                        "lane": "continuous_gpu" if domain_guess in {"QIT", "GEO"} else "exact_cpsat_sms_cpu",
                        "cert_family": "comb_dual",
                        "known_tight_families": [],
                        "source_file": md_path.name,
                        "formal_decl": decl,
                    }
                )

    total_lean = sum(v["lean_files"] for v in categories.values())
    return {
        "available": True,
        "docs_dir": _portable_path_label(docs_dir),
        "markdown_files": len(md_files),
        "declared_lean_files_total": total_lean,
        "categories": categories,
        "extracted_open_candidates": extracted,
    }


def scan_formalizes_ledger(
    ledger_path: Path = DEFAULT_FORMALIZES_LEDGER,
) -> dict[str, Any]:
    """Read-only fast-skip scan of an optional ``formalizes_ledger.sqlite``."""
    ledger_path = Path(ledger_path)
    if not ledger_path.is_file():
        return {
            "available": False,
            "ledger_path": _portable_path_label(ledger_path),
            "entry_count": 0,
            "canonical_ids": [],
        }

    with _open_readonly_sqlite_copy(ledger_path) as con:
        entry_count = int(con.execute("SELECT COUNT(*) FROM formalizes_entries").fetchone()[0])
        layer_rows = con.execute(
            "SELECT source_layer, COUNT(*) FROM formalizes_entries GROUP BY source_layer"
        ).fetchall()
        canon_rows = con.execute(
            "SELECT DISTINCT canonical_id FROM formalizes_entries ORDER BY canonical_id"
        ).fetchall()
        built_row = con.execute("SELECT value FROM meta WHERE key = 'built_at'").fetchone()

    return {
        "available": True,
        "ledger_path": _portable_path_label(ledger_path),
        "built_at": str(built_row[0]) if built_row else "",
        "entry_count": entry_count,
        "by_layer": {str(k): int(v) for k, v in layer_rows},
        "canonical_ids_count": len(canon_rows),
        "canonical_ids": [str(r[0]) for r in canon_rows],
    }


def probe_online_freshness(*, timeout_sec: float = 5.0) -> dict[str, Any]:
    """Optional non-fatal live GitHub API check for ``google-deepmind/formal-conjectures``."""
    url = "https://api.github.com/repos/google-deepmind/formal-conjectures/commits?per_page=1"
    try:
        with httpx.Client(timeout=timeout_sec) as client:
            resp = client.get(url, headers={"Accept": "application/vnd.github+json"})
            if resp.status_code == 200:
                data = resp.json()
                head = data[0] if isinstance(data, list) and data else {}
                return {
                    "checked": True,
                    "ok": True,
                    "repo": "google-deepmind/formal-conjectures",
                    "latest_sha": str(head.get("sha") or "")[:12],
                    "latest_date": str(((head.get("commit") or {}).get("committer") or {}).get("date") or ""),
                }
            return {"checked": True, "ok": False, "error": f"HTTP {resp.status_code}"}
    except (httpx.HTTPError, ValueError) as exc:
        return {"checked": True, "ok": False, "error": str(exc)}


# Curated fallback slots (used only if local GDM docs are absent on a fresh checkout)
_FALLBACK_OPEN_20: tuple[dict[str, Any], ...] = tuple(
    {
        "conjecture_id": f"OPEN-FALLBACK-{i:02d}",
        "title": f"Reserve Open Spectral/Extremal Target #{i:02d}",
        "domain": ("SGT", "MAT", "GEO", "QIT", "EXT")[i % 5],
        "vanguard": False,
        "citation": "CounterexampleEngine reserve slot (populate from external math-canon corpus)",
        "exact_hypotheses_math": "Pending formalization bind",
        "polarity_slack": "Universal-Strict",
        "n_min_open": 16,
        "n_range": [16, 128],
        "lane": "concave_discrete_gpu",
        "cert_family": "comb_dual",
        "known_tight_families": [],
    }
    for i in range(1, 21)
)


@contextlib.contextmanager
def _open_readonly_sqlite_copy(db_path: Path) -> Generator[sqlite3.Connection]:
    """Copy a SQLite DB plus optional WAL/SHM sidecars to a temp dir before `?mode=ro`.

    Guarantees zero source DB/SHM writes and immunity to concurrent WAL writer locks.
    """
    src = Path(db_path).resolve()
    with tempfile.TemporaryDirectory(prefix="ce_ro_sqlite_") as td:
        td_path = Path(td)
        dst = td_path / src.name
        shutil.copy2(src, dst)
        for suffix in ("-wal", "-shm"):
            sidecar = src.with_name(f"{src.name}{suffix}")
            if sidecar.is_file():
                with contextlib.suppress(OSError):
                    shutil.copy2(sidecar, td_path / sidecar.name)
        encoded = _url_quote(dst.as_posix(), safe="/:")
        con = sqlite3.connect(f"file:{encoded}?mode=ro", uri=True)
        try:
            yield con
        finally:
            con.close()


def _open_ro_sqlite(db_path: Path) -> sqlite3.Connection:
    encoded = _url_quote(Path(db_path).resolve().as_posix(), safe="/:")
    return sqlite3.connect(f"file:{encoded}?mode=ro", uri=True)


def _normalize_pattern(raw: str) -> str:
    return re.sub(r"\s+", " ", str(raw or "").strip().lower())


def _is_safe_phrase_pattern(pat: str) -> bool:
    """Require specific multi-word settled phrases (>=16 chars, >=3 tokens) to prevent false leaks."""
    clean = _normalize_pattern(pat)
    if len(clean) < 16:
        return False
    tokens = [t for t in re.split(r"[^a-z0-9]+", clean) if t]
    if len(tokens) < 3:
        return False
    return not bool(_PARTIAL_QUALIFIER_RE.search(clean))


def _dedupe_patterns(patterns: list[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in patterns:
        clean = _normalize_pattern(raw)
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return tuple(out)


def scan_corpus_resolutions(
    *,
    resolutions_toml: Path = DEFAULT_MATH_RESOLUTIONS_TOML,
    palomar_db: Path = DEFAULT_PALOMAR_DB,
    tex_claims_jsonl: Path = DEFAULT_TEX_CLAIMS_JSONL,
) -> dict[str, Any]:
    """Read-only dynamic scan of conjecture resolutions from TOML, Palomar SQLite, and TeX JSONL.

    Gracefully handles missing or empty optional files and enforces strict pattern specificity
    so partial/conditional titles never falsely collide with verified-open ``CORE_OPEN_30`` targets.
    """
    resolutions_toml = Path(resolutions_toml)
    palomar_db = Path(palomar_db)
    tex_claims_jsonl = Path(tex_claims_jsonl)

    dynamic_entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    source_stats: dict[str, dict[str, Any]] = {}

    # 1. Declarative config/math_resolutions.toml
    toml_count = 0
    if resolutions_toml.is_file():
        try:
            raw_toml = tomllib.loads(resolutions_toml.read_text(encoding="utf-8"))
            for idx, rec in enumerate(raw_toml.get("resolutions") or (), start=1):
                if not isinstance(rec, dict):
                    continue
                target_cid = str(rec.get("target_canonical_id") or "").strip()
                superseded_by = str(rec.get("superseded_by") or "").strip()
                superseding_cid = str(rec.get("superseding_canonical_id") or "").strip()
                scope = str(rec.get("scope") or "full").strip().lower()
                verified_date = str(rec.get("verified_date") or "").strip()
                notes = str(rec.get("notes") or "").strip()
                if not target_cid:
                    continue

                patterns: list[str] = []
                # Partial millennium entry must stay explicitly scoped to RH/GRH only
                if scope == "partial" and "millennium" in target_cid.lower():
                    patterns.extend(
                        [
                            "riemann hypothesis",
                            "generalized riemann hypothesis",
                            "lsernau/grh-lean",
                        ]
                    )
                else:
                    patterns.append(target_cid)
                    if target_cid.lower().startswith("arxiv:"):
                        patterns.append(target_cid.split(":", 1)[1])
                    if superseding_cid:
                        patterns.append(superseding_cid)
                    if _is_safe_phrase_pattern(superseded_by):
                        patterns.append(superseded_by)

                entry_id = f"CORPUS-TOML-{idx:03d}"
                if entry_id not in seen_ids and patterns:
                    seen_ids.add(entry_id)
                    toml_count += 1
                    dynamic_entries.append(
                        {
                            "id": entry_id,
                            "name": f"{target_cid} ({superseded_by or scope})",
                            "domain": "CORPUS",
                            "status": "settled_partial" if scope == "partial" else "settled",
                            "settled_date": verified_date or VERIFIED_OPEN_DATE,
                            "citation": superseded_by or superseding_cid or target_cid,
                            "source": "corpus_math_resolutions_toml",
                            "notes": notes,
                            "patterns": _dedupe_patterns(patterns),
                        }
                    )
        except (OSError, ValueError):
            pass
    source_stats["math_resolutions_toml"] = {
        "available": resolutions_toml.is_file(),
        "path": _portable_path_label(resolutions_toml),
        "entries_loaded": toml_count,
    }

    # 2. Read-only out/palomar_registry.sqlite (?mode=ro)
    palomar_count = 0
    palomar_total_rows = 0
    if palomar_db.is_file():
        try:
            with _open_readonly_sqlite_copy(palomar_db) as con:
                palomar_total_rows = int(
                    con.execute("SELECT COUNT(*) FROM palomar_results").fetchone()[0]
                )
                rows = con.execute(
                    "SELECT palomar_id, title, repository, trust_level, review_outcome, "
                    "published_at, hydrated "
                    "FROM palomar_results "
                    "WHERE LOWER(COALESCE(trust_level, '')) IN ('high', 'qualified') "
                    "AND LOWER(COALESCE(review_outcome, '')) != 'rejected' "
                    "ORDER BY palomar_id"
                ).fetchall()
            for (
                palomar_id,
                title,
                repository,
                trust_level,
                _outcome,
                published_at,
                hydrated,
            ) in rows:
                pid = str(palomar_id or "").strip()
                ttl = str(title or "").strip()
                repo = str(repository or "").strip()
                if not pid:
                    continue
                # Only emit exact machine IDs (palomar_id, palomar:<id>, exact repo slug) plus
                # full settled multi-word titles when hydrated=1 & non-partial, preventing false leaks.
                patterns = [pid, f"palomar:{pid}"]
                if repo and "/" in repo:
                    patterns.append(repo)
                if int(hydrated or 0) == 1 and _is_safe_phrase_pattern(ttl):
                    patterns.append(ttl)
                entry_id = f"CORPUS-PALOMAR-{pid}"
                if entry_id not in seen_ids:
                    seen_ids.add(entry_id)
                    palomar_count += 1
                    dynamic_entries.append(
                        {
                            "id": entry_id,
                            "name": ttl or pid,
                            "domain": "PALOMAR",
                            "status": f"lean4_verified_{str(trust_level or 'high').lower()}",
                            "settled_date": str(published_at or "")[:10] or VERIFIED_OPEN_DATE,
                            "citation": f"Palomar {pid} ({repo or 'Lean 4'})",
                            "source": "corpus_palomar_registry",
                            "hydrated": int(hydrated or 0),
                            "patterns": _dedupe_patterns(patterns),
                        }
                    )
        except (OSError, sqlite3.Error):
            pass
    source_stats["palomar_registry"] = {
        "available": palomar_db.is_file(),
        "path": _portable_path_label(palomar_db),
        "total_rows": palomar_total_rows,
        "entries_loaded": palomar_count,
    }

    # 3. Contract B JSONL: out/scouts/tex_resolution_claims.jsonl
    tex_claims_total = 0
    tex_claims_quarantined = 0
    if tex_claims_jsonl.is_file():
        try:
            for idx, raw_line in enumerate(
                tex_claims_jsonl.read_text(encoding="utf-8", errors="replace").splitlines(),
                start=1,
            ):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                tex_claims_total += 1
                claim_type = str(obj.get("claim_type") or "").strip().lower()
                # Strictly quarantine high-confidence proof/disproof claims only (NEVER partial_resolution!)
                if claim_type not in _HIGH_CONF_TEX_CLAIM_TYPES:
                    continue
                canonical_id = str(obj.get("canonical_id") or "").strip()
                arxiv_id = str(obj.get("arxiv_id") or "").strip()
                title = str(obj.get("title") or "").strip()
                target_conj = str(obj.get("target_conjecture") or "").strip()
                pub_date = str(obj.get("published_date") or "").strip()
                evidence = str(obj.get("evidence_snippet") or "").strip()
                source_shelf = str(obj.get("source_shelf") or "").strip()

                patterns = []
                if canonical_id:
                    patterns.append(canonical_id)
                if arxiv_id:
                    patterns.append(arxiv_id)
                    if not arxiv_id.lower().startswith("arxiv:"):
                        patterns.append(f"arxiv:{arxiv_id}")
                if _is_safe_phrase_pattern(target_conj) or (
                    len(target_conj) >= 6
                    and re.fullmatch(r"[A-Za-z]{2,5}-\d{1,3}[A-Za-z]?", target_conj)
                ):
                    patterns.append(target_conj)
                if not patterns:
                    continue

                entry_id = f"CORPUS-TEX-{arxiv_id or idx}"
                if entry_id not in seen_ids:
                    seen_ids.add(entry_id)
                    tex_claims_quarantined += 1
                    dynamic_entries.append(
                        {
                            "id": entry_id,
                            "name": target_conj or title or canonical_id or entry_id,
                            "domain": "TEX-CLAIM",
                            "status": claim_type,
                            "settled_date": pub_date or VERIFIED_OPEN_DATE,
                            "citation": f"{canonical_id or arxiv_id} ({title[:80]})".strip(),
                            "source": "corpus_tex_resolution_claims",
                            "source_shelf": source_shelf,
                            "evidence_snippet": evidence[:240],
                            "patterns": _dedupe_patterns(patterns),
                        }
                    )
        except OSError:
            pass
    source_stats["tex_resolution_claims"] = {
        "available": tex_claims_jsonl.is_file(),
        "path": _portable_path_label(tex_claims_jsonl),
        "claims_scanned": tex_claims_total,
        "entries_quarantined": tex_claims_quarantined,
    }

    return {
        "sources": source_stats,
        "dynamic_entries_count": len(dynamic_entries),
        "dynamic_entries": dynamic_entries,
    }


def _parse_cex_v5_frontmatter(md_text: str) -> dict[str, Any]:
    """Minimal zero-dependency YAML frontmatter parser for ``cex-v5`` dossier markdown."""
    lines = md_text.lstrip("\ufeff").replace("\r\n", "\n").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    fm_end = -1
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            fm_end = i
            break
    if fm_end <= 1:
        return {}

    meta: dict[str, Any] = {}
    list_key: str | None = None
    in_verify_stub = False
    for raw in lines[1:fm_end]:
        if in_verify_stub:
            if raw and not raw.startswith((" ", "\t")):
                in_verify_stub = False
            else:
                st = raw.strip()
                if st.startswith(("runner:", "kind:", "engine:")):
                    meta["verify_runner"] = (
                        st.split(":", 1)[1].split("#", 1)[0].strip().strip("\"'")
                    )
                continue
        if list_key is not None:
            lm = _FM_LIST_ITEM_RE.match(raw)
            if lm:
                meta.setdefault(list_key, []).append(lm.group(1).strip().strip("\"'"))
                continue
            list_key = None
        m = _FM_SCALAR_RE.match(raw)
        if not m:
            continue
        k = m.group(1).strip()
        v = m.group(2).strip()
        if k == "verify_stub":
            in_verify_stub = True
            if v.startswith("{"):
                try:
                    parsed = json.loads(v)
                    if isinstance(parsed, dict) and parsed.get("runner"):
                        meta["verify_runner"] = str(parsed["runner"])
                except json.JSONDecodeError:
                    pass
                in_verify_stub = False
        elif not v:
            list_key = k
            meta.setdefault(k, [])
        else:
            meta[k] = v.strip("\"'")
    return meta


def scan_corpus_obstruction_dossiers(
    *,
    corpus_domains_dir: Path = DEFAULT_CORPUS_DOMAINS_DIR,
    cex_v5_manifest: Path = DEFAULT_CEX_V5_MANIFEST,
    seeds_out_path: Path | None = None,
) -> dict[str, Any]:
    """Scan optional external ``catalog.sqlite`` (``?mode=ro``) and/or ``cex_dossiers_v5_manifest.toml``.

    Falls back to bundled ``data/obstruction_seeds.json`` when no external corpus is mounted.
    Returns an exact Contract C JSON payload::

        {
            "schema_version": 1,
            "generated_at": str,
            "count": int,
            "seeds": [{
                "id", "title", "shelf", "obstruction_family", "polarity_slack",
                "counterexample_to", "witness_summary", "verify_runner", "verified_ms"
            }]
        }

    When ``seeds_out_path`` is provided, atomically writes the Contract C JSON file.
    """
    corpus_domains_dir = Path(corpus_domains_dir)
    cex_v5_manifest = Path(cex_v5_manifest)

    seeds_by_id: dict[str, dict[str, Any]] = {}
    catalog_shelves_scanned = 0
    catalog_hits = 0

    # 1. Read-only scan of out/domains/*/corpus/catalog.sqlite (?mode=ro) for cex-v5:* docs
    if corpus_domains_dir.is_dir():
        for shelf_dir in sorted(corpus_domains_dir.iterdir()):
            cat_db = shelf_dir / "corpus" / "catalog.sqlite"
            if not cat_db.is_file():
                continue
            catalog_shelves_scanned += 1
            try:
                with _open_readonly_sqlite_copy(cat_db) as con:
                    cols = {
                        str(r[1]).lower()
                        for r in con.execute("PRAGMA table_info(documents)").fetchall()
                    }
                    if "canonical_id" not in cols:
                        continue
                    sel_vstub = "verify_stub_json" if "verify_stub_json" in cols else "NULL"
                    sel_md = "md_path" if "md_path" in cols else "NULL"
                    rows = con.execute(
                        f"SELECT doc_id, canonical_id, title, {sel_md}, {sel_vstub} "
                        "FROM documents WHERE canonical_id LIKE 'cex-v5:%' ORDER BY canonical_id"
                    ).fetchall()
                for _doc_id, cid, title, md_rel, vstub_json in rows:
                    cid_s = str(cid or "").strip()
                    if not cid_s.startswith("cex-v5:"):
                        continue
                    seed_id = cid_s.split(":", 1)[1].strip()
                    if not seed_id:
                        continue
                    fm: dict[str, Any] = {}
                    witness_summary = str(title or "").strip()
                    if md_rel:
                        md_full = shelf_dir / "corpus" / str(md_rel)
                        if md_full.is_file():
                            md_text = md_full.read_text(encoding="utf-8", errors="replace")
                            fm = _parse_cex_v5_frontmatter(md_text)
                            m_wit = re.search(
                                r"\*\*Executable Witness\*\*:\s*(.+)", md_text
                            )
                            if m_wit:
                                witness_summary = m_wit.group(1).strip()

                    verify_runner = str(fm.get("verify_runner") or "python_assert")
                    if vstub_json:
                        try:
                            stubs = json.loads(str(vstub_json))
                            if isinstance(stubs, list) and stubs and isinstance(stubs[0], dict):
                                verify_runner = str(
                                    stubs[0].get("runner") or stubs[0].get("kind") or verify_runner
                                )
                        except json.JSONDecodeError:
                            pass

                    cex_to = fm.get("counterexample_to")
                    cex_to_list = (
                        [str(x) for x in cex_to if str(x).strip()]
                        if isinstance(cex_to, list)
                        else []
                    )
                    seeds_by_id[seed_id] = {
                        "id": seed_id,
                        "title": str(title or fm.get("title") or seed_id).strip(),
                        "shelf": shelf_dir.name,
                        "obstruction_family": str(
                            fm.get("obstruction_family") or "counterexample_obstruction"
                        ),
                        "polarity_slack": str(fm.get("polarity_slack") or "Universal-Strict"),
                        "counterexample_to": cex_to_list,
                        "witness_summary": witness_summary,
                        "verify_runner": verify_runner,
                        "verified_ms": 0.0,
                    }
                    catalog_hits += 1
            except (OSError, sqlite3.Error):
                continue

    # 2. Enrich / fallback from external config/cex_dossiers_v5_manifest.toml
    manifest_hits = 0
    if cex_v5_manifest.is_file():
        try:
            raw_m = tomllib.loads(cex_v5_manifest.read_text(encoding="utf-8"))
            for item in raw_m.get("dossiers") or ():
                if not isinstance(item, dict):
                    continue
                seed_id = str(item.get("id") or "").strip()
                if not seed_id:
                    continue
                manifest_hits += 1
                if seed_id in seeds_by_id:
                    # Enrich missing fields from manifest while preserving catalog shelf/id
                    existing = seeds_by_id[seed_id]
                    if not existing.get("counterexample_to"):
                        existing["counterexample_to"] = [
                            str(x) for x in item.get("counterexample_to", ()) if str(x).strip()
                        ]
                    if existing.get("obstruction_family") == "counterexample_obstruction":
                        existing["obstruction_family"] = str(
                            item.get("obstruction_family") or "counterexample_obstruction"
                        )
                    if not existing.get("witness_summary") or existing["witness_summary"] == existing["title"]:
                        existing["witness_summary"] = str(item.get("witness_summary") or existing["title"])
                    continue
                seeds_by_id[seed_id] = {
                    "id": seed_id,
                    "title": str(item.get("title") or seed_id).strip(),
                    "shelf": str(item.get("shelf") or "math-canon-rag").strip(),
                    "obstruction_family": str(
                        item.get("obstruction_family") or "counterexample_obstruction"
                    ).strip(),
                    "polarity_slack": str(
                        item.get("polarity_slack") or "Universal-Strict"
                    ).strip(),
                    "counterexample_to": [
                        str(x).strip()
                        for x in item.get("counterexample_to", ())
                        if str(x).strip()
                    ],
                    "witness_summary": str(item.get("witness_summary") or "").strip(),
                    "verify_runner": str(item.get("verify_runner") or "python_assert").strip(),
                    "verified_ms": 0.0,
                }
        except (OSError, ValueError):
            pass

    # 3. Portable standalone fallback: load bundled data/obstruction_seeds.json if external corpus unset
    if not seeds_by_id and DEFAULT_OBSTRUCTION_SEEDS_PATH.is_file():
        try:
            bundled = json.loads(DEFAULT_OBSTRUCTION_SEEDS_PATH.read_text(encoding="utf-8"))
            for item in bundled.get("seeds") or ():
                if isinstance(item, dict) and item.get("id"):
                    seeds_by_id[str(item["id"])] = dict(item)
        except (OSError, ValueError):
            pass

    seeds_list = [seeds_by_id[k] for k in sorted(seeds_by_id.keys())]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "count": len(seeds_list),
        "seeds": seeds_list,
    }
    if seeds_out_path is not None:
        atomic_write_text(
            Path(seeds_out_path),
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        )
    return {
        "payload": payload,
        "count": len(seeds_list),
        "catalog_shelves_scanned": catalog_shelves_scanned,
        "catalog_hits": catalog_hits,
        "manifest_hits": manifest_hits,
        "seeds_out_path": _portable_path_label(Path(seeds_out_path))
        if seeds_out_path is not None
        else "",
    }


def build_manifest(
    *,
    gdm_docs_dir: Path = DEFAULT_GDM_DOCS_DIR,
    formalizes_ledger: Path = DEFAULT_FORMALIZES_LEDGER,
    resolutions_toml: Path = DEFAULT_MATH_RESOLUTIONS_TOML,
    palomar_db: Path = DEFAULT_PALOMAR_DB,
    tex_claims_jsonl: Path = DEFAULT_TEX_CLAIMS_JSONL,
    online_check: bool = False,
    queue_size: int = 50,
) -> dict[str, Any]:
    """Build the verified Dec-2026 manifest with 12-target vanguard and 50-conjecture queue."""
    gdm_scan = scan_gdm_formal_conjectures(gdm_docs_dir)
    ledger_scan = scan_formalizes_ledger(formalizes_ledger)
    corpus_res_scan = scan_corpus_resolutions(
        resolutions_toml=resolutions_toml,
        palomar_db=palomar_db,
        tex_claims_jsonl=tex_claims_jsonl,
    )
    online_info = (
        probe_online_freshness()
        if online_check
        else {"checked": False, "ok": None, "note": "offline mode"}
    )

    # Merge static Dec-2026 graveyard + dynamic corpus resolutions into effective_graveyard
    effective_graveyard: tuple[dict[str, Any], ...] = (
        *GRAVEYARD_DENYLIST,
        *corpus_res_scan["dynamic_entries"],
    )
    formalized_canon = {cid.lower() for cid in ledger_scan.get("canonical_ids", ())}

    # Start queue with verified-open CORE_OPEN_30 (Slots 1-12 = vanguard, 13-30 = core+reserves)
    queue: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for slot_idx, entry in enumerate(CORE_OPEN_30, start=1):
        item = dict(entry)
        item["slot"] = slot_idx
        item["status"] = "open"
        item["verified_open_date"] = VERIFIED_OPEN_DATE
        queue.append(item)
        seen_ids.add(item["conjecture_id"])

    # Fill slots 31..queue_size from local GDM formal-conjectures (skipping graveyard + ledger-settled)
    extracted_pool = list(gdm_scan.get("extracted_open_candidates", ()))

    # Prefer WOWII open graph conjectures and OpenQuantumProblems first (highest quantitative ROI)
    def _rank_gdm(rec: dict[str, Any]) -> tuple[int, str]:
        cid = str(rec.get("conjecture_id") or "")
        if cid.startswith("GDM-WOWII-"):
            return (0, cid)
        if cid.startswith("GDM-OPENQU"):
            return (1, cid)
        if cid.startswith("GDM-OPTIMI"):
            return (2, cid)
        if cid.startswith("GDM-ARXIV-"):
            return (3, cid)
        return (4, cid)

    extracted_pool.sort(key=_rank_gdm)

    for cand in extracted_pool:
        if len(queue) >= queue_size:
            break
        cid = str(cand["conjecture_id"])
        if cid in seen_ids:
            continue
        # Fast-skip if citation directly matches an already-formalized proof in formalizes_ledger
        citation_lower = str(cand.get("citation") or "").lower()
        if any(fc in citation_lower for fc in formalized_canon if fc.startswith("arxiv:")):
            continue
        if (
            is_in_graveyard(
                cid,
                str(cand.get("title") or ""),
                (str(cand.get("citation") or ""), str(cand.get("exact_hypotheses_math") or "")),
                graveyard=effective_graveyard,
            )
            is not None
        ):
            continue
        item = dict(cand)
        item["slot"] = len(queue) + 1
        item["status"] = "open"
        item["verified_open_date"] = VERIFIED_OPEN_DATE
        queue.append(item)
        seen_ids.add(cid)

    # Guarantee exact `queue_size` even if run on an isolated machine without external corpus
    for fb in _FALLBACK_OPEN_20:
        if len(queue) >= queue_size:
            break
        if fb["conjecture_id"] not in seen_ids:
            item = dict(fb)
            item["slot"] = len(queue) + 1
            item["status"] = "open"
            item["verified_open_date"] = VERIFIED_OPEN_DATE
            queue.append(item)
            seen_ids.add(item["conjecture_id"])

    # Hard anti-leak invariant: ZERO static or dynamic graveyard items allowed in queue_50!
    assert_no_graveyard_leak(queue, graveyard=effective_graveyard)
    vanguard_12 = [item for item in queue if item.get("vanguard")]
    if len(vanguard_12) != 12:
        msg = f"Expected exactly 12 vanguard targets, got {len(vanguard_12)}"
        raise RuntimeError(msg)

    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "verified_open_date": VERIFIED_OPEN_DATE,
        "sources_scanned": {
            "gdm_formal_conjectures": {
                "available": gdm_scan["available"],
                "docs_dir": gdm_scan["docs_dir"],
                "markdown_files": gdm_scan["markdown_files"],
                "declared_lean_files_total": gdm_scan["declared_lean_files_total"],
                "extracted_open_candidates_count": len(gdm_scan["extracted_open_candidates"]),
            },
            "formalizes_ledger": {
                "available": ledger_scan["available"],
                "ledger_path": ledger_scan["ledger_path"],
                "entry_count": ledger_scan["entry_count"],
                "canonical_ids_count": ledger_scan.get("canonical_ids_count", 0),
                "by_layer": ledger_scan.get("by_layer", {}),
            },
            "corpus_resolutions": {
                "dynamic_entries_count": corpus_res_scan["dynamic_entries_count"],
                "sources": corpus_res_scan["sources"],
            },
            "online_freshness": online_info,
        },
        "counts": {
            "graveyard_denylist": len(effective_graveyard),
            "graveyard_static": len(GRAVEYARD_DENYLIST),
            "graveyard_dynamic_corpus": corpus_res_scan["dynamic_entries_count"],
            "tier0_calibration": len(TIER0_CALIBRATION),
            "tier0_tight_decoys": len(TIER0_TIGHT_DECOYS),
            "vanguard_12": len(vanguard_12),
            "queue_50": len(queue),
        },
        "graveyard_denylist": list(effective_graveyard),
        "tier0_calibration": list(TIER0_CALIBRATION),
        "tier0_tight_decoys": list(TIER0_TIGHT_DECOYS),
        "vanguard_12": vanguard_12,
        "queue_50": queue,
    }


def write_manifest(
    out_path: Path = DEFAULT_MANIFEST_PATH,
    *,
    gdm_docs_dir: Path = DEFAULT_GDM_DOCS_DIR,
    formalizes_ledger: Path = DEFAULT_FORMALIZES_LEDGER,
    resolutions_toml: Path = DEFAULT_MATH_RESOLUTIONS_TOML,
    palomar_db: Path = DEFAULT_PALOMAR_DB,
    tex_claims_jsonl: Path = DEFAULT_TEX_CLAIMS_JSONL,
    corpus_domains_dir: Path = DEFAULT_CORPUS_DOMAINS_DIR,
    cex_v5_manifest: Path = DEFAULT_CEX_V5_MANIFEST,
    write_obstruction_seeds: bool = True,
    obstruction_seeds_out: Path | None = None,
    online_check: bool = False,
) -> dict[str, Any]:
    """Build and atomically write ``data/manifest_dec2026.json`` (+ Contract C ``obstruction_seeds.json``)."""
    out_path = Path(out_path)
    manifest = build_manifest(
        gdm_docs_dir=gdm_docs_dir,
        formalizes_ledger=formalizes_ledger,
        resolutions_toml=resolutions_toml,
        palomar_db=palomar_db,
        tex_claims_jsonl=tex_claims_jsonl,
        online_check=online_check,
    )
    if write_obstruction_seeds:
        seeds_target = (
            Path(obstruction_seeds_out)
            if obstruction_seeds_out is not None
            else (out_path.parent / "obstruction_seeds.json")
        )
        seeds_scan = scan_corpus_obstruction_dossiers(
            corpus_domains_dir=corpus_domains_dir,
            cex_v5_manifest=cex_v5_manifest,
            seeds_out_path=seeds_target,
        )
        manifest["sources_scanned"]["corpus_obstruction_dossiers"] = {
            "count": seeds_scan["count"],
            "catalog_shelves_scanned": seeds_scan["catalog_shelves_scanned"],
            "catalog_hits": seeds_scan["catalog_hits"],
            "manifest_hits": seeds_scan["manifest_hits"],
            "seeds_out_path": seeds_scan["seeds_out_path"],
        }
        manifest["counts"]["obstruction_seeds"] = seeds_scan["count"]

    atomic_write_text(out_path, json.dumps(manifest, indent=2, sort_keys=False) + "\n")
    return manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build verified Dec-2026 CounterexampleEngine freshness manifest.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Destination JSON path (default: data/manifest_dec2026.json).",
    )
    parser.add_argument(
        "--gdm-docs-dir",
        type=Path,
        default=DEFAULT_GDM_DOCS_DIR,
        help="Optional local mirror of DeepMind formal-conjectures docs.",
    )
    parser.add_argument(
        "--formalizes-ledger",
        type=Path,
        default=DEFAULT_FORMALIZES_LEDGER,
        help="Path to optional formalizes_ledger.sqlite.",
    )
    parser.add_argument(
        "--resolutions-toml",
        type=Path,
        default=DEFAULT_MATH_RESOLUTIONS_TOML,
        help="Path to optional config/math_resolutions.toml.",
    )
    parser.add_argument(
        "--palomar-db",
        type=Path,
        default=DEFAULT_PALOMAR_DB,
        help="Path to optional out/palomar_registry.sqlite (opened read-only).",
    )
    parser.add_argument(
        "--tex-claims-jsonl",
        type=Path,
        default=DEFAULT_TEX_CLAIMS_JSONL,
        help="Path to optional out/scouts/tex_resolution_claims.jsonl (Contract B).",
    )
    parser.add_argument(
        "--corpus-domains-dir",
        type=Path,
        default=DEFAULT_CORPUS_DOMAINS_DIR,
        help="Path to optional out/domains directory for read-only catalog.sqlite dossier scan.",
    )
    parser.add_argument(
        "--cex-v5-manifest",
        type=Path,
        default=DEFAULT_CEX_V5_MANIFEST,
        help="Path to optional config/cex_dossiers_v5_manifest.toml.",
    )
    parser.add_argument(
        "--write-obstruction-seeds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also write Contract C obstruction_seeds.json alongside --out (default: True).",
    )
    parser.add_argument(
        "--obstruction-seeds-out",
        type=Path,
        default=None,
        help="Explicit path for obstruction_seeds.json (default: <out.parent>/obstruction_seeds.json).",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="Also run optional live GitHub API check for formal-conjectures HEAD.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    manifest = write_manifest(
        out_path=args.out,
        gdm_docs_dir=args.gdm_docs_dir,
        formalizes_ledger=args.formalizes_ledger,
        resolutions_toml=args.resolutions_toml,
        palomar_db=args.palomar_db,
        tex_claims_jsonl=args.tex_claims_jsonl,
        corpus_domains_dir=args.corpus_domains_dir,
        cex_v5_manifest=args.cex_v5_manifest,
        write_obstruction_seeds=bool(args.write_obstruction_seeds),
        obstruction_seeds_out=args.obstruction_seeds_out,
        online_check=args.online,
    )
    summary = {
        "out": _portable_path_label(args.out),
        "verified_open_date": manifest["verified_open_date"],
        "counts": manifest["counts"],
        "gdm_lean_files": manifest["sources_scanned"]["gdm_formal_conjectures"][
            "declared_lean_files_total"
        ],
        "formalizes_entries": manifest["sources_scanned"]["formalizes_ledger"]["entry_count"],
        "corpus_dynamic_resolutions": manifest["sources_scanned"]["corpus_resolutions"][
            "dynamic_entries_count"
        ],
        "obstruction_seeds": manifest["sources_scanned"]
        .get("corpus_obstruction_dossiers", {})
        .get("count", 0),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
