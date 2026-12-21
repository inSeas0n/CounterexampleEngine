"""Cross-field Duality Seeder: <50 ms structural motif injection on search stagnation.

Reads optional cached cross-domain structural dualities configured via
``CE_DUALITY_CATALOG`` (falling back cleanly to built-in deterministic construction
motifs) and optionally queries a local read-only corpus CLI (``CE_CORPUS_CLI``)
with graceful offline fallback to inject algebraic and combinatorial construction
templates into Explorer island mutations.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT: Path = Path(__file__).resolve().parents[3]


def _resolve_default_duality_catalog() -> Path:
    env_override = os.environ.get("CE_DUALITY_CATALOG", "").strip()
    if env_override:
        return Path(env_override)
    return _REPO_ROOT / "data" / "duality_catalog.json"


def _resolve_default_corpus_cli() -> Path:
    env_override = os.environ.get("CE_CORPUS_CLI", "").strip()
    if env_override:
        return Path(env_override)
    return _REPO_ROOT / "data" / "corpus_cli.mjs"


DEFAULT_PILLAR2_JSON: Path = _resolve_default_duality_catalog()
DEFAULT_OBSTRUCTION_SEEDS_JSON: Path = _REPO_ROOT / "data" / "obstruction_seeds.json"
DEFAULT_CORPUS_CLI: Path = _resolve_default_corpus_cli()

# Maps Pillar 2 mechanism clusters to concrete mathematical construction families
MECHANISM_TO_CONSTRUCTIONS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "spectral_cheeger_mixing": (
        "ramanujan_cayley_expander",
        "Construct non-bipartite Cayley / Paley / Ramanujan expanders and 2-lifts with controlled spectral gap.",
        ("SGT", "EXT"),
    ),
    "packing_covering_syndrome": (
        "projective_incidence_root_lattice",
        "Use finite-field projective incidence graphs, error-correcting syndrome cosets, or D_n/E_8 root-system packings.",
        ("GEO", "EXT", "SGT"),
    ),
    "factor_graph_message_passing": (
        "girth_cage_tanner_graph",
        "Build high-girth Tanner / LDPC / generalized Petersen / bipartite-defect blow-up graphs.",
        ("SGT", "EXT"),
    ),
    "galois_closure_adjunction": (
        "finite_field_paley_conference",
        "Use finite-field quadratic-residue (Paley), conference, or skew-Hadamard Goethals-Seidel circulant blocks.",
        ("SGT", "MAT", "EXT"),
    ),
    "symplectic_hamiltonian_noether": (
        "cayley_unitary_symplectic_block",
        "Parameterize unitary/orthogonal matrices via skew-Hermitian Cayley transforms U=(I-iS)(I+iS)^{-1} or symplectic blocks.",
        ("MAT", "QIT"),
    ),
    "minmax_saddle_equilibrium": (
        "adversarial_dual_witness_game",
        "Co-optimize primal graph/matrix with dual Rayleigh/Ky-Fan/Bell hyperplane witness via saddle-point alternation.",
        ("QIT", "MAT", "SGT"),
    ),
    "variational_kl_bregman": (
        "sinkhorn_bregman_entropic_lift",
        "Use log-domain Sinkhorn / Bregman projection onto doubly-stochastic or weighted step-graphon simplices.",
        ("EXT", "MAT", "QIT"),
    ),
    "legendre_fenchel_conjugate": (
        "polar_dual_polytope_sos",
        "Flip between primal polytope/channel and polar dual / Choi-state realignment representation.",
        ("GEO", "QIT", "MAT"),
    ),
    "tropical_semiring_bellman": (
        "unbalanced_comet_blowup_tree",
        "Build extremal unbalanced double-tailed comets, spiders, or weighted blow-up palettes optimizing max-plus paths.",
        ("SGT", "EXT"),
    ),
    "lyapunov_contraction_fixedpoint": (
        "iterated_self_similar_blowup",
        "Construct recursive iterated blow-ups / step-graphons with self-similar diagonal blocks.",
        ("EXT", "SGT"),
    ),
    "martingale_noarbitrage_stopping": (
        "equitable_partition_defect",
        "Perturb balanced equitable partitions with asymmetric low-degree defects or boundary bottlenecks.",
        ("SGT", "EXT"),
    ),
    "causal_counterfactual_do": (
        "surgical_edge_rewire_cut",
        "Apply targeted surgical vertex-deletion / edge-subdivision / Kempe-chain rewiring to break equality symmetry.",
        ("SGT", "EXT", "GEO"),
    ),
    "sdp_sos_moment_dual": (
        "sos_moment_gram_certificate",
        "Flip between primal polynomial / matrix positivity and dual SOS Gram / truncated moment Hankel obstructions.",
        ("MAT", "GEO", "QIT", "EXT"),
    ),
    "choi_ppt_channel_dual": (
        "choi_jamiolkowski_ppt_witness",
        "Use Choi-Jamiolkowski state-channel duality, UPB complement projectors, and indecomposable positive maps.",
        ("QIT", "MAT"),
    ),
    "poisson_theta_lattice_dual": (
        "dual_lattice_theta_series",
        "Apply Poisson summation / modular theta-series and Cohn-Elkies Fourier LP bounds across dual lattices.",
        ("GEO", "EXT"),
    ),
    "tensor_network_contraction": (
        "mps_peps_entanglement_cut",
        "Exploit bond-dimension / Schmidt-rank bipartition cuts and tensor-network contraction obstructions.",
        ("QIT", "MAT", "EXT"),
    ),
    "adjoint_pde_sensitivity": (
        "adjoint_variational_perturbation",
        "Use adjoint sensitivity / non-normal pseudospectral perturbations to expose transient amplification.",
        ("MAT", "GEO"),
    ),
}


_SHELF_TO_DOMAIN_TAGS: dict[str, tuple[str, ...]] = {
    "math-canon-rag": ("SGT", "MAT", "GEO", "EXT"),
    "quantum-info-computation-rag": ("QIT",),
    "algorithms-modeling-cs-rag": ("EXT", "SGT", "MAT"),
    "crypto-zk-lattices-rag": ("GEO", "EXT"),
    "quant-econ-rag": ("MAT", "EXT"),
    "ai-papers-rag": ("EXT",),
}


@dataclass(frozen=True, slots=True)
class ObstructionSeed:
    """One verified Counterexample/Obstruction Dossier seed (Contract C)."""

    id: str
    title: str
    shelf: str
    obstruction_family: str
    polarity_slack: str
    counterexample_to: tuple[str, ...]
    witness_summary: str
    verify_runner: str
    verified_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_obstruction_seeds(
    path: Path = DEFAULT_OBSTRUCTION_SEEDS_JSON,
    *,
    shelf: str | None = None,
    domain: str | None = None,
    obstruction_family: str | None = None,
    polarity_slack: str | None = None,
) -> list[ObstructionSeed]:
    """Load structured ``ObstructionSeed`` objects from Contract C ``obstruction_seeds.json``.

    Gracefully returns an empty list if ``path`` does not exist or cannot be parsed.
    """
    seeds_path = Path(path)
    if not seeds_path.is_file():
        return []
    try:
        raw = json.loads(seeds_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []

    raw_seeds = raw.get("seeds") if isinstance(raw, dict) else None
    if not isinstance(raw_seeds, list):
        return []

    shelf_filter = shelf.strip().lower() if shelf else ""
    domain_filter = domain.strip().upper() if domain else ""
    fam_filter = obstruction_family.strip().lower() if obstruction_family else ""
    pol_filter = polarity_slack.strip().lower() if polarity_slack else ""

    out: list[ObstructionSeed] = []
    for item in raw_seeds:
        if not isinstance(item, dict):
            continue
        seed_id = str(item.get("id") or "").strip()
        if not seed_id:
            continue
        seed_shelf = str(item.get("shelf") or "").strip()
        seed_fam = str(item.get("obstruction_family") or "").strip()
        seed_pol = str(item.get("polarity_slack") or "").strip()
        if shelf_filter and seed_shelf.lower() != shelf_filter:
            continue
        if domain_filter:
            dom_tags = _SHELF_TO_DOMAIN_TAGS.get(seed_shelf, ())
            if domain_filter not in dom_tags and domain_filter.lower() not in seed_id.lower():
                continue
        if fam_filter and seed_fam.lower() != fam_filter:
            continue
        if pol_filter and seed_pol.lower() != pol_filter:
            continue
        cex_to_raw = item.get("counterexample_to") or ()
        cex_to = tuple(str(x).strip() for x in cex_to_raw if str(x).strip())
        try:
            ver_ms = float(item.get("verified_ms", 0.0))
        except (TypeError, ValueError):
            ver_ms = 0.0
        out.append(
            ObstructionSeed(
                id=seed_id,
                title=str(item.get("title") or seed_id).strip(),
                shelf=seed_shelf,
                obstruction_family=seed_fam,
                polarity_slack=seed_pol,
                counterexample_to=cex_to,
                witness_summary=str(item.get("witness_summary") or "").strip(),
                verify_runner=str(item.get("verify_runner") or "python_assert").strip(),
                verified_ms=ver_ms,
            )
        )
    return out


@dataclass(frozen=True, slots=True)
class DualityMotif:
    """One cross-domain structural motif ready to seed Explorer mutations."""

    motif_id: str
    mechanism_cluster: str
    duality_score: float
    field_a: str
    field_b: str
    construction_family: str
    template_hint: str
    target_domains: tuple[str, ...]
    excerpt_a: str = ""
    excerpt_b: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Pillar2DualitySeeder:
    """Fast (<50 ms) cached cross-field duality loader + optional read-only corpus CLI bridge."""

    def __init__(
        self,
        *,
        pillar2_json: Path = DEFAULT_PILLAR2_JSON,
        corpus_cli: Path = DEFAULT_CORPUS_CLI,
    ) -> None:
        self.pillar2_json = Path(pillar2_json)
        self.corpus_cli = Path(corpus_cli)
        self.motifs: list[DualityMotif] = []
        self.n_fields_scanned: int = 0
        self.loaded_from_cache: bool = False
        self._load_cached_dualities()

    def _load_cached_dualities(self) -> None:
        if self.pillar2_json.is_file():
            try:
                raw = json.loads(self.pillar2_json.read_text(encoding="utf-8"))
                self.n_fields_scanned = int(raw.get("n_fields", 0))
                top_by_mech = raw.get("top_by_mechanism") or {}
                idx = 0
                for mech, pairs in top_by_mech.items():
                    fam, hint, domains = MECHANISM_TO_CONSTRUCTIONS.get(
                        str(mech),
                        (
                            "cross_domain_structured_lift",
                            f"Transfer mechanism {mech} into a parametric symmetry-quotient generator.",
                            ("SGT", "MAT", "GEO", "QIT", "EXT"),
                        ),
                    )
                    for item in pairs or ():
                        idx += 1
                        self.motifs.append(
                            DualityMotif(
                                motif_id=f"P2-{idx:03d}-{mech[:12]}",
                                mechanism_cluster=str(mech),
                                duality_score=float(item.get("duality_score", 0.0)),
                                field_a=str(item.get("field_a", "")),
                                field_b=str(item.get("field_b", "")),
                                construction_family=fam,
                                template_hint=hint,
                                target_domains=domains,
                                excerpt_a=str(item.get("excerpt_a", ""))[:220],
                                excerpt_b=str(item.get("excerpt_b", ""))[:220],
                            )
                        )
                self.motifs.sort(key=lambda m: -m.duality_score)
                self.loaded_from_cache = True
                return
            except (OSError, ValueError, KeyError):
                pass

        # Built-in deterministic fallback motifs if Pillar 2 cache is unavailable
        for idx, (mech, (fam, hint, domains)) in enumerate(
            MECHANISM_TO_CONSTRUCTIONS.items(), start=1
        ):
            self.motifs.append(
                DualityMotif(
                    motif_id=f"FALLBACK-{idx:02d}-{mech[:12]}",
                    mechanism_cluster=mech,
                    duality_score=0.5 - 0.01 * idx,
                    field_a="math-canon-rag",
                    field_b="formal-bridges-rag",
                    construction_family=fam,
                    template_hint=hint,
                    target_domains=domains,
                )
            )

    def suggest_explorer_seeds(
        self,
        *,
        domain: str,
        pathology_flags: list[str] | tuple[str, ...] = (),
        stagnation_rounds: int = 0,
        limit: int = 3,
    ) -> list[DualityMotif]:
        """Rank and select top cross-domain construction motifs for Explorer island injection."""
        dom_up = domain.strip().upper()
        flags = {f.lower() for f in pathology_flags}

        def _score(m: DualityMotif) -> float:
            s = m.duality_score
            if dom_up in m.target_domains:
                s += 0.35
            if "persistent_integrality_gap" in flags and m.mechanism_cluster in {
                "galois_closure_adjunction",
                "factor_graph_message_passing",
                "packing_covering_syndrome",
            }:
                s += 0.25
            if "tight_zero_plateau" in flags and m.mechanism_cluster in {
                "causal_counterfactual_do",
                "martingale_noarbitrage_stopping",
                "tropical_semiring_bellman",
            }:
                s += 0.25
            if "eigenvalue_coalescence" in flags and m.mechanism_cluster in {
                "spectral_cheeger_mixing",
                "minmax_saddle_equilibrium",
            }:
                s += 0.20
            return s

        ranked = sorted(self.motifs, key=lambda m: (-_score(m), m.motif_id))
        # Rotate offset on deeper stagnation so Explorer never repeats the same 3 motifs forever
        seen_fams: set[str] = set()
        diverse: list[DualityMotif] = []
        offset = (max(0, stagnation_rounds) * max(1, limit)) % max(1, len(ranked))
        rotated = ranked[offset:] + ranked[:offset]
        for m in rotated:
            if m.construction_family in seen_fams:
                continue
            seen_fams.add(m.construction_family)
            diverse.append(m)
            if len(diverse) >= limit:
                break
        return diverse

    def query_corpus_cli(
        self,
        query: str,
        *,
        index_name: str = "math-canon-rag",
        top_k: int = 3,
        timeout_sec: float = 8.0,
    ) -> dict[str, Any]:
        """Optional read-only CPU corpus CLI search with graceful offline fallback."""
        if not self.corpus_cli.is_file():
            return {"ok": False, "reason": "corpus_cli_missing", "output": ""}
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        cmd = [
            "node",
            str(self.corpus_cli),
            "search",
            "--name",
            index_name,
            "--query",
            query,
            "--device",
            "cpu",
            "--top-k",
            str(int(top_k)),
            "--max-chunks-per-doc",
            "1",
            "--format",
            "scan",
            "--max-chars",
            "3000",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=env,
                check=False,
            )
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "output": (proc.stdout or "")[:3000],
                "stderr": (proc.stderr or "")[:400],
            }
        except (OSError, subprocess.SubprocessError) as exc:
            return {"ok": False, "reason": str(exc), "output": ""}

    def suggest_obstruction_guardrails(
        self,
        *,
        domain: str,
        seeds_path: Path = DEFAULT_OBSTRUCTION_SEEDS_JSON,
        polarity_slack: str | None = None,
        limit: int = 5,
    ) -> list[ObstructionSeed]:
        """Return up to ``limit`` relevant verified obstruction seeds for ``domain``."""
        seeds = load_obstruction_seeds(
            path=seeds_path,
            domain=domain,
            polarity_slack=polarity_slack,
        )
        return seeds[: max(0, int(limit))]
