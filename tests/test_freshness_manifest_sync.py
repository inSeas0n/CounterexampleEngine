"""Unit & integration tests for dynamic freshness & obstruction seed manifest sync."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from ce_engine.evolve.duality_seeder import (
    ObstructionSeed,
    Pillar2DualitySeeder,
    load_obstruction_seeds,
)
from ce_engine.manifest.freshness_manifest import (
    GRAVEYARD_DENYLIST,
    assert_no_graveyard_leak,
    build_manifest,
    is_in_graveyard,
    scan_corpus_obstruction_dossiers,
    scan_corpus_resolutions,
    write_manifest,
)


def _create_synthetic_palomar_db(db_path: Path) -> None:
    con = sqlite3.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE TABLE palomar_results (
                palomar_id TEXT PRIMARY KEY,
                title TEXT,
                repository TEXT,
                trust_level TEXT,
                review_outcome TEXT,
                published_at TEXT,
                hydrated INTEGER
            )
            """
        )
        con.executemany(
            "INSERT INTO palomar_results VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "PALOMAR-2026-12-09-000101",
                    "Disproof of synthetic spectral conjecture alpha beta gamma",
                    "example-org/spectral-disproof",
                    "high",
                    "accepted",
                    "2026-12-09T00:00:00Z",
                    1,
                ),
                (
                    "PALOMAR-2026-12-09-000102",
                    "Partial bound for Tuza conjecture on split graphs",
                    "example-org/tuza-split-partial",
                    "high",
                    "",
                    "2026-12-09T00:00:00Z",
                    1,
                ),
                (
                    "PALOMAR-2026-12-09-000103",
                    "Rejected attempt on open conjecture",
                    "example-org/rejected-attempt",
                    "high",
                    "rejected",
                    "2026-12-09T00:00:00Z",
                    1,
                ),
            ],
        )
        con.commit()
    finally:
        con.close()


def _create_synthetic_catalog_db(domains_dir: Path, shelf: str) -> None:
    corpus_dir = domains_dir / shelf / "corpus"
    md_dir = corpus_dir / "markdown" / "counterexample-dossiers-v5" / "docs"
    md_dir.mkdir(parents=True, exist_ok=True)
    md_rel = "markdown/counterexample-dossiers-v5/docs/cex-v5-syn-01.md"
    (corpus_dir / md_rel).write_text(
        "---\n"
        'canonical_id: "cex-v5:syn-01-motzkin"\n'
        'obstruction_family: "psd_not_sos_obstruction"\n'
        'polarity_slack: "Universal-Strict"\n'
        "counterexample_to:\n"
        '  - "proofwiki:motzkin-polynomial"\n'
        "verify_stub:\n"
        '  runner: "sympy"\n'
        "  timeout_ms: 200\n"
        "  code: |\n"
        "    import sympy as sp\n"
        "    assert sp.Integer(2) + 2 == 4\n"
        "---\n\n"
        "## Witness Summary & Metadata\n\n"
        "- **Executable Witness**: Motzkin ternary sextic is globally nonnegative yet not SOS.\n",
        encoding="utf-8",
    )
    con = sqlite3.connect(str(corpus_dir / "catalog.sqlite"))
    try:
        con.execute(
            """
            CREATE TABLE documents (
                doc_id TEXT PRIMARY KEY,
                canonical_id TEXT,
                title TEXT,
                md_path TEXT,
                verify_stub_json TEXT
            )
            """
        )
        con.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
            (
                "counterexample-dossiers-v5/docs/cex-v5-syn-01",
                "cex-v5:syn-01-motzkin",
                "Synthetic Motzkin Non-SOS Witness",
                md_rel,
                json.dumps([{"runner": "sympy", "timeout_ms": 200, "code": "assert 1 == 1"}]),
            ),
        )
        con.commit()
    finally:
        con.close()


def test_scan_corpus_resolutions_missing_files_graceful(tmp_path: Path) -> None:
    res = scan_corpus_resolutions(
        resolutions_toml=tmp_path / "missing_resolutions.toml",
        palomar_db=tmp_path / "missing_palomar.sqlite",
        tex_claims_jsonl=tmp_path / "missing_claims.jsonl",
    )
    assert res["dynamic_entries_count"] == 0
    assert res["dynamic_entries"] == []
    assert res["sources"]["math_resolutions_toml"]["available"] is False
    assert res["sources"]["palomar_registry"]["available"] is False
    assert res["sources"]["tex_resolution_claims"]["available"] is False


def test_scan_corpus_resolutions_merges_toml_palomar_and_contract_b_jsonl(tmp_path: Path) -> None:
    res_toml = tmp_path / "math_resolutions.toml"
    res_toml.write_text(
        'schema_version = 1\n'
        '[[resolutions]]\n'
        'target_canonical_id = "arxiv:2612.99991"\n'
        'superseded_by = "Settled by synthetic Lean proof 2026"\n'
        'superseding_canonical_id = "github:org/synth-proof"\n'
        'scope = "full"\n'
        'verified_date = "2026-12-09"\n',
        encoding="utf-8",
    )
    palomar_db = tmp_path / "palomar_registry.sqlite"
    _create_synthetic_palomar_db(palomar_db)

    claims_jsonl = tmp_path / "tex_resolution_claims.jsonl"
    claims_rows = [
        {
            "canonical_id": "arxiv:2612.88881",
            "arxiv_id": "2612.88881",
            "title": "A counterexample to Synthetic Conjecture Omega",
            "published_date": "2026-12-09",
            "claim_type": "disproof",
            "target_conjecture": "Synthetic Conjecture Omega Graph Inequality",
            "evidence_snippet": "Theorem 1.1 disproves Synthetic Conjecture Omega for n=22.",
            "source_shelf": "math-canon-rag",
        },
        {
            "canonical_id": "arxiv:2612.88882",
            "arxiv_id": "2612.88882",
            "title": "Partial progress on open conjecture",
            "published_date": "2026-12-09",
            "claim_type": "partial_resolution",
            "target_conjecture": "Open Conjecture Beta Partial Case",
            "evidence_snippet": "We resolve only the bipartite special case.",
            "source_shelf": "math-canon-rag",
        },
    ]
    claims_jsonl.write_text(
        "\n".join(json.dumps(r) for r in claims_rows) + "\n",
        encoding="utf-8",
    )

    scanned = scan_corpus_resolutions(
        resolutions_toml=res_toml,
        palomar_db=palomar_db,
        tex_claims_jsonl=claims_jsonl,
    )
    assert scanned["sources"]["math_resolutions_toml"]["entries_loaded"] == 1
    # Rejected palomar row must be excluded (2 accepted/empty loaded, not 3)
    assert scanned["sources"]["palomar_registry"]["entries_loaded"] == 2
    # Only disproof/proof is quarantined; partial_resolution MUST NOT be quarantined!
    assert scanned["sources"]["tex_resolution_claims"]["claims_scanned"] == 2
    assert scanned["sources"]["tex_resolution_claims"]["entries_quarantined"] == 1

    merged_graveyard = (*GRAVEYARD_DENYLIST, *scanned["dynamic_entries"])
    # Disproof claim matches graveyard
    assert (
        is_in_graveyard(
            "TEST-1",
            "Synthetic Conjecture Omega Graph Inequality",
            graveyard=merged_graveyard,
        )
        is not None
    )
    # Partial resolution MUST NOT match graveyard
    assert (
        is_in_graveyard(
            "TEST-2",
            "Open Conjecture Beta Partial Case",
            graveyard=merged_graveyard,
        )
        is None
    )
    # Partial Tuza split-graph Palomar title MUST NOT falsely quarantine Tuza conjecture!
    assert (
        is_in_graveyard(
            "EXT-04",
            "Tuza Triangle Packing-Covering Conjecture tau(G) <= 2 nu(G)",
            graveyard=merged_graveyard,
        )
        is None
    )
    # Attempting to pass a quarantined TeX claim into assert_no_graveyard_leak raises ValueError
    with pytest.raises(ValueError, match="Graveyard leak"):
        assert_no_graveyard_leak(
            [{"conjecture_id": "LEAK-1", "title": "Paper 2612.88881 counterexample"}],
            graveyard=merged_graveyard,
        )


def test_build_and_write_manifest_standalone_sync_and_obstruction_seeds(tmp_path: Path) -> None:
    out_manifest = tmp_path / "manifest_dec2026.json"
    seeds_out = tmp_path / "obstruction_seeds.json"

    manifest = write_manifest(
        out_path=out_manifest,
        obstruction_seeds_out=seeds_out,
        online_check=False,
    )
    assert out_manifest.is_file()
    assert seeds_out.is_file()
    # Exact vanguard=12 and queue=50 invariants preserved cleanly!
    assert manifest["counts"]["vanguard_12"] == 12
    assert manifest["counts"]["queue_50"] == 50
    assert manifest["counts"]["tier0_calibration"] == 10
    assert manifest["counts"]["graveyard_static"] == len(GRAVEYARD_DENYLIST)
    assert manifest["counts"]["graveyard_denylist"] >= len(GRAVEYARD_DENYLIST)

    # Verify Contract C obstruction_seeds.json written & loadable by duality_seeder
    seeds_raw = json.loads(seeds_out.read_text(encoding="utf-8"))
    assert seeds_raw["schema_version"] == 1
    assert seeds_raw["count"] == 200
    assert len(seeds_raw["seeds"]) == 200

    loaded = load_obstruction_seeds(seeds_out)
    assert len(loaded) == 200
    assert all(isinstance(s, ObstructionSeed) for s in loaded)

    qit_seeds = load_obstruction_seeds(seeds_out, domain="QIT")
    assert len(qit_seeds) >= 30
    assert all(s.shelf == "quantum-info-computation-rag" or "qit" in s.id for s in qit_seeds)

    decoy_seeds = load_obstruction_seeds(seeds_out, polarity_slack="Tight-Decoy")
    assert len(decoy_seeds) >= 10
    assert all(s.polarity_slack == "Tight-Decoy" for s in decoy_seeds)


def test_scan_corpus_obstruction_dossiers_reads_catalog_sqlite_ro(tmp_path: Path) -> None:
    domains_dir = tmp_path / "domains"
    _create_synthetic_catalog_db(domains_dir, "math-canon-rag")
    seeds_out = tmp_path / "seeds_from_catalog.json"

    scan = scan_corpus_obstruction_dossiers(
        corpus_domains_dir=domains_dir,
        cex_v5_manifest=tmp_path / "absent_manifest.toml",
        seeds_out_path=seeds_out,
    )
    assert scan["catalog_shelves_scanned"] == 1
    assert scan["catalog_hits"] == 1
    assert scan["count"] == 1
    assert seeds_out.is_file()

    seeds = load_obstruction_seeds(seeds_out)
    assert len(seeds) == 1
    s0 = seeds[0]
    assert s0.id == "syn-01-motzkin"
    assert s0.shelf == "math-canon-rag"
    assert s0.obstruction_family == "psd_not_sos_obstruction"
    assert s0.polarity_slack == "Universal-Strict"
    assert s0.counterexample_to == ("proofwiki:motzkin-polynomial",)
    assert s0.verify_runner == "sympy"
    assert "Motzkin" in s0.witness_summary


def test_duality_seeder_backward_compat_speed_and_missing_seeds(tmp_path: Path) -> None:
    assert load_obstruction_seeds(tmp_path / "nonexistent_seeds.json") == []

    t0 = time.perf_counter()
    seeder = Pillar2DualitySeeder()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"Pillar2DualitySeeder load exceeded 50 ms: {elapsed_ms:.2f} ms"
    assert len(seeder.motifs) >= 12
    motifs = seeder.suggest_explorer_seeds(domain="QIT", limit=3)
    assert len(motifs) == 3

    # Verify build_manifest also works cleanly when all optional corpus files are absent
    isolated = build_manifest(
        gdm_docs_dir=tmp_path / "no_gdm",
        formalizes_ledger=tmp_path / "no_ledger.sqlite",
        resolutions_toml=tmp_path / "no_res.toml",
        palomar_db=tmp_path / "no_palomar.sqlite",
        tex_claims_jsonl=tmp_path / "no_claims.jsonl",
        online_check=False,
    )
    assert isolated["counts"]["vanguard_12"] == 12
    assert isolated["counts"]["queue_50"] == 50
