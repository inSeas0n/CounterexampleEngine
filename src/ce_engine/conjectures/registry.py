"""Central registry of all Tier-0 Calibration, Tight Decoy, and Tier-1 Open ConjectureSpecs.

Exports the locked cross-module contract:
  - ``get_tier0_specs() -> list[ConjectureSpec]`` (10 calibration benchmarks: T0-1..T0-10)
  - ``get_decoy_specs() -> list[ConjectureSpec]`` (5 known-true tight decoys: D0-1..D0-5)
  - ``get_tier1_vanguard_specs() -> list[ConjectureSpec]`` (12 Dec-2026 manifest vanguard specs)
  - ``get_extra_open_specs() -> list[ConjectureSpec]`` (SGT-05R & GEO-02)
  - ``get_all_specs() -> list[ConjectureSpec]``
  - ``get_spec(conjecture_id: str) -> ConjectureSpec``
"""

from __future__ import annotations

from ce_engine.conjectures.decoys.specs import get_decoy_specs
from ce_engine.conjectures.tier0_calibration.specs import get_tier0_specs
from ce_engine.conjectures.tier1_open.specs import (
    get_extra_open_specs,
    get_reserve_open_specs,
    get_tier1_vanguard_specs,
)
from ce_engine.spec.spec import ConjectureSpec


def get_all_specs() -> list[ConjectureSpec]:
    """Return all registered specs (10 Tier-0 + 5 Decoys + 12 Vanguard + 2 Extra Open = 29)."""
    return [
        *get_tier0_specs(),
        *get_decoy_specs(),
        *get_tier1_vanguard_specs(),
        *get_extra_open_specs(),
    ]


def get_spec(conjecture_id: str) -> ConjectureSpec:
    """Look up a registered ``ConjectureSpec`` by exact ``conjecture_id`` (including reserve open specs)."""
    target = conjecture_id.strip()
    catalog = [*get_all_specs(), *get_reserve_open_specs()]
    for spec in catalog:
        if spec.meta.conjecture_id == target:
            return spec
    available = ", ".join(s.meta.conjecture_id for s in catalog)
    msg = f"Unknown conjecture_id {conjecture_id!r}. Available: {available}"
    raise KeyError(msg)


__all__ = [
    "get_all_specs",
    "get_decoy_specs",
    "get_extra_open_specs",
    "get_reserve_open_specs",
    "get_spec",
    "get_tier0_specs",
    "get_tier1_vanguard_specs",
]
