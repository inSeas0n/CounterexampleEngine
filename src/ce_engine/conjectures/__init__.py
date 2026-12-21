"""Conjecture specifications package (Tier-0 Calibration, Tight Decoys, and Tier-1 Open Vanguard)."""

from ce_engine.conjectures.registry import (
    get_all_specs,
    get_decoy_specs,
    get_extra_open_specs,
    get_spec,
    get_tier0_specs,
    get_tier1_vanguard_specs,
)

__all__ = [
    "get_all_specs",
    "get_decoy_specs",
    "get_extra_open_specs",
    "get_spec",
    "get_tier0_specs",
    "get_tier1_vanguard_specs",
]
