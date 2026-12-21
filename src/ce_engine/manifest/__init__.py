"""Dec-2026 freshness manifest, graveyard denylist, and local formal-conjectures scanner."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ce_engine.manifest.freshness_manifest import (
        DEFAULT_FORMALIZES_LEDGER,
        DEFAULT_GDM_DOCS_DIR,
        DEFAULT_MANIFEST_PATH,
        GRAVEYARD_DENYLIST,
        assert_no_graveyard_leak,
        build_manifest,
        is_in_graveyard,
        scan_formalizes_ledger,
        scan_gdm_formal_conjectures,
        write_manifest,
    )

__all__ = [
    "DEFAULT_FORMALIZES_LEDGER",
    "DEFAULT_GDM_DOCS_DIR",
    "DEFAULT_MANIFEST_PATH",
    "GRAVEYARD_DENYLIST",
    "assert_no_graveyard_leak",
    "build_manifest",
    "is_in_graveyard",
    "scan_formalizes_ledger",
    "scan_gdm_formal_conjectures",
    "write_manifest",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from ce_engine.manifest import freshness_manifest

        return getattr(freshness_manifest, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
