"""CS2 demo parsing, map geometry, and visibility helpers."""

from __future__ import annotations

__all__ = ["MapAssets", "get_awpy_data_dir", "load_map_assets"]


def __getattr__(name: str):
    if name in __all__:
        from auto_observer.demo import assets

        return getattr(assets, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
