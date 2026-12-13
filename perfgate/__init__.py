"""perfgate-rs: Self-contained Rust startup performance gate and analysis toolkit."""

from __future__ import annotations

from importlib import metadata

__all__ = ["__version__"]

try:
    __version__ = metadata.version("perfgate-rs")
except metadata.PackageNotFoundError:
    __version__ = "0.1.0"
