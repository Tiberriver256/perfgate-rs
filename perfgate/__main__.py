"""Allow running perfgate via `python3 -m perfgate`."""

from __future__ import annotations

import sys

from perfgate.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
