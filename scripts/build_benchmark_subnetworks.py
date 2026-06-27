#!/usr/bin/env python3
"""CLI entry point for building PINC benchmark subnetworks from local PPI files."""
from __future__ import annotations

import sys
from pathlib import Path

# Allow `python scripts/build_benchmark_subnetworks.py` without package install.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pinc.data.build_benchmark_subnetworks import main

if __name__ == "__main__":
    raise SystemExit(main())
