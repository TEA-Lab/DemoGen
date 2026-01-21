#!/usr/bin/env python3
"""DEPRECATED wrapper.

The importable CLI is `demo_generation.cli.auto_pipeline`.
"""

from __future__ import annotations

import pathlib
import sys


def main() -> None:
    # Allow `python3 demo_generation/cli/auto_pipeline.py` from repo root.
    repo_demo_generation = pathlib.Path(__file__).resolve().parents[1]
    if str(repo_demo_generation) not in sys.path:
        sys.path.insert(0, str(repo_demo_generation))

    from demo_generation.cli.auto_pipeline import main as _main

    _main()


if __name__ == "__main__":
    main()
