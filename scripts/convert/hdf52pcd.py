#!/usr/bin/env python3
"""DEPRECATED wrapper.

This file used to be an ad-hoc local script with hard-coded paths.
It is kept only for compatibility / convenience.

Use the reusable CLI instead:
  python3 tools/h5_export_pcd_frames.py --h5 <episode.hdf5> --out_dir <dir>
"""

from __future__ import annotations

import pathlib
import runpy


def main() -> None:
    tool = pathlib.Path(__file__).resolve().parent / "tools" / "h5_export_pcd_frames.py"
    runpy.run_path(str(tool), run_name="__main__")


if __name__ == "__main__":
    main()