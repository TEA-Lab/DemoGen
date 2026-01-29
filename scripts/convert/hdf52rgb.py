#!/usr/bin/env python3
"""DEPRECATED wrapper.

Use the reusable CLI instead:
  python3 tools/h5_export_rgb.py --h5 <episode.hdf5> --out_dir <dir> --camera head_camera --frame 0
"""

from __future__ import annotations

import pathlib
import runpy


def main() -> None:
    tool = pathlib.Path(__file__).resolve().parent / "tools" / "h5_export_rgb.py"
    runpy.run_path(str(tool), run_name="__main__")


if __name__ == "__main__":
    main()
