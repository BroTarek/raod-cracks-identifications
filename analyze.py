#!/usr/bin/env python3
"""Top-level entry point: analyze all videos in input_videos/ (or a specific video path)."""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC_DIR))

from analyze_video import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
