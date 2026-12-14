"""Phase 2 helper: inspect a DaVinci Resolve .drx grade file.

Usage: python drx/inspect_drx.py samples/test.drx

This only PRINTS what is readable in the file (printable strings, sizes).
It does not write or modify anything. ColorMatch v1 does not generate
.drx files: whether a generated file imports correctly into free Resolve
is untested, and guessing the format would waste your time.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    path = Path(sys.argv[1])
    if not path.exists():
        print(f"No file at {path}. Export a still from Resolve's Gallery "
              "first (it creates a .drx plus a .dpx thumbnail).")
        return 1
    data = path.read_bytes()
    print(f"{path}: {len(data)} bytes")
    strings = re.findall(rb"[ -~]{4,}", data)
    print(f"{len(strings)} printable strings found. First 100:")
    for s in strings[:100]:
        print(" ", s.decode("ascii", "replace"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
