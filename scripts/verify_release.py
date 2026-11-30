#!/usr/bin/env python3
"""Verify that a release version matches PLUGIN_VERSION in the source.

Usage: python scripts/verify_release.py --version 0.1.1
Exits non-zero when the versions disagree.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INIT = ROOT / "cell_editor" / "__init__.py"


def source_version():
    match = re.search(
        r'^PLUGIN_VERSION\s*=\s*"([^"]+)"', INIT.read_text(encoding="utf-8"), re.M
    )
    if not match:
        raise SystemExit(f"PLUGIN_VERSION not found in {INIT}")
    return match.group(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True, help="Release version, without 'v'")
    args = parser.parse_args()
    version = args.version.lstrip("v")
    actual = source_version()
    if actual != version:
        print(f"Version mismatch: PLUGIN_VERSION is {actual}, release is {version}")
        return 1
    print(f"Version OK: {actual}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
