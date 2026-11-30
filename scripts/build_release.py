#!/usr/bin/env python3
"""Build the plugin ZIP asset for a release.

Usage: python scripts/build_release.py --version 0.1.2 [--out dist]

Creates ``cell_editor_<version>.zip`` containing the plugin
package plus README.md and LICENSE/COPYING when present at the repo root.
"""

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "cell_editor"
EXTRA_FILES = ["README.md", "LICENSE", "COPYING", "LICENSING.md"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--out", default="dist")
    args = parser.parse_args()
    version = args.version.lstrip("v")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from verify_release import source_version

    if source_version() != version:
        print(f"Version mismatch: PLUGIN_VERSION is {source_version()}, release is {version}")
        return 1

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"{PACKAGE}_{version}.zip"

    package_dir = ROOT / PACKAGE
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(package_dir.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                zf.write(path, path.relative_to(ROOT))
        for name in EXTRA_FILES:
            extra = ROOT / name
            if extra.is_file():
                zf.write(extra, name)
    print(f"Built {archive}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
