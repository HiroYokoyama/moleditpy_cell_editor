import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
for entry in (str(ROOT), str(ROOT / ".pkgs")):
    if entry not in sys.path:
        sys.path.insert(0, entry)


def _ensure_display() -> None:
    # The GUI smoke tests run headless on the offscreen platform.  A real
    # GL context (needed only to exercise screen projection interactively)
    # can be requested with CELL_EDITOR_TEST_XCB=1, which starts Xvfb.
    if os.environ.get("QT_QPA_PLATFORM") or os.environ.get("DISPLAY"):
        return
    if os.environ.get("CELL_EDITOR_TEST_XCB") and os.path.exists("/usr/bin/Xvfb"):
        try:
            subprocess.Popen(
                ["/usr/bin/Xvfb", ":99", "-screen", "0", "1280x1024x24"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(1.0)
            os.environ["DISPLAY"] = ":99"
            os.environ["QT_QPA_PLATFORM"] = "xcb"
            return
        except OSError:
            pass
    os.environ["QT_QPA_PLATFORM"] = "offscreen"


_ensure_display()
