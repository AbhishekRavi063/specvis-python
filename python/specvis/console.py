"""Printed output as UTF-8, whatever the console's code page.

Windows' console uses an old code page (cp1252) unless ``PYTHONUTF8=1`` is set: a bare
print() of the practice feedback "Seen ✓" (run_test_process.py's trial line) crashed with
UnicodeEncodeError on the lab PC when the script was started without specvis.bat
(lab, 8 Dec 2026). File reading and writing already give ``encoding="utf-8"``; this covers
stdout and stderr. The app reads the test process's output as UTF-8.
"""

from __future__ import annotations

import sys


def use_utf8_console() -> None:
    """Make stdout and stderr write UTF-8; characters a console cannot show become '?'
    instead of stopping the program."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):      # replaced streams (tests, IDEs)
            pass
