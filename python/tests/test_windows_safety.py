"""Two rules that only break on the Windows lab PC, checked on any machine.

1. Every text file is opened with ``encoding="utf-8"``. Windows otherwise uses its old code
   page (cp1252): the practice's "Seen ✓" in trials.csv crashed the save at the end of
   Block 1, and presets with "—" and "°" came back garbled (lab PC, 7 Dec 2026). The Mac
   uses UTF-8 anyway, so only a check like this one catches it here.
2. Printed output is UTF-8 too: a bare print() of "Seen ✓" crashed with UnicodeEncodeError
   when a script was started without PYTHONUTF8 (lab, 8 Dec 2026). Every run_*.py calls
   ``specvis.console.use_utf8_console()`` first.

(The 7 Dec "no TextStim" rule is NOT here: its replacement, ImageText, made the lab screen
flicker grey (bisected 8 Dec), so this branch keeps TextStim until a tested fix exists.)

Run: .venv/bin/python tests/test_windows_safety.py
"""

from __future__ import annotations

import ast
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parents[1]
ok = True


def require(condition, what: str) -> None:
    global ok
    print(("  ok   " if condition else "  FAIL ") + what)
    ok = ok and bool(condition)


def sources():
    for folder in ("specvis", "tools", "tests"):
        yield from sorted((HERE / folder).rglob("*.py"))
    yield from sorted(HERE.glob("*.py"))


def _const(node) -> str:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def text_opens_without_encoding(tree: ast.AST):
    """Calls that open a text file without saying the encoding."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        kw = {k.arg for k in node.keywords}
        if "encoding" in kw or None in kw:          # encoding given, or **kwargs
            continue
        f = node.func
        name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
        mode = ""
        if name == "open" and isinstance(f, ast.Name):            # open(path, mode)
            if len(node.args) >= 2:
                mode = _const(node.args[1])
        elif name == "open" and isinstance(f, ast.Attribute):     # path.open(mode)
            base = f.value
            # only pathlib-style opens: skip backend.open(w, h, grey), Image.open, os.open
            if isinstance(base, ast.Name) and base.id in ("Image", "os", "webbrowser", "backend",
                                                         "b", "obs", "observer", "self"):
                continue
            if node.args and not _const(node.args[0]):
                continue                     # not a mode string: backend.open(w, h, grey)
            if node.args:
                mode = _const(node.args[0])
        elif name in ("read_text", "write_text"):
            pass
        else:
            continue
        for k in node.keywords:
            if k.arg == "mode":
                mode = _const(k.value)
        if "b" in mode:
            continue
        yield node.lineno, name


print("1. every text file is opened as UTF-8")
bad = []
for path in sources():
    if path.name == pathlib.Path(__file__).name:
        continue
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    bad += [f"{path.relative_to(HERE)}:{line} {what}()" for line, what in
            text_opens_without_encoding(tree)]
require(not bad, "no open() / read_text() / write_text() without encoding="
        + ("" if not bad else "\n         " + "\n         ".join(bad)))

print("2. printed output is UTF-8 too")
missing = [p.name for p in sorted(HERE.glob("run_*.py"))
           if p.name != "run_tests.py" and "use_utf8_console()" not in p.read_text(encoding="utf-8")]
require(not missing, "every run_*.py calls use_utf8_console()"
        + ("" if not missing else ": missing in " + ", ".join(missing)))
import os  # noqa: E402
import subprocess  # noqa: E402

env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
env["PYTHONIOENCODING"] = "cp1252"          # the Windows console's old code page
snippet = ("import sys; sys.path.insert(0, %r); print('Seen \\u2713')" % str(HERE))
plain = subprocess.run([sys.executable, "-c", snippet], env=env, capture_output=True)
fixed = subprocess.run([sys.executable, "-c", snippet.replace(
    "print(", "from specvis.console import use_utf8_console; use_utf8_console(); print(")],
    env=env, capture_output=True)
require(plain.returncode != 0 and b"UnicodeEncodeError" in plain.stderr,
        "without it, printing 'Seen \u2713' under cp1252 crashes (the lab's error)")
require(fixed.returncode == 0 and "Seen \u2713".encode("utf-8") in fixed.stdout,
        "with use_utf8_console() it prints, as UTF-8")

print("\n" + ("ALL OK" if ok else "SOME CHECKS FAILED"))
sys.exit(0 if ok else 1)
