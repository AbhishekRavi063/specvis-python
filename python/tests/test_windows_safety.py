"""Two rules that only break on the Windows lab PC, checked on any machine.

1. Every text file is opened with ``encoding="utf-8"``. Windows otherwise uses its old code
   page (cp1252): the practice's "Seen ✓" in trials.csv crashed the save at the end of
   Block 1, and presets with "—" and "°" came back garbled (lab PC, 7 Dec 2026). The Mac
   uses UTF-8 anyway, so only a check like this one catches it here.
2. No PsychoPy ``TextStim`` / ``TextBox2`` in the test window. On the lab PC (Intel UHD 630,
   240 Hz, grey 0.353 background) drawing one ONCE made every later frame ~5.7 ms instead
   of 4.17 for the rest of the session: Block 1's 200 ms patch lasted ~280 ms, 30 Hz flicker
   ran at ~22 Hz. Text is drawn by ``psychopy_backend.ImageText`` instead.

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

print("2. no PsychoPy TextStim / TextBox2 in the test window")
where = [HERE / "specvis" / "stimulus" / "psychopy_backend.py",
         *sorted((HERE / "specvis" / "procedure").rglob("*.py")), *sorted(HERE.glob("run_*.py"))]
hits = []
for path in where:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            if name in ("TextStim", "TextBox2"):
                hits.append(f"{path.relative_to(HERE)}:{node.lineno}")
require(not hits, "none in psychopy_backend.py, procedure/ or run_*.py (use ImageText)"
        + ("" if not hits else ": " + ", ".join(hits)))

print("3. slow frames are visible in the data")
sys.path.insert(0, str(HERE))
from specvis.stimulus.backend import PresentationReport, frame_timing_summary  # noqa: E402

# Block 1's 200 ms patch at 240 Hz = 48 frames; the lab PC after a TextStim: 5.7 ms each.
good = PresentationReport(48, 0, 240.0, 0, [1000 / 240] * 47)
slow = PresentationReport(48, 0, 240.0, 0, [5.7] * 47)
require(abs(good.shown_ms - 200.0) < 0.1 and good.late_frames == 0
        and abs(good.median_frame_ms - 4.167) < 0.01, f"a good patch: {good.timing_columns()}")
require(slow.dropped_frames == 0 and slow.late_frames == 47 and abs(slow.shown_ms - 273.6) < 0.1,
        f"the lab PC's slow patch: 0 'dropped', but {slow.late_frames} late and "
        f"{slow.shown_ms:.0f} ms on screen")
rows = [good.timing_columns(), {"median_frame_ms": ""}] + [slow.timing_columns()] * 3
s = frame_timing_summary(rows, 240.0)
require(s["slow"] is True and s["patches"] == 4 and s["patches_slow"] == 3
        and "SLOW" in s.get("note", ""), f"session.json flags the run: {s}")
require(frame_timing_summary([good.timing_columns()] * 3, 240.0)["slow"] is False,
        "and not a good one")
require(frame_timing_summary([], 240.0)["patches"] == 0, "no patches: no crash")

print("4. on-screen text: one picture per text, refilled; grey; no mask")
# Lab PC, 7 Dec 2026 evening: the first ImageText made a new ImageStim (2 new GPU
# textures) each time the text changed -- every 100 ms on the head-positioning screen --
# and with the flat-field on the whole screen flickered grey with no text visible.
import numpy as np  # noqa: E402
from psychopy import event, visual  # noqa: E402
from specvis.stimulus import psychopy_backend as pb  # noqa: E402
from specvis.stimulus.backend import Mark  # noqa: E402

made = []


class FakeStim:
    def __init__(self, win=None, image=None, **kw):
        made.append(self)
        self.image, self.kw, self.images = image, kw, [image]
        self.__dict__.update({k: v for k, v in kw.items() if k != "image"})

    def __setattr__(self, name, value):
        if name == "image" and "images" in self.__dict__:
            self.images.append(value)
        object.__setattr__(self, name, value)

    def draw(self):
        pass


class FakeWin:
    size = (1920, 1080)
    color = (-0.294, -0.294, -0.294)
    winHandle = None
    flips = 0

    def flip(self, clearBuffer=True):
        FakeWin.flips += 1


class FakeFlatField:
    size = (1920, 1080)

    def background_levels(self):
        return np.full((1080, 1920), 90.0)


real = visual.ImageStim, visual.Circle, event.getKeys
visual.ImageStim = FakeStim
visual.Circle = FakeStim
event.getKeys = lambda *a, **k: []
try:
    for flat in (False, True):
        made.clear()
        b = pb.PsychoPyBackend(fullscreen=False)
        b._win, b._scale, b._measured_refresh, b._plain_value = FakeWin(), 1.0, 240.0, -0.294
        if flat:
            b._flat_field, b._background_stim, b._crops, b._dirty = \
                FakeFlatField(), FakeStim(), {}, []
            made.clear()
        marks = [Mark((700.0, 500.0), 30.0, "L", "lime"), Mark((1200.0, 500.0), 30.0, "R", "red")]
        for i in range(25):                       # 2.5 s of the positioning screen
            b.show_status(f"Distance {590 + i} mm  Keep still", marks, 10.0)
        texts = [s for s in made if not hasattr(s, "radius") and "lineWidth" not in s.kw]
        status = b._status_cache["text"]
        require(status.stims_made == 1 and status.renders == 25,
                f"flat-field {'on' if flat else 'off'}: the status text is ONE ImageStim, "
                f"refilled {status.renders} times for 25 different texts")
        require(len(texts) == 3, f"  {len(texts)} text ImageStims in all (status + 2 labels)")
        imgs = [im for s in texts for im in s.images]
        require(all(np.ndim(im) == 2 for im in imgs) and not any("mask" in s.kw for s in texts),
                "  every text picture is grey (2-D) with no mask, like the patches")
        if flat:
            req = b._text(b._win, text="x", height=20)
            req.draw()
            box = np.flipud(made[-1].images[-1])       # back to top row first
            bare = box[req._alpha == 0]
            require(bare.size and np.allclose(bare, 90 / 255 * 2 - 1)
                    and box[req._alpha == 1].min() == 1.0,
                    "  the box is the flat-field's own values where there are no letters")
finally:
    visual.ImageStim, visual.Circle, event.getKeys = real

masks = []
for node in ast.walk(ast.parse((HERE / "specvis/stimulus/psychopy_backend.py").read_text(encoding="utf-8"))):
    if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "ImageStim":
        if any(k.arg == "mask" for k in node.keywords):
            masks.append(node.lineno)
require(not masks, "no ImageStim with a mask in psychopy_backend.py"
        + (f": lines {masks}" if masks else ""))

print("\n" + ("ALL OK" if ok else "SOME CHECKS FAILED"))
sys.exit(0 if ok else 1)
