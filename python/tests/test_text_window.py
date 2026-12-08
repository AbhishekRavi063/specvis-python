"""Design E: no text (and no circle) is ever drawn in the stimulus window.

Lab PC, 8 Dec 2026 (tools/text_timing_probe.py): one TextStim in the useFBO=True stimulus
window slowed every later frame to ~5.5 ms (a 48-frame "200 ms" patch: ~265 ms). Text in a
second window that was then closed left the stimulus window at 4.161 ms. This checks the
backend's bookkeeping with a FAKE PsychoPy (no window is opened, nothing is timed): which
window each text/circle is made in, that the text window is closed before the stimulus
window is used again, and that keys still come back. It says nothing about the real
screen's timing; only a run on the lab PC can."""

from __future__ import annotations

import pathlib
import sys
import types

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from specvis.console import use_utf8_console  # noqa: E402

use_utf8_console()

ok = True


def require(condition: bool, what: str) -> None:
    global ok
    print(("  ok    " if condition else "  FAIL  ") + what)
    ok = ok and bool(condition)


# -- a fake psychopy: records what is made in which window -------------------------
LOG = []                     # (event, window name, ...)
KEYS = []                    # keys the next getKeys / waitKeys returns


class FakeHandle:
    def __init__(self, win):
        self.win = win

    def activate(self):
        LOG.append(("activate", self.win.name))


class FakeWindow:
    count = 0

    def __init__(self, **kw):
        FakeWindow.count += 1
        self.name = "stimulus" if FakeWindow.count == 1 else f"text{FakeWindow.count - 1}"
        self.kw = kw
        self.size = np.array(kw["size"])
        self.useFBO = kw["useFBO"]
        self.mouseVisible = True
        self.contentScaleFactor = 1.0
        self.closed = False
        self.winHandle = FakeHandle(self)
        self.backgroundImage = None
        self.t = 0.0
        LOG.append(("open", self.name, kw["fullscr"], kw["useFBO"]))

    def flip(self, clearBuffer=True):
        assert not self.closed, f"flip on closed {self.name}"
        LOG.append(("flip", self.name))
        self.t += 1 / 240.0
        return self.t

    def clearBuffer(self):
        pass

    def callOnFlip(self, f, *a):
        pass

    def close(self):
        self.closed = True
        LOG.append(("close", self.name))


class FakeStim:
    def __init__(self, win, *a, **kw):
        assert not win.closed, f"{type(self).__name__} made in closed {win.name}"
        self.win = win
        self.text = kw.get("text", "")
        LOG.append(("make", type(self).__name__, win.name))

    def draw(self):
        assert not self.win.closed
        LOG.append(("draw", type(self).__name__, self.win.name))


class TextStim(FakeStim):
    pass


class Circle(FakeStim):
    pass


class Line(FakeStim):
    pass


class ImageStim(FakeStim):
    pass


class Clock:
    def reset(self):
        pass

    def getTime(self):
        return 0.0


def get_keys(keyList=None, timeStamped=None, **kw):
    if KEYS:
        k = KEYS.pop(0)
        return [(k, 0.1)] if timeStamped else [k]
    return []


def wait_keys(keyList=None, **kw):
    return [KEYS.pop(0) if KEYS else keyList[0]]


psychopy = types.ModuleType("psychopy")
visual = types.ModuleType("psychopy.visual")
event = types.ModuleType("psychopy.event")
core = types.ModuleType("psychopy.core")
visual.Window, visual.TextStim, visual.Circle = FakeWindow, TextStim, Circle
visual.Line, visual.ImageStim = Line, ImageStim
event.getKeys, event.waitKeys, event.clearEvents = get_keys, wait_keys, lambda: None
core.Clock = Clock
psychopy.visual, psychopy.event, psychopy.core = visual, event, core
sys.modules.update({"psychopy": psychopy, "psychopy.visual": visual,
                    "psychopy.event": event, "psychopy.core": core})

from specvis.stimulus import psychopy_backend as pb  # noqa: E402
from specvis.stimulus.backend import Mark, Texture  # noqa: E402

b = pb.PsychoPyBackend(screen=0, fullscreen=True)
b.open(1920, 1080, 0.353)
fix = ((960.0, 540.0), 20.0)
patch = [Texture(np.full((40, 40), 0.4), (700.0, 500.0))]


def made_in(name, kinds=("TextStim", "Circle")):
    return [e for e in LOG if e[0] == "make" and e[1] in kinds and e[2] == name]


print("1. text screens go to a second window")
LOG.clear()
key = b.show_screen("Instructions", marks=[Mark((500.0, 500.0), 30.0, "here", "yellow")],
                    keys=("space", "escape"))
require(key == "space", "show_screen still returns the key pressed")
require(not made_in("stimulus"), "no TextStim / Circle made in the stimulus window")
require(len(made_in("text1")) == 3, "text, circle and its label made in the text window")
opened = [e for e in LOG if e[0] == "open"]
require(opened == [("open", "text1", False, pb.TEXT_WINDOW_FBO)],
        "one text window: not fullscreen, no FBO")
require(b._text_win.kw["size"] == (1920, 1080) and b._text_win.kw["screen"] == 0,
        "same size and screen as the stimulus window (circles land where they did)")
require(("activate", "text1") in LOG, "the text window is given the keyboard")

print("2. text screens one after another share the window")
LOG.clear()
KEYS[:] = ["p"]
require(b.show_screen("Next", keys=("space", "p")) == "p", "the next screen's key comes back")
for _ in range(5):                        # the head-positioning screen, every 100 ms
    b.show_status("Move closer", [Mark((960.0, 540.0), 40.0, "", "green")], 100.0)
b.show_message("Pause", 500.0, fixation=fix)
require(not [e for e in LOG if e[0] == "open"], "no new window for screens that follow")
require(len(made_in("text1", ("Circle",))) == 1 and len(made_in("text1", ("TextStim",))) == 4,
        "show_status builds its text and circle once (cached), show_message its own text")
require(not [e for e in LOG if e[1:2] == ("stimulus",) or (len(e) > 2 and e[2] == "stimulus")],
        "the stimulus window is not touched while text is up")
require(sum(1 for e in LOG if e == ("flip", "text1")) >= 120,
        "show_message still counts frames (500 ms at 240 Hz = 120 flips)")

print("3. using the stimulus window closes the text window first")
LOG.clear()
report = b.present_train(patch, 0, 48, fixation=fix)
names = [e for e in LOG if e[0] in ("close", "activate") or e == ("flip", "stimulus")]
require(names[:3] == [("close", "text1"), ("activate", "stimulus"), ("flip", "stimulus")],
        "closed, keyboard back to the stimulus window, one flip -- before the patch")
require(b._text_win is None and report.frames_presented == 48, "then the 48-frame patch")
require(not made_in("stimulus"), "still no text or circle in the stimulus window")
require(report.timing_columns()["shown_ms"] != "" and "median_frame_ms" in report.timing_columns(),
        "the patch still reports shown_ms / median_frame_ms")
LOG.clear()
b.show_message("Again", 100.0)
KEYS[:] = ["space"]                       # the fake clock never runs out: press a key
k = b.wait_for_key(["space"], 50.0, fixation=fix)
require([e for e in LOG if e[0] == "open"] == [("open", "text2", False, pb.TEXT_WINDOW_FBO)]
        and ("close", "text2") in LOG and k[0] == "space", "wait_for_key also closes the text window first")
require(b.text_windows_opened == 2, "opened twice in all (once per run of text screens)")

print("4. reading the size does not end a text screen")
b.show_screen("Hold")
_ = b.size_px
require(b._text_win is not None, "size_px leaves the text window open")
b.close()
require(b._text_win is None and b._win is None, "close() closes both windows")

print("5. the source: TextStim / Circle only in the text-window methods")
src = (pathlib.Path(pb.__file__)).read_text(encoding="utf-8")
for name in ("show_screen", "show_status", "show_message"):
    start = src.index(f"    def {name}(")
    end = src.find("\n    def ", start + 10)
    body = src[start:end if end > 0 else None]
    require("self._text_window()" in body and "self._require_window()" not in body,
            f"{name} draws in the text window")
outside = [ln for ln in src.splitlines() if ("TextStim(" in ln or "Circle(" in ln)]
require(len(outside) == 7, f"7 TextStim/Circle calls, all in those three methods ({len(outside)})")
code = "\n".join(ln.split("#")[0] for ln in src.splitlines())
require("ImageText" not in code and "hold_until_key" not in code,
        "no ImageText, no hold_until_key (both flicker on the lab screen)")

print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
