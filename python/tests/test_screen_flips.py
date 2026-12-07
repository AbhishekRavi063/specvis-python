"""A screen that stands still must still be flipped every frame.

Lab PC, 7 Dec 2026 (Intel UHD 630, 1920 x 1080 at 240 Hz): the instructions screen was
drawn, flipped ONCE, and then left standing while ``event.waitKeys()`` blocked. The whole
screen flickered grey and the white text was invisible; pressing SPACE moved to the head-
positioning screen, which flips every frame, and that one was steady. A window has two
buffers and one flip fills only one of them, so anything on the PC that presents the two
in turn (a game overlay, desktop composition, HDR, variable refresh) shows the picture and
bare grey in alternation.

So: every screen that waits for a key keeps flipping, and nothing calls
``event.waitKeys()`` any more. Both are checked here, without a screen.

Run: .venv/bin/python tests/test_screen_flips.py
"""

from __future__ import annotations

import ast
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
ok = True


def require(condition, what: str) -> None:
    global ok
    print(("  ok   " if condition else "  FAIL ") + what)
    ok = ok and bool(condition)


# -- 1. nothing blocks on waitKeys ------------------------------------------------

print("1. no event.waitKeys(): a blocked screen is a screen that stops flipping")


def sources():
    for folder in ("specvis", "tools"):
        yield from sorted((HERE / folder).rglob("*.py"))
    yield from sorted(HERE.glob("*.py"))


#: Standalone measuring tools, run by hand with no participant and no timed stimulus;
#: their screens may block. Everything that a test session shows must not.
ALLOWED = {"calibrate_photometer.py", "uniformity_targets.py", "flicker_probe.py"}

blocking = []
for path in sources():
    if path.name in ALLOWED:
        continue
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "waitKeys":
            blocking.append(f"{path.relative_to(HERE)}:{node.lineno}")
require(not blocking, "no waitKeys in the test session's code"
        + (f": {blocking}" if blocking else ""))


# -- 2. show_screen keeps flipping ------------------------------------------------

print("2. show_screen keeps flipping while it waits")

import numpy as np  # noqa: E402
from psychopy import event, visual  # noqa: E402
from specvis.stimulus import psychopy_backend as pb  # noqa: E402

FRAMES_BEFORE_KEY = 10


class FakeStim:
    def __init__(self, win=None, image=None, **kw):
        self.image, self.kw, self.draws = image, kw, 0
        self.__dict__.update({k: v for k, v in kw.items() if k != "image"})

    def draw(self):
        self.draws += 1


class FakeLine(FakeStim):
    pass


class FakeWin:
    size = (1920, 1080)
    color = (-0.294, -0.294, -0.294)
    winHandle = None

    def __init__(self):
        self.clears = 0
        self.kept = []              # clearBuffer of every flip, in order

    def flip(self, clearBuffer=True):
        self.kept.append(bool(clearBuffer))
        return 0.0

    def clearBuffer(self):
        self.clears += 1


class FakeFlatField:
    size = (1920, 1080)

    def background_levels(self):
        return np.full((1080, 1920), 90.0)


def backend(flat: bool):
    b = pb.PsychoPyBackend(fullscreen=False)
    b._win, b._scale, b._measured_refresh, b._plain_value = FakeWin(), 1.0, 240.0, -0.294
    if flat:
        b._flat_field, b._background_stim, b._crops, b._dirty = \
            FakeFlatField(), FakeStim(), {}, []
    return b


real = visual.ImageStim, visual.Circle, visual.Line, event.getKeys, event.clearEvents
visual.ImageStim = visual.Circle = FakeStim
visual.Line = FakeLine
cleared = []
event.clearEvents = lambda *a, **k: cleared.append(True)
try:
    for flat in (False, True):
        name = "flat-field on " if flat else "flat-field off"
        calls = {"n": 0}

        def getKeys(keyList=None, **kw):
            calls["n"] += 1
            return ["space"] if calls["n"] > FRAMES_BEFORE_KEY else []

        event.getKeys = getKeys
        cleared.clear()
        b = backend(flat)
        key = b.show_screen("Press SPACE to begin")
        win = b._win
        require(key == "space", f"{name}: returns the key pressed")
        require(len(win.kept) == FRAMES_BEFORE_KEY + 1,
                f"{name}: flipped {len(win.kept)} times for {FRAMES_BEFORE_KEY} waiting "
                f"frames, not once")
        require(cleared == [True],
                f"{name}: earlier key presses are dropped once, as waitKeys did")
        if flat:
            require(not any(win.kept),
                    f"{name}: every flip keeps the frame buffer (it holds the background)")
            require(win.clears == 0, f"{name}: the kept background is never cleared")
        else:
            require(all(win.kept),
                    f"{name}: every flip clears, and the picture is drawn again")
finally:
    visual.ImageStim, visual.Circle, visual.Line, event.getKeys, event.clearEvents = real


# -- 3. the picture is really redrawn on each cleared frame -----------------------

print("3. with the buffer cleared, the picture is drawn again for every frame")

visual.ImageStim = visual.Circle = FakeStim
visual.Line = FakeLine
drawn = {"n": 0}


def counting_getKeys(keyList=None, **kw):
    drawn["n"] += 1
    return ["space"] if drawn["n"] > FRAMES_BEFORE_KEY else []


event.getKeys = counting_getKeys
event.clearEvents = lambda *a, **k: None
try:
    b = backend(False)
    made = []

    class Counting(FakeStim):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            made.append(self)

    visual.ImageStim = visual.Circle = Counting
    b.show_screen("Press SPACE to begin")
    total = sum(s.draws for s in made)
    require(total >= FRAMES_BEFORE_KEY,
            f"the text was drawn {total} times for {FRAMES_BEFORE_KEY + 1} frames")
finally:
    visual.ImageStim, visual.Circle, visual.Line, event.getKeys, event.clearEvents = real

print("\n" + ("ALL OK" if ok else "SOME CHECKS FAILED"))
sys.exit(0 if ok else 1)
