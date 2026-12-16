"""16 Dec 2026 (Aflah): the person may fall asleep during a block. When the eye tracker
has not seen the eye for 10 s the test PAUSES (it is not stopped) and tells the
operator; SPACE goes on, the cancel key stops and saves.

No window, no tracker: a made-up eye that "falls asleep" and wakes when the operator's
pause screen comes up. Time is counted in the waits the test asks for, so this runs at
full speed. Whether the real Tobii and the lab screen behave is for the lab PC.

Run:  python tests/test_eye_lost_pause.py
"""

import dataclasses
import math
import os
import pathlib
import random
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from specvis.procedure import flicker as fl  # noqa: E402
from specvis.procedure.fixation import FIX_TRACKER, FixationMonitor  # noqa: E402
from specvis.procedure.perimetry import (PerimetrySettings, results_text,  # noqa: E402
                                         run_perimetry)
from specvis.procedure.session import SessionError  # noqa: E402
from specvis.stimulus.backend import NullBackend  # noqa: E402

ok = True


def require(condition, what: str) -> None:
    global ok
    print(("  ok    " if condition else "  FAIL  ") + what)
    ok = ok and bool(condition)


class Eye(FixationMonitor):
    """On the + while awake; not seen at all while asleep."""

    kind = FIX_TRACKER
    watches_gaze = True

    def __init__(self):
        super().__init__()
        self._asleep, self.slept = False, []        # (from, to) times asleep

    @property
    def asleep(self):
        return self._asleep

    @asleep.setter
    def asleep(self, value):
        now = time.perf_counter()
        if value and not self._asleep:
            self.slept.append([now, math.inf])
        elif not value and self._asleep:
            self.slept[-1][1] = now
        self._asleep = value

    def current(self):
        return None if self.asleep else (0.0, 0.0)

    def between(self, t0, t1):
        return [None] if any(a <= t1 and b >= t0 for a, b in self.slept) else [(0.0, 0.0)]

    def describe(self):
        return "made-up eye (test)"


class Screen(NullBackend):
    """Falls asleep after ``sleep_after`` patches; the pause screen wakes them (or, with
    ``operator`` = the cancel key, the operator stops). Asleep = no answer; awake = the
    right stripe direction in Blocks 2/3, a press in Block 1."""

    def __init__(self, eye, sleep_after=3, operator="space"):
        super().__init__(refresh_hz=240.0)
        self.eye, self.sleep_after, self.operator = eye, sleep_after, operator
        self.n, self.screens, self.answer_waits = 0, [], 0

    def present_train(self, polarities, fpr, total, fixation=None, response_keys=()):
        r = super().present_train(polarities, fpr, total, fixation, response_keys)
        self.n += 1
        if self.n == self.sleep_after:
            self.eye.asleep = True
        if not self.eye.asleep:
            r.keys = [("left" if "left" in response_keys else "space", 500.0)]
        return r

    def wait_for_key(self, keys, timeout_ms, fixation=None, clear_events=True):
        if "left" in keys:
            self.answer_waits += 1
            if timeout_ms is None and self.eye.asleep:
                raise RuntimeError("waited forever for a sleeping person")
            if not self.eye.asleep:
                return "left", 300.0
        return None, None

    def show_screen(self, text, marks=(), keys=("space",)):
        self.screens.append(text)
        if text.startswith("PAUSED: the eye has not been seen"):
            self.eye.asleep = False                    # the operator wakes them
            return self.operator if self.operator in keys else keys[0]
        return keys[0]


def paused(screen):
    return [t for t in screen.screens if t.startswith("PAUSED: the eye has not been seen")]


# ------------------------------------------------------------------ 1. the setting
print("1. the setting")
require(PerimetrySettings().eye_lost_pause_s == 10.0 and fl.FlickerSettings().eye_lost_pause_s
        == 10.0, "10 s by default in Block 1 and Blocks 2/3")
for bad in (lambda: PerimetrySettings(eye_lost_pause_s=-1).validate(),
            lambda: dataclasses.replace(fl.FlickerSettings(), eye_lost_pause_s=-1).validate()):
    try:
        bad()
        require(False, "a negative pause time is refused")
    except SessionError:
        require(True, "a negative pause time is refused")


# ------------------------------------------------------------- 2. Blocks 2 and 3
print("2. Blocks 2/3: asleep while the forced choice waits for an answer")


def run_block2(screen, eye, **kw):
    s = dataclasses.replace(fl.FlickerSettings(), setup=False, fixation_monitoring="none",
                            practice_trials=0, practice_pass=0, frequencies=(30.0,),
                            break_every=0, **kw)
    screen.open(1920, 1080, 0.5)
    return fl.run_flicker(s, screen, rng=random.Random(2), show_instructions=False,
                          fixation_monitor=eye)


eye = Eye()
scr = Screen(eye, sleep_after=3)
out = run_block2(scr, eye)
require(len(paused(scr)) == 1 and "10 s" in paused(scr)[0] and "SPACE" in paused(scr)[0],
        f"one pause, after 10 s, telling the operator (SPACE goes on): "
        f"{paused(scr)[0][:60] if paused(scr) else 'none'!r}")
require(not out.aborted and out.counts.get("eye_lost_pauses") == 1,
        "the block was not stopped; the pause is counted")
marked = [r for r in out.rows if "EYE_LOST_PAUSE" in r["note"]]
require(len(marked) == 1 and marked[0]["counts"] == 0 and "FIXATION_BREAK" in marked[0]["note"],
        "the trial they slept through is marked EYE_LOST_PAUSE, does not count, and is repeated")
require(any(r["counts"] for r in out.rows[out.rows.index(marked[0]) + 1:]),
        "after SPACE the block goes on with counted trials")
require("PAUSED 1 time(s)" in fl.results_text(out), "the results say it paused once")

eye = Eye()
scr = Screen(eye, sleep_after=3, operator="escape")
out = run_block2(scr, eye)
require(out.aborted and len(paused(scr)) == 1,
        "the cancel key on the pause screen stops (and saves) the block")

eye = Eye()
scr = Screen(eye, sleep_after=10 ** 6)
out = run_block2(scr, eye)
require(not paused(scr) and not out.counts.get("eye_lost_pauses")
        and "No pauses" in fl.results_text(out), "awake throughout: never pauses")

eye = Eye()
scr = Screen(eye, sleep_after=10 ** 6)
eye.asleep = False
try:
    s = dataclasses.replace(fl.FlickerSettings(), setup=False, fixation_monitoring="none",
                            practice_trials=0, practice_pass=0, frequencies=(30.0,),
                            break_every=0, eye_lost_pause_s=0)
    scr.open(1920, 1080, 0.5)
    fl.run_flicker(s, scr, rng=random.Random(2), show_instructions=False, fixation_monitor=eye)
    require(scr.answer_waits == 0 or not paused(scr), "0 = never pause")
except RuntimeError as e:
    require(False, f"0 = never pause ({e})")


class Blink(Eye):
    """Blinks: the eye is lost for one check in every three, then seen again."""

    def __init__(self):
        super().__init__()
        self.k = 0

    def current(self):
        self.k += 1
        return None if self.k % 3 == 0 else (0.0, 0.0)


eye = Blink()
scr = Screen(eye, sleep_after=10 ** 6)
out = run_block2(scr, eye)
require(not paused(scr), "blinks (the eye lost for a moment, then back) never pause")


# ------------------------------------------------------------------ 3. Block 1
print("3. Block 1: asleep while the patch waits for the eye on the +")


class B1Screen(Screen):
    def wait_for_key(self, keys, timeout_ms, fixation=None, clear_events=True):
        return None, None


eye = Eye()
scr = B1Screen(eye, sleep_after=40)          # after the practice
scr.open(1920, 1080, 0.5)
s = PerimetrySettings(participant_id="SLEEP", eye="R", screen_width_mm=542.3,
                      screen_height_mm=305.0, viewing_distance_mm=600.0,
                      extent="24-2 within 9", fixation_monitoring="mouse", dithering=False)
o = run_perimetry(s, scr, rng=random.Random(4), show_instructions=False, fixation_monitor=eye)
require(len(paused(scr)) >= 1 and "10 s" in paused(scr)[0],
        f"Block 1 pauses ({len(paused(scr))} time(s)) instead of waiting silently")
require(not o.aborted and o.counts.get("eye_lost_pauses") == len(paused(scr)),
        "Block 1 was not stopped; the pauses are counted")
require("PAUSED" in results_text(o), "Block 1's results say it paused")

print()
print("ALL OK" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
