"""16 Dec 2026 (lab): the + in Blocks 2/3 behaves like Block 1's.

- After each patch the + turns GREEN = "answer now" (no text to read: reading moved the
  eye off the +); back to white after the answer. Also in the practice.
- With an eye tracker the + turns RED while the eye is off it, and the next patch waits
  until the eye is back on the +. After 10 s off the + (eye seen) the block PAUSES for
  the operator (Aflah, 16 Dec: trials ran on while the gaze was out).
- Blinks and a missing eye for a moment never pause.

No window, no tracker: made-up eyes. Time is counted in the waits the test asks for.
Run:  python tests/test_flicker_plus_colours.py
"""

import dataclasses
import os
import pathlib
import random
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from specvis.procedure import flicker as fl  # noqa: E402
from specvis.procedure.fixation import FIX_TRACKER, FixationMonitor  # noqa: E402
from specvis.stimulus.backend import NullBackend  # noqa: E402

ok = True


def require(condition, what: str) -> None:
    global ok
    print(("  ok    " if condition else "  FAIL  ") + what)
    ok = ok and bool(condition)


class Eye(FixationMonitor):
    """Gaze from ``script(k)``, k = the number of live checks so far."""

    kind = FIX_TRACKER
    watches_gaze = True

    def __init__(self, script=lambda k: (0.0, 0.0)):
        super().__init__()
        self.script, self.k, self.patch_k = script, 0, []

    def current(self):
        self.k += 1
        return self.script(self.k)

    def between(self, t0, t1):
        return [(0.0, 0.0)]

    def describe(self):
        return "made-up eye (test)"


class Screen(NullBackend):
    """Answers only after the patch (so the answer wait runs); records the + colour."""

    def __init__(self, eye):
        super().__init__(refresh_hz=240.0)
        self.eye, self._colour, self.colours, self.answer_colours = eye, "white", [], []
        self.train_at_k = []

    @property
    def fixation_colour(self):
        return self._colour

    @fixation_colour.setter
    def fixation_colour(self, value):
        if value != self._colour:
            self.colours.append(value)
        self._colour = value

    def present_train(self, polarities, fpr, total, fixation=None, response_keys=()):
        self.train_at_k.append(self.eye.k if self.eye else 0)
        return super().present_train(polarities, fpr, total, fixation, response_keys)

    def wait_for_key_watching(self, keys, timeout_ms, fixation=None, clear_events=True,
                              on_frame=None):
        if "left" in keys:
            if on_frame:
                on_frame()
            self.answer_colours.append(self._colour)
            return "left", 300.0
        return None, None

    def wait_for_key(self, keys, timeout_ms, fixation=None, clear_events=True):
        if "left" in keys:
            self.answer_colours.append(self._colour)
            return "left", 300.0
        return None, None

    def show_screen(self, text, marks=(), keys=("space",)):
        self.screens.append(text)
        if text.startswith("PAUSED: the eye has been off"):
            self.eye.script = lambda k: (0.0, 0.0)          # looks back at the +
        return keys[0]


def run(screen, eye, **kw):
    kw = dict(dict(break_every=0), **kw)
    s = dataclasses.replace(fl.FlickerSettings(), setup=False, fixation_monitoring="none",
                            practice_trials=0, practice_pass=0, frequencies=(30.0,), **kw)
    screen.open(1920, 1080, 0.5)
    return fl.run_flicker(s, screen, rng=random.Random(2), show_instructions=False,
                          fixation_monitor=eye)


print("1. the settings and the instructions")
d = fl.FlickerSettings()
require(d.fixation_feedback and d.answer_cue_colour == "green"
        and d.fixation_off_colour == "red", "red + and green answer cue on by default")
t = fl.task_text(d)
require("turns GREEN, answer" in t and "turns RED" in t,
        "the person is told: green = answer, red = look back at the +")

print("2. green + after each patch = answer now; white again after the answer")
eye = Eye()
scr = Screen(eye)
out = run(scr, eye)
require(scr.answer_colours and all(c == "green" for c in scr.answer_colours),
        f"green during every answer wait ({len(scr.answer_colours)} answers)")
require(scr.fixation_colour == "white", "white again at the end")
require("red" not in scr.colours, "eye on the + all the time: never red")

print("3. eye off the + before a patch: red +, the patch waits until it is back")
eye = Eye(lambda k: (8.0, 0.0) if k <= 30 else (0.0, 0.0))
scr = Screen(eye)
out = run(scr, eye)
require("red" in scr.colours, "the + turned red")
require(scr.train_at_k and scr.train_at_k[0] > 30,
        f"the first patch came only after the eye was back (check {scr.train_at_k[0]})")
require(not any(s.startswith("PAUSED") for s in scr.screens), "a short look away: no pause")

print("4. off the + for 10 s (eye seen): PAUSED for the operator, SPACE goes on")
eye = Eye(lambda k: (8.0, 0.0))
scr = Screen(eye)
out = run(scr, eye)
p = [s for s in scr.screens if s.startswith("PAUSED: the eye has been off")]
require(len(p) == 1 and "10 s" in p[0] and "SPACE" in p[0], "one look-away pause, after 10 s")
require(not out.aborted and out.counts.get("look_away_pauses") == 1,
        "not stopped; the pause is counted")
require("off the + for 10 s" in fl.results_text(out), "the results say it paused")

print("5. blinks (the eye lost for a moment) never pause, never red")
eye = Eye(lambda k: None if k % 3 == 0 else (0.0, 0.0))
scr = Screen(eye)
out = run(scr, eye)
require(not any(s.startswith("PAUSED") for s in scr.screens) and "red" not in scr.colours,
        "no pause, no red")

print("6. no eye tracker: no red, no waiting, but the green answer cue still")
scr = Screen(None)
scr.open(1920, 1080, 0.5)
s = dataclasses.replace(fl.FlickerSettings(), setup=False, fixation_monitoring="none",
                        practice_trials=0, practice_pass=0, frequencies=(30.0,),
                        break_every=0)
out = fl.run_flicker(s, scr, rng=random.Random(2), show_instructions=False)
require("red" not in scr.colours and scr.answer_colours
        and all(c == "green" for c in scr.answer_colours), "green cue, never red")

print("7. cue switched off: the + stays white")
eye = Eye()
scr = Screen(eye)
out = run(scr, eye, answer_cue_colour="")
require(all(c == "white" for c in scr.answer_colours), "white while answering")

print("8. a blink during the patch (eye lost 150 of 500 ms), then a WRONG answer: repeated")


class BlinkEye(Eye):
    """Every patch: 20 samples, the middle 6 missing = a 150 ms blink (a test without a
    screen takes no real time, so the gap is given, not measured)."""

    def between(self, t0, t1):
        return [None if 7 <= i < 13 else (0.0, 0.0) for i in range(20)]

    def longest_gap_ms(self, t0, t1):
        return 150.0


eye = BlinkEye()
scr = Screen(eye)                       # always answers LEFT: about half are wrong
out = run(scr, eye)
blinks = [r for r in out.rows if r["note"].startswith("BLINK")]
require(blinks and all(r["counts"] == 0 and r["outcome"] == "wrong" for r in blinks),
        f"wrong answers in a blink are not counted ({len(blinks)} repeated)")
require(all(r["counts"] == 1 for r in out.rows if r["outcome"] == "right"),
        "a right answer in a blink always counts")
per = {}
for r in blinks:
    per[(r["place"], r["requested_hz"])] = per.get((r["place"], r["requested_hz"]), 0) + 1
require(max(per.values()) <= fl.BLINK_REPEATS_PER_TRACK and not out.aborted,
        f"at most {fl.BLINK_REPEATS_PER_TRACK} blink repeats per spot, then it stands; "
        "the block ends")
require(out.counts.get("blinks") == len(blinks)
        and f"blinks repeated: {len(blinks)}" in fl.results_text(out), "counted and reported")

eye = BlinkEye()
scr = Screen(eye)
out = run(scr, eye, blink_min_ms=0)
require(not any(r["note"].startswith("BLINK") for r in out.rows), "blink_min_ms 0 = off")

print("9. after the pause between blocks: 1 s at the +; head moved (5 deg) -> operator told")


class Moved(Eye):
    """5 deg off the + for the first 1 s check (20 polls), on it after that."""

    def __init__(self):
        super().__init__(lambda k: (5.0, 0.0) if k <= 20 else (0.0, 0.0))


class Operator(Screen):
    def __init__(self, eye, answer="space"):
        super().__init__(eye)
        self.answer = answer

    def show_screen(self, text, marks=(), keys=("space",)):
        self.screens.append(text)
        if text.startswith("For the operator: after the break"):
            a, self.answer = self.answer, "space"
            return a
        return keys[0]


eye = Moved()
scr = Operator(eye)
out = run(scr, eye)
told = [t for t in scr.screens if t.startswith("For the operator: after the break")]
require(len(told) == 1 and "5.0 deg from the  +" in told[0] and "C = calibrate again" in told[0],
        "one operator screen: gaze 5.0 deg off, C = calibrate again offered")
bc = out.setup.get("break_checks") or []
require(bc and bc[0]["where"] == "start of the block" and bc[0]["operator_choice"] == "went on"
        and not out.aborted, "kept in session.json (setup.break_checks); SPACE went on")

print("10. R = check again: the second 1 s check passes, the block goes on")
eye = Moved()
scr = Operator(eye, answer="r")
out = run(scr, eye)
bc = out.setup.get("break_checks") or []
require(len(bc) == 2 and bc[0]["operator_choice"] == "checked again"
        and bc[1]["offset_deg"] == 0.0 and not out.aborted, "checked again, then fine")

print("11. the short breaks inside the block are checked too; eye on the + = no screen")
eye = Eye()
scr = Operator(eye)
out = run(scr, eye, break_every=10)
bc = out.setup.get("break_checks") or []
require(len(bc) >= 3 and any(b["where"].startswith("break after") for b in bc)
        and not any(t.startswith("For the operator: after the break") for t in scr.screens),
        f"{len(bc)} checks (start + breaks), all fine, no operator screen")

print("12. ESC on that screen stops and saves")
eye = Moved()
scr = Operator(eye, answer="escape")
out = run(scr, eye)
require(out.aborted and (out.setup.get("break_checks") or [{}])[0].get("operator_choice")
        == "stopped", "stopped; the check is saved")

print()
print("ALL OK" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
