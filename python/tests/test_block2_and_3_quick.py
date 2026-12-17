"""Blocks 2 and 3, 11 Dec 2026: the quick 2-down-1-up and the wrong-flicker-speed check.

No window, no real screen: the frame times are made up (a fake backend), so this checks
the logic only. Whether the lab PC really shows 30 and 40 Hz is for the lab PC.

Run:  python tests/test_block2_and_3_quick.py
"""

import dataclasses
import math
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from specvis.core.contrast_db import from_db, to_db  # noqa: E402
from specvis.procedure import flicker as fl  # noqa: E402
from specvis.stimulus.backend import NullBackend, PresentationReport  # noqa: E402
from specvis.threshold.base import Termination  # noqa: E402
from specvis.threshold.updown import UpDownLocation, UpDownSettings  # noqa: E402

ok = True


def require(condition, what: str) -> None:
    global ok
    print(("  ok    " if condition else "  FAIL  ") + what)
    ok = ok and bool(condition)


# ---------------------------------------------------------------- 1. the quick rule
print("1. the quick 2-down-1-up")
d0 = fl.FlickerSettings()
s16 = d0.updown(top=0.9, floor=0.002)
require((d0.ud_coarse_db, d0.ud_fine_db, s16.quick_descent, s16.reversals, s16.use_last,
         d0.ud_start_at_max) == (4.0, 2.0, False, 2, 2, False),
        "Aflah 16-17 Dec default: 4 then 2 dB, always 2 right, 2 reversals, from Block 1")
# the quick rule's own mechanics (11-16 Dec: 2 then 1 dB, 1-right descent, from the top):
d = dataclasses.replace(d0, ud_coarse_db=2.0, ud_fine_db=1.0, ud_quick_descent=True,
                        ud_start_at_max=True)
require(d.quick and d.method == fl.UPDOWN_FC, "quick is the default for 2-down-1-up")
s = d.updown(top=0.9, floor=0.002)
require((s.reversals, s.use_last, s.quick_descent, s.near_top_db) == (2, 2, True, 2.0),
        "quick: 2 reversals (Aflah 17 Dec), mean of both, quick descent, 2 dB near the top")
s0 = dataclasses.replace(d, quick=False).updown(top=0.9, floor=0.002)
require((s0.reversals, s0.use_last, s0.quick_descent, s0.near_top_db) == (8, 6, False, 0.0),
        "quick off = the 7 Dec rule exactly (8 reversals, last 6, nothing else)")

u = d.new_location(0.05, top=0.9, floor=0.002)
db0 = to_db(u.next_level())
require(abs(u.next_level() - 0.9) < 1e-6, "still starts at the strongest contrast")
u.record(True)
require(abs(to_db(u.next_level()) - (db0 + 2)) < 1e-9,
        "on the way down: ONE right answer -> 2 dB fainter")
u.record(True)
require(abs(to_db(u.next_level()) - (db0 + 4)) < 1e-9, "and again: 4 dB below the start")
u.record(False)
require(abs(to_db(u.next_level()) - (db0 + 3)) < 1e-9 and len(u.reversal_levels) == 1,
        "first wrong: 1 dB stronger, the first reversal")
u.record(True)
require(abs(to_db(u.next_level()) - (db0 + 3)) < 1e-9,
        "after the first wrong it is 2-down-1-up again: one right = same contrast")
u.record(True)
require(abs(to_db(u.next_level()) - (db0 + 4)) < 1e-9, "two right in a row: 1 dB fainter")

# A threshold that settles within 2 dB of the strongest contrast = not seen.
st = UpDownSettings(min_contrast=0.002, max_contrast=0.9, reversals=6, use_last=4,
                    wrong_at_max=3, quick_descent=True, near_top_db=2.0)
loc = UpDownLocation(st, start_contrast=0.9)
answers = iter([True, False] + [True, True, False] * 10)
while not loc.finished():
    loc.record(next(answers))
r = loc.result()
require(r.termination is Termination.CEILING_NOT_SEEN and "dB below the maximum" in r.note,
        f"reversals at the top -> 'not seen at maximum' ({r.note})")
loc = UpDownLocation(st, start_contrast=0.9)
for _ in range(3):
    loc.record(False)
require(loc.result().termination is Termination.CEILING_NOT_SEEN
        and "wrong at the maximum" in loc.result().note,
        "3 wrong at the strongest contrast still ends it as not seen")


def person(alpha_db, blind, rng):
    def p(c):
        if blind:
            return 0.5
        return 0.5 + 0.47 * (1 - math.exp(-((c / from_db(alpha_db)) ** 3.5)))
    return lambda c: rng.random() < p(c)


def simulate(quick, n=600, seed=4):
    rng = random.Random(seed)
    s = dataclasses.replace(d, quick=quick)
    seen_n, blind_found, blind_n = [], 0, 0
    for i in range(n):
        blind = i % 4 == 0
        answer = person(rng.uniform(8, 20), blind, rng)
        loc = s.new_location(0.9, top=0.9, floor=0.002)
        while not loc.finished():
            loc.record(answer(loc.next_level()))
        if blind:
            blind_n += 1
            blind_found += loc.result().termination is Termination.CEILING_NOT_SEEN
        else:
            seen_n.append(loc.trials)
    return sum(seen_n) / len(seen_n), 100.0 * blind_found / blind_n


q_n, q_blind = simulate(True)
f_n, f_blind = simulate(False)
require(q_n < 0.8 * f_n,
        f"simulated people: quick ~{q_n:.0f} answers per seen spot vs {f_n:.0f} (7 Dec)")
require(q_blind >= 65.0, f"blind spots still found as 'not seen' {q_blind:.0f} % (2 reversals, "
        "Aflah 17 Dec: fewer than with 6) "
        f"(7 Dec rule {f_blind:.0f} %)")
est_q = fl.estimate(d, 32)["minutes"]
est_f = fl.estimate(dataclasses.replace(d, quick=False), 32)["minutes"]
require(est_q < est_f, f"the operator's time estimate: {est_q:.0f} min vs {est_f:.0f} min")
require(fl.app_defaults()["quick"] is True
        and fl.flicker_settings(dict(quick=False)).quick is False,
        "the app saves and loads 'quick'")


# ------------------------------------------------------- 2. wrong flicker speed check
print("2. a flicker that ran at the wrong speed does not count")


class Screen(NullBackend):
    """Made-up frame times: ``slow_ms`` per frame for the first ``slow_trains`` trains."""

    def __init__(self, slow_ms=5.5, slow_trains=0, operator="space"):
        super().__init__(refresh_hz=240.0)
        self.slow_ms, self.slow_trains, self.operator = slow_ms, slow_trains, operator
        self.n, self.screens = 0, []

    def present_train(self, polarities, fpr, total, fixation=None, response_keys=()):
        r = super().present_train(polarities, fpr, total, fixation, response_keys)
        self.n += 1
        if self.n <= self.slow_trains:
            r = PresentationReport(frames_presented=total, reversals_presented=0,
                                   measured_refresh_hz=240.0, dropped_frames=0,
                                   frame_intervals_ms=[self.slow_ms] * total)
        r.keys = [("left", 600.0)]
        return r

    def show_screen(self, text, marks=(), keys=("space",)):
        self.screens.append(text)
        return self.operator if self.operator in keys else keys[0]


def run(screen, **kw):
    kw = dict(dict(frequencies=(30.0,)), **kw)
    s = dataclasses.replace(fl.FlickerSettings(), setup=False, fixation_monitoring="none",
                            practice_trials=0, practice_pass=0, break_every=0, **kw)
    screen.open(1920, 1080, 0.5)
    return fl.run_flicker(s, screen, rng=random.Random(2), show_instructions=False)


out = run(Screen(slow_trains=0))
require(out.counts["wrong_rate"] == 0 and not any("WRONG_RATE" in r["note"] for r in out.rows),
        "frames at 4.17 ms: every train right, nothing marked")
require(all(abs(float(r["real_hz"]) - 30.0) < 0.1 for r in out.rows if r["real_hz"] != ""),
        "real_hz = 30 in every row")

scr = Screen(slow_trains=3)
out = run(scr)
bad = [r for r in out.rows if "WRONG_RATE" in r["note"]]
require(len(bad) == 3 and all(r["counts"] == 0 for r in bad)
        and all(abs(float(r["real_hz"]) - 22.7) < 0.1 for r in bad),
        "3 slow trains (5.5 ms frames = 22.7 Hz): marked WRONG_RATE and not counted")
require(not out.aborted and not scr.screens and out.counts["wrong_rate"] == 3
        and out.counts["repeated"] >= 3,
        "fewer than 5 in a row: no question, the trials are simply shown again")
require("WRONG FLICKER SPEED: 3" in fl.results_text(out), "the results text says so")

scr = Screen(slow_trains=10 ** 6, operator="escape")
out = run(scr)
require(out.aborted and len(scr.screens) == 1 and "wrong speed" in scr.screens[0]
        and out.counts["wrong_rate"] == fl.RATE_STOP_AFTER,
        "5 in a row: the operator is asked; ESC stops the block")
require(all(r["counts"] == 0 for r in out.rows), "none of them counted")

scr = Screen(slow_trains=10 ** 6, operator="space")
out = run(scr, ud_max_trials=12)
counted = [r for r in out.rows if "WRONG_RATE_COUNTED" in r["note"]]
require(len(scr.screens) == 1 and counted and all(r["counts"] == 1 for r in counted)
        and not out.aborted,
        "SPACE: asked once, then counted anyway and marked WRONG_RATE_COUNTED")

out = run(Screen(slow_trains=10 ** 6), rate_tolerance_hz=0.0, ud_max_trials=12)
require(out.counts["wrong_rate"] == 0, "rate_tolerance_hz = 0 turns the check off")

print("3. no flat-field map on the real screen: Blocks 2/3 do not start")


class RealScreen(Screen):
    """Says what the PsychoPy backend says: flicker needs the flat-field (11 Dec lab test)."""
    flicker_needs_flat_field = True


from specvis.procedure.session import SessionError  # noqa: E402
from specvis.stimulus.psychopy_backend import PsychoPyBackend  # noqa: E402

require(getattr(PsychoPyBackend, "flicker_needs_flat_field", False) is True,
        "the real (PsychoPy) backend asks for the flat-field")
try:
    run(RealScreen())
    require(False, "without a map the run must refuse")
except SessionError as e:
    require("flat-field" in str(e) and "22 Hz" in str(e), "refused, and says why")
scr = RealScreen()
scr._flat_field = object()            # any map set: the check passes (run as normal)
require(not run(scr).aborted, "with a map set it runs")
require(not getattr(NullBackend, "flicker_needs_flat_field", False),
        "the fake screen used by tests does not ask for it")

print("16 Dec: the limit is 1 Hz or 5 %, whichever is smaller (6 Hz: +-0.3 Hz)")
d = fl.FlickerSettings()
require(abs(d.rate_limit_hz(6.0) - 0.3) < 1e-9 and abs(d.rate_limit_hz(10.0) - 0.5) < 1e-9
        and d.rate_limit_hz(30.0) == 1.0 and d.rate_limit_hz(40.0) == 1.0,
        "6 Hz 0.3, 10 Hz 0.5, 30/40 Hz 1 Hz")
# 4.47 ms frames: a 6 Hz train plays at ~5.6 Hz (0.4 Hz off: inside 1 Hz, outside 5 %)
out = run(Screen(slow_ms=4.47, slow_trains=3), frequencies=(6.0,), ud_max_trials=12)
require(out.counts["wrong_rate"] == 3, f"three 5.6 Hz trains at 6 Hz repeated "
        f"({out.counts['wrong_rate']})")
out = run(Screen(slow_ms=4.47, slow_trains=3), frequencies=(6.0,), ud_max_trials=12,
          rate_tolerance_pct=0.0)
require(out.counts["wrong_rate"] == 0, "rate_tolerance_pct 0 = the old 1 Hz limit: they count")

print()
print("ALL OK" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
