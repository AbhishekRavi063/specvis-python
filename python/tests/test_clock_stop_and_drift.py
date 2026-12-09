"""Lab PC fixes of 9 Dec 2026, checked without a real window or eye tracker.

1. A static patch (Block 1) stops by the clock: with frames 5.5 ms apart (the lab PC
   after any text) a 48-frame "200 ms" patch shows 36 frames, about 200 ms. A flicker
   train still runs all its frames (reversals are counted in frames).
2. Waiting screens keep flipping until a key (the lab PC froze on a screen flipped once),
   and ESC always leaves a screen, counting as its first key where it is not one of them.
3. Drift correction (FixationMonitor): a slow drift is taken out, looks at a patch do
   not move it, it is capped, missing gaze passes through, it is off until switched on,
   and its summary is what session.json saves.

A fake ``psychopy`` (core, event, visual) is put in sys.modules, so nothing is drawn.
This checks the logic only; real frame times are for the lab PC to measure.
"""

from __future__ import annotations

import math
import pathlib
import sys
import types

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

ok = True


def require(condition: bool, what: str) -> None:
    global ok
    print(("  ok    " if condition else "  FAIL  ") + what)
    ok = ok and bool(condition)


# -- a fake psychopy --------------------------------------------------------------------
class FakeEvent(types.ModuleType):
    def __init__(self):
        super().__init__("psychopy.event")
        self.script = []        # keys returned by successive getKeys calls ([] = none)
        self.cleared = 0

    def clearEvents(self, *a, **k):
        self.cleared += 1

    def getKeys(self, keyList=None, timeStamped=None):
        if not self.script:
            return []
        keys = self.script.pop(0)
        keys = [k for k in keys if keyList is None or k in keyList]
        return [(k, 0.0) for k in keys] if timeStamped is not None else keys


class FakeClock:
    def reset(self):
        pass


class Drawable:
    def __init__(self, *a, **k):
        self.draws = 0

    def draw(self):
        self.draws += 1


core = types.ModuleType("psychopy.core")
core.Clock = FakeClock
event = FakeEvent()
visual = types.ModuleType("psychopy.visual")
visual.TextStim = Drawable
visual.Circle = Drawable
psychopy = types.ModuleType("psychopy")
psychopy.core, psychopy.event, psychopy.visual = core, event, visual
sys.modules.update({"psychopy": psychopy, "psychopy.core": core,
                    "psychopy.event": event, "psychopy.visual": visual})

from specvis.stimulus.backend import Texture, frame_timing_summary  # noqa: E402
from specvis.stimulus.psychopy_backend import PsychoPyBackend  # noqa: E402
from specvis.procedure.fixation import FixationMonitor  # noqa: E402


class FakeWindow:
    """Each flip returns a time ``frame_ms`` after the previous one."""

    def __init__(self, frame_ms: float):
        self.frame_ms = frame_ms
        self.t = 10.0
        self.flips = 0
        self.mouseVisible = False
        self.size = (1920, 1080)

    def flip(self, clearBuffer=True):
        self.flips += 1
        self.t += self.frame_ms / 1000.0
        return self.t

    def clearBuffer(self):
        pass

    def callOnFlip(self, fn, *a):
        pass


def backend_with(frame_ms: float, refresh_hz: float = 240.0) -> PsychoPyBackend:
    b = PsychoPyBackend()
    b._win = FakeWindow(frame_ms)
    b._measured_refresh = refresh_hz
    b._to_stim = lambda texture: Drawable()
    return b


patch = Texture(np.zeros((40, 40)), (960.0, 540.0))
other = Texture(np.ones((40, 40)), (960.0, 540.0))

print("1. static patches stop by the clock; flicker trains count frames")
slow = backend_with(5.5)
r = slow.present_train([patch], 0, 48)
require(r.frames_presented == 36, f"5.5 ms frames: 48-frame patch shows {r.frames_presented} "
        "frames (36 expected)")
require(abs(r.shown_ms - 198.0) < 3.0, f"... lasting {r.shown_ms:.1f} ms (about 200)")
fast = backend_with(1000.0 / 240.0)
r = fast.present_train([patch], 0, 48)
require(r.frames_presented == 48, f"4.17 ms frames: all 48 frames shown ({r.frames_presented})")
require(abs(r.shown_ms - 200.0) < 0.5, f"... lasting {r.shown_ms:.1f} ms")
r = slow.present_train([patch, other], 8, 120)
require(r.frames_presented == 120, "flicker train (2 polarities, 8 frames each): all 120 "
        f"frames even when slow ({r.frames_presented})")
require(r.reversals_presented == 15, f"... 15 phases ({r.reversals_presented})")
r = slow.present_train([patch], 8, 48)
require(r.frames_presented == 36, "one polarity with frames_per_reversal set is static too: "
        f"{r.frames_presented} frames")
nan = backend_with(5.5, float("nan"))
r = nan.present_train([patch], 0, 48)
require(r.frames_presented == 48, "refresh not measured: falls back to counting frames")

rows = [dict(median_frame_ms=5.5, shown_ms=198.0 + i % 3, late_frames=35) for i in range(10)]
s = frame_timing_summary(rows, 240.0, asked_ms=200.0)
require(s["slow"] is True and s["duration_ok"] is True,
        "session.json: slow frames are still flagged, but duration_ok is true at ~200 ms")
require("duration is right" in s["note"], "... and the note says to judge by shown_ms")
rows = [dict(median_frame_ms=5.5, shown_ms=264.0, late_frames=35)] * 5
s = frame_timing_summary(rows, 240.0, asked_ms=200.0)
require(s["duration_ok"] is False and s["note"].startswith("SLOW"),
        "264 ms patches: duration_ok false, SLOW note")
require("duration_ok" not in frame_timing_summary(rows, 240.0),
        "without asked_ms (flicker blocks) nothing about duration is added")

print("2. waiting screens keep flipping; ESC always leaves")
b = backend_with(4.17)
event.script = [[], [], [], ["space"]]
key = b.hold_until_key(["space", "escape"])
require(key == "space" and b._win.flips == 3, f"hold_until_key flipped {b._win.flips} times "
        "while waiting, then returned the key")
b = backend_with(4.17)
event.script = [[], [], ["escape"]]
key = b.show_screen("Press SPACE.")
require(key == "space", f"ESC on a SPACE-only screen counts as SPACE ({key!r})")
require(b._win.flips >= 3, f"... and the screen kept flipping while it waited ({b._win.flips})")
event.script = [["escape"]]
require(backend_with(4.17).show_screen("Stop?", keys=["n", "y"]) == "n",
        "ESC on the Y/N 'stop the whole test?' screen = N, go back")
event.script = [["escape"]]
require(backend_with(4.17).show_screen("x", keys=["space", "escape"]) == "escape",
        "where ESC is one of the keys, it is returned as itself")
event.script = [["y"]]
require(backend_with(4.17).show_screen("Stop?", keys=["n", "y"]) == "y", "other keys unchanged")

print("3. drift correction")
M = FixationMonitor
rate = 120.0                                        # samples per second (Tobii Fusion: 120+)


def feed(mon, seconds, gaze_at, t0=0.0):
    out = []
    for i in range(int(seconds * rate)):
        t = t0 + i / rate
        mon._add(t, gaze_at(t))
        out.append(mon.samples[-1][1])
    return out


def drift(t):                                       # slides 1.5 deg down-left in 60 s
    k = min(t / 60.0, 1.0)
    return (-1.06 * k, -1.06 * k)


off = M()
feed(off, 30, drift)
require(off.samples[-1][1] == drift(off.samples[-1][0]), "off until enabled: raw gaze kept")
require(off.drift_summary() is None, "... and no summary for session.json")

on = M()
on.enable_drift_correction(True)
corrected = feed(on, 90, drift)
end = corrected[-1]
require(math.hypot(*end) < 0.3, f"a 1.5 deg slow drift is taken out: last gaze "
        f"{math.hypot(*end):.2f} deg from the + (raw 1.50)")


def with_looks(t):                                  # steady 1 deg offset, looks at a patch
    if int(t) % 10 == 0:
        return (12.0, 0.0)                          # one second in ten, far away
    return (1.0, 0.0)


looks = M()
looks.enable_drift_correction(True)
feed(looks, 60, with_looks)
dx, dy = looks._drift
require(abs(dx - 1.0) < 0.05 and abs(dy) < 0.05,
        f"looks at a patch 12 deg away are ignored: drift ({dx:.2f}, {dy:.2f}) = the 1 deg offset")
seen = [g for t, g in looks.samples if t > 40.0 and g[0] > 5.0]
require(seen and all(abs(g[0] - 11.0) < 0.05 for g in seen),
        "... and the look itself is still seen, only shifted by the drift (12 -> 11 deg)")

cap = M()
cap.enable_drift_correction(True)
feed(cap, 30, lambda t: (3.0, 0.0))
require(abs(math.hypot(*cap._drift) - M.DRIFT_MAX_DEG) < 1e-9,
        f"a 3 deg offset is corrected by at most {M.DRIFT_MAX_DEG} deg")
require(abs(cap.samples[-1][1][0] - 1.0) < 1e-9, "... so 1 deg of it stays visible")

none = M()
none.enable_drift_correction(True)
feed(none, 5, lambda t: (0.5, 0.5))
none._add(5.0, None)
require(none.samples[-1][1] is None, "missing gaze (blink) passes through as None")

few = M()
few.enable_drift_correction(True)
feed(few, (M.DRIFT_MIN_SAMPLES - 1) / rate, lambda t: (1.0, 1.0))
require(few._drift == (0.0, 0.0), f"fewer than {M.DRIFT_MIN_SAMPLES} samples: no correction yet")

summary = on.drift_summary()
require(summary is not None and set(summary) == {"rule", "max_deg", "final_deg", "log_t_dx_dy"},
        "summary for session.json: rule, max_deg, final_deg, log")
require(summary["final_deg"] <= M.DRIFT_MAX_DEG and len(summary["log_t_dx_dy"]) > 10,
        f"... final {summary['final_deg']} deg, {len(summary['log_t_dx_dy'])} updates logged")
gaps = [b[0] - a[0] for a, b in zip(summary["log_t_dx_dy"], summary["log_t_dx_dy"][1:])]
require(min(gaps) >= M.DRIFT_UPDATE_S - 1e-6, f"updated at most every {M.DRIFT_UPDATE_S} s")

src = (pathlib.Path(__file__).resolve().parents[1] / "specvis" / "procedure"
       / "perimetry.py").read_text(encoding="utf-8")
switch = src.index("monitor.enable_drift_correction(True)")
require(src.index("practice_block(instructions") > switch,
        "perimetry: drift correction is switched on before the practice block")
require('gaze_check["drift_correction"] = drift' in src, "perimetry: summary saved in gaze_check")

sys.exit(0 if ok else 1)
