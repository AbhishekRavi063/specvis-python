"""Shared by screen_uniformity.py and calibrate_photometer.py --uniformity: a red target
ring with a cross shows where the ColorCAL goes; the operator places it and presses
ENTER; the ring and text disappear (plain grey only), and the meter reads.

Keys at a target: ENTER / keypad ENTER / SPACE = measure here; R = measure the previous
place again; ESC = stop (the places already measured are kept).

Manual meter (9 Dec 2026, IIT Jodhpur: a handheld lux meter the PC cannot read):
``type_places`` shows the same rings; the operator puts the meter down, presses ENTER
(the ring goes, plain grey only), reads the meter and types the number. See its
docstring. ``ScriptedUI`` plays typed readings from a list (``--readings FILE``), so the
manual modes run in tests without a person or a window.

The screen is drawn by ``PsychoUI``; ``measure_places`` and ``type_places`` only talk to a
small interface (size, show_target, wait_key, show_grey, keep_alive, read_typed), so the
tests drive them with a fake.
"""

from __future__ import annotations

import math
import statistics
import threading
import time
from typing import List, Optional, Sequence

from specvis.core import photometry

KEYS = {"return": "enter", "num_enter": "enter", "enter": "enter", "space": "enter",
        "r": "repeat", "escape": "escape"}

#: Manual meter: no text within this distance of the place while a reading is typed
#: (the lab's rule: nothing under or near the meter but the plain grey).
TEXT_CLEARANCE_MM = 80.0
#: Readings at one place (manual meter) that differ by more than this % of their mean:
#: the meter was probably placed differently; offer to measure the place again.
SPREAD_LIMIT_PCT = 5.0


class Stopped(Exception):
    """ESC while measuring."""


class PsychoUI:
    """The target screens on a PsychoPy window (made by the caller)."""

    def __init__(self, win, width_mm: float, ring_mm: float, on_black: bool = False,
                 auto: bool = False):
        from psychopy import visual
        self.win, self.on_black, self.auto = win, on_black, auto
        scale = float(getattr(win, "contentScaleFactor", 1.0) or 1.0)
        # 'pix' units are logical points; win.size is physical pixels on a Retina Mac.
        self.size = (win.size[0] / scale, win.size[1] / scale)
        self.px_per_mm = self.size[0] / width_mm
        r = ring_mm / 2.0 * self.px_per_mm
        red = (1.0, -1.0, -1.0)
        self.ring = visual.Circle(win, radius=r, edges=128, units="pix", fillColor=None,
                                  lineColor=red, lineWidth=6)
        self.cross = [visual.Line(win, start=(-0.4 * r, 0), end=(0.4 * r, 0), units="pix",
                                  lineColor=red, lineWidth=3),
                      visual.Line(win, start=(0, -0.4 * r), end=(0, 0.4 * r), units="pix",
                                  lineColor=red, lineWidth=3)]
        self.text = visual.TextStim(win, "", units="pix", color=0.8,
                                    height=self.size[1] * 0.028, wrapWidth=self.size[0] * 0.55)
        self.grey = -1.0

    def set_ring_mm(self, ring_mm: float) -> None:
        r = ring_mm / 2.0 * self.px_per_mm
        self.ring.radius = r
        self.cross[0].start, self.cross[0].end = (-0.4 * r, 0), (0.4 * r, 0)
        self.cross[1].start, self.cross[1].end = (0, -0.4 * r), (0, 0.4 * r)

    def set_grey(self, level: int) -> None:
        self.grey = level / 255.0 * 2.0 - 1.0

    def show_target(self, message: str, x: float, y: float) -> None:
        w, h = self.size
        for s in [self.ring] + self.cross:
            s.pos = (x, y)
        # the text on the half of the screen away from the ring
        if y > 0:
            self.text.pos = (0, -h * 0.22)
        elif y < 0:
            self.text.pos = (0, h * 0.22)
        elif x != 0:
            self.text.pos = (-w * 0.25 if x > 0 else w * 0.25, 0)
        else:
            self.text.pos = (0, -h * 0.28)
        self.text.text = message
        self.win.color = -1.0 if self.on_black else self.grey
        for _ in range(2):                 # the window colour shows from the next frame
            self.ring.draw()
            for c in self.cross:
                c.draw()
            self.text.draw()
            self.win.flip()

    def wait_key(self) -> str:
        if self.auto:
            return "enter"
        from psychopy import event
        event.clearEvents()
        key = event.waitKeys(keyList=list(KEYS))[0]
        return KEYS[key]

    def far_corner(self, x: float, y: float):
        """The screen corner farthest from (x, y), in pix from the centre, inset a little."""
        w, h = self.size
        return far_corner(x, y, w, h)

    def read_typed(self, x: float, y: float, what: str):
        """Manual meter: plain grey (no ring, no text) until the first key; then the typed
        digits, small, in the corner farthest from the place. Returns the number, or
        'escape' / 'repeat' (R before any digit = do the previous place again)."""
        from psychopy import event, visual
        cx, cy = self.far_corner(x, y)
        small = visual.TextStim(self.win, "", units="pix", color=0.8,
                                height=self.size[1] * 0.022, pos=(cx, cy),
                                alignText="left" if cx < 0 else "right",
                                anchorHoriz="left" if cx < 0 else "right",
                                anchorVert="bottom" if cy < 0 else "top")
        self.win.color = self.grey
        typed = ""
        event.clearEvents()
        while True:
            if typed:
                small.text = f"{what}: {typed}_   (ENTER keeps, BACKSPACE deletes)"
                small.draw()
            self.win.flip()
            for key in event.getKeys():
                if key == "r" and not typed:
                    return "repeat"
                typed, action = edit_number(typed, key)
                if action == "escape":
                    return "escape"
                if action == "enter":
                    return float(typed)

    def show_grey(self) -> None:
        self.win.color = self.grey
        self.win.flip()
        self.win.flip()

    def keep_alive(self, until: float = None, worker=None) -> None:
        """Redraw while waiting so Windows never marks the window 'Not responding'."""
        from psychopy import event
        while (worker is not None and worker.is_alive()) or (until is not None
                                                             and time.time() < until):
            self.win.flip()
            if "escape" in event.getKeys(["escape"]):
                raise Stopped()


def read_meter(ui, meter, repeats: int):
    """`repeats` readings in a thread while the window keeps redrawing."""
    out = {}

    def work():
        try:
            out["vals"] = [float(meter.read()) for _ in range(repeats)]
        except BaseException as e:                 # noqa: BLE001 -- raised below
            out["error"] = e

    th = threading.Thread(target=work, daemon=True)
    th.start()
    ui.keep_alive(worker=th)
    th.join()
    if "error" in out:
        raise out["error"]
    return out["vals"]


def measure_places(ui, meter, places, fx: float, fy: float, grey_level: int,
                   repeats: int = 3, settle_s: float = 1.5, log=print):
    """Each place in turn: target, ENTER, plain grey, settle, read. Returns
    ({place: [readings]}, stopped). R at a target measures the previous place again."""
    ui.set_grey(grey_level)
    if hasattr(meter, "set_level"):              # the simulated meter
        meter.set_level(grey_level)
    results, i, n = {}, 0, len(places)
    try:
        while i < n:
            place = places[i]
            x, y = photometry.place_pixels(place, ui.size[0], ui.size[1], fx, fy)
            again = f"\n(R = measure {places[i - 1].upper()} again)" if i > 0 else ""
            ui.show_target(f"Place {i + 1} of {n}: {place.upper()}\n\n"
                           "Put the ColorCAL flat on the screen, centred on the cross inside "
                           "the ring. Touch lightly.\n\nThen press ENTER.   (ESC stops)" + again,
                           x, y)
            key = ui.wait_key()
            if key == "escape":
                raise Stopped()
            target = i
            if key == "repeat":
                if i == 0:
                    continue
                target = i - 1
                place = places[target]
                x, y = photometry.place_pixels(place, ui.size[0], ui.size[1], fx, fy)
                log(f"  measuring {place.upper()} again: put the meter back there "
                    "(its target is not shown)")
                ui.show_target(f"Again: {place.upper()}\n\nPut the ColorCAL back on the cross, "
                               "then press ENTER.   (ESC stops)", x, y)
                if ui.wait_key() == "escape":
                    raise Stopped()
            ui.show_grey()
            log(f"  {place}: measuring... don't move the meter", flush=True)
            ui.keep_alive(until=time.time() + settle_s)
            vals = read_meter(ui, meter, repeats)
            results[place] = vals
            m = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            spread = 100.0 * (max(vals) - min(vals)) / m if m > 0 else 0.0
            log(f"  {place:13s} {m:8.3f} cd/m2   spread {spread:.1f} %  sd {sd:.3f}   "
                f"(readings {', '.join(f'{v:.3f}' for v in vals)})", flush=True)
            if photometry.unsteady(vals):
                log("  WARNING: readings unsteady: meter moved or pressed too hard? "
                    "(R = repeat this place)", flush=True)
            i = target + 1 if key == "enter" else i
    except Stopped:
        return results, True
    return results, False


# -- manual meter (typed readings) ------------------------------------------------------

#: PsychoPy key names for typing a number (main keys and the keypad).
_DIGIT_KEYS = {**{str(d): str(d) for d in range(10)},
               **{f"num_{d}": str(d) for d in range(10)},
               "period": ".", "num_decimal": ".", "comma": ".", "decimal": "."}


def edit_number(typed: str, key: str):
    """One key applied to the number being typed: (new text, action), the action being
    'enter' (a number above 0 is ready), 'escape', or ''. ENTER without a usable number
    is ignored, so a reading can never be saved empty or as 0."""
    if key == "escape":
        return typed, "escape"
    if key in ("return", "num_enter", "enter"):
        try:
            ok = float(typed) > 0
        except ValueError:
            ok = False
        return typed, ("enter" if ok else "")
    if key == "backspace":
        return typed[:-1], ""
    ch = _DIGIT_KEYS.get(key)
    if ch is None or (ch == "." and "." in typed) or len(typed) >= 10:
        return typed, ""
    return typed + ch, ""


def far_corner(x: float, y: float, w: float, h: float, inset: float = 0.03):
    """The corner of a w x h screen (pix from the centre, y up) farthest from (x, y)."""
    cx = (-1 if x > 0 else 1) * w * (0.5 - inset)
    cy = (-1 if y > 0 else 1) * h * (0.5 - inset)
    if x == 0:                          # middle column: the side with more room, else left
        cx = -w * (0.5 - inset)
    if y == 0:
        cy = -h * (0.5 - inset)
    return cx, cy


def read_numbers(path) -> List[float]:
    """--readings FILE: one number per line (blank lines and # comments ignored)."""
    import pathlib
    out = []
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(float(line))
    return out


class ScriptedUI:
    """No window: typed readings come from a list (``--readings FILE``, and the tests).
    Every key prompt answers ENTER. Records where text was shown during each reading
    (``typed_text_at``: (place x, place y, text x, text y) in pix), so the tests can check
    that no text comes near the meter."""

    def __init__(self, numbers: Sequence[float], size=(1920.0, 1080.0),
                 px_per_mm: float = 1920.0 / 542.3, keys: Sequence[str] = ()):
        self.numbers = list(numbers)
        self.size = (float(size[0]), float(size[1]))
        self.px_per_mm = px_per_mm
        self.keys = list(keys)                  # answers to wait_key before ENTER is used
        self.shown: List[str] = []
        self.typed_text_at: List[tuple] = []
        self.grey = None
        self.background = None

    def set_ring_mm(self, ring_mm: float) -> None:
        pass

    def set_grey(self, level: int) -> None:
        self.grey = level

    def show_target(self, message: str, x: float, y: float) -> None:
        self.shown.append(message)

    def show_message(self, message: str) -> None:
        self.shown.append(message)

    def wait_key(self) -> str:
        if self.keys:
            return self.keys.pop(0)
        return "enter" if self.numbers else "escape"   # out of readings: stop, like ESC

    def show_grey(self) -> None:
        pass

    def keep_alive(self, until: float = None, worker=None) -> None:
        pass

    def read_typed(self, x: float, y: float, what: str):
        if not self.numbers:
            return "escape"                      # the file ran out: like ESC
        cx, cy = far_corner(x, y, *self.size)
        self.typed_text_at.append((x, y, cx, cy))
        return self.numbers.pop(0)


def text_clear_of(place_xy, text_xy, px_per_mm: float,
                  limit_mm: float = TEXT_CLEARANCE_MM) -> bool:
    """True if the text's anchor is at least limit_mm from the place."""
    return math.hypot(text_xy[0] - place_xy[0], text_xy[1] - place_xy[1]) / px_per_mm \
        >= limit_mm


def spread_pct(vals: Sequence[float]) -> float:
    """(max - min) in % of the mean; 0 for fewer than 2 readings."""
    vals = [float(v) for v in vals]
    if len(vals) < 2 or statistics.mean(vals) <= 0:
        return 0.0
    return 100.0 * (max(vals) - min(vals)) / statistics.mean(vals)


def type_places(ui, places, fx: float, fy: float, grey_level: int, repeats: int = 3,
                unit: str = "lux", log=print, prefix: str = ""):
    """Manual meter (no ColorCAL): each place ``repeats`` times, the meter LIFTED and put
    back between readings (placement changes a reading by up to ~20 %); the typed values
    are averaged later. At each reading: the ring shows where the meter goes; ENTER = the
    meter is down (ring and text go, plain grey only); read the meter and type the
    number (it appears small in the far corner after the first digit), ENTER.

    Keys at a ring: ENTER = go on, R = do the previous place again, ESC = stop (what was
    measured is kept). While typing: BACKSPACE deletes, ESC = back to this ring, R (before
    any digit) = previous place. If a place's readings differ by more than
    SPREAD_LIMIT_PCT, R measures it again and ENTER keeps it.

    Returns ({place: [readings]}, stopped, {place: spread % of the kept readings})."""
    ui.set_grey(grey_level)
    results, spreads, i, n = {}, {}, 0, len(places)
    try:
        while i < n:
            place = places[i]
            x, y = photometry.place_pixels(place, ui.size[0], ui.size[1], fx, fy)
            vals: List[float] = []
            back = False
            while len(vals) < repeats:
                k = len(vals) + 1
                again = (f"\nR = go back to {places[i - 1].upper()}" if i > 0 and not vals
                         else "")
                lift = ("LIFT the meter and put it back in the ring.\n" if vals else
                        "Put the meter flat in the ring, touching lightly.\n")
                ui.show_target(f"{prefix}Place {i + 1} of {n}: {place.upper()}   "
                               f"reading {k} of {repeats}\n\n{lift}Then ENTER: the ring "
                               "goes. Read the meter and type the number, then ENTER.\n"
                               "(ESC stops)" + again, x, y)
                key = ui.wait_key()
                if key == "escape":
                    raise Stopped()
                if key == "repeat" and i > 0 and not vals:
                    back = True
                    break
                ui.show_grey()
                value = ui.read_typed(x, y, f"{place} reading {k} of {repeats} ({unit})")
                if value == "escape":
                    continue                    # back to this ring
                if value == "repeat":
                    if i > 0 and not vals:
                        back = True
                        break
                    continue
                vals.append(float(value))
                log(f"  {place:13s} reading {k}: {float(value):g} {unit}", flush=True)
            if back:
                i -= 1
                continue
            sp = spread_pct(vals)
            if sp > SPREAD_LIMIT_PCT:
                log(f"  {place}: the {repeats} readings differ by {sp:.1f} % (more than "
                    f"{SPREAD_LIMIT_PCT:g} %)", flush=True)
                show = getattr(ui, "show_message", None) or (lambda m: ui.show_target(m, x, y))
                show(f"{place.upper()}: the readings differ by {sp:.1f} % "
                     f"({', '.join(f'{v:g}' for v in vals)} {unit}).\n\n"
                     "R = measure this place again      ENTER = keep them")
                if ui.wait_key() == "repeat":
                    continue
            results[place] = vals
            spreads[place] = round(sp, 2)
            log(f"  {place:13s} mean {statistics.mean(vals):g} {unit}   spread {sp:.1f} %",
                flush=True)
            i += 1
    except Stopped:
        return results, True, spreads
    return results, False, spreads
