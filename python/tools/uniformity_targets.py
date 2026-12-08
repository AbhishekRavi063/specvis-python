"""Shared by screen_uniformity.py and calibrate_photometer.py --uniformity: a red target
ring with a cross shows where the ColorCAL goes; the operator places it and presses
ENTER; the ring and text disappear (plain grey only), and the meter reads.

Keys at a target: ENTER / keypad ENTER / SPACE = measure here; R = measure the previous
place again; ESC = stop (the places already measured are kept).

Any other meter (8 Dec 2026, IIT Jodhpur): ``type_places`` shows the same rings, and
the operator types each reading in (see its docstring for the keys).

The screen is drawn by ``PsychoUI``; ``measure_places`` and ``type_places`` only talk to a
small interface (size, show_target, wait_key, show_grey, keep_alive, read_number), so the
tests drive them with a fake.
"""

from __future__ import annotations

import statistics
import threading
import time

from specvis.core import photometry

KEYS = {"return": "enter", "num_enter": "enter", "enter": "enter", "space": "enter",
        "r": "repeat", "escape": "escape"}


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
        #: the corrected background (an ImageStim) for the flat-field check; None = plain
        self.background = None
        self._scene, self._on_black_now = [], False

    def set_ring_mm(self, ring_mm: float) -> None:
        r = ring_mm / 2.0 * self.px_per_mm
        self.ring.radius = r
        self.cross[0].start, self.cross[0].end = (-0.4 * r, 0), (0.4 * r, 0)
        self.cross[1].start, self.cross[1].end = (0, -0.4 * r), (0, 0.4 * r)

    def set_grey(self, level: int) -> None:
        self.grey = level / 255.0 * 2.0 - 1.0

    def _text_away_from(self, x: float, y: float) -> None:
        """Put the text on the half of the screen away from the place (x, y)."""
        w, h = self.size
        if y > 0:
            self.text.pos = (0, -h * 0.22)
        elif y < 0:
            self.text.pos = (0, h * 0.22)
        elif x != 0:
            self.text.pos = (-w * 0.25 if x > 0 else w * 0.25, 0)
        else:
            self.text.pos = (0, -h * 0.28)

    def _draw_scene(self) -> None:
        """What the screen shows now, drawn again on every frame: the corrected
        background if there is one (flat-field check), then the ring/text if shown."""
        if self.background is not None and not self._on_black_now:
            self.background.draw()
        for s in self._scene:
            s.draw()

    def _show(self, scene, on_black: bool = False) -> None:
        self._scene, self._on_black_now = list(scene), on_black
        self.win.color = -1.0 if on_black else self.grey
        for _ in range(2):                 # the window colour shows from the next frame
            self._draw_scene()
            self.win.flip()

    def show_target(self, message: str, x: float, y: float) -> None:
        for s in [self.ring] + self.cross:
            s.pos = (x, y)
        self._text_away_from(x, y)
        self.text.text = message
        self._show([self.ring] + self.cross + [self.text], on_black=self.on_black)

    def wait_key(self) -> str:
        """The next key, redrawing the screen on every frame meanwhile: a screen that is
        flipped once and then left alone can flicker on Windows (lab PC, 7 Dec)."""
        if self.auto:
            return "enter"
        from psychopy import event
        event.clearEvents()
        while True:
            self._draw_scene()
            self.win.flip()
            keys = event.getKeys(keyList=list(KEYS))
            if keys:
                return KEYS[keys[0]]

    def show_grey(self) -> None:
        self._show([])

    def clear_scene(self) -> None:
        """Nothing is redrawn from now on (the caller draws the screen itself)."""
        self._scene = []

    def read_number(self, message: str, x: float, y: float):
        """Typed reading: digits and a point (or comma); BACKSPACE deletes; ENTER keeps a
        number above 0; ESC returns None. The ring is not shown (the meter covers it)."""
        from psychopy import event
        self._text_away_from(x, y)
        typed = ""
        self.text.text = f"{message}\n\n>  _"
        self._show([self.text])
        event.clearEvents()
        while True:
            self.text.text = f"{message}\n\n>  {typed}_"
            self._draw_scene()
            self.win.flip()
            for key in event.getKeys():
                typed, action = edit_number(typed, key)
                if action == "escape":
                    return None
                if action == "enter":
                    return float(typed)

    def keep_alive(self, until: float = None, worker=None) -> None:
        """Redraw while waiting so Windows never marks the window 'Not responding'."""
        from psychopy import event
        while (worker is not None and worker.is_alive()) or (until is not None
                                                             and time.time() < until):
            self._draw_scene()
            self.win.flip()
            if "escape" in event.getKeys(["escape"]):
                raise Stopped()


#: PsychoPy key names for typing a number (main keys and the keypad).
_DIGIT_KEYS = {**{str(d): str(d) for d in range(10)},
               **{f"num_{d}": str(d) for d in range(10)},
               "period": ".", "num_decimal": ".", "comma": ".", "decimal": "."}


def edit_number(typed: str, key: str):
    """One key applied to the number being typed: (new text, action), the action being
    'enter' (a number above 0 is ready), 'escape', or ''. ENTER with no usable number is
    ignored, so a reading can never be saved empty or as 0."""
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


def type_places(ui, places, fx: float, fy: float, grey_level: int, prefix: str = "",
                unit: str = "cd/m2", log=print):
    """The same places, read on ANY meter and typed in (IIT Jodhpur, 8 Dec 2026: a meter
    the app cannot talk to). At each place: the ring shows where the meter goes; ENTER
    hides it (plain screen only, nothing under the meter but the screen); the operator
    reads the meter, presses ENTER again, types the value and presses ENTER.

    Keys at a ring: ENTER = measure here, R = go back and do the previous place again,
    ESC = stop. While typing: ESC = back to this place's ring. Returns ({place: [value]},
    stopped), like measure_places (one value per place)."""
    ui.set_grey(grey_level)
    results, i, n = {}, 0, len(places)
    try:
        while i < n:
            place = places[i]
            x, y = photometry.place_pixels(place, ui.size[0], ui.size[1], fx, fy)
            back = f"\nR = go back to {places[i - 1].upper()}" if i > 0 else ""
            ui.show_target(f"{prefix}Place {i + 1} of {n}: {place.upper()}\n\n"
                           "Put your meter flat on the screen, centred on the cross inside "
                           "the ring. Touch lightly.\n\nENTER: the ring disappears. Read the "
                           "meter, then press ENTER again to type the value.\n"
                           "(ESC stops)" + back, x, y)
            key = ui.wait_key()
            if key == "escape":
                raise Stopped()
            if key == "repeat":
                i = max(0, i - 1)
                continue
            ui.show_grey()
            if ui.wait_key() == "escape":
                continue                        # back to this ring
            value = ui.read_number(f"{prefix}{place.upper()}: type the reading in {unit}, "
                                   "then ENTER.\n(BACKSPACE deletes; ESC = back to the ring)",
                                   x, y)
            if value is None:
                continue
            results[place] = [float(value)]
            log(f"  {place:13s} {value:10.4f} {unit} (typed)", flush=True)
            i += 1
    except Stopped:
        return results, True
    return results, False
