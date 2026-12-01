"""A simulated observer for perimetry tests: it sees only what the backend is asked
to draw (the patch's light and where it is), never the procedure's state."""

from __future__ import annotations

import math
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from specvis.core.gabor import GaborParameters, luminance_field  # noqa: E402
from specvis.core.geometry import PhysicalScreen  # noqa: E402
from specvis.core.luminance import LuminanceCalibration  # noqa: E402
from specvis.procedure.perimetry import FULL, SITA_FAST, PerimetrySettings, run_perimetry  # noqa: E402
from specvis.stimulus.backend import NullBackend  # noqa: E402

W, H = 3024, 1964                      # 14-inch MacBook Pro, full screen
WIDTH_MM, DIST_MM = 302.0, 350.0

# The display the procedure assumes without a photometer (10 cd/m^2 background on a
# gamma-2.2, 300 cd/m^2 screen). The observer turns brightness back into light with it.
DISPLAY = LuminanceCalibration.assumed_display(300.0, 2.2)
_PPD = PhysicalScreen(W, H, 302.0, 302.0 * 1964 / 3024, 350.0
                      ).local_px_per_degree_x(0.0)
_TEMPLATE = luminance_field(GaborParameters(2.0, 4.0, 45.0, 0.0, 2.0 / 6.0, 1.0, 1.0),
                            _PPD, _PPD) - 1.0


#: Stripe frequencies the observer reads (the test patch 4 c/deg; the blind-spot map
#: patch, 1.5 c/deg since 1 Dec, or others a test asks for).
CPDS = (4.0, 1.5, 1.0, 2.0)


def seen_contrast(brightness) -> float:
    """The patch's contrast as an ideal eye reads it: the light, projected onto the
    Gabor's own shape -- so dithering noise averages out, as it does for a real eye.
    The best of the known stripe frequencies (an eye sees whichever is shown)."""
    lum = DISPLAY.luminance_at(np.asarray(brightness) * 100.0)
    mean = float(lum[0, 0])
    if mean <= 0:
        return float((lum.max() - lum.min()) / max(lum.max() + lum.min(), 1e-9))
    best = None
    for cpd in CPDS:
        template = _template_for(lum.shape, cpd)
        if template is None:
            continue
        c = abs(float(((lum / mean - 1.0) * template).sum() / (template ** 2).sum()))
        best = c if best is None else max(best, c)
    if best is None:
        return float((lum.max() - lum.min()) / max(lum.max() + lum.min(), 1e-9))
    return best


_TEMPLATES = {(_TEMPLATE.shape, 4.0): _TEMPLATE}


def _template_for(shape, cpd: float = 4.0):
    """The Gabor's own shape at the patch's pixel size, for any screen geometry (the
    patch is 2 deg wide, so its size in pixels fixes the pixels per degree)."""
    if (shape, cpd) not in _TEMPLATES:
        found = None
        for ppd in np.arange(max(1.0, shape[1] / 2.0 - 2.0), shape[1] / 2.0 + 2.0, 0.05):
            f = luminance_field(GaborParameters(2.0, cpd, 45.0, 0.0, 2.0 / 6.0, 1.0, 1.0),
                                ppd, ppd)
            if f.shape == shape:
                found = f - 1.0
                break
        _TEMPLATES[(shape, cpd)] = found
    return _TEMPLATES[(shape, cpd)]

def healthy(x: float, y: float) -> float:
    return math.log10(0.02 + 0.004 * math.hypot(x, y))


def right_hemianopia(x: float, y: float):
    return None if x > 0 else healthy(x, y)          # right half blind


class Observer(NullBackend):
    """Sees a patch by a Weibull on its rendered contrast at its field position."""

    def __init__(self, threshold, rng, false_alarm=0.02, lapse=0.02,
                 sees_blind_spot=False, abort_after=None, eye="R", press_ms=350.0,
                 early_blank_presses=False, blind_spot=(15.5, -1.5),
                 width_mm=WIDTH_MM, dist_mm=DIST_MM, blind_spot_half=(2.5, 2.5),
                 blind_spot_oval=False, scatter=None):
        super().__init__(refresh_hz=120.0)
        self.press_ms, self.early_blank_presses = press_ms, early_blank_presses
        self.threshold, self.rng = threshold, rng
        self.false_alarm, self.lapse = false_alarm, lapse
        self.sees_blind_spot, self.abort_after, self.eye = sees_blind_spot, abort_after, eye
        self.shown = []
        self.blind_spot = blind_spot     # centre (temporal deg, y deg); 5 x 5 deg
        # Its half width and height, and its shape: a box (the old tests) or an oval.
        self.blind_spot_half, self.blind_spot_oval = blind_spot_half, blind_spot_oval
        # Light scattered onto seeing retina: the chance a blind-spot patch of contrast c
        # is noticed anyway (a function of c), or None for none at all.
        self.scatter = scatter
        self.interval_seen = []          # seen or not, per patch (for the 1-or-2 answers)
        self.width_mm, self.dist_mm = width_mm, dist_mm   # the screen the test assumes

    def field_deg(self, px, py):
        mm_x, mm_y = (px - W / 2) * self.width_mm / W, (H / 2 - py) * self.width_mm / W
        return (math.degrees(math.atan(mm_x / self.dist_mm)),
                math.degrees(math.atan(mm_y / self.dist_mm)))

    def present_train(self, polarities, frames_per_reversal, total_frames,
                      fixation=None, response_keys=()):
        report = super().present_train(polarities, frames_per_reversal, total_frames,
                                       fixation, response_keys)
        c = seen_contrast(polarities[0].brightness)
        x, y = self.field_deg(*polarities[0].centre_px)
        self.shown.append((round(x, 1), round(y, 1), c))
        if self.abort_after is not None and len(self.shown) > self.abort_after:
            report.keys = [("escape", 10.0)]
            return report
        temporal = x if self.eye == "R" else -x
        bx, by = self.blind_spot
        hw, hh = self.blind_spot_half
        if self.blind_spot_oval:
            in_blind_spot = ((temporal - bx) / hw) ** 2 + ((y - by) / hh) ** 2 <= 1.0
        else:
            in_blind_spot = abs(temporal - bx) <= hw and abs(y - by) <= hh
        if c < 1e-6:
            if self.early_blank_presses:
                report.keys = [("space", 90.0)]      # pressing before anything could be seen
                self.interval_seen.append(True)
                return report
            p = self.false_alarm
        elif in_blind_spot and not self.sees_blind_spot:
            p = self.false_alarm + (self.scatter(c) if self.scatter else 0.0)
        else:
            t = self.threshold(x, y)
            p = self.false_alarm if t is None else self.false_alarm + (
                1 - self.false_alarm - self.lapse) * (1 - math.exp(-10 ** (3.5 * (math.log10(c) - t))))
        seen = self.rng.random() < p
        self.interval_seen.append(seen)
        if seen:
            report.keys = [("space", self.press_ms)]
        return report

    def show_screen(self, text, marks=(), keys=("space",)):
        """The probe block's questions: which flash (the one seen, else a guess), and
        whether anything was seen. Every other screen: the first key, as before."""
        if "1" in keys and "2" in keys:
            self.screens.append(text)
            a, b = (self.interval_seen[-2:] + [False, False])[:2]
            if a != b:
                return "1" if a else "2"
            return self.rng.choice(("1", "2"))
        if "y" in keys and "n" in keys:
            self.screens.append(text)
            return "y" if any(self.interval_seen[-2:]) else "n"
        return super().show_screen(text, marks, keys)

    def wait_for_key(self, keys, timeout_ms, fixation=None, clear_events=True):
        return (None, None)


def run(threshold, seed, eye="R", settings_overrides=None, **kw):
    # The older tests were written for SITA Fast (the default until 2026-11-13) on the
    # MacBook screen; keep that unless a test asks for something else.
    values = dict(participant_id=kw.pop("pid", f"SIM{seed}"), eye=eye,
                  screen_width_mm=WIDTH_MM, viewing_distance_mm=DIST_MM,
                  pilot_mode=kw.pop("pilot_mode", True), extent=kw.pop("extent", FULL),
                  strategy=SITA_FAST,
                  # the practice block (1 Dec) is tested on its own; off here unless asked
                  practice_trials=0)
    values.update(settings_overrides or {})
    settings = PerimetrySettings(**values)
    table = kw.pop("table", None)
    saved = kw.pop("saved_blind_spot", None)
    obs = Observer(threshold, random.Random(seed), eye=eye, width_mm=settings.screen_width_mm,
                   dist_mm=settings.viewing_distance_mm, **kw)
    obs.open(W, H, 0.5)
    out = run_perimetry(settings, obs, prior_table=table, rng=random.Random(seed),
                        show_instructions=False, saved_blind_spot=saved)
    return out, obs
