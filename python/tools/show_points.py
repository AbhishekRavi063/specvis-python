#!/usr/bin/env python
"""Show the "not seen" patches of a finished Block 1 run STEADY on the screen, one at a
time, so the operator can check by eye (lab, 10 Dec 2026). Nothing is saved.

    python\\specvis.bat show-points <run folder>

The patch is the run's own: same size, stripes, tilt, maximum contrast, luminance scale,
flat-field, viewing distance (taken from the run's session.json). The first point is a
CONTROL (the run's best-seen point), then every point the run marked "not seen".

Keys (look at the + the whole time; the + is the only thing to look at):
    RIGHT / LEFT   next / previous point
    P              patch on / off (to see it appear)
    M              marker on / off: a ring around the patch's place, to know where it is
    ESCAPE         quit

No eye tracker here: keep your eye on the + yourself. A steady patch fades after a few
seconds of still fixation (Troxler fading, normal): press P twice to bring it back.
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from specvis.app.store import SCALES_FILE, ScaleStore  # noqa: E402
from specvis.core.flatfield import FlatField, FlatFieldStore  # noqa: E402
from specvis.core.gabor import GaborParameters, dither_8bit, render_brightness  # noqa: E402
from specvis.core.geometry import PhysicalScreen  # noqa: E402
from specvis.procedure.perimetry import background_for, contrast_range_db  # noqa: E402
from specvis.stimulus.backend import Texture  # noqa: E402
from run_test_process import settings_and_calibration  # noqa: E402


def points_to_show(folder: pathlib.Path):
    """[(x, y, label)]: one control (best threshold), then every 'not seen' point."""
    with open(folder / "summary.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    seen = [r for r in rows if r.get("threshold_db")]
    out = []
    if seen:
        best = max(seen, key=lambda r: float(r["threshold_db"]))
        out.append((float(best["x_deg"]), float(best["y_deg"]),
                    f"CONTROL (seen at {float(best['threshold_db']):.0f} dB)"))
    for r in rows:
        if r.get("category") == "blind":
            out.append((float(r["x_deg"]), float(r["y_deg"]), "NOT SEEN in this run"))
    return out


def main(argv) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    folder = pathlib.Path(argv[0])
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    job = {"settings": session["settings"]}
    source = (session.get("calibration") or {}).get("source", "")
    name = source[len("scale "):].split(" (")[0] if source.startswith("scale ") else ""
    for sc in ScaleStore(SCALES_FILE).all():
        if sc.name == name:
            job["scale"] = {"name": sc.name, "table": sc.table,
                            "measurements": sc.measurements}
    if "scale" not in job:
        print(f"WARNING: luminance scale of the run not found ({source!r}); assumed display")
    settings, calibration = settings_and_calibration(job)
    _, background = background_for(settings, calibration)
    strongest = float(contrast_range_db(settings, calibration)["strongest_contrast"])
    points = points_to_show(folder)
    if not points:
        print("no points to show")
        return 1

    from psychopy import event, visual
    from specvis.stimulus.psychopy_backend import PsychoPyBackend

    backend = PsychoPyBackend(fullscreen=True)
    backend.open(1400, 900, background_brightness=background)
    try:
        ff_id = (session.get("flat_field") or {}).get("id")
        fmap = FlatFieldStore().get(ff_id) if ff_id else None
        if fmap is not None:
            backend.set_flat_field(FlatField(fmap, calibration, background, *backend.size_px))
            print(f"flat-field: {fmap.name}")
        elif ff_id:
            print(f"WARNING: flat-field {ff_id} not found; shown without it")
        w, h = backend.size_px
        screen = PhysicalScreen(w, h, settings.screen_width_mm,
                                settings.screen_width_mm * h / w, settings.viewing_distance_mm)
        ppd_x, ppd_y = screen.local_px_per_degree_x(0.0), screen.local_px_per_degree_y(0.0)
        d = settings.viewing_distance_mm
        centre = (w / 2.0, h / 2.0)

        def to_px(x, y):
            return (centre[0] + d * math.tan(math.radians(x)) * screen.px_per_mm_x,
                    centre[1] - d * math.tan(math.radians(y)) * screen.px_per_mm_y)

        mean, _ = background_for(settings, calibration)
        base = GaborParameters(settings.diameter_degrees, settings.spatial_frequency_cpd,
                               settings.orientation_degrees, 0.0,
                               settings.diameter_degrees / 6.0, mean, 1.0)
        image = render_brightness(base.with_contrast(strongest), calibration, ppd_x, ppd_y)
        if settings.dithering:
            image = dither_8bit(image, np.random.default_rng(1))
        win = backend._win
        scale = backend._scale
        ring = visual.Circle(win, units="pix", radius=1.6 * ppd_x / scale, edges=90,
                             lineColor=[0.35, 0.35, 0.35], fillColor=None, lineWidth=2)
        info = visual.TextStim(win, units="pix", height=18, color=[0.1, 0.1, 0.1],
                               alignText="left", anchorHoriz="left", anchorVert="top",
                               pos=(-w / 2 / scale + 20, h / 2 / scale - 20))
        i, patch_on, marker_on = 0, True, False
        stims = {}
        print(f"{len(points)} points; contrast {strongest:.3f}; "
              f"{settings.diameter_degrees:g} deg, {settings.spatial_frequency_cpd:g} c/deg")
        while True:
            x, y, label = points[i]
            if i not in stims:
                stims[i] = backend._to_stim(Texture(image, to_px(x, y)))
            backend._dirty = "all"
            backend._restore()
            if patch_on:
                stims[i].draw()
            if marker_on:
                ring.pos = backend._to_units(to_px(x, y))
                ring.draw()
            info.text = (f"{i + 1}/{len(points)}  ({x:g}, {y:g})  {label}   "
                         f"patch {'ON' if patch_on else 'OFF'}   marker "
                         f"{'ON' if marker_on else 'OFF'}\n"
                         "RIGHT/LEFT next/previous   P patch   M marker   ESC quit")
            info.draw()
            backend.draw_fixation(centre, max(12.0, 0.5 * ppd_x))
            backend._flip()
            for key in event.getKeys(keyList=["right", "left", "p", "m", "escape"]):
                if key == "escape":
                    return 0
                if key == "right":
                    i = (i + 1) % len(points)
                elif key == "left":
                    i = (i - 1) % len(points)
                elif key == "p":
                    patch_on = not patch_on
                elif key == "m":
                    marker_on = not marker_on
    finally:
        backend.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
