#!/usr/bin/env python
"""Show the plain grey test screen with one flat-field map or another, to compare them by
eye from the chin rest (lab, 10 Dec 2026). Nothing is saved.

    python\\specvis.bat compare-flatfield [run folder]

The grey, luminance scale and dithering are a run's own (its session.json; by default the
newest run in output\\replication). The maps are every map in the flat-field store.

Keys:
    1 / 2 / 3 ...   map 1 / map 2 / ... (as listed on the screen and in the console)
    0               no flat-field (plain grey)
    SPACE           next map
    H               hide / show the text (the text itself darkens the top-left a little)
    ESCAPE          quit
"""

from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from specvis.app.store import SCALES_FILE, ScaleStore  # noqa: E402
from specvis.core.flatfield import FlatField, FlatFieldStore  # noqa: E402
from specvis.procedure.perimetry import background_for  # noqa: E402
from run_test_process import settings_and_calibration  # noqa: E402


def newest_run() -> pathlib.Path:
    runs = sorted((HERE / "output" / "replication").glob("*/P_*/session.json"),
                  key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit("no run found in output\\replication: give a run folder")
    return runs[-1].parent


def main(argv) -> int:
    folder = pathlib.Path(argv[0]) if argv else newest_run()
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
    maps = FlatFieldStore().all()
    print(f"settings from {folder.name}; scale {name or '?'}")
    for k, m in enumerate(maps, 1):
        print(f"  {k} = {m.describe()}")

    from psychopy import event, visual
    from specvis.stimulus.psychopy_backend import PsychoPyBackend

    backend = PsychoPyBackend(fullscreen=True)
    backend.open(1400, 900, background_brightness=background)
    try:
        w, h = backend.size_px
        win, scale = backend._win, backend._scale
        made = {}

        def flat_field(k):
            if k not in made:
                made[k] = FlatField(maps[k - 1], calibration, background, w, h)
            return made[k]

        info = visual.TextStim(win, units="pix", height=18, color=[-0.3, -0.3, -0.3],
                               alignText="left", anchorHoriz="left", anchorVert="bottom",
                               pos=(-w / 2 / scale + 20, -h / 2 / scale + 20))
        current, text_on, changed = (1 if maps else 0), True, True
        keys = ["escape", "space", "h", "0"] + [str(k) for k in range(1, min(9, len(maps)) + 1)]
        while True:
            if changed:
                backend.set_flat_field(flat_field(current) if current else None)
                print("showing:", maps[current - 1].describe() if current else "no flat-field")
                changed = False
            backend._dirty = "all"
            backend._restore()
            if text_on:
                shown = maps[current - 1].describe() if current else "NO flat-field (plain grey)"
                info.text = (f"{current}: {shown}\n"
                             + "   ".join(f"{k} = {m.name}" for k, m in enumerate(maps, 1))
                             + "   0 = none   SPACE next   H hide text   ESC quit")
                info.draw()
            backend.draw_fixation((w / 2.0, h / 2.0), 12.0)
            backend._flip()
            for key in event.getKeys(keyList=keys):
                if key == "escape":
                    return 0
                if key == "h":
                    text_on = not text_on
                elif key == "space":
                    current = (current + 1) % (len(maps) + 1)
                    changed = True
                else:
                    current = int(key)
                    changed = True
    finally:
        backend.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
