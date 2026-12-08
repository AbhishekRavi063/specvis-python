#!/usr/bin/env python
"""Blocks 2 and 3, flicker perimetry: a forced-choice ZEST (default) or a 4-2 staircase at
every spot of a Block 1 map for
each flicker frequency of the block (Block 2: 30 and 40 Hz; Block 3: 6, 10 and 20 Hz;
mixed). See specvis/procedure/flicker.py.

    python\\specvis.bat flicker --participant P01 --scale "Lab screen" --tracker
    python\\specvis.bat flicker --block 3 --participant P01 --scale "Lab screen" --tracker
    python\\specvis.bat flicker --continue output\\flicker\\P01_R_...   (a stopped run)
    python/specvis.sh flicker --no-map --windowed          (a try-out on the Mac, no map)

--participant (as typed in Block 1) finds that person's latest finished Block 1 run;
--eye L/R picks the eye's run; --block1 <folder> picks one run by hand. The eye, screen,
distance and background are taken from that run.

Forced choice (default, 2-down-1-up; or --method zest): after every patch the person answers LEFT arrow = horizontal
stripes, RIGHT arrow = vertical, guessing if nothing was seen; no time limit; 8 practice
trials with feedback first. ``--method 4-2``: answer only if seen (a right answer = seen).

Saves to ``python/output/flicker/<participant>_<eye>_<date>_<time>/``: trials.csv,
summary.csv (per spot and frequency: threshold, how the staircase ended), overall.csv,
session.json, map_<Hz>Hz.png per frequency and maps_all.png. Set the screen to its
highest refresh rate first.
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from specvis.console import use_utf8_console  # noqa: E402

use_utf8_console()

from specvis.procedure.fixation import FIX_MOUSE, FIX_NONE, FIX_TRACKER  # noqa: E402
from specvis.procedure.flicker import STAIRCASE_42, UPDOWN_FC, ZEST_FC  # noqa: E402
from specvis.procedure.flicker import (FLICKERS, FREQUENCIES_OF_BLOCK, ON_OFF,  # noqa: E402
                                       FlickerSettings, continue_settings, results_text,
                                       run_flicker, unique_dir, write_outputs)
from specvis.procedure.perimetry import background_for, default_calibration  # noqa: E402
from specvis.procedure.session import SessionError  # noqa: E402

OUTPUT = HERE / "output" / "flicker"
PERIMETRY = HERE / "output" / "perimetry"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--participant", default="pilot")
    ap.add_argument("--eye", choices=("L", "R"), default=None)
    ap.add_argument("--distance-mm", type=float, default=600.0)
    ap.add_argument("--screen-width-mm", type=float, default=542.3)
    ap.add_argument("--screen-height-mm", type=float, default=305.0)
    ap.add_argument("--scale", default="", help='the ColorCAL scale, e.g. "Lab screen"')
    ap.add_argument("--flat-field", default="", help="a flat-field map's name or id")
    ap.add_argument("--block1", default="", help="folder of the Block 1 run to use")
    ap.add_argument("--no-map", action="store_true",
                    help="no Block 1 map: 4 quadrants (try-outs only)")
    ap.add_argument("--block", type=int, choices=(2, 3), default=2,
                    help="2 = 30 and 40 Hz (default), 3 = 6, 10 and 20 Hz")
    ap.add_argument("--frequencies", default="",
                    help="Hz, comma-separated (default: the block's)")
    ap.add_argument("--continue", dest="resume", default="",
                    help="folder of a stopped run: go on where it stopped, same settings")
    ap.add_argument("--flicker", choices=FLICKERS, default=ON_OFF,
                    help="on/off (Hz = cycles/s, default) or reversal (Hz = reversals/s)")
    ap.add_argument("--train-s", type=float, default=0.5, help="seconds each patch is up")
    ap.add_argument("--method", choices=("2down1up", "zest", "4-2"), default="2down1up",
                    help="2down1up = forced-choice 2-down-1-up (default); zest = forced-"
                         "choice ZEST; 4-2 = answer only if seen")
    ap.add_argument("--practice", type=int, default=8, help="practice trials (0 = none)")
    ap.add_argument("--no-setup", action="store_true", help="skip the eye-tracker check")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--tracker", action="store_true", help="record gaze with the Tobii")
    group.add_argument("--mouse", action="store_true", help="mouse stands in for the eye")
    ap.add_argument("--windowed", action="store_true", help="not full screen (try-outs)")
    args = ap.parse_args()
    try:
        freqs = (tuple(float(f) for f in args.frequencies.split(",") if f.strip())
                 or FREQUENCIES_OF_BLOCK[args.block])
    except ValueError:
        print("--frequencies: numbers separated by commas, e.g. 30,40")
        return 1
    resume_rows = None
    if args.resume:
        try:
            settings, resume_rows = continue_settings(args.resume)
        except SessionError as error:
            print(f"Cannot continue: {error}")
            return 1
        args.block1 = settings.block1_folder or ""
        args.no_map = not args.block1
    if not args.block1 and not args.no_map:
        from specvis.procedure.block2 import latest_block1
        found = latest_block1(args.participant, args.eye, PERIMETRY)
        if found is None:
            print(f'No finished Block 1 run for participant "{args.participant}"'
                  + (f", {args.eye} eye" if args.eye else "") + f" in {PERIMETRY}.\n"
                  "Give --participant as in Block 1, or --block1 <folder>, or --no-map.")
            return 1
        args.block1 = str(found)
    print(f"Block 1 run: {args.block1 or 'none (--no-map)'}", flush=True)

    if resume_rows is None:
        settings = FlickerSettings(
            block=args.block, participant_id=args.participant, eye=args.eye or "R",
            viewing_distance_mm=args.distance_mm, screen_width_mm=args.screen_width_mm,
            screen_height_mm=args.screen_height_mm, train_ms=1000.0 * args.train_s,
            setup=not args.no_setup, block1_folder=args.block1 or None,
            frequencies=freqs, flicker=args.flicker,
            method={"2down1up": UPDOWN_FC, "zest": ZEST_FC}.get(args.method, STAIRCASE_42),
            practice_trials=args.practice,
            practice_pass=min(6, args.practice),
            fixation_monitoring=FIX_TRACKER if args.tracker else (FIX_MOUSE if args.mouse
                                                                  else FIX_NONE))
    else:
        settings = dataclasses.replace(settings, setup=not args.no_setup)
    if args.scale:
        from specvis.app.store import ScaleStore
        found = [s for s in ScaleStore().all() if s.name == args.scale]
        if not found:
            print(f'No ColorCAL scale called "{args.scale}". Known: '
                  + ", ".join(f'"{s.name}"' for s in ScaleStore().all()))
            return 1
        calibration = found[0].calibration()
    else:
        calibration = default_calibration(settings.perimetry_settings())
        print("No --scale: contrast and background are for an ASSUMED screen, not measured.")

    flat_map = None
    if args.flat_field:
        from specvis.core.flatfield import FlatFieldStore
        flat_map = FlatFieldStore().find(args.flat_field)
        if flat_map is None or not calibration.calibrated:
            print("--flat-field needs a known map and --scale (a measured luminance scale).")
            return 1

    from specvis.stimulus.psychopy_backend import PsychoPyBackend
    backend = PsychoPyBackend(fullscreen=not args.windowed)
    background = background_for(settings.perimetry_settings(), calibration)[1]
    backend.open(1400, 900, background_brightness=background)
    try:
        print(f"Display {backend.size_px[0]}x{backend.size_px[1]} px, "
              f"measured {backend.refresh_hz:.2f} Hz", flush=True)
        if flat_map is not None:
            from specvis.core.flatfield import FlatField
            backend.set_flat_field(FlatField(flat_map, calibration, background,
                                             *backend.size_px))
        try:
            outcome = run_flicker(settings, backend, calibration=calibration,
                                  resume_rows=resume_rows, continued_from=args.resume)
        except SessionError as error:
            print(f"Cannot run: {error}", flush=True)
            backend.show_screen(f"Cannot run the flicker test:\n\n{error}\n\nPress SPACE.")
            return 1
        stamp = time.strftime("%Y%m%d_%H%M%S")
        folder = write_outputs(outcome, unique_dir(
                               OUTPUT / f"{settings.participant_id}_{outcome.settings.eye}_B"
                               f"{outcome.settings.block}_{stamp}"),
                               extra=dict(started_from="run_flicker.py"))
        text = results_text(outcome)
        print(text)
        print(f"Saved to {folder}", flush=True)
        backend.show_screen(text + "\n\nPress SPACE to finish.")
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
