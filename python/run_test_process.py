#!/usr/bin/env python
"""The stimulus side of the app: runs in its own process, so PsychoPy's full-screen
window and the app's Qt window never share an event loop (on a Mac they cannot).

    run_test_process.py test  JOB.json   one eye; writes JOB.result.json
    run_test_process.py check JOB.json   the screen check: a box of known size to measure

``"test"`` in the job picks what runs (one window, one eye-tracker connection):
``"block1"`` (or absent) = perimetry only, as always; ``"both"`` = perimetry, a pause
screen, then Block 2 on the map just measured (the tracker setup once); ``"block2"`` =
Block 2 only, on ``"block1_folder"`` or this person's latest finished Block 1 run.
``"block2"`` in the job holds the app's Block 2 settings (see block2.APP_FIELDS).

``JOB.json`` holds ``{"settings": {...}, "screen": 0, "fullscreen": true}``, the chosen
luminance ``"scale"`` and, when chosen in Step 2, a ``"flat_field"`` map (screen evenness
correction; absent or null = off, nothing drawn differently).
The result file holds ``{"folder": ..., "valid": ...}`` (Block 1) and/or
``{"block2_folder": ..., "block2_valid": ..., "block2_aborted": ...}``, or
``{"block2_skipped": reason}``, or ``{"error": ...}``.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from specvis.app.store import (BLOCK2_DIR, PERIMETRY_DIR, PRIOR_TABLE_FILE,  # noqa: E402
                               BlindSpotStore)
from specvis.core.luminance import LuminanceCalibration  # noqa: E402
from specvis.procedure.perimetry import (background_for, default_calibration,  # noqa: E402
                                         field_half_degrees, fit_problem,
                                         results_marks, results_text, run_perimetry,
                                         settings_from_dict, write_outputs)
from specvis.procedure.prior_table import PriorTable  # noqa: E402
from specvis.procedure.session import SessionError  # noqa: E402
from specvis.procedure.fixation import FIX_MOUSE, FIX_NONE, FIX_TRACKER, monitor_for  # noqa: E402

TESTS = ("block1", "both", "block2")
PAUSE_TEXT = ("Part 1 finished. Well done.\n\nShort break: rest your eyes, stay in the "
              "chin rest.\n\nNext: THE STRIPES TEST. A new task, not the flash test:\n"
              "you will say which way the stripes went\n(LEFT arrow = horizontal,  "
              "RIGHT arrow = vertical).\n\nPress SPACE when ready.")

CHECK_BOX_MM = 100.0


def _log(row: dict) -> None:
    if row["note"]:
        print(f"trial {row['trial']}: {row['kind']} ({row['x_deg']}, {row['y_deg']}) "
              f"-> {row['note']}", flush=True)


def settings_and_calibration(job: dict):
    """The settings, and the luminance scale chosen in step 2 (or the assumed display).

    The background is the set cd/m^2 (10, the Humphrey's) on the measured scale, or on
    an assumed display when there is no scale. With ``background_cd_m2`` 0 the old
    Specvis way is kept: the background is the brightness % of the scale. The highest
    contrast is limited to what the screen can show around the background.
    """
    settings = settings_from_dict(job["settings"])
    scale = job.get("scale")
    if not scale:
        calibration = default_calibration(settings)
    else:
        if len(scale.get("table") or []) == 101:       # measured by the ColorCAL tool
            calibration = LuminanceCalibration.from_table(
                scale["table"], f"scale {scale.get('name', '?')} (ColorCAL, measured)")
        else:
            calibration = LuminanceCalibration.from_measurements(
                scale["measurements"], f"scale {scale.get('name', '?')} (photometer)")
        if settings.background_cd_m2 <= 0:
            settings = dataclasses.replace(settings, mean_luminance=float(
                calibration.luminance_at(settings.background_brightness_pct)))
    mean, _ = background_for(settings, calibration)
    limit = calibration.max_achievable_contrast(mean)
    zest = dataclasses.replace(settings.zest,
                               max_contrast=max(min(settings.zest.max_contrast, limit), 0.002))
    settings = dataclasses.replace(settings, zest=zest,
                                   high_contrast=min(settings.high_contrast, zest.max_contrast),
                                   blind_spot_contrast=min(settings.blind_spot_contrast,
                                                           zest.max_contrast))
    return settings, calibration


def use_flat_field(job: dict, backend, calibration, background: float):
    """Switch on the flat-field map chosen in Step 2, if any. Returns a problem or None."""
    d = job.get("flat_field")
    if not d:
        print("flat-field correction: none", flush=True)
        return None
    from specvis.core.flatfield import FlatField, map_from_dict
    try:
        ff = FlatField(map_from_dict(d), calibration, background, *backend.size_px,
                       strength=job.get("flat_field_strength"))
        backend.set_flat_field(ff)
    except ValueError as e:
        return f"flat-field map '{d.get('name', '?')}': {e}"
    print(f"flat-field correction: {ff.map.describe(ff.strength)} ({ff.surface_kind}, "
          f"dither seed {ff.seed})", flush=True)
    return None


def run_test(job: dict, result_path: pathlib.Path) -> int:
    from specvis.stimulus.psychopy_backend import PsychoPyBackend

    settings, calibration = settings_and_calibration(job)
    table = PriorTable.load(PRIOR_TABLE_FILE) if PRIOR_TABLE_FILE.exists() else None
    backend = PsychoPyBackend(screen=int(job.get("screen", 0)),
                              fullscreen=bool(job.get("fullscreen", True)))
    _, background = background_for(settings, calibration)
    backend.open(1400, 900, background_brightness=background)
    try:
        print(f"display {backend.size_px[0]}x{backend.size_px[1]} px, "
              f"{backend.refresh_hz:.2f} Hz; luminance: {calibration.source}", flush=True)
        return run_job(job, backend, result_path, table=table)
    finally:
        backend.close()


def block2_from_job(job: dict, settings, calibration, block1_folder: str, setup: bool):
    """Block 2's settings: the app's Block 2 choices, plus everything the app already
    knows (participant, eye, screen, seating, background, fixation check), so nothing is
    typed twice."""
    from specvis.procedure.block2 import block2_settings
    mean, _ = background_for(settings, calibration)
    fix = settings.fixation_monitoring
    return block2_settings(
        job.get("block2") or {}, participant_id=settings.participant_id, eye=settings.eye,
        screen_width_mm=settings.screen_width_mm, screen_height_mm=settings.screen_height_mm,
        viewing_distance_mm=settings.viewing_distance_mm,
        background_cd_m2=settings.background_cd_m2 if settings.background_cd_m2 > 0 else mean,
        fixation_monitoring=fix if fix in (FIX_TRACKER, FIX_MOUSE) else FIX_NONE,
        fixation_tolerance_deg=settings.fixation_tolerance_deg,
        fixation_max_out_frac=settings.fixation_break_max_out_frac,
        block1_folder=block1_folder, setup=setup)


def run_job(job: dict, backend, result_path: pathlib.Path, table=None,
            perimetry_dir: pathlib.Path = PERIMETRY_DIR, block2_dir: pathlib.Path = BLOCK2_DIR,
            blind_spots: BlindSpotStore = None, rng=None, show_instructions: bool = True,
            monitor=None, report: bool = True) -> int:
    """Run the job's test on an open backend and write the result file. Tests call this
    directly with a simulated observer (``rng``, ``monitor``, ``show_instructions``)."""
    test = job.get("test") or "block1"
    if test not in TESTS:
        raise ValueError(f"unknown test {test!r}")
    settings, calibration = settings_and_calibration(job)
    _, background = background_for(settings, calibration)
    result: dict = {"test": test}

    def finish(code: int = 0) -> int:
        result_path.write_text(json.dumps(result), encoding="utf-8")
        return code

    def refuse(problem: str) -> int:
        backend.show_screen(f"Cannot run this test:\n\n{problem}\n\nPress SPACE.")
        result["error"] = problem
        return finish(1)

    problem = use_flat_field(job, backend, calibration, background)
    if problem:
        return refuse(problem)
    # One monitor for both blocks: one tracker connection, calibrated once.
    if (monitor is None and test == "both"
            and settings.fixation_monitoring in (FIX_TRACKER, FIX_MOUSE)):
        monitor = monitor_for(settings.fixation_monitoring, settings.eye)

    block1_folder = ""
    if test in ("block1", "both"):
        spots = blind_spots or BlindSpotStore()
        try:
            # This person's blind spot from an earlier session, if the map is on: the
            # test only checks its centre and maps again when it is seen.
            saved = (spots.latest(settings.participant_id, settings.eye)
                     if settings.blind_spot_map else None)
            outcome = run_perimetry(settings, backend, calibration=calibration,
                                    prior_table=table, on_trial=_log, rng=rng,
                                    show_instructions=show_instructions,
                                    fixation_monitor=monitor, saved_blind_spot=saved)
        except SessionError as error:
            return refuse(str(error))
        stamp = time.strftime("%Y%m%d_%H%M%S")
        folder = write_outputs(outcome,
                               perimetry_dir / f"{settings.participant_id}_{settings.eye}_{stamp}",
                               table)
        spots.add(settings.participant_id, settings.eye, outcome.blind_spot_map, folder.name)
        result.update(folder=str(folder), valid=outcome.valid)
        print(f"saved {folder}", flush=True)
        if test == "block1":
            finish()
            backend.show_screen(results_text(outcome).replace(
                "Press SPACE to finish.", "Press SPACE to go back to the app."),
                results_marks(outcome, table))
            return 0
        if outcome.aborted or not outcome.valid:
            why = "stopped early" if outcome.aborted else "not valid"
            result["block2_skipped"] = (f"Block 1 was {why}, so Block 2 did not start. "
                                        "Repeat Block 1, or run 'Block 2 only' later.")
            print(result["block2_skipped"], flush=True)
            finish()
            backend.show_screen(results_text(outcome).replace(
                "Press SPACE to finish.", "Press SPACE to go back to the app."),
                results_marks(outcome, table))
            return 0
        block1_folder = str(folder)
        if show_instructions and backend.show_screen(
                PAUSE_TEXT, keys=["space", settings.cancel_key]) == settings.cancel_key:
            result["block2_skipped"] = "Block 2 was not started (escape at the pause)."
            return finish()
    else:
        from specvis.procedure.block2 import latest_block1
        block1_folder = job.get("block1_folder") or ""
        if not block1_folder:
            found = latest_block1(settings.participant_id, settings.eye, perimetry_dir)
            if found is None:
                return refuse(f"No finished Block 1 run for {settings.participant_id}, "
                              f"{settings.eye} eye. Run Block 1 first, or choose a Block 1 "
                              "run by hand.")
            block1_folder = str(found)

    from specvis.procedure.block2 import (results_text as block2_text, run_block2,
                                          write_outputs as write_block2)
    print(f"Block 2 on the Block 1 run {block1_folder}", flush=True)
    try:
        b2 = block2_from_job(job, settings, calibration, block1_folder, setup=test == "block2")
        outcome2 = run_block2(b2, backend, calibration=calibration, rng=rng,
                              show_instructions=show_instructions, fixation_monitor=monitor)
    except SessionError as error:
        if test == "both":
            result["block2_error"] = str(error)
            backend.show_screen(f"Block 2 could not run:\n\n{error}\n\nBlock 1 is saved."
                                "\n\nPress SPACE.")
            return finish()
        return refuse(str(error))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    folder2 = write_block2(outcome2,
                           block2_dir / f"{b2.participant_id}_{outcome2.settings.eye}_{stamp}",
                           extra=dict(started_from=f"app, mode {test}"))
    print(f"saved {folder2}", flush=True)
    if report:
        try:
            from tools.block2_report import report as make_report
            make_report(folder2)
            print("Block 2 figures and results_std.csv written.", flush=True)
        except Exception as error:                 # the data are saved; figures are extra
            print(f"(Block 2 figures not made: {error})", flush=True)
    result.update(block2_folder=str(folder2), block2_aborted=outcome2.aborted,
                  block2_valid=not outcome2.aborted and outcome2.counts["trials"] > 0)
    finish()
    backend.show_screen(block2_text(outcome2) + "\n\nPress SPACE to go back to the app.")
    return 0


def run_check(job: dict) -> int:
    """A box that must measure exactly 10 cm, and the field the settings imply."""
    from psychopy import visual
    from specvis.stimulus.psychopy_backend import ImageText
    from specvis.stimulus.psychopy_backend import PsychoPyBackend

    settings = settings_from_dict(job["settings"])
    backend = PsychoPyBackend(screen=int(job.get("screen", 0)),
                              fullscreen=bool(job.get("fullscreen", True)))
    backend.open(1400, 900, background_brightness=0.5)
    try:
        w_px, h_px = backend.size_px
        win, scale = backend._win, backend._scale
        box_px = CHECK_BOX_MM * w_px / settings.screen_width_mm / scale   # in points
        hx, hy = field_half_degrees(settings, w_px, h_px)
        problem = fit_problem(settings, w_px, h_px)
        visual.Rect(win, width=box_px, height=box_px / 2, units="pix", lineColor="white",
                    fillColor=None, lineWidth=3).draw()
        text = (f"SCREEN CHECK.  This box should be exactly {CHECK_BOX_MM / 10:.0f} cm wide "
                f"(and {CHECK_BOX_MM / 20:.0f} cm tall).\n"
                "Measure it with a ruler. If it is not, correct the screen width:\n"
                "true width = entered width x 10 / measured box width (cm).\n\n"
                f"Entered: width {settings.screen_width_mm / 10:.1f} cm, distance "
                f"{settings.viewing_distance_mm / 10:.1f} cm, {w_px}x{h_px} px, "
                f"{backend.refresh_hz:.1f} Hz -> covers +/-{hx:.1f} x +/-{hy:.1f} deg.\n"
                + ("The grid FITS." if not problem else "The grid DOES NOT FIT: " + problem)
                + "\n\nPress SPACE to close.")
        ImageText(win, text=text, height=h_px / scale * 0.022, wrapWidth=w_px / scale * 0.85,
                  color="white", pos=(0, h_px / scale * 0.3), scale=scale).draw()
        backend.draw_fixation((w_px / 2.0, h_px / 2.0), 30.0)
        win.flip()
        # Keep flipping while it stands: a screen left on one flip flickered grey on the
        # lab PC (see PsychoPyBackend.hold_until_key).
        backend.hold_until_key(["space", "escape"])
        print(json.dumps({"width_px": w_px, "height_px": h_px, "refresh_hz": backend.refresh_hz,
                          "half_degrees": [hx, hy], "fits": problem is None}), flush=True)
    finally:
        backend.close()
    return 0


def main(argv) -> int:
    if len(argv) != 2 or argv[0] not in ("test", "check"):
        print(__doc__)
        return 2
    job_path = pathlib.Path(argv[1])
    job = json.loads(job_path.read_text(encoding="utf-8"))
    if argv[0] == "check":
        return run_check(job)
    return run_test(job, job_path.with_suffix(".result.json"))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
