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
``"block2_kind"``: ``"classic"`` (or absent) = the stripes test of block2.py;
``"flicker"`` = the flicker perimetry of flicker.py (Aflah's design, 5-6 Dec), whose
settings are in ``"flicker"`` (see flicker.APP_FIELDS). Both save in the Block 2 folder.
With the flicker kind there is a Block 3 too (Aflah, 6 Dec): Block 2 = 30 and 40 Hz,
Block 3 = 6, 10 and 20 Hz. ``"block3"`` = Block 3 only; ``"all"`` = Block 1, Block 2,
Block 3 in a row (pause screens between, one tracker setup). A stopped block keeps what
it did (files and maps); ``"continue_folder"`` (with ``"block2"`` or ``"block3"``) goes
on with that stopped flicker run, with its own settings, into a new folder.

``JOB.json`` holds ``{"settings": {...}, "screen": 0, "fullscreen": true}``, the chosen
luminance ``"scale"`` and, when chosen in Step 2, a ``"flat_field"`` map (screen evenness
correction; absent or null = off, nothing drawn differently).
``"freqcheck"`` = the frequency check of freqcheck.py (22 Dec) on a finished Block 1 run;
its choices are in ``"freqcheck"`` and it saves in the folder "freqcheck".
The result file holds ``{"folder": ..., "valid": ...}`` (Block 1) and/or
``{"block2_folder": ..., "block2_valid": ..., "block2_aborted": ...}`` (and the same
with ``block3_``), or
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

from specvis.console import use_utf8_console  # noqa: E402

use_utf8_console()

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
from specvis.procedure.flicker import unique_dir  # noqa: E402

TESTS = ("block1", "both", "block2", "block3", "all", "freqcheck")
#: Tests that need the flicker kind (Block 3 exists only there).
FLICKER_ONLY = ("block3", "all")
PAUSE_TEXT = ("Part 1 finished. Well done.\n\nShort break: rest your eyes, stay in the "
              "chin rest.\n\nNext: THE STRIPES TEST. A new task, not the flash test:\n"
              "you will say which way the stripes went\n(LEFT arrow = horizontal,  "
              "UP arrow = vertical).\n\nPress SPACE when ready.")

FLICKER_PAUSE_TEXT = ("Part 1 finished. Well done.\n\nShort break: rest your eyes, stay "
                      "in the chin rest.\n\nNext: THE FLICKER TEST. Flickering stripes;\n"
                      "when the  +  turns GREEN, say which way they went\n(LEFT arrow = "
                      "horizontal,  UP arrow = vertical).\nAlways answer: if you saw nothing, "
                      "just guess.\n\n"
                      "Press SPACE when ready.")
BLOCK2_KINDS = ("classic", "flicker")


def flicker_pause_text(block: int, done: str) -> str:
    """The pause screen before flicker Block 2 or 3."""
    which = "30 and 40 Hz" if block == 2 else "6, 10 and 20 Hz"
    return (f"{done} finished. Well done.\n\nShort break: rest your eyes, stay in the "
            f"chin rest.\n\nNext: BLOCK {block}, THE FLICKER TEST ({which}).\n"
            "Flickering stripes; when the  +  turns GREEN, say which way they went\n"
            "(LEFT arrow = horizontal,  UP arrow = vertical).\nAlways answer: if you saw "
            "nothing, just guess.\n\n"
            "Press SPACE when ready.  (ESCAPE = stop here; what is done is saved.)")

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


def _save_metrics(folder) -> None:
    """metrics.csv (FP, FN, fixation losses, ...: specvis.procedure.metrics) in the run's
    folder. Never stops a session: a failure is only printed."""
    try:
        from specvis.procedure.metrics import write_metrics
        write_metrics(folder)
    except Exception as e:                         # noqa: BLE001
        print(f"metrics not saved: {e}", flush=True)


def run_job(job: dict, backend, result_path: pathlib.Path, table=None,
            perimetry_dir: pathlib.Path = PERIMETRY_DIR, block2_dir: pathlib.Path = BLOCK2_DIR,
            blind_spots: BlindSpotStore = None, rng=None, show_instructions: bool = True,
            monitor=None, report: bool = True) -> int:
    """Run the job's test on an open backend and write the result file. Tests call this
    directly with a simulated observer (``rng``, ``monitor``, ``show_instructions``)."""
    test = job.get("test") or "block1"
    if test not in TESTS:
        raise ValueError(f"unknown test {test!r}")
    kind = job.get("block2_kind") or "classic"
    if kind not in BLOCK2_KINDS:
        raise ValueError(f"unknown Block 2 kind {kind!r}")
    if test in FLICKER_ONLY and kind != "flicker":
        raise ValueError(f"test {test!r} needs the flicker Block 2 (block2_kind 'flicker')")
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
    if (monitor is None and test in ("both", "all")
            and settings.fixation_monitoring in (FIX_TRACKER, FIX_MOUSE)):
        monitor = monitor_for(settings.fixation_monitoring, settings.eye)

    block1_folder = ""
    if test in ("block1", "both", "all"):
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
        folder = write_outputs(outcome, unique_dir(
                               perimetry_dir / f"{settings.participant_id}_{settings.eye}_{stamp}"),
                               table)
        spots.add(settings.participant_id, settings.eye, outcome.blind_spot_map, folder.name)
        _save_metrics(folder)
        result.update(folder=str(folder), valid=outcome.valid)
        print(f"saved {folder}", flush=True)
        if test == "block1" or (outcome.aborted and test == "all"):
            if test == "all":
                result["block2_skipped"] = ("Block 1 was stopped early, so Blocks 2 and 3 "
                                            "did not start. Its results so far are saved.")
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
        if test == "all":
            return run_flicker_blocks(job, backend, settings, calibration, block1_folder,
                                      test, result, finish, refuse, block2_dir, rng,
                                      show_instructions, monitor, blocks=(2, 3),
                                      pause_first=True)
        if show_instructions and backend.show_screen(
                FLICKER_PAUSE_TEXT if kind == "flicker" else PAUSE_TEXT,
                keys=["space", settings.cancel_key]) == settings.cancel_key:
            result["block2_skipped"] = "Block 2 was not started (escape at the pause)."
            return finish()
    elif job.get("continue_folder"):
        block1_folder = ""                         # the stopped run's own Block 1 map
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

    if test == "freqcheck":
        return run_freqcheck_job(job, backend, settings, calibration, block1_folder, result,
                                 finish, refuse, block2_dir, rng, show_instructions, monitor)
    if kind == "flicker":
        return run_flicker_blocks(job, backend, settings, calibration, block1_folder, test,
                                  result, finish, refuse, block2_dir, rng, show_instructions,
                                  monitor, blocks=(3,) if test == "block3" else (2,),
                                  pause_first=False)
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
    folder2 = write_block2(outcome2, unique_dir(
                           block2_dir / f"{b2.participant_id}_{outcome2.settings.eye}_{stamp}"),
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


def flicker_from_job(job: dict, settings, calibration, block1_folder: str, setup: bool,
                     block: int = 2):
    """A flicker block's settings: the app's flicker choices plus what the app knows."""
    from specvis.procedure.flicker import flicker_settings
    mean, _ = background_for(settings, calibration)
    fix = settings.fixation_monitoring
    return flicker_settings(
        job.get("flicker") or {}, block=block, participant_id=settings.participant_id,
        eye=settings.eye,
        screen_width_mm=settings.screen_width_mm, screen_height_mm=settings.screen_height_mm,
        viewing_distance_mm=settings.viewing_distance_mm,
        background_cd_m2=settings.background_cd_m2 if settings.background_cd_m2 > 0 else mean,
        fixation_monitoring=fix if fix in (FIX_TRACKER, FIX_MOUSE) else FIX_NONE,
        fixation_tolerance_deg=settings.fixation_tolerance_deg,
        fixation_max_out_frac=settings.fixation_break_max_out_frac,
        block1_folder=block1_folder, setup=setup)


def run_freqcheck_job(job, backend, settings, calibration, block1_folder, result, finish,
                      refuse, block2_dir, rng, show_instructions, monitor) -> int:
    """Freqcheck on a finished Block 1 run; saves next to the Block 2 folder."""
    from specvis.procedure import freqcheck as fc
    mean, _ = background_for(settings, calibration)
    fix = settings.fixation_monitoring
    print(f"Freqcheck on the Block 1 run {block1_folder}", flush=True)
    try:
        fs = fc.freqcheck_settings(
            job.get("freqcheck"), participant_id=settings.participant_id, eye=settings.eye,
            screen_width_mm=settings.screen_width_mm,
            screen_height_mm=settings.screen_height_mm,
            viewing_distance_mm=settings.viewing_distance_mm,
            background_cd_m2=(settings.background_cd_m2 if settings.background_cd_m2 > 0
                              else mean),
            diameter_degrees=settings.diameter_degrees,
            spatial_frequency_cpd=settings.spatial_frequency_cpd,
            fixation_monitoring=fix if fix in (FIX_TRACKER, FIX_MOUSE) else FIX_NONE,
            fixation_tolerance_deg=settings.fixation_tolerance_deg,
            fixation_max_out_frac=settings.fixation_break_max_out_frac,
            block1_folder=block1_folder)
        outcome = fc.run_freqcheck(fs, backend, calibration=calibration, rng=rng,
                                   show_instructions=show_instructions,
                                   fixation_monitor=monitor)
    except SessionError as error:
        return refuse(str(error))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    folder = fc.write_outputs(
        outcome, unique_dir(block2_dir.with_name("freqcheck")
                            / f"{fs.participant_id}_{outcome.settings.eye}_{stamp}"),
        extra=dict(started_from="app, mode freqcheck"))
    print(f"saved {folder}", flush=True)
    result.update(freqcheck_folder=str(folder), freqcheck_aborted=outcome.aborted)
    finish()
    backend.show_screen(fc.results_text(outcome) + "\n\nPress SPACE to go back to the app.")
    return 0


def flicker_dir(block2_dir: pathlib.Path, block: int) -> pathlib.Path:
    """Block 2 saves in the Block 2 folder, Block 3 next to it in "block3"."""
    return block2_dir if block == 2 else block2_dir.with_name("block3")


def run_flicker_blocks(job, backend, settings, calibration, block1_folder, test, result,
                       finish, refuse, block2_dir, rng, show_instructions, monitor,
                       blocks=(2,), pause_first=False) -> int:
    """Flicker Blocks 2 and/or 3, one after another. Each saves its own folder (with its
    maps) as soon as it ends, also when stopped; a stop ends the session there."""
    import dataclasses as dc
    from specvis.procedure.flicker import continue_settings, results_text as flicker_text
    from specvis.procedure.flicker import run_flicker, unique_dir, write_outputs as write_flicker
    texts = []
    done = "Block 1"
    for i, block in enumerate(blocks):
        resume_rows, continued = None, job.get("continue_folder") or ""
        try:
            if continued:
                fs, resume_rows = continue_settings(continued)
                block = fs.block
                fs = dc.replace(fs, setup=test in ("block2", "block3"),
                                fixation_monitoring=flicker_from_job(
                                    job, settings, calibration, "", False).fixation_monitoring)
                print(f"Continuing flicker Block {block} from {continued} "
                      f"({len(resume_rows)} trials done)", flush=True)
            else:
                fs = flicker_from_job(job, settings, calibration, block1_folder,
                                      setup=test in ("block2", "block3"), block=block)
                print(f"Flicker Block {block} on the Block 1 run {block1_folder}", flush=True)
        except SessionError as error:
            return refuse(str(error))
        key = f"block{block}"
        if (pause_first or i > 0) and show_instructions and backend.show_screen(
                flicker_pause_text(block, done),
                keys=["space", settings.cancel_key]) == settings.cancel_key:
            result[f"{key}_skipped"] = f"Block {block} was not started (escape at the pause)."
            break
        try:
            outcome = run_flicker(fs, backend, calibration=calibration, rng=rng,
                                  show_instructions=show_instructions, fixation_monitor=monitor,
                                  resume_rows=resume_rows, continued_from=continued)
        except SessionError as error:
            if test in ("both", "all"):
                result[f"{key}_error"] = str(error)
                backend.show_screen(f"Block {block} could not run:\n\n{error}\n\nWhat was "
                                    "done before is saved.\n\nPress SPACE.")
                return finish()
            return refuse(str(error))
        stamp = time.strftime("%Y%m%d_%H%M%S")
        folder = write_flicker(
            outcome, unique_dir(flicker_dir(block2_dir, block)
                                / f"{fs.participant_id}_{outcome.settings.eye}_{stamp}"),
            extra=dict(started_from=f"app, mode {test}"))
        print(f"saved {folder}", flush=True)
        _save_metrics(folder)
        result.update({f"{key}_folder": str(folder), f"{key}_kind": "flicker",
                       f"{key}_aborted": outcome.aborted,
                       f"{key}_valid": not outcome.aborted and outcome.counts["trials"] > 0})
        texts.append(flicker_text(outcome))
        done = f"Block {block}"
        if outcome.aborted:
            break
    finish()
    backend.show_screen("\n\n".join(texts or ["Nothing was run."])
                        + "\n\nPress SPACE to go back to the app.")
    return 0


def run_check(job: dict) -> int:
    """A box that must measure exactly 10 cm, and the field the settings imply."""
    from psychopy import event, visual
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
        visual.TextStim(win, text=text, units="pix", height=h_px / scale * 0.022,
                        wrapWidth=w_px / scale * 0.85, color="white",
                        pos=(0, h_px / scale * 0.3)).draw()
        backend.draw_fixation((w_px / 2.0, h_px / 2.0), 30.0)
        win.flip()
        # Keep flipping until the key (a screen left on one flip froze the lab PC, 9 Dec).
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
