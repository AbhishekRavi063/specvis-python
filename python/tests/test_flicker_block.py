"""Blocks 2 and 3 as flicker perimetry (5-6 Dec): at every Block 1 spot for each
frequency -- Block 2: 30 and 40 Hz, Block 3: 6, 10 and 20 Hz -- a forced-choice ZEST
(default; LEFT = horizontal, RIGHT = vertical, always answer) or the 4-2 answer-or-skip;
0.5 s patch; practice with feedback; maps also for a stopped block; continuing a stopped
block. Runs through the app's stimulus process
against simulated people, and checks the window's choices, presets and results view."""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
import pathlib
import random
import statistics
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import run_test_process  # noqa: E402
from specvis.app import store  # noqa: E402
from specvis.procedure import flicker as fl  # noqa: E402
from specvis.procedure.perimetry import settings_from_dict, settings_to_dict  # noqa: E402
from specvis.procedure.session import SessionError  # noqa: E402
from specvis.stimulus.backend import NullBackend  # noqa: E402

ok = True
PRESETS = HERE / "presets"
OLD_PRESETS = HERE / "tests" / "old_presets"   # presets 1-6, kept only for the tests (16 Dec)
PRESET4 = json.loads((OLD_PRESETS / "4_lab_eye_tracker_24-2_30pts_57cm.json").read_text(encoding="utf-8"))


def require(condition, what: str) -> None:
    global ok
    print(("  ok    " if condition else "  FAIL  ") + what)
    ok = ok and bool(condition)


class Person(NullBackend):
    """Block 1: presses for contrast above 4 % except in the blind spot and (``blind_left``)
    the left half. Block 2: gives the right stripe direction when the contrast is above
    ``flicker_limit`` (and the spot is not blind), else nothing."""

    def __init__(self, blind_left=False, flicker_limit=0.04, wrong_every=0,
                 escape_after=None, escape_block1=None, guess=False):
        super().__init__(refresh_hz=239.96)
        self.guess, self.guess_rng = guess, random.Random(11)
        self.escape_after, self.escape_block1, self.block1_patches = (escape_after,
                                                                      escape_block1, 0)
        self.width_mm, self.dist = 542.3, 570.0
        self.blind_left, self.flicker_limit, self.wrong_every = (blind_left, flicker_limit,
                                                                 wrong_every)
        self.block2_patches, self.screens, self.b2_trains = 0, [], []

    def _deg(self, centre):
        w, h = self.size_px
        return (math.degrees(math.atan((centre[0] - w / 2) * self.width_mm / w / self.dist)),
                math.degrees(math.atan((h / 2 - centre[1]) * self.width_mm / w / self.dist)))

    def present_train(self, polarities, fpr, total, fixation=None, response_keys=()):
        r = super().present_train(polarities, fpr, total, fixation, response_keys)
        b = polarities[0].brightness
        x, y = self._deg(polarities[0].centre_px)
        blind = (12 <= abs(x) <= 18 and -5 <= y <= 2) or (self.blind_left and x < -0.5)
        c = float((b.max() - b.min()) / (b.max() + b.min())) if b.max() > 0 else 0.0
        if "left" in response_keys:                         # Block 2
            self.block2_patches += 1
            if self.escape_after is not None and self.block2_patches > self.escape_after:
                r.keys = [("escape", 300.0)]
                return r
            self.b2_trains.append((len(polarities), fpr))
            horizontal = np.abs(np.diff(b, axis=0)).mean() > np.abs(np.diff(b, axis=1)).mean()
            if c > self.flicker_limit and not blind:
                right = "left" if horizontal else "up"
                wrong = "right" if horizontal else "left"
                bad = self.wrong_every and self.block2_patches % self.wrong_every == 0
                r.keys = [(wrong if bad else right, 600.0)]
            elif self.guess:                                # forced choice: a coin flip
                r.keys = [(self.guess_rng.choice(("left", "up")), 700.0)]
            return r
        self.block1_patches += 1                            # Block 1
        if self.escape_block1 is not None and self.block1_patches > self.escape_block1:
            r.keys = [("escape", 300.0)]
            return r
        if c > 0.04 and not blind:
            r.keys = [("space", 400.0)]
        return r

    def show_screen(self, text, marks=(), keys=("space",)):
        self.screens.append(text)
        return keys[0]


def job_for(test, pid="TEST", flicker=None, block1_folder="", kind="flicker",
            continue_folder="") -> dict:
    d = dict(PRESET4["settings"], participant_id=pid, eye="R", blind_spot_map=False,
             pilot_mode=True, fixation_monitoring="none")
    s = settings_to_dict(settings_from_dict(d))
    job = {"settings": s, "screen": 0, "fullscreen": True,
           "scale": dict(name="LAB_TEST", measurements=[0.5, 10, 40, 90, 160, 250]),
           "flat_field": None, "test": test, "block2": {}, "block1_folder": block1_folder,
           "flicker": flicker or {}, "continue_folder": continue_folder}
    if kind is not None:
        job["block2_kind"] = kind
    return job


def run(job, tmp: pathlib.Path, person=None, name="job"):
    person = person or Person()
    person.open(1920, 1080, 0.5)
    path = tmp / f"{name}.result.json"
    code = run_test_process.run_job(
        job, person, path, perimetry_dir=tmp / "perimetry", block2_dir=tmp / "block2",
        blind_spots=store.BlindSpotStore(tmp / "blind_spots.json"), rng=random.Random(5),
        show_instructions=True, monitor=None, report=True)
    return code, json.loads(path.read_text(encoding="utf-8")), person


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


QUICK = dict(frequencies=[30.0, 40.0], block3_frequencies=[10.0, 20.0], catch_fraction=0.05)

print("1. defaults, and frame maths on the lab screen (239.96 Hz)")
d = fl.FlickerSettings()
require(d.flicker == fl.ON_OFF and d.train_ms == 500.0
        and (d.iti_min_ms, d.iti_max_ms) == (400.0, 500.0),
        "on/off, 0.5 s patch, 400-500 ms gap (Aflah, 6 Dec)")
require(d.method == fl.UPDOWN_FC and d.must_answer and d.catch_used == 0.0
        and (d.ud_coarse_db, d.ud_fine_db, d.ud_reversals, d.ud_use_last) == (4, 2, 8, 6)
        and d.practice_trials == 8,
        "forced-choice 2-down-1-up by default (Aflah, 7 Dec): 4 then 2 dB (10 log10, as "
        "Block 1; Aflah 16 Dec), 8 reversals, "
        "mean of last 6 (the 7 Dec rule, quick off); no catch trials; 8 practice")
require(d.quick, "the quick 2-down-1-up is the default (11 Dec; test_block2_and_3_quick)")
# the step mechanics, with the 7-16 Dec steps (2 then 1 dB):
u = dataclasses.replace(d, quick=False, ud_coarse_db=2.0, ud_fine_db=1.0,
                        ud_start_at_max=True).new_location(0.05, top=0.9, floor=0.002)
require(abs(u.next_level() - 0.9) < 1e-6, "2-down-1-up starts at the strongest contrast")
db0 = fl.to_db(u.next_level())
u.record(True)
require(abs(fl.to_db(u.next_level()) - db0) < 1e-9, "one right answer: same contrast")
u.record(True)
require(abs(fl.to_db(u.next_level()) - (db0 + 2)) < 1e-9
        and abs(0.9 / u.next_level() - 10 ** 0.2) < 1e-9,
        "two right in a row: 2 dB fainter (contrast /1.585, the same patch as before 8 Dec)")
u.record(False)
require(abs(fl.to_db(u.next_level()) - (db0 + 1)) < 1e-9 and u.reversal_levels,
        "one wrong: stronger; it is the first reversal, so already the 1 dB step (as in "
        "Block 1's 4-2)")
u.record(True); u.record(True)
require(abs(fl.to_db(u.next_level()) - (db0 + 2)) < 1e-9, "after the first reversal: 1 dB")
blind = dataclasses.replace(d, ud_start_at_max=True).new_location(0.05, top=0.9, floor=0.002)
for _ in range(3):
    blind.record(False)
require(blind.finished() and blind.result().termination.value == "ceiling_not_seen",
        "3 wrong at the strongest contrast: 'not seen at maximum'")
z = dataclasses.replace(d, method=fl.ZEST_FC).new_location(0.05, top=0.9, floor=0.002)
require(z.s.guess == 0.5 and abs(z.next_level() - 0.9) < 0.01,
        "ZEST: 50 % guessing, the first patches at the maximum")
z.record(True); z.next_level(); z.record(True)
require(abs(math.log10(z.next_level()) - math.log10(0.05)) < 0.3,
        "then near the Block 1 threshold")
a = fl.app_defaults()
require(a["frequencies"] == [30.0, 40.0] and a["block3_frequencies"] == [6.0, 10.0, 20.0]
        and fl.flicker_settings(a, block=3).frequencies == (6.0, 10.0, 20.0)
        and fl.flicker_settings(a).block == 2,
        "Block 2 = 30, 40 Hz; Block 3 = 6, 10, 20 Hz")
old = fl.app_settings(dict(frequencies=[6.0, 10.0, 20.0, 30.0, 40.0], train_ms=2000.0,
                           catch_fraction=0.1))
require(old["frequencies"] == [30.0, 40.0] and old["train_ms"] == 500.0
        and old["catch_fraction"] == 0.1, "a set saved before the split takes the new plan")
s = fl.FlickerSettings(frequencies=(6.0, 10.0, 20.0, 30.0, 40.0, 38.0), flicker=fl.REVERSAL)
rows = {r["requested_hz"]: r for r in fl.rate_table(s, 239.96)}
require([rows[f]["frames_per_state"] for f in (6, 10, 20, 30, 40)] == [40, 24, 12, 8, 6],
        "6/10/20/30/40 Hz = 40/24/12/8/6 frames per reversal")
require(rows[38.0]["frames_per_state"] == 6 and not rows[38.0]["exact"],
        f"38 Hz cannot be shown: becomes {rows[38.0]['shown_hz']} Hz")
on = {r["requested_hz"]: r for r in fl.rate_table(
    fl.FlickerSettings(frequencies=(10.0, 30.0), flicker=fl.ON_OFF), 239.96)}
require(on[10.0]["frames_per_state"] == 12 and on[30.0]["frames_per_state"] == 4,
        "on/off: frames per half-cycle = refresh / (2 Hz)")
try:
    fl.FlickerSettings(frequencies=(10.0, 10.0)).validate(240.0)
    require(False, "a frequency listed twice is refused")
except SessionError:
    require(True, "a frequency listed twice is refused")

with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)

    print("2. Block 1 + flicker Block 2, healthy person")
    code, res, p = run(job_for("both", flicker=QUICK), tmp, name="both")
    require(code == 0 and res.get("valid") and res.get("block2_valid")
            and res.get("block2_kind") == "flicker", f"both blocks ran: {res}")
    f1, f2 = pathlib.Path(res["folder"]), pathlib.Path(res["block2_folder"])
    m2 = json.loads((f2 / "session.json").read_text(encoding="utf-8"))
    require(m2["kind"] == "flicker" and m2["settings"]["frequencies"] == [30.0, 40.0]
            and m2["settings"]["flicker"] == fl.ON_OFF and m2["flicker_block"] == 2,
            "session.json: kind and settings")
    require(m2["block1_folder"] == str(f1), "used the Block 1 run just written")
    t2 = read_csv(f2 / "trials.csv")
    patch = [r for r in t2 if r["place"] != fl.CATCH]
    require(patch and all(r["median_frame_ms"] and r["shown_ms"] and r["late_frames"] == "0"
                          and r["real_hz"] for r in patch)
            and m2["frame_timing"]["slow"] is False
            and m2["frame_timing"]["patches"] == len(patch),
            "trials.csv: frame time, time on screen, late frames and real Hz per patch; "
            "session.json: frame_timing, not slow")
    require(all((f2 / x).exists() for x in ("trials.csv", "summary.csv", "overall.csv",
                                             "map_30Hz.png", "map_40Hz.png", "maps_all.png")),
            "trials, summary, overall and one map per frequency")
    summ = read_csv(f2 / "summary.csv")
    b1 = [r for r in read_csv(f1 / "summary.csv")]
    places = {r["place"] for r in summ}
    require(len(summ) == 2 * len(places) and {r["requested_hz"] for r in summ}
            == {"30.0", "40.0"}, f"one staircase per spot x frequency ({len(summ)})")
    bs = [r for r in summ if r["kind"] == "blind spot"]
    require(len(bs) == 4 and {(float(r["x_deg"]), float(r["y_deg"])) for r in bs}
            == {(15.0, -3.0), (15.0, 3.0)} and all(float(r["start_contrast"]) >= 0.5
                                                    for r in bs),
            "the natural blind spot is tested (Aflah, 6 Dec): its 2 grid spots x 2 "
            "frequencies, starting at the highest contrast")
    require(all(r["category"] == "blind" for r in bs
                if (float(r["x_deg"]), float(r["y_deg"])) == (15.0, -3.0)),
            "inside the simulated blind spot: not seen at maximum")
    ov = {r["condition"]: r for r in read_csv(f2 / "overall.csv")}
    require(all(ov[c]["blind_spot_spots"] == "2" for c in ("30 Hz", "40 Hz"))
            and all(ov[c]["blind_spot_seen"] in ("0", "1") for c in ("30 Hz", "40 Hz")),
            "overall.csv counts the natural blind spot apart")
    seen = sum(r["category"] == "seen" for r in summ)
    require(seen >= 0.9 * len(summ), f"healthy: thresholds at {seen}/{len(summ)}")
    orient = {}
    trials = read_csv(f2 / "trials.csv")
    for t in trials:
        if t["place"] != fl.CATCH:
            orient.setdefault((t["place"], t["requested_hz"]), []).append(t["orientation"])
    alternating = all(all(a != b for a, b in zip(o, o[1:])) for o in orient.values())
    require(alternating, "orientation alternates H/V within each staircase")
    require(not any(t["place"] == fl.CATCH for t in trials),
            "forced choice: no catch trials")
    require(max(sum(1 for t in trials if (t["place"], t["requested_hz"]) == k)
                for k in orient) <= fl.FlickerSettings().ud_max_trials,
            "no staircase over the safety limit")
    prac = read_csv(f2 / "practice.csv")
    require(len(prac) == 8 and all(abs(float(r["x_deg"])) < 3 for r in prac)
            and "Right" in getattr(p, "messages", []),
            "8 practice trials near the +, with feedback, kept apart")
    require(any("Part 1 finished" in t for t in p.screens)
            and any(t.startswith("THE FLICKER TEST") for t in p.screens),
            "pause screen, then the flicker test's instructions")
    fprs = {fpr for n, fpr in p.b2_trains}
    require(fprs == {4, 3}, f"on/off frames per half: 30 Hz = 4, 40 Hz = 3 {sorted(fprs)}")
    require(len(b1) > 0, "Block 1 summary readable")
    # Later runs finish within the same second and reuse the folder name: keep a copy.
    import shutil
    f2 = pathlib.Path(shutil.copytree(f2, tmp / "flicker_healthy"))

    print("3. Block 2 only, half blind on the left, reversal")
    code, res, p = run(job_for("block2", flicker=dict(QUICK, flicker=fl.REVERSAL),
                               block1_folder=str(f1)),
                       tmp, person=Person(blind_left=True), name="half")
    f3 = pathlib.Path(res["block2_folder"])
    summ = read_csv(f3 / "summary.csv")
    left = [r for r in summ if float(r["x_deg"]) < -0.5]
    right = [r for r in summ if float(r["x_deg"]) > 0.5]
    require(code == 0 and left and all(r["category"] == "blind" for r in left),
            "left half: every staircase ends 'not seen at max'")
    require(right and sum(r["category"] == "seen" for r in right) >= 0.9 * len(right),
            "right half: thresholds found")
    require(json.loads((f3 / "session.json").read_text(encoding="utf-8"))["settings"]["flicker"]
            == fl.REVERSAL, "reversal stored")

    print("4. wrong answers count as not seen")
    code, res, _ = run(job_for("block2", flicker=dict(QUICK, frequencies=[20.0]),
                               block1_folder=str(f1)),
                       tmp, person=Person(wrong_every=3), name="wrong")
    allr = next(r for r in read_csv(pathlib.Path(res["block2_folder"]) / "overall.csv")
                if r["condition"] == "all")
    require(code == 0 and int(allr["wrong"]) > 0, f"wrong answers counted: {allr['wrong']}")

    found_by = {}
    for method, most in ((fl.UPDOWN_FC, 14.0), (fl.ZEST_FC, 9.5)):
        print(f"4b. forced choice, {method}: a person who guesses when they see nothing")
        code, res, _ = run(job_for("block2", flicker=dict(QUICK, frequencies=[30.0],
                                                          method=method),
                                   block1_folder=str(f1)),
                           tmp, person=Person(blind_left=True, guess=True, flicker_limit=0.15),
                           name="guess")
        fg = pathlib.Path(res["block2_folder"])
        mtxt = (fg / "metrics.csv").read_text(encoding="utf-8")
        require(all(k in mtxt for k in ("TP (true", "TN (true", "FP (false", "FN (false")),
                "18 Dec: the flicker folder has metrics.csv with TP, TN, FP, FN")
        summ = read_csv(fg / "summary.csv")
        left = [r for r in summ if float(r["x_deg"]) < -0.5]
        right = [r for r in summ if float(r["x_deg"]) > 0.5 and r["kind"] != "blind spot"]
        blind_ok = sum(r["category"] == "blind" for r in left)
        # 17 Dec (Aflah): 2 reversals from the Block 1 threshold find fewer (~55 %, was 75 %+)
        require(code == 0 and blind_ok >= 0.5 * len(left),
                f"lucky guesses do not fake seeing: {blind_ok}/{len(left)} blind spots "
                "'not seen at max'")
        require(statistics.fmean(int(r["trials"]) for r in left) <= most,
                "blind spots end quickly: "
                f"{statistics.fmean(int(r['trials']) for r in left):.1f} answers on average")
        found = [float(r["threshold_contrast"]) for r in right if r["threshold_contrast"]]
        require(len(found) >= 0.8 * len(right), f"seeing half: thresholds at {len(found)}/"
                f"{len(right)} spots")
        found_by[method] = found

    print("4c. the 4-2 answer-or-skip still runs, with catch trials; same person")
    code, res, _ = run(job_for("block2", flicker=dict(QUICK, frequencies=[30.0],
                                                      method=fl.STAIRCASE_42),
                               block1_folder=str(f1)),
                       tmp, person=Person(blind_left=True, flicker_limit=0.15), name="fourtwo")
    f42 = pathlib.Path(res["block2_folder"])
    t42 = read_csv(f42 / "trials.csv")
    require(code == 0 and any(t["place"] == fl.CATCH for t in t42)
            and all(t["method"] == fl.STAIRCASE_42 for t in t42),
            "4-2: catch trials present, method written to every row")
    s42 = [float(r["threshold_contrast"]) for r in read_csv(f42 / "summary.csv")
           if float(r["x_deg"]) > 0.5 and r["kind"] != "blind spot" and r["threshold_contrast"]]
    for method, found in found_by.items():
        gap = fl.to_db(statistics.median(s42)) - fl.to_db(statistics.median(found))
        require(abs(gap) <= 2.0, f"forced-choice {method} (guessing) and 4-2 (no guessing) "
                f"agree on the same person within 2 dB (x1.585; 4 dB in the old 20 log10): "
                f"{gap:+.1f} dB")

    print("5. an old job without block2_kind still runs the stripes test")
    code, res, _ = run(job_for("block2", block1_folder=str(f1), kind=None), tmp, name="old")
    meta = json.loads((pathlib.Path(res["block2_folder"]) / "session.json").read_text(encoding="utf-8"))
    require(code == 0 and res.get("block2_kind", "classic") != "flicker"
            and meta.get("kind") != "flicker" and "phases" in meta["settings"],
            "classic Block 2 by default for old jobs")

    print("6. Blocks 1 + 2 + 3 in a row")
    code, res, p = run(job_for("all", flicker=QUICK), tmp, name="all")
    require(code == 0 and res.get("valid") and res.get("block2_valid") and res.get("block3_valid"),
            f"all three blocks ran: {sorted(res)}")
    f3b = pathlib.Path(res["block3_folder"])
    m3 = json.loads((f3b / "session.json").read_text(encoding="utf-8"))
    require(f3b.parent.name == "block3" and m3["flicker_block"] == 3
            and m3["settings"]["frequencies"] == [10.0, 20.0]
            and (f3b / "map_10Hz.png").exists() and (f3b / "map_20Hz.png").exists(),
            "Block 3 in its own folder, its frequencies, its maps")
    require(sum("BLOCK 2, THE FLICKER TEST" in t for t in p.screens) == 1
            and sum("BLOCK 3, THE FLICKER TEST" in t for t in p.screens) == 1,
            "a pause screen before Block 2 and before Block 3")

    print("7. stopped in Block 2: saved and mapped; Block 3 not started")
    code, res, p = run(job_for("all", flicker=QUICK), tmp, person=Person(escape_after=25),
                       name="stop")
    stopped = pathlib.Path(res["block2_folder"])
    ms = json.loads((stopped / "session.json").read_text(encoding="utf-8"))
    ss = read_csv(stopped / "summary.csv")
    require(code == 0 and res.get("block2_aborted") and ms["aborted"]
            and "block3_folder" not in res, "Block 2 stopped; Block 3 did not run")
    require((stopped / "maps_all.png").exists() and (stopped / "map_30Hz.png").exists()
            and any(r["category"] == "not_finished" for r in ss)
            and len(read_csv(stopped / "trials.csv")) >= 15,
            "the trials so far, the summary and the maps are saved")

    print("8. continue the stopped Block 2")
    n_old = len(read_csv(stopped / "trials.csv"))
    before = {f.name: f.read_bytes() for f in stopped.iterdir()}
    code, res, p = run(job_for("block2", continue_folder=str(stopped),
                               flicker=dict(QUICK, frequencies=[6.0])), tmp, name="cont")
    done = pathlib.Path(res["block2_folder"])
    mc = json.loads((done / "session.json").read_text(encoding="utf-8"))
    tc = read_csv(done / "trials.csv")
    sc = read_csv(done / "summary.csv")
    require(code == 0 and done != stopped and not mc["aborted"]
            and mc["continued_from"] == str(stopped), "a new, finished folder")
    require(mc["settings"]["frequencies"] == [30.0, 40.0],
            "the stopped run's own settings, not the app's current ones")
    require(len(tc) > n_old and tc[:n_old] and {r["part"] for r in tc[:n_old]} == {"1"}
            and {r["part"] for r in tc[n_old:]} == {"2"}
            and [int(r["trial"]) for r in tc] == list(range(1, len(tc) + 1)),
            f"old trials kept (part 1), new ones after them (part 2): {n_old} + {len(tc) - n_old}")
    require(not any(r["category"] == "not_finished" for r in sc)
            and sum(r["category"] == "seen" for r in sc) >= 0.9 * len(sc),
            "every staircase finished")
    require({f.name: f.read_bytes() for f in stopped.iterdir()} == before,
            "the stopped folder is left as it was")
    require(any("CONTINUING a stopped run" in t for t in p.screens), "the operator is told")
    code, res, p = run(job_for("block2", continue_folder=str(done)), tmp, name="cont2")
    require(code == 1 and "nothing to continue" in res.get("error", ""),
            "a finished run cannot be continued (redo it instead)")

    print("9. stopped in Block 1 (all): saved with its map; no Block 2")
    code, res, p = run(job_for("all", flicker=QUICK), tmp, person=Person(escape_block1=15),
                       name="stop1")
    f1s = pathlib.Path(res["folder"])
    require(code == 0 and "block2_folder" not in res and res.get("block2_skipped")
            and (f1s / "map.png").exists() and (f1s / "summary.csv").exists(),
            "Block 1's results so far and its map are saved")

    print("10. the window: Block 2 choice, dialog, job, presets, results")
    from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

    from specvis.app.specvis_ui import (FlickerDialog, FlickerResultsWidget,  # noqa: E402
                                        SpecvisWindow, block2_kind_of, block2_results_widget)

    app = QApplication.instance() or QApplication(sys.argv)
    QMessageBox.information = staticmethod(lambda *a, **k: None)
    QMessageBox.warning = staticmethod(lambda *a, **k: None)
    root = tmp / "ui"
    pdir = root / "output" / "perimetry"
    pdir.mkdir(parents=True)
    win = SpecvisWindow(pdir, root / "output" / "participants.json", PRESETS,
                        pdir / "prior_table.csv", root / "calibration" / "scales.json",
                        root / "calibration" / "ff.json")
    require(win.block2_kind == "flicker", "new Block 2 (flicker) is the default")
    win.f_test.setCurrentText("Blocks 1 + 2")
    win._refresh()
    require("flicker perimetry, Block 2 30 / 40 Hz, on/off, 0.5 s patch" in win.f_summary.toPlainText(),
            "summary line names the flicker test")
    win.f_test.setCurrentText("Blocks 1 + 2 + 3")
    require(win.test == "all" and "Block 2 30 / 40 Hz, Block 3 6 / 10 / 20 Hz"
            in win.f_summary.toPlainText(), "Blocks 1 + 2 + 3 in the Test list")
    j = win.job()
    require(j["block2_kind"] == "flicker" and j["test"] == "all"
            and j["flicker"]["frequencies"] == [30.0, 40.0]
            and j["flicker"]["block3_frequencies"] == [6.0, 10.0, 20.0],
            "the job carries both blocks' frequencies")
    win.f_test.setCurrentText("Block 3 only")
    require(win.test == "block3" and win.b_block1_run.isEnabled(), "Block 3 only")
    win.people.add(store.Participant("TEST"))
    win.patient = win.people.get("TEST")
    win.continue_choice = str(stopped)
    win.test = "block2"
    win._show_test()
    win._refresh()
    require(win.job()["continue_folder"] == str(stopped)
            and "CONTINUE" in win.f_summary.toPlainText()
            and not any("Continue:" in x for x in win.problems()),
            "continue: the job carries the stopped folder")
    win.patient = None
    win.people.add(store.Participant("OTHER"))
    win.patient = win.people.get("OTHER")
    require(any("that run is TEST" in x for x in win.problems()),
            "continuing someone else's run is refused")
    win.f_test.setCurrentText("Blocks 1 + 2")
    require(win.continue_choice is None, "changing the Test choice drops the continue")
    win.flat_field_id = None
    require(any("need a flat-field map" in x for x in win.problems()),
            "Blocks 2/3 with no flat-field map: the test does not start (11 Dec lab timing)")
    win.f_test.setCurrentText("Block 1")
    require(not any("need a flat-field map" in x for x in win.problems()),
            "Block 1 alone does not need it")
    win.f_test.setCurrentText("Blocks 1 + 2")

    dlg = FlickerDialog(win, win.flicker, 239.96, "test", 52, "test", block1_sf=4.0)
    require("40 -> 39.993 Hz (3 frames)" in dlg.info.text() and "min" in dlg.info.text(),
            f"dialog shows the real rates and a duration: {dlg.info.text()[:100]}")
    dlg.freqs.setText("6, 38")
    require(dlg.ok_button.isEnabled() and "Not exact" in dlg.info.text(),
            "38 Hz warned about (shown as the nearest)")
    dlg.freqs.setText("abc")
    require(not dlg.ok_button.isEnabled(), "a non-number blocks OK")
    dlg.freqs.setText("10, 20")
    win.flicker = fl.app_settings(dlg.values())

    path = root / "p.json"
    store.save_settings_file(path, "p", "", settings_to_dict(win.settings), test=win.test,
                             block2=win._block2_saved())
    win.flicker, win.block2_kind = fl.app_defaults(), "classic"
    win._apply_test(store.load_settings_file(path))
    require(win.block2_kind == "flicker" and win.flicker["frequencies"] == [10.0, 20.0],
            "a preset round-trips the flicker choice")
    require(block2_kind_of({"phases": [[0.0]]}) == "classic" and block2_kind_of({}) == "flicker",
            "old presets with stripes settings stay the stripes test")
    view = block2_results_widget(f2)
    require(isinstance(view, FlickerResultsWidget) and view.table.rowCount() == 2,
            "results view: flicker table, one row per frequency")
    win.close()

print()
print("ALL OK" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
