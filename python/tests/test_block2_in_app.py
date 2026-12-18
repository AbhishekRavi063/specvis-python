"""Block 2 inside the app (30 Nov): the Test dropdown (Block 1 only / Block 1 + Block 2 /
Block 2 only), the Block 2 settings, presets, and the stimulus process running both
blocks in one window with one tracker, against simulated people."""

from __future__ import annotations

import json
import math
import os
import pathlib
import random
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))

import numpy as np  # noqa: E402

import run_test_process  # noqa: E402
from specvis.app import store  # noqa: E402
from specvis.core import flatfield, photometry  # noqa: E402
from specvis.procedure import block2 as b2  # noqa: E402
from specvis.procedure.fixation import ScriptedMonitor  # noqa: E402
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
    """Healthy, steady: Block 1 -- presses for patches stronger than 4 % contrast, except
    in the blind spot; Block 2 -- says the right stripe direction for every patch, never
    presses on a catch trial. ``escape_after`` Block 2 patches, presses Escape."""

    def __init__(self, width_mm=542.3, dist_mm=570.0, escape_after=None, escape_block1=False):
        super().__init__(refresh_hz=239.76)
        self.width_mm, self.dist = width_mm, dist_mm
        self.current = None
        self.block2_patches = 0
        self.escape_after, self.escape_block1 = escape_after, escape_block1
        self.block1_patches = 0
        self.screens = []

    def _deg(self, centre):
        w, h = self.size_px
        return (math.degrees(math.atan((centre[0] - w / 2) * self.width_mm / w / self.dist)),
                math.degrees(math.atan((h / 2 - centre[1]) * self.width_mm / w / self.dist)))

    def present_train(self, polarities, fpr, total, fixation=None, response_keys=()):
        r = super().present_train(polarities, fpr, total, fixation, response_keys)
        b = polarities[0].brightness
        x, y = self._deg(polarities[0].centre_px)
        blind = 12 <= abs(x) <= 18 and -5 <= y <= 2
        if "left" in response_keys:                         # Block 2
            self.block2_patches += 1
            if self.escape_after is not None and self.block2_patches > self.escape_after:
                r.keys = [("escape", 300.0)]
                return r
            horizontal = np.abs(np.diff(b, axis=0)).mean() > np.abs(np.diff(b, axis=1)).mean()
            if not blind:
                r.keys = [("left" if horizontal else "up", 600.0)]
            return r
        self.block1_patches += 1                            # Block 1
        if self.escape_block1 and self.block1_patches > 20:
            r.keys = [("escape", 300.0)]
            return r
        c = float((b.max() - b.min()) / (b.max() + b.min())) if b.max() > 0 else 0.0
        if c > 0.04 and not blind:
            r.keys = [("space", 400.0)]
        return r

    def show_screen(self, text, marks=(), keys=("space",)):
        self.screens.append(text)
        return keys[0]


class CalTracker(ScriptedMonitor):
    """A calibratable tracker, always on target, 570 mm away, head centred; counts
    calibrations and connections."""
    calibration_supported = True

    def __init__(self):
        super().__init__(lambda i: (0.0, 0.0))
        self.calls, self.look, self.begins = [], (0.0, 0.0), 0

    def begin(self, backend, to_deg):
        self.begins += 1
        super().begin(backend, to_deg)

    def target_shown(self, x, y):
        self.look = (x, y)

    def current(self):
        self._add(__import__("time").perf_counter(), self.look)
        return self.look

    def patch_shown(self, t0, t1):
        self.look = (0.0, 0.0)
        super().patch_shown(t0, t1)

    def eye_distance_mm(self, window_s=0.5):
        return 570.0

    def display_area(self):
        return dict(width_mm=542.3, height_mm=305.0)

    def head_position(self):
        return dict(left=(-32.0, 170.0, 570.0), right=(32.0, 170.0, 570.0),
                    distance_mm=570.0, left_box=(0.5, 0.5, 0.5), right_box=(0.5, 0.5, 0.5))

    def cal_enter(self, eye=None):
        self.calls.append(("enter", eye))

    def cal_point(self, x, y):
        return True

    def cal_compute(self):
        self.calls.append("compute")
        return dict(ok=True, status="success", points=5)

    def cal_leave(self):
        pass


SCALE = dict(dataclasses_free=True)


def lab_map() -> dict:
    lab = {"centre": 0.0, "top": -12.28, "bottom": -9.73, "left": -9.62, "right": -6.24,
           "top-left": -9.89, "top-right": -10.75, "bottom-left": -10.82,
           "bottom-right": -4.54}
    fx, fy = photometry.place_fractions()
    places = []
    for p, pct in lab.items():
        x, y = photometry.place_offset(p, fx, fy)
        places.append(dict(place=p, x_frac=x, y_frac=y, pct=pct))
    import dataclasses
    return dataclasses.asdict(flatfield.FlatFieldMap(id="FF_test", name="BenQ test map",
                                                     places=places, monitor="BenQ"))


def job_for(test, pid="TEST", eye="R", tracker=True, block2=None, block1_folder="",
            flat=False) -> dict:
    d = dict(PRESET4["settings"], participant_id=pid, eye=eye, blind_spot_map=False,
             pilot_mode=True)
    if not tracker:
        d["fixation_monitoring"] = "none"
    s = settings_to_dict(settings_from_dict(d))
    return {"settings": s, "screen": 0, "fullscreen": True,
            "scale": dict(name="LAB_TEST", measurements=[0.5, 10, 40, 90, 160, 250]),
            "flat_field": lab_map() if flat else None,
            "test": test, "block2": block2 or {}, "block1_folder": block1_folder}


def run(job, tmp: pathlib.Path, person=None, monitor=None, name="job"):
    person = person or Person()
    person.open(1920, 1080, 0.5)
    path = tmp / f"{name}.result.json"
    code = run_test_process.run_job(
        job, person, path, perimetry_dir=tmp / "perimetry", block2_dir=tmp / "block2",
        blind_spots=store.BlindSpotStore(tmp / "blind_spots.json"), rng=random.Random(3),
        show_instructions=True, monitor=monitor, report=True)
    return code, json.loads(path.read_text(encoding="utf-8")), person


QUICK = dict(phases=[[0.0], [20.0]], repeats=1, catch_fraction=0.1)

with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)

    print("1. Block 1 only: as before")
    code, res, p = run(job_for("block1", tracker=False), tmp, name="b1")
    folder1 = pathlib.Path(res.get("folder", ""))
    require(code == 0 and set(res) == {"test", "folder", "valid"} and res["valid"],
            f"result holds the Block 1 folder and validity only: {sorted(res)}")
    require(all((folder1 / f).exists() for f in ("summary.csv", "session.json", "trials.csv"))
            and not (tmp / "block2").exists(), "Block 1 files written; no Block 2 folder")
    require(not any("STRIPES" in t for t in p.screens), "no Block 2 screens")
    old_job = job_for("block1", tracker=False)
    for k in ("test", "block2", "block1_folder"):
        old_job.pop(k)
    code, res_old, _ = run(old_job, tmp, name="old")
    require(code == 0 and res_old.get("test") == "block1" and res_old.get("folder"),
            "an old job file without 'test' still runs Block 1")

    print("2. Block 2 only, no Block 1 run for this person and eye")
    code, res, p = run(job_for("block2", pid="NOBODY"), tmp, name="none")
    require(code == 1 and "No finished Block 1 run for NOBODY" in res.get("error", "")
            and any("Cannot run" in t for t in p.screens),
            "a clear refusal, shown on the screen too, no crash")

    print("3. Block 1 + Block 2, eye tracker: setup once, Block 2 on the new map")
    ct = CalTracker()
    code, res, p = run(job_for("both", block2=QUICK, flat=True), tmp, monitor=ct, name="both")
    require(code == 0 and res.get("valid") and res.get("block2_valid")
            and not res.get("block2_aborted"), f"both blocks ran and are valid: {res}")
    enters = [c for c in ct.calls if isinstance(c, tuple) and c[0] == "enter"]
    require(len(enters) == 1, f"the tracker was calibrated once ({len(enters)})")
    require(ct.begins == 2, "one tracker object for both blocks (started per block)")
    f1, f2 = pathlib.Path(res["folder"]), pathlib.Path(res["block2_folder"])
    mrows = (f1 / "metrics.csv").read_text(encoding="utf-8")
    require(all(k in mrows for k in ("TP (true", "TN (true", "FP (false", "FN (false")),
            "18 Dec: Block 1 folder has metrics.csv with TP, TN, FP, FN")
    m1 = json.loads((f1 / "session.json").read_text(encoding="utf-8"))
    m2 = json.loads((f2 / "session.json").read_text(encoding="utf-8"))
    require(m2["block1_folder"] == str(f1) and m2["settings"]["block1_folder"] == str(f1),
            "Block 2 used the folder Block 1 just wrote")
    require(m2["started_from"] == "app, mode both" and m2["settings"]["setup"] is False,
            "session.json: started from the app, mode both; Block 2 setup off")
    require(m2["settings"]["phases"] == [[0.0], [20.0]] and m2["settings"]["repeats"] == 1,
            "all Block 2 settings stored")
    require(m2["calibration"]["source"] == m1["luminance"]["source"]
            if "luminance" in m1 else "LAB_TEST" in m2["calibration"]["source"],
            f"the Step 2 scale reached Block 2: {m2['calibration']['source']}")
    require(m2["flat_field"].get("name") == "BenQ test map"
            and m1.get("flat_field", {}).get("name") == "BenQ test map",
            "the Step 2 flat-field map was used by both blocks")
    require(abs(m2["settings"]["viewing_distance_mm"] - 570.0) < 1e-9
            and m2["settings"]["eye"] == "R" and m2["settings"]["participant_id"] == "TEST"
            and m2["settings"]["fixation_monitoring"] == "eye tracker",
            "participant, eye, distance and fixation check came from the app")
    order = [i for i, t in enumerate(p.screens) if "Part 1 finished" in t]
    stripes = [i for i, t in enumerate(p.screens) if t.startswith("THE STRIPES TEST")]
    require(order and stripes and order[0] < stripes[0]
            and "UP arrow = vertical" in p.screens[order[0]],
            "a pause screen in Block 2's words, then Block 2's instructions")
    require(all((f2 / x).exists() for x in ("trials.csv", "summary.csv", "overall.csv",
                                             "results_std.csv", "block2_greymap.png")),
            "Block 2 files and the report's figures written")
    g = b2.results_by_group(f2)
    groups = {(r["condition"], r["places"]) for r in g["rows"]}
    require(("static", "seen") in groups and ("20 Hz", "blind spot") in groups
            and g["catch_trials"] > 0 and g["false_presses"] == 0,
            f"results per condition and place group, catch trials: {sorted(groups)[:4]}...")
    seen = next(r for r in g["rows"] if r["condition"] == "static" and r["places"] == "seen")
    require(seen["right_pct"] == 100 and seen["p_vs_50"] < 0.001,
            f"direction right on seen spots, p vs 50 %: {seen}")

    print("4. Block 1 + Block 2 when Block 1 is stopped")
    code, res, p = run(job_for("both", tracker=False, block2=QUICK), tmp,
                       person=Person(escape_block1=True), name="stop1")
    require(code == 0 and res.get("folder") and "block2_folder" not in res
            and "did not start" in res.get("block2_skipped", ""),
            "Block 2 does not start; Block 1's result is saved")
    require(json.loads((pathlib.Path(res["folder"]) / "session.json").read_text(encoding="utf-8"))["aborted"],
            "the saved Block 1 says stopped early")

    print("5. Escape during Block 2")
    code, res, p = run(job_for("both", tracker=False, block2=QUICK), tmp,
                       person=Person(escape_after=10), name="esc2")
    f2 = pathlib.Path(res["block2_folder"])
    rows = (f2 / "trials.csv").read_text(encoding="utf-8").strip().splitlines()
    require(res.get("valid") and res["block2_aborted"] and not res["block2_valid"]
            and 5 <= len(rows) - 1 < 40,
            f"partial Block 2 saved ({len(rows) - 1} trials), marked stopped")
    m1 = json.loads((pathlib.Path(res["folder"]) / "session.json").read_text(encoding="utf-8"))
    require(m1["session_valid"] and not m1["aborted"]
            and (pathlib.Path(res["folder"]) / "summary.csv").exists(),
            "Block 1 untouched and saved")

    print("6. Block 2 only on the latest finished run, and on a chosen one")
    code, res, p = run(job_for("block2", tracker=False, block2=QUICK), tmp, name="only")
    m = json.loads((pathlib.Path(res["block2_folder"]) / "session.json").read_text(encoding="utf-8"))
    latest = b2.latest_block1("TEST", "R", tmp / "perimetry")
    require(code == 0 and "folder" not in res and m["block1_folder"] == str(latest)
            and m["started_from"] == "app, mode block2",
            f"Block 2 only uses the latest finished Block 1 run ({latest.name})")
    code, res, p = run(job_for("block2", tracker=False, block2=QUICK,
                               block1_folder=str(folder1)), tmp, name="chosen")
    m = json.loads((pathlib.Path(res["block2_folder"]) / "session.json").read_text(encoding="utf-8"))
    require(m["block1_folder"] == str(folder1), "a Block 1 run chosen by hand is used")

    print("7. validation")
    for bad, what in ((dict(phases=[[0.0], [150.0]]), "a rate above refresh / 2"),
                      (dict(phases=[[0.0], []]), "an empty part"),
                      (dict(train_ms=0.0), "patch time 0"),
                      (dict(repeats=0), "repeats below 1")):
        try:
            b2.block2_settings(bad).validate(239.76)
            require(False, f"{what} refused")
        except SessionError as e:
            require(True, f"{what} refused: {e}")
    require(b2.parse_rates("static") == (0.0,) and b2.parse_rates("20, 38 Hz") == (20.0, 38.0),
            "rates typed as 'static' and '20, 38'")
    est = b2.estimate(b2.block2_settings({}), 32)
    require(est["patches"] == 32 * 2 * 2 * 3 and 25 < est["minutes"] < 60,
            f"duration estimate: {est['trials']} trials, {est['minutes']:.0f} min")

print("8. the window: Test dropdown, Block 2 dialog, presets, summary, patient form")
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from specvis.app.specvis_ui import (Block2Dialog, PatientDialog, SpecvisWindow,  # noqa: E402
                                    TESTS)

app = QApplication.instance() or QApplication(sys.argv)
QMessageBox.information = staticmethod(lambda *a, **k: None)
QMessageBox.warning = staticmethod(lambda *a, **k: None)
with tempfile.TemporaryDirectory() as tmp:
    root = pathlib.Path(tmp)
    pdir = root / "output" / "perimetry"
    pdir.mkdir(parents=True)
    win = SpecvisWindow(pdir, root / "output" / "participants.json", PRESETS,
                        pdir / "prior_table.csv", root / "calibration" / "scales.json",
                        root / "calibration" / "ff.json")
    require(win.test == "block1" and win.f_test.currentText() == "Block 1",
            "default: Block 1 only")
    require(win.job()["test"] == "block1", "the job says block1")

    d = PatientDialog(win, eye="R")
    labels = [d.layout().itemAt(i, d.layout().ItemRole.LabelRole).widget().text()
              for i in range(d.layout().rowCount())
              if d.layout().itemAt(i, d.layout().ItemRole.LabelRole)]
    shown = [lab for i, lab in enumerate(labels)
             if d.layout().isRowVisible(i)]
    require(shown == ["ID *", "Name", "Age", "Tested eye", "Correction worn",
                      "Right eye power (optional)", "Left eye power (optional)"],
            f"new patient asks ID, name, age, eye, the correction worn and (optional, "
            f"11 Dec) each eye's power: {shown}")
    d.f_corr.setCurrentText("own glasses")
    d.f_age.setText("45")
    shown = [lab for i, lab in enumerate(labels) if d.layout().isRowVisible(i)]
    require("Lens power used" in shown and "Right eye power (optional)" in shown
            and "trial lens" in d.hint.text(),
            "glasses: the lens row appears (eye powers always shown); age 45 -> the "
            "+1.5 D hint")
    d.f_corr.setCurrentText("(not recorded)")
    d.f_id.setText("PT07")
    d.f_age.setText("54")
    d.f_eye.setCurrentIndex(1)
    p = d.patient()
    require(p.id == "PT07" and p.age == "54" and d.eye == "L" and p.name == "",
            "name optional; eye returned")
    old = store.Participant("PT08", group="patient", phone="123", first_name="A",
                            last_name="B", age="60")
    e = PatientDialog(win, old)
    e.f_age.setText("61")
    q = e.patient()
    require(q.group == "patient" and q.phone == "123" and q.name == "A B" and q.age == "61",
            "editing keeps older fields it no longer shows")

    win.people.add(store.Participant("TEST"))
    win.patient = win.people.get("TEST")
    win.f_test.setCurrentText("Block 2 only")
    require(win.test == "block2" and not win.f_procedure.isEnabled()
            and not win.f_pilot.isEnabled() and win.b_block2.isEnabled()
            and win.b_block1_run.isEnabled(),
            "Block 2 only: procedure and pilot greyed out; Block 2 buttons on")
    require(any("no finished Block 1 run for TEST" in x for x in win.problems())
            and not win.start_button.isEnabled(), "Block 2 only without a Block 1 run: refused")

    win.f_test.setCurrentText("Blocks 1 + 2")
    win.block2_kind = "classic"                 # the old stripes test (flicker is the default)
    win.block2 = b2.app_settings(dict(forced_choice=True, awareness_rating=True))
    win._refresh()
    require("Test               Blocks 1 + 2 (forced choice, rating on, rates static / "
            "20, 38 Hz)" in win.f_summary.toPlainText(), "the summary line")
    j = win.job()
    require(j["test"] == "both" and j["block2"]["forced_choice"] is True
            and j["block2"]["phases"] == [[0.0], [20.0, 38.0]], "the job carries Block 2")

    dlg = Block2Dialog(win, win.block2, 240.5, "test", 32, "test", block1_sf=4.0)
    require("38 Hz -> 40.08 Hz" in dlg.info.text() and "min" in dlg.info.text(),
            f"dialog shows the real rates and a duration: {dlg.info.text()[:90]}")
    dlg.phase2.setText("20, 130")
    require(not dlg.ok_button.isEnabled() and "cannot be shown" in dlg.info.text(),
            "a rate above refresh / 2 blocks OK")
    dlg.phase2.setText("abc")
    require(not dlg.ok_button.isEnabled(), "nonsense rates block OK")
    dlg.phase2.setText("6, 10")
    dlg.sf.setValue(2.0)
    require(dlg.ok_button.isEnabled() and "differs from Block 1" in dlg.info.text(),
            "a stripe frequency unlike Block 1's is flagged")
    require(dlg.values()["phases"] == [[0.0], [6.0, 10.0]], "dialog values")

    path = root / "p5.json"
    win.block2 = b2.app_settings(dlg.values())
    store.save_settings_file(path, "p5", "", settings_to_dict(win.settings), test=win.test,
                             block2=win.block2)
    win.f_test.setCurrentText("Block 1")
    win.block2 = b2.app_defaults()
    back = store.load_settings_file(path)
    win._apply_test(back)
    require(win.test == "both" and win.block2["phases"] == [[0.0], [6.0, 10.0]]
            and abs(win.block2["spatial_frequency_cpd"] - 2.0) < 1e-9
            and win.f_test.currentText() == "Blocks 1 + 2",
            "a preset round-trips the Test choice and the Block 2 settings")
    old4 = store.load_settings_file(OLD_PRESETS / "4_lab_eye_tracker_24-2_30pts_57cm.json")
    win._apply_test(old4)
    require(win.test == "block1" and win.block2 == b2.app_defaults(),
            "an old preset loads as Block 1 only, Block 2 defaults")
    win._save_last()
    again = SpecvisWindow(pdir, root / "output" / "participants.json", PRESETS,
                          pdir / "prior_table.csv", root / "calibration" / "scales.json",
                          root / "calibration" / "ff.json")
    require(again.test == "block1", "remembered next time")
    win.close()
    again.close()

print()
print("ALL OK" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
