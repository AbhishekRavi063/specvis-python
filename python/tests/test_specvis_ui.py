"""The Specvis-style window, driven offscreen, with the test process replaced by an
in-process run against a simulated observer."""

from __future__ import annotations

import json
import math
import os
import pathlib
import random
import shutil
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

import run_test_process  # noqa: E402
from specvis.app import specvis_map, store  # noqa: E402
from specvis.app.specvis_ui import (CompareDialog, PatientResultsDialog,  # noqa: E402
                                    ResultsDialog, SpecvisWindow, study_value_notes)
from specvis.procedure.perimetry import run_perimetry, settings_from_dict, write_outputs  # noqa: E402
from specvis.stimulus.backend import NullBackend  # noqa: E402

ok = True


def require(condition: bool, what: str) -> None:
    global ok
    print(("  ok   " if condition else "  FAIL ") + what)
    if not condition:
        ok = False


class Observer(NullBackend):
    def __init__(self, width_mm, dist_mm, rng):
        super().__init__(refresh_hz=120.0)
        self.width_mm, self.dist, self.rng = width_mm, dist_mm, rng
        self.pressed_pause = False

    def present_train(self, polarities, fpr, total, fixation=None, response_keys=()):
        r = super().present_train(polarities, fpr, total, fixation, response_keys)
        b = polarities[0].brightness
        c = float((b.max() - b.min()) / (b.max() + b.min()))
        px, py = polarities[0].centre_px
        w, h = self.size_px
        x = math.degrees(math.atan((px - w / 2) * self.width_mm / w / self.dist))
        y = math.degrees(math.atan((h / 2 - py) * self.width_mm / w / self.dist))
        blind = x > 0 or (13 <= abs(x) <= 18 and -4 <= y <= 1)
        p = 0.02 if c < 1e-6 or blind else \
            0.02 + 0.96 * (1 - math.exp(-10 ** (3.5 * (math.log10(c) - math.log10(0.04)))))
        if self.rng.random() < p:
            r.keys = [("space", 300.0)]
        return r

    def wait_for_key(self, keys, timeout_ms, fixation=None, clear_events=True):
        if "p" in keys and not self.pressed_pause:           # press pause once
            self.pressed_pause = True
            return ("p", 10.0)
        return (None, None)


app = QApplication.instance() or QApplication(sys.argv)
for name in ("information", "warning"):
    setattr(QMessageBox, name, staticmethod(lambda *a, **k: None))
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes)

root = pathlib.Path(tempfile.mkdtemp(prefix="refrem_specvis_ui_"))
pdir = root / "output" / "perimetry"
pdir.mkdir(parents=True)
PRESETS = root / "presets"
shutil.copytree(store.PRESETS_DIR, PRESETS)
shutil.copy(pathlib.Path(__file__).parent / "fixtures" / "0_macbook_practice.json", PRESETS)
# 16 Dec: old preset 4 now lives in tests/old_presets; part 7 still checks it.
shutil.copy(pathlib.Path(__file__).parent / "old_presets" / "4_lab_eye_tracker_24-2_30pts_57cm.json", PRESETS)
win = SpecvisWindow(pdir, root / "output" / "participants.json", PRESETS,
                    pdir / "prior_table.csv", root / "calibration" / "scales.json")
win.monitor_pixels = lambda: (3024, 1964)

print("1. Step 1 - patient")
require(win.pages.currentIndex() == 0 and win.left_button.text() == "Exit",
        "opens on Step 1 with Exit")
win._go(1)
require(win.pages.currentIndex() == 0, "Next is refused until a patient is chosen")
win.people.add(store.Participant("PILOT02", first_name="", group="pilot", age="25"))
win.patient = win.people.get("PILOT02")
win._show_patient()
require(win.f_patient_id.text() == "PILOT02", "patient shown in the ID field")
win.apply_preset(1)                                     # MacBook practice (test fixture)
require(win.f_settings.text().startswith("MacBook"), "preset name shown in Settings")
require(win.problems() == [], f"ready to start: {win.problems()}")

print("2. Step 2 - screen and luminance scale")
win._go(1)
require(win.left_button.text() == "Back", "Back replaces Exit after Step 1")
require(win.f_res_x.text() == "3024" and "fits" in win.fit_label.text(),
        "screen bounds and 'the grid fits'")
require(abs(float(win.f_field_x.text()) - 46.67) < 0.05, f"tested field {win.f_field_x.text()} deg")
scale = store.LuminanceScale(store.new_scale_id(), "LAB_TEST", [0.5, 10, 40, 90, 160, 250])
win.scales.put(scale)
win.scale_id = scale.id
win._refresh()
require(win.f_scale_name.text() == "LAB_TEST" and "nominal" not in win.f_bg_lum.text(),
        f"measured scale chosen: background {win.f_bg_lum.text()} cd/m2")
q = store.fit_quality(scale.measurements)
require(q["chi_squared"] < 1 and 0 <= q["p_value"] <= 1, f"fit quality {q}")
s2, cal = run_test_process.settings_and_calibration(win.job())
from specvis.procedure.perimetry import background_for  # noqa: E402
bg_mean, _ = background_for(s2, cal)
require(cal.calibrated and abs(bg_mean - s2.background_cd_m2) < 1.0,
        f"the test process gets the scale and puts the background at "
        f"{s2.background_cd_m2:g} cd/m2 on it ({bg_mean:.2f})")
# 18 Dec 2026: the no-eye-tracker tests: the same test, the + only, no gaze check.
win.f_test.setCurrentText("Block 2 only, no eye tracker")
j = win.job()
require(win.test == "block2" and win.no_tracker and j["test"] == "block2"
        and j["no_eye_tracker"] and j["settings"]["fixation_monitoring"] == "none",
        "'Block 2 only, no eye tracker': test block2, fixation check none in the job")
win.f_test.setCurrentText("Blocks 1 + 2, no eye tracker")
require(win.test == "both" and win.job()["settings"]["fixation_monitoring"] == "none",
        "'Blocks 1 + 2, no eye tracker': test both, no fixation check")
win.f_test.setCurrentText("Block 1")
require(win.test == "block1" and not win.no_tracker, "back to Block 1: eye tracker as set")
win.scale_id = None
win._refresh()

print("3. Steps 3 and 4")
win._go(2)
win.f_sf.setValue(2.0)
require(win.settings.spatial_frequency_cpd == 2.0, "stimulus field reaches the settings")
win.f_sf.setValue(4.0)
win.f_iti_c.setValue(400.0)
win.f_iti_r.setValue(300.0)
require(win.settings.iti_ms == (400.0, 700.0), "interval const/rand -> 400-700 ms")
win.f_iti_c.setValue(300.0)
win.f_iti_r.setValue(500.0)
require("dB" in win.f_db_range.text(), f"contrast range shown: {win.f_db_range.text()}")
win._go(3)
win.f_fix_colour.setCurrentText("black")
win.f_key_pause.setCurrentText("p")
require(win.settings.fixation_colour == "black", "fixation colour reaches the settings")
win.f_key_answer.setCurrentText("p")
require(any("different" in p for p in win.problems()), "same key for answer and pause is refused")
win.f_key_answer.setCurrentText("space")
win._apply(dict(pilot_mode=True, zest=dict(sd_stop=0.2)))
require(win.settings.pilot_mode and abs(win.settings.zest.sd_stop - 0.2) < 1e-9,
        "procedure settings applied")

print("4. START -> results -> other eye")
win._go(4)
require(not win.next_button.isVisible() and win.start_button.isEnabled(),
        "START page: no Next, Start enabled")
require("PILOT02" in win.f_summary.toPlainText(), "summary shows the patient")
shown = []


def fake_launch(mode, job_path, on_done):
    job = json.loads(job_path.read_text(encoding="utf-8"))
    s, cal = run_test_process.settings_and_calibration(job)
    # This observer is hemianopic; about 1 staircase session in 20 then fails the strong-
    # check (miss) test by chance (a lucky press on a blind point). Seeds that pass are used
    # here because this file checks the window, not the method (see test_full_threshold).
    backend = Observer(s.screen_width_mm, s.viewing_distance_mm, random.Random(len(shown) + 11))
    backend.open(3024, 1964, 0.5)
    out = run_perimetry(s, backend, calibration=cal, rng=random.Random(5), show_instructions=False)
    folder = write_outputs(out, pdir / f"{s.participant_id}_{s.eye}_2026110{len(shown)}_1200")
    job_path.with_suffix(".result.json").write_text(json.dumps({"folder": str(folder),
                                                                 "valid": out.valid}), encoding="utf-8")
    on_done(0)


win._launch = fake_launch
win.show_results = lambda info: shown.append(info)
win.start_test()
require(len(shown) == 1 and shown[0].valid and shown[0].eye == "R",
        "a test runs (pause pressed once on the way) and comes back valid")
require(win.b_show.isEnabled() and win.b_repeat.isEnabled(), "Show results / Repeat enabled")
meta = json.loads((shown[0].folder / "session.json").read_text(encoding="utf-8"))
require(meta["settings"]["fixation_colour"] == "black", "settings travel into the session")
win.f_eye.setCurrentIndex(1)
win.start_test()
require(len(shown) == 2 and shown[1].eye == "L", "the other eye runs")
# 9 Dec: a Block 1 not at the study's stimulus (2 c/deg left over from preset 6) asks first.
asked: list = []
QMessageBox.question = staticmethod(
    lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.No)
win.f_sf.setValue(2.0)
win.start_test()
require(len(shown) == 2 and asked and "stripes 2 c/deg (study: 4)" in asked[0],
        "2 c/deg: Start asks first, and No does not start the test")
win.f_sf.setValue(4.0)
asked.clear()
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes)
require(study_value_notes(win.settings) == [] or all("dithering" in n for n in
                                                     study_value_notes(win.settings)),
        f"4 c/deg, 2 deg, 200 ms: nothing else to ask ({study_value_notes(win.settings)})")

print("5. results, patient results, compare, delete")
d = ResultsDialog(win, shown[0], offer_next=True)
require(not d.map_image.pixmap().isNull(), "contour map drawn")
d.scheme.setCurrentText(specvis_map.MONO)
d.iso.setValue(2.0)
d.redraw()
require(not d.map_image.pixmap().isNull(), "redraw with Monochromatic, isofactor 2")
csv_path = root / "map.csv"
specvis_map.export_map_data(d.rows, csv_path)
require("contrast_db" in csv_path.read_text(encoding="utf-8"), "export data writes the dB values")
pr = PatientResultsDialog(win, "PILOT02", pdir)
require(pr.table.rowCount() == 2, "patient results list both sessions")
CompareDialog(win, pr.sessions[0], pr.sessions[1])
require(True, "compare maps and table open")
pr.table.selectRow(0)
pr.delete()
require(pr.table.rowCount() == 1 and (pdir / "_deleted").exists() and
        any((pdir / "_deleted").iterdir()), "delete moves the session to _deleted (recoverable)")

print("6. remembered next time")
win._save_last()
again = SpecvisWindow(pdir, root / "output" / "participants.json", PRESETS,
                      pdir / "prior_table.csv", root / "calibration" / "scales.json")
require(again.patient and again.patient.id == "PILOT02" and again.settings.eye == "L",
        "patient and settings come back")

print("7. lab PC 8 Dec: remembered steps 2/1/2 (halved twice) under preset 4's name")
import json as _json  # noqa: E402
from specvis.procedure.perimetry import settings_from_dict as _sfd, settings_to_dict as _std  # noqa: E402
p4 = next(q for q in store.list_presets(PRESETS) if q.name.startswith("Lab: 24-2 (30 points)")
          and q.test == "block1" and "2 c/deg" not in q.name)
base = _std(_sfd(dict(_std(again.settings), **p4.settings)))
last = _json.loads(again.last_file.read_text(encoding="utf-8"))
for steps, label in (((2.0, 1.0, 2.0), "healed"), ((3.5, 2.0, 4.0), "edited")):
    last.update(settings_name=p4.name, settings=dict(base, ft_coarse_step_db=steps[0],
                ft_fine_step_db=steps[1], ft_retest_db=steps[2], db_scale=10.0))
    again.last_file.write_text(_json.dumps(last), encoding="utf-8")
    w3 = SpecvisWindow(pdir, root / "output" / "participants.json", PRESETS,
                       pdir / "prior_table.csv", root / "calibration" / "scales.json")
    w3.monitor_pixels = lambda: (3024, 1964)
    w3._refresh()
    got = (w3.settings.ft_coarse_step_db, w3.settings.ft_fine_step_db, w3.settings.ft_retest_db)
    problems = " ".join(w3.start_problems()) if hasattr(w3, "start_problems") else ""
    if label == "healed":
        require(got == (4.0, 2.0, 4.0), f"2/1/2 put back to 4/2/4 on start ({got})")
        require("set back to the standard 4/2" in w3.status.text(), "and the status line says so")
        require(w3.f_settings.text() == p4.name, "the preset name then really matches: no mark")
        require("Full Threshold 4-2" in w3.f_proc_summary.text(), "method line: 4-2")
    else:
        require(got == steps, "usable non-standard steps are kept (an operator's choice)")
        require(w3.f_settings.text() == p4.name + " (edited)",
                f"the name is marked when the values differ ({w3.f_settings.text()!r})")
        require("Full Threshold 3.5-2" in w3.f_proc_summary.text()
                and "NOTE: not the standard" in w3.f_proc_summary.text(),
                "method line shows the live 3.5-2 and a note")
        w3.apply_preset(1 + w3.presets.index(next(q for q in w3.presets if q.name == p4.name)))
        require((w3.settings.ft_coarse_step_db, w3.settings.ft_fine_step_db,
                 w3.settings.ft_retest_db) == (4.0, 2.0, 4.0)
                and w3.f_settings.text() == p4.name,
                "loading preset 4 now really sets 4/2/4, and the mark goes")
    w3.close()

win.close()
again.close()
shutil.rmtree(root, ignore_errors=True)
sys.exit(0 if ok else 1)
