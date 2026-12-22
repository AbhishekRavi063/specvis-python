"""Freqcheck (22 Dec 2026): 200 ms forced choice at each spot's Block 1 threshold,
6/10/20/30/40 Hz and static, at 4 grid spots near the + and 4 near the blind spot. Through the
app's stimulus process against a simulated person with an oval blind spot."""

from __future__ import annotations

import collections
import csv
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

import numpy as np  # noqa: E402

import run_test_process  # noqa: E402
from specvis.procedure import freqcheck as fc  # noqa: E402
from specvis.procedure.fixation import ScriptedMonitor  # noqa: E402
from specvis.procedure.perimetry import settings_from_dict, settings_to_dict  # noqa: E402
from specvis.stimulus.backend import NullBackend  # noqa: E402

ok = True
PRESET4 = json.loads((HERE / "tests" / "old_presets" / "4_lab_eye_tracker_24-2_30pts_57cm.json"
                      ).read_text(encoding="utf-8"))
W, H, MM, DIST = 1920, 1080, 542.3, 570.0


def require(condition, what: str) -> None:
    global ok
    print(("  ok    " if condition else "  FAIL  ") + what)
    ok = ok and bool(condition)


class Person(NullBackend):
    """An oval blind spot; presses ``lag`` steps after the moving spot vanishes or comes
    back; answers right for every patch outside the blind spot, guesses inside it."""

    def __init__(self, centre=(16.2, -3.0), half=(2.8, 3.4), lag=4, leak=0.0,
                 escape_after=None, never_press=False):
        super().__init__(refresh_hz=239.96)
        self.centre, self.half, self.lag = centre, half, lag
        self.leak, self.escape_after, self.never_press = leak, escape_after, never_press
        self.rng = random.Random(5)
        self.visible, self.due, self.patches = True, [], []
        self.all_screens, self.answers = [], {}

    def deg(self, c):
        return (math.degrees(math.atan((c[0] - W / 2) * MM / W / DIST)),
                math.degrees(math.atan((H / 2 - c[1]) * MM / W / DIST)))

    def inside(self, x, y):
        return (((x - self.centre[0]) / self.half[0]) ** 2
                + ((y - self.centre[1]) / self.half[1]) ** 2) <= 1

    def present_train(self, tex, k, total, fixation=None, response_keys=()):
        r = super().present_train(tex, k, total, fixation, response_keys)
        x, y = self.deg(tex[0].centre_px)
        b = tex[0].brightness
        blind = self.inside(x, y)
        if not response_keys:                                   # the moving spot
            self.due = [n - 1 for n in self.due]
            if self.visible == blind:
                self.visible = not blind
                self.due.append(self.lag)
            return r
        if blind and self.rng.random() < self.leak:
            blind = False
        if "left" not in response_keys:                         # the yes/no check
            r.keys = [] if blind else [("space", 400.0)]
            return r
        self.patches.append((round(x, 1), round(y, 1), len(tex), k, total,
                             float(b.max() - b.min())))
        if self.escape_after and len(self.patches) > self.escape_after:
            r.keys = [("escape", 10.0)]
            return r
        horizontal = np.abs(np.diff(b, axis=0)).mean() > np.abs(np.diff(b, axis=1)).mean()
        r.keys = [(self.rng.choice(("left", "up")) if blind else
                   "left" if horizontal else "up", 600.0)]
        return r

    def wait_for_key(self, keys, timeout_ms, fixation=None, clear_events=True):
        if clear_events:
            self.due, self.visible = [], True
        elif "space" in keys and timeout_ms == 0 and self.due and self.due[0] <= 0:
            self.due.pop(0)
            if not self.never_press:
                return "space", 0.0
        return None, None

    def show_screen(self, text, marks=(), keys=("space",)):
        self.all_screens.append(text)
        for part, key in self.answers.items():
            if part in text:
                return key
        return keys[0]


def block1(root: pathlib.Path, contrast=0.05) -> str:
    d = root / "perimetry" / "TEST_R_20261222_100000"
    d.mkdir(parents=True)
    with open(d / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x_deg", "y_deg", "valid", "threshold_contrast", "category"])
        for x in (-21, -15, -9, -3, 3, 9, 15, 21):
            for y in (-9, -3, 3, 9):
                if (x, y) in ((15, -3), (15, 3)):
                    continue                            # Block 1 leaves these two out
                c = (contrast + 0.01 * (x > 0) if abs(x) == abs(y) == 3 else 0.3)
                w.writerow([x, y, True, c, "seen"])
    (d / "session.json").write_text(json.dumps(dict(
        settings=dict(eye="R", screen_width_mm=MM, viewing_distance_mm=DIST,
                      spatial_frequency_cpd=4.0, diameter_degrees=2.0),
        blind_spot_grid_points_dropped=[[15, -3], [15, 3]],
        blind_spot=dict(used_xy=[15.5, -1.5]))), encoding="utf-8")
    return str(d)


def run(person, tmp, tracker=False, monitor=None, **choices):
    s = settings_to_dict(settings_from_dict(dict(
        PRESET4["settings"], participant_id="TEST", eye="R",
        fixation_monitoring="eye tracker" if tracker else "none")))
    job = dict(settings=s, scale=dict(name="T", measurements=[0.5, 10, 40, 90, 160, 250]),
               flat_field=None, test="freqcheck", block1_folder="",
               freqcheck=dict(dict(trials_per_spot=2, practice_trials=2), **choices))
    person.open(W, H, 0.5)
    path = pathlib.Path(tmp) / "job.result.json"
    code = run_test_process.run_job(job, person, path, perimetry_dir=pathlib.Path(tmp) / "perimetry",
                                    block2_dir=pathlib.Path(tmp) / "block2",
                                    rng=random.Random(3), monitor=monitor)
    result = json.loads(path.read_text(encoding="utf-8"))
    folder = pathlib.Path(result["freqcheck_folder"]) if "freqcheck_folder" in result else None
    return code, result, folder


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


print("1. a whole run without an eye tracker")
with tempfile.TemporaryDirectory() as tmp:
    block1(pathlib.Path(tmp))
    p = Person()
    code, result, folder = run(p, tmp)
    require(code == 0 and folder and folder.parent.name == "freqcheck", f"runs and saves {result}")
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    rows = read(folder / "trials.csv")
    m = meta["setup"]["blind_spot_mapping"]
    cx, cy = m["centre_xy"]
    require(abs(cx - 16.2) < 0.35 and abs(cy + 3.0) < 0.35,
            f"blind spot found at ({cx}, {cy}), true (16.2, -3.0), reaction lag cancelled")
    a = m["attempts"][-1]
    require(abs(a["width_deg"] - 5.6) < 0.6 and abs(a["height_deg"] - 6.8) < 0.6,
            f"its size {a['width_deg']} x {a['height_deg']} (true 5.6 x 6.8)")
    require(len(a["passes"]) == 18, "3 round trips on 3 lines = 18 passes")
    require([c["shown"] for c in m["checks"]] == [20, 20] and m["safe"],
            "checked with 20 patches before the test and halfway, seen 0 times")
    n = collections.Counter((r["place"], r["condition"]) for r in rows)
    require(len(rows) == 96 and len(n) == 48 and set(n.values()) == {2},
            "8 grid spots x 6 conditions x 2 trials")
    require(len({(r["place"], r["condition"]) for r in rows[:48]}) == 48,
            "the first half holds every spot and condition once")
    area = {r["place"]: r["kind"] for r in rows}
    require(area == {"(+3, +3)": "fovea", "(-3, +3)": "fovea", "(-3, -3)": "fovea",
                     "(+3, -3)": "fovea", "(+15, -3)": "blind spot",
                     "(+21, -3)": "beside blind spot", "(+15, +3)": "beside blind spot",
                     "(+15, -9)": "beside blind spot"}, f"the spots and areas: {area}")
    cs = collections.defaultdict(set)
    for r in rows:
        cs[r["place"]].add(round(float(r["contrast"]), 3))
    top = max(max(v) for v in cs.values())
    require(cs["(+3, +3)"] == {0.06} and cs["(-3, -3)"] == {0.05} and cs["(+21, -3)"] == {0.3},
            "each spot at its own Block 1 threshold, unchanged, the same for all conditions")
    require(cs["(+15, -3)"] == cs["(+15, +3)"] == {top} and top > 0.9,
            f"spots Block 1 left out: the strongest contrast ({top})")
    require({c["condition"] for c in rows} == {"6 Hz", "10 Hz", "20 Hz", "30 Hz", "40 Hz",
                                               "static"}, "one static, no half contrast")
    ks = {r["condition"]: int(r["frames_per_state"]) for r in rows}
    require([ks[c] for c in ("6 Hz", "10 Hz", "20 Hz", "30 Hz", "40 Hz")] == [20, 12, 6, 4, 3]
            and all(r["train_frames"] == "48" for r in rows), "right frames, 48 = 200 ms")
    require({t[2] for t in p.patches if t[3] == 48} == {1} and len(p.patches) == 98, "static is one steady picture")
    require(all(r["real_hz"] == "" and r["shown_hz"] == "0.0" for r in rows
                if r["condition"].startswith("static")), "static has no flicker rate")
    summ = {(r["area"], r["condition"]): r for r in read(folder / "summary.csv")}
    require(len(summ) == 18 and summ["fovea", "30 Hz"]["right_pct"] == "100.0"
            and summ["beside blind spot", "30 Hz"]["trials"] == "6"
            and len(read(folder / "by_place.csv")) == 48, "summary per area and per spot")
    inside = [r for r in rows if r["kind"] == "blind spot"]
    right = sum(r["outcome"] == "right" for r in inside)
    require(len(inside) == 12 and 1 <= right <= 11, f"blind spot near guessing ({right}/{len(inside)})")
    require((folder / "curve.png").exists() and "NO EYE TRACKER" in "".join(p.all_screens)
            and any("No eye tracker" in x for x in meta["honest_limits"]),
            "curve drawn; the missing eye tracker is said and saved")

print("2. an unsafe blind spot, failed mapping, stopping early")
with tempfile.TemporaryDirectory() as tmp:
    block1(pathlib.Path(tmp))
    p = Person(leak=0.5)
    _, _, folder = run(p, tmp, map_blind_spot=False)
    m = json.loads((folder / "session.json").read_text(encoding="utf-8"))["setup"][
        "blind_spot_mapping"]
    require(m["safe"] is False and any("NOT SAFE" in t for t in p.all_screens),
            "patches seen in the blind spot: the operator is told, saved as not safe")
    p = Person(never_press=True)
    _, _, folder = run(p, tmp)
    m = json.loads((folder / "session.json").read_text(encoding="utf-8"))["setup"][
        "blind_spot_mapping"]
    require("failed" in m["status"] and m["centre_xy"] == [15.5, -1.5],
            "no presses: mapping fails, Block 1's position is used")
    _, result, folder = run(Person(escape_after=30), tmp, practice_trials=0)
    require(result["freqcheck_aborted"] and len(read(folder / "trials.csv")) == 30,
            "Escape: the 30 trials done are saved")
    p = Person()
    p.answers = {"FINDING YOUR BLIND SPOT": "escape"}
    code, result, folder = run(p, tmp)
    require(code == 0 and result["freqcheck_aborted"] and (folder / "session.json").exists(),
            "Escape during the mapping: saved, no error")
    code, result, _ = run(Person(), pathlib.Path(tmp) / "none") if (
        (pathlib.Path(tmp) / "none").mkdir() is None) else None
    require(code == 1 and "Block 1" in result["error"], "no Block 1 run: refused")

print("3. with an eye tracker: 1 deg at the blind spot, the usual limit elsewhere")
s = fc.freqcheck_settings(None, fixation_tolerance_deg=3.0)
plan = fc.FreqcheckPlan(s)
tol = {k: plan.tolerance(fc.fl.Track(fc.Place(k, 0, 0, k), 6.0, None, "", 1.0))
       for k in fc.AREAS}
require(tol == {"fovea": 3.0, "blind spot": 1.0, "beside blind spot": 1.0}, f"gaze limits {tol}")
require(s.trials_total() == 720 and s.minutes() < 30,
        f"720 trials, about {s.minutes():.0f} min")
with tempfile.TemporaryDirectory() as tmp:
    s = fc.freqcheck_settings(None, block1_folder=block1(pathlib.Path(tmp)))
    kinds = [p.kind for p in s.places((17.9, 0.0), (5.0, 5.0))]
    require("blind spot" not in kinds and len(kinds) == 8, "a map no grid spot fits in: none inside")

with tempfile.TemporaryDirectory() as tmp:
    folder1 = block1(pathlib.Path(tmp))


    class Gaze(ScriptedMonitor):
        """2 deg off the + in every 5th patch; steady otherwise. Samples all the time."""

        def between(self, t0, t1):
            return [(2.0, 0.0) if self.patch % 5 == 0 else (0.0, 0.0)] * 20

    p = Person()
    p.open(W, H, 0.5)
    out = fc.run_freqcheck(fc.freqcheck_settings(
        dict(trials_per_spot=2, practice_trials=0), block1_folder=folder1, setup=False,
        fixation_monitoring="eye tracker", recalibrate_between_blocks=False), p,
        rng=random.Random(2), show_instructions=False,
        fixation_monitor=Gaze(lambda n: (0.0, 0.0)))
    off = collections.Counter(r["kind"] for r in out.rows if not r["counts"])
    good = [r for r in out.rows if r["counts"]]
    require(off and "fovea" not in off and len(good) == 96 and len(out.rows) > 96,
            f"2 deg off the +: only trials near the blind spot are thrown away and shown again ({off})")

with tempfile.TemporaryDirectory() as tmp:
    block1(pathlib.Path(tmp))

    class Steady(ScriptedMonitor):
        def between(self, t0, t1):
            return [(0.0, 0.0)] * 20

    p = Person()
    code, result, folder = run(p, tmp, tracker=True, monitor=Steady(lambda n: (0.0, 0.0)))
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8")) if folder else {}
    m = meta.get("setup", {}).get("blind_spot_mapping", {})
    require(code == 0 and not result.get("freqcheck_aborted", True) and m.get("safe")
            and meta["settings"]["fixation_monitoring"] == "eye tracker",
            f"the app's whole run with a tracker: setup, mapping, test ({result.get('error')})")
    require(meta.get("setup", {}).get("gaze_check") and "NO EYE TRACKER" not in
            "".join(p.all_screens), "the gaze check ran before the mapping")

print("4. the window")
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from specvis.app import specvis_ui as ui  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)
QMessageBox.information = QMessageBox.warning = staticmethod(lambda *a, **k: None)
with tempfile.TemporaryDirectory() as tmp:
    root = pathlib.Path(tmp)
    (root / "output" / "perimetry").mkdir(parents=True)
    win = ui.SpecvisWindow(root / "output" / "perimetry", root / "output" / "participants.json",
                           HERE / "presets", root / "prior.csv", root / "scales.json",
                           root / "last.json")
    names = [win.f_test.itemText(i) for i in range(win.f_test.count())]
    require([n for n in names if "Freqcheck" in n] == ["Freqcheck, with eye tracker"],
            "one Freqcheck entry, with the eye tracker")
    win.settings = settings_from_dict(dict(settings_to_dict(win.settings),
                                           fixation_monitoring="none"))
    win.f_test.setCurrentText("Freqcheck, with eye tracker")
    j = win.job()
    require(j["test"] == "freqcheck" and j["settings"]["fixation_monitoring"] == "eye tracker"
            and not j["no_eye_tracker"] and j["freqcheck"]["trials_per_spot"] == 15,
            "the job uses the eye tracker even when Step 4 says none")
    win._show_test()
    require(win.f_test.currentText() == "Freqcheck, with eye tracker", "the choice stays shown")
    require(win.b_block2.text().startswith("Freqcheck") and win.b_continue.isHidden()
            and "720 trials" in win.f_summary.toPlainText(), "its own settings button and text")
    d = ui.FreqcheckDialog(win, win.freqcheck)
    d.trials.setValue(3)
    d.map.setChecked(False)
    win.freqcheck = fc.app_settings(d.values())
    require(win.job()["freqcheck"]["trials_per_spot"] == 3
            and win._block2_saved()["freqcheck"]["map_blind_spot"] is False, "choices are kept")
    win.f_test.setCurrentText("Block 2 only")
    require(win.b_block2.text().startswith("Block 2") and win.job()["test"] == "block2"
            and win.job()["settings"]["fixation_monitoring"] == "none",
            "back to Block 2: the fixation check of Step 4 again")
    block1(root / "x")
    _, _, folder = run(Person(), root / "x", map_blind_spot=False)
    shown = ui.block2_results_widget(folder)
    require(shown.table.rowCount() == 18, "results are shown")

print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
