"""1 Dec (late): one stimulus for every patch (the study's own), the practice block, and
a stripe frequency that can be changed safely (an option; the default stays 4 c/deg):
labels, no mixing of stimuli, "beyond test range" on the maps, compare-stimulus."""

from __future__ import annotations

import contextlib
import csv
import io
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
sys.path.insert(0, str(HERE / "tools"))

from specvis.app import store  # noqa: E402
from specvis.procedure import maps, perimetry  # noqa: E402
from specvis.procedure.fixation import ScriptedMonitor  # noqa: E402
from specvis.procedure.perimetry import (PRACTICE, PerimetrySettings, SessionError,  # noqa: E402
                                         run_perimetry, settings_from_dict, settings_to_dict,
                                         summary_rows, write_outputs)
from specvis.procedure.prior_table import PriorEntry, PriorTable  # noqa: E402
from specvis.stimulus.backend import NullBackend  # noqa: E402

ok = True
W, H = 1920, 1080
WIDTH_MM, DIST_MM = 542.3, 600.0
PRESETS = HERE / "presets"
OLD_PRESETS = HERE / "tests" / "old_presets"   # presets 1-6, kept only for the tests (16 Dec)


def require(condition, what: str) -> None:
    global ok
    print(("  ok    " if condition else "  FAIL  ") + what)
    ok = ok and bool(condition)


class Person(NullBackend):
    """Deterministic: sees a patch when its brightness range beats a threshold that rises
    with eccentricity; never inside the average blind spot; never a blank. Misses the
    first ``miss_first`` patches. Records every screen and patch in ``events``."""

    def __init__(self, eye="R", miss_first=0, screens=None, sees_to_deg=99.0):
        super().__init__(refresh_hz=239.76)
        self.eye, self.miss_first, self.n = eye, miss_first, 0
        self.sees_to_deg = sees_to_deg          # nothing seen further out (a 4 c/deg eye)
        self.script = list(screens or [])
        self.events = []

    def deg(self, px, py):
        mm_x, mm_y = (px - W / 2) * WIDTH_MM / W, (H / 2 - py) * WIDTH_MM / W
        return (math.degrees(math.atan(mm_x / DIST_MM)), math.degrees(math.atan(mm_y / DIST_MM)))

    def present_train(self, polarities, fpr, total, fixation=None, response_keys=()):
        r = super().present_train(polarities, fpr, total, fixation, response_keys)
        self.n += 1
        self.events.append("patch")
        b = polarities[0].brightness
        c = float(b.max() - b.min())
        x, y = self.deg(*polarities[0].centre_px)
        tx = x if self.eye == "R" else -x
        in_spot = ((tx - 15.5) / 2.75) ** 2 + ((y + 1.5) / 3.75) ** 2 <= 1.0
        if (self.n > self.miss_first and not in_spot and math.hypot(x, y) < self.sees_to_deg
                and c > 0.01 + 0.0015 * math.hypot(x, y)):
            r.keys = [("space", 400.0)]
        return r

    def show_screen(self, text, marks=(), keys=("space",)):
        self.screens.append(text)
        self.events.append("screen: " + text[:40])
        for i, (needle, key) in enumerate(self.script):
            if needle in text and key in keys:
                self.script.pop(i)
                return key
        return keys[0]

    def show_message(self, text, ms, fixation=None):
        self.events.append("message: " + text)


def settings(**kw) -> PerimetrySettings:
    values = dict(participant_id="STIM", eye="R", screen_width_mm=WIDTH_MM,
                  screen_height_mm=305.0, viewing_distance_mm=DIST_MM,
                  extent="24-2 within 9", fixation_monitoring="none", dithering=False)
    values.update(kw)
    return PerimetrySettings(**values)


def run(person=None, seed=1, show=False, on_trial=None, **kw):
    person = person or Person()
    person.open(W, H, 0.5)
    out = run_perimetry(settings(**kw), person, rng=random.Random(seed),
                        show_instructions=show, on_trial=on_trial)
    return out, person


@contextlib.contextmanager
def gabors_drawn():
    """Every GaborParameters the session renders."""
    seen = []
    real = perimetry.render_brightness

    def spy(p, *a, **k):
        seen.append(p)
        return real(p, *a, **k)

    perimetry.render_brightness = spy
    try:
        yield seen
    finally:
        perimetry.render_brightness = real


ALL_PARTS = dict(blind_spot_map=True)          # the probe block was removed on 16 Dec

print("A1. every patch is 2 deg, 45 deg, sigma d/6; 4 c/deg, but 2 c/deg for the blind-spot patches")
with gabors_drawn() as drawn:
    out, _ = run(**ALL_PARTS)
kinds = {r["kind"] for r in out.trial_rows}
shapes = {(p.diameter_degrees, p.spatial_frequency_cpd, p.orientation_degrees,
           round(p.sigma_degrees, 6)) for p in drawn}
require({"practice", "visibility_check", "blind_spot_search", "blind_spot_map"} <= kinds
        and "blind_spot_probe" not in kinds,
        f"practice, visibility, search and map all ran; no probe block: {sorted(kinds)}")
require(shapes == {(2.0, 4.0, 45.0, round(2.0 / 6, 6)), (2.0, 2.0, 45.0, round(2.0 / 6, 6))},
        f"{len(drawn)} patches drawn, all 2 deg, 45 deg, sigma d/6, 4 or 2 c/deg: {shapes}")
m = out.blind_spot_map
require(m.get("map_cpd") == 2.0 and m.get("map_diameter_deg") == 2.0,
        "the saved map logs its 2 c/deg patch as its stimulus")

print("A2. old files with the removed map-patch settings still load")
old = dict(settings_to_dict(PerimetrySettings()), blind_spot_map_cpd=1.5,
           blind_spot_map_diameter_deg=3.0)
loaded = settings_from_dict(old)
require(loaded.spatial_frequency_cpd == 4.0 and not hasattr(loaded, "blind_spot_map_cpd"),
        "settings / specvis_last.json with blind_spot_map_cpd load (the key is ignored)")
with tempfile.TemporaryDirectory() as d:
    f = pathlib.Path(d) / "old.json"
    f.write_text(json.dumps(dict(name="old", settings=old)), encoding="utf-8")
    preset = store.load_settings_file(f)
    require(settings_from_dict(preset.settings).blind_spot_map_contrast == 0.99,
            "an old preset with them loads")

print("A3. a saved map made with the 1.5 c/deg map patch is not reused")
saved = dict(status="mapped", eye="R", centre_xy=[15.5, -1.5], half_width_deg=2.75,
             half_height_deg=3.75, patch_diameter_deg=2.0, map_cpd=1.5,
             map_diameter_deg=2.0, contrast=0.99, mapped_on="2026-12-01 10:00")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    p = Person()
    p.open(W, H, 0.5)
    o = run_perimetry(settings(blind_spot_map=True), p, rng=random.Random(2),
                      show_instructions=False, saved_blind_spot=saved)
require(o.blind_spot_map.get("status") != "reused"
        and "saved map was made with another patch: mapping again" in buf.getvalue(),
        f"mapped again ({o.blind_spot_map.get('status')}), and the operator log says why")

print("B1. the practice block: 8 trials near the +, never in the blind spot, 1-2 blanks")
out, person = run(practice_trials=8)
prac = [r for r in out.trial_rows if r["kind"] == PRACTICE]
patches = [r for r in prac if r["x_deg"] != ""]
blanks = [r for r in prac if r["x_deg"] == ""]
eccs = [math.hypot(float(r["x_deg"]), float(r["y_deg"])) for r in patches]
contrasts = sorted({r["requested_contrast"] for r in patches})
in_spot = [r for r in patches if abs(float(r["x_deg"]) - 15.5) <= 3.25
           and abs(float(r["y_deg"]) + 1.5) <= 4.25]
require(len(prac) == 8 and 1 <= len(blanks) <= 2, f"{len(prac)} trials, {len(blanks)} blank")
require(max(eccs) <= 15.0 + 1e-9 and not in_spot, f"all within 15 deg ({max(eccs):.1f}), none in the blind spot")
require(len(contrasts) == 2 and abs(20 * math.log10(contrasts[1] / contrasts[0]) - 12.0) < 0.2,
        f"two contrasts, 12 dB apart: {contrasts}")
quads = {(float(r["x_deg"]) > 0, float(r["y_deg"]) > 0) for r in patches}
require(len(quads) == 4, "spread over the four quadrants")
msgs = [e for e in person.events if e.startswith("message: ")]
require("message: Seen ✓" in msgs and all("feedback:" in r["note"] for r in patches),
        f"feedback after each patch ({len(msgs)} messages), written in trials.csv")
require(out.practice.get("trials") == 8 and out.practice.get("passed")
        and not out.practice.get("repeated"), f"session.json practice: {out.practice}")
last = max(i for i, e in enumerate(person.events) if e.startswith("message: "))
first_test = min(i for i, e in enumerate(person.events) if e == "patch"
                 and i > last) if any(e == "patch" for e in person.events[last + 1:]) else last
main_msgs = [e for e in person.events[first_test:] if e.startswith("message: ")]
require(not main_msgs, "no feedback after the practice")
require(PerimetrySettings().practice_trials == 8, "8 by default")
presets = sorted(OLD_PRESETS.glob("[1-6]_*.json")) + sorted(PRESETS.glob("*.json"))
require(all(json.loads(f.read_text(encoding="utf-8"))["settings"]["practice_trials"] == 8 for f in presets),
        "old presets 1-6 and the study preset set 8")

print("B2. the practice changes nothing in the test's results")
a, _ = run(seed=5, practice_trials=8)
b, _ = run(seed=5, practice_trials=0)
ra = [(r["x_deg"], r["y_deg"], r["threshold_db"], r["category"]) for r in summary_rows(a)]
rb = [(r["x_deg"], r["y_deg"], r["threshold_db"], r["category"]) for r in summary_rows(b)]
same_counts = {k: v for k, v in a.counts.items() if k != "dropped_frames"} == \
    {k: v for k, v in b.counts.items() if k != "dropped_frames"}
require(ra == rb and same_counts and a.valid == b.valid
        and (a.false_alarm_rate, a.miss_rate) == (b.false_alarm_rate, b.miss_rate),
        "same thresholds, counts, false-press / miss rates and validity with or without it")

print("B3. the repeat rule")
out, person = run(Person(miss_first=8), show=True)
require(out.practice.get("repeated") and out.practice.get("passed")
        and sum("Let's practise once more" in t for t in person.screens) == 1
        and not any("Practice not passed" in t for t in person.screens),
        "first round failed (3+ missed) -> the instructions again, a second round passed")
out, person = run(Person(miss_first=16, screens=[("Practice not passed", "space")]), show=True)
require(out.practice.get("operator_choice") == "started anyway"
        and any("Practice finished" in t for t in person.screens) and not out.aborted,
        "failed twice -> the operator screen; SPACE starts anyway (logged)")
out, person = run(Person(miss_first=24, screens=[("Practice not passed", "r"),
                                                 ("Practice not passed", "space")]), show=True)
require(len(out.practice.get("rounds", [])) == 3, "R = one more round")
out, person = run(Person(miss_first=99, screens=[("Practice not passed", "escape"),
                                                 ("Stop the whole test", "y")]), show=True)
require(out.aborted and out.practice.get("operator_choice") == "stopped",
        "Escape, then Y: stopped (logged)")
for bad in (-1, 11):
    try:
        settings(practice_trials=bad).validate()
        require(False, f"practice_trials {bad} refused")
    except SessionError:
        require(True, f"practice_trials {bad} refused")


class CalTracker(ScriptedMonitor):
    calibration_supported = True

    def __init__(self, person):
        super().__init__(lambda i: (0.0, 0.0))
        self.person, self.look = person, (0.0, 0.0)

    def target_shown(self, x, y):
        self.look = (x, y)

    def current(self):
        self._add(__import__("time").perf_counter(), self.look)
        return self.look

    def patch_shown(self, t0, t1):
        self.look = (0.0, 0.0)
        super().patch_shown(t0, t1)

    def eye_distance_mm(self, window_s=0.5):
        return 600.0

    def display_area(self):
        return dict(width_mm=542.3, height_mm=305.0)

    def head_position(self):
        return dict(left=(-32.0, 170.0, 600.0), right=(32.0, 170.0, 600.0),
                    distance_mm=600.0, left_box=(0.5, 0.5, 0.5), right_box=(0.5, 0.5, 0.5))

    def cal_enter(self, eye=None):
        self.person.events.append("calibration")

    def cal_point(self, x, y):
        return True

    def cal_compute(self):
        return dict(ok=True, status="success", points=5)

    def cal_leave(self):
        pass


print("B4. the order: calibration, instructions, practice, visibility, map, test")
person = Person()
person.open(W, H, 0.5)
rows = []


def note(row):
    person.events.append("row: " + row["kind"])


run_perimetry(settings(fixation_monitoring="eye tracker", blind_spot_map=True), person,
              rng=random.Random(3), show_instructions=True, fixation_monitor=CalTracker(person),
              on_trial=note)
ev = person.events


def first(pred):
    return next((i for i, e in enumerate(ev) if pred(e)), 10 ** 9)


order = [first(lambda e: e == "calibration"),
         first(lambda e: e.startswith("screen: Cover your")),
         first(lambda e: e == "row: practice"),
         first(lambda e: e.startswith("screen: Practice finished")),
         first(lambda e: e == "row: visibility_check"),
         first(lambda e: e == "row: blind_spot_search"),
         first(lambda e: e == "row: staircase")]
require(order == sorted(order) and max(order) < 10 ** 9,
        f"in order (event positions {order})")

print("C1. another stripe frequency changes every patch")
with gabors_drawn() as drawn:
    out, _ = run(spatial_frequency_cpd=2.0, **ALL_PARTS)
require({p.spatial_frequency_cpd for p in drawn} == {2.0} and len(drawn) > 50,
        f"all {len(drawn)} patches at 2 c/deg (test, practice, visibility, map, probe)")
require(out.contrast_range == run(**ALL_PARTS)[0].contrast_range,
        "the dB range does not depend on the frequency (the screen and background set it)")
with tempfile.TemporaryDirectory() as d:
    folder = write_outputs(out, pathlib.Path(d) / "two")
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    with (folder / "summary.csv").open(encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    require(meta["stimulus"] == "2° · 2 c/°" and row["stimulus"] == "2° · 2 c/°"
            and "2° · 2 c/°" in maps._title(meta)[1],
            "session.json, summary.csv and the map title name the stimulus")

print("C2. presets 1-5 unchanged (4 c/deg); preset 6 only differs in frequency")
p4 = json.loads((OLD_PRESETS / "4_lab_eye_tracker_24-2_30pts_57cm.json").read_text(encoding="utf-8"))
p6 = json.loads((OLD_PRESETS / "6_lab_eye_tracker_24-2_30pts_57cm_2cpd.json").read_text(encoding="utf-8"))
require(all(settings_from_dict(json.loads(f.read_text(encoding="utf-8"))["settings"]).spatial_frequency_cpd
            == 4.0 for f in sorted(OLD_PRESETS.glob("[1-5]_*.json"))), "presets 1-5: 4 c/deg")
diff = {k for k in set(p4["settings"]) | set(p6["settings"])
        if p4["settings"].get(k) != p6["settings"].get(k)}
require(diff == {"spatial_frequency_cpd"} and p6["settings"]["spatial_frequency_cpd"] == 2.0
        and p6["description"].startswith("TRIAL ONLY — not the proposal's stimulus"),
        f"preset 6: only the frequency differs ({diff}); marked TRIAL ONLY")

print("C3. a normal table is only used for its own stimulus")
table = PriorTable({(9.0, 3.0): PriorEntry(10, 10, -1.5, 0.1, -1.5, -1.5)}, "test table")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    p = Person()
    p.open(W, H, 0.5)
    o = run_perimetry(settings(spatial_frequency_cpd=2.0, pilot_mode=False,
                               strategy="sita_fast"), p,
                      prior_table=table, rng=random.Random(4), show_instructions=False)
require(o.prior_table_source.startswith("no normal table for 2 c/deg")
        and "no normal table for 2 c/deg" in buf.getvalue(), f"not used: {o.prior_table_source}")
table2 = PriorTable(dict(table.entries), "test table", spatial_frequency_cpd=2.0)
p = Person()
p.open(W, H, 0.5)
o = run_perimetry(settings(spatial_frequency_cpd=2.0, pilot_mode=False, strategy="sita_fast"),
                  p, prior_table=table2, rng=random.Random(4), show_instructions=False)
require(o.prior_table_source == "test table", "a 2 c/deg table is used at 2 c/deg")
with tempfile.TemporaryDirectory() as d:
    f = table2.save(pathlib.Path(d) / "t.csv")
    require(PriorTable.load(f).spatial_frequency_cpd == 2.0, "the table file keeps its stimulus")

print("C4. comparing runs made with different stimuli")
m4 = dict(settings=dict(spatial_frequency_cpd=4.0, diameter_degrees=2.0))
m2 = dict(settings=dict(spatial_frequency_cpd=2.0, diameter_degrees=2.0))
require(maps.stimulus_mismatch(m4, m2).startswith("DIFFERENT STIMULI")
        and not maps.stimulus_mismatch(m4, m4), "detected")
from PyQt6.QtWidgets import QApplication  # noqa: E402

from specvis.app.specvis_ui import CompareDialog  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    run4, _ = run(Person(sees_to_deg=17.0), seed=7)           # the 21 deg ring: not seen
    run2, _ = run(seed=7, spatial_frequency_cpd=2.0)
    f4 = write_outputs(run4, d / "STIM_R_20261201_100000")
    f2 = write_outputs(run2, d / "STIM_R_20261201_110000")
    i4, i2 = store.read_session(f4), store.read_session(f2)
    dlg = CompareDialog(None, i4, i2)
    tab = dlg.findChildren(__import__("PyQt6.QtWidgets", fromlist=["QTableWidget"]).QTableWidget)[0]
    diffs = {tab.item(r, 4).text() for r in range(tab.rowCount())}
    require(dlg.mismatch and diffs == {"not compared"},
            "the compare window warns and computes no differences")

    print("C5. 'beyond test range' on the maps (display only)")
    rows4, meta4 = maps.read_session(f4)
    blind = [r for r in rows4 if r["category"] == "blind"]
    meta_on = json.loads(json.dumps(meta4))
    meta_on["settings"]["healthy_limit_ecc_deg"] = 15.0
    beyond = [r for r in rows4 if maps.beyond_range(r, meta_on)]
    require(blind and beyond and all(math.hypot(float(r["x_deg"]), float(r["y_deg"])) >= 15
                                     for r in beyond)
            and not any(maps.beyond_range(r, meta4) for r in rows4),
            f"on: {len(beyond)} of {len(blind)} not-seen points drawn as beyond range; off: none")
    a_png, b_png = d / "a.png", d / "b.png"
    maps.draw_grid_map(rows4, a_png, meta=meta4)
    meta_zero = json.loads(json.dumps(meta4))
    meta_zero["settings"]["healthy_limit_ecc_deg"] = 0.0
    maps.draw_grid_map(rows4, b_png, meta=meta_zero)
    require(a_png.read_bytes() == b_png.read_bytes(), "off: the map is exactly today's")
    on_png = d / "on.png"
    maps.draw_grid_map(rows4, on_png, meta=meta_on)
    maps.draw_contour_map(rows4, d / "on_c.png", meta=meta_on)
    require(on_png.read_bytes() != a_png.read_bytes(), "on: the drawing changes")
    o15, _ = run(Person(sees_to_deg=17.0), seed=7, healthy_limit_ecc_deg=15.0)
    require([r for r in summary_rows(o15)] == [dict(r) for r in summary_rows(run4)]
            and o15.valid == run4.valid, "summary.csv and validity identical either way")
    try:
        settings(healthy_limit_ecc_deg=-1.0).validate()
        require(False, "a negative limit refused")
    except SessionError:
        require(True, "a negative limit refused")

    print("C6. compare-stimulus")
    import compare_stimulus  # noqa: E402
    out_dir = compare_stimulus.compare([f4, f2], out_root=d / "docs")
    text = (out_dir / "summary.txt").read_text(encoding="utf-8")
    expect = {}
    for r in rows4:
        ring = max(abs(float(r["x_deg"])), abs(float(r["y_deg"])))
        expect[ring] = expect.get(ring, 0) + (r["category"] == "blind")
    lines = {float(l.split()[0]): l for l in text.splitlines()
             if l.strip() and l.split()[0].replace(".", "").isdigit()}
    require(all(lines[ring].split()[1] == str(n) for ring, n in expect.items())
            and (out_dir / "compare_maps.png").exists() and "Fewest points" in text
            and out_dir.name.startswith("compare_STIM_R_"),
            f"per-ring counts match summary.csv ({expect}); maps side by side")

print()
print("ALL OK" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
