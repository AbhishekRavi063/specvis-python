"""Flat-field map from ANY meter (8 Dec 2026, IIT Jodhpur): the 9 rings, readings typed
in, several rounds combined by the mean, the map saved, and a check with the correction
on. Driven with a pretend screen and keyboard, no window."""

from __future__ import annotations

import csv
import json
import pathlib
import sys
import tempfile

import numpy as np

PY = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PY), str(PY / "tools"), str(PY / "tests")]

from specvis.core import flatfield, photometry  # noqa: E402
from specvis.core.luminance import TABLE_SIZE, LuminanceCalibration  # noqa: E402
import flatfield as ff_tool  # noqa: E402
import screen_uniformity  # noqa: E402
from uniformity_targets import edit_number, type_places  # noqa: E402

ok = True


def require(condition: bool, what: str) -> None:
    global ok
    print(("  ok    " if condition else "  FAIL  ") + what)
    ok = ok and bool(condition)


FX, FY = photometry.place_fractions()
# a screen darker at the top than at the bottom (the lab's 24 Nov shape)
SHAPE = {"centre": 0.0, "top": -12.28, "bottom": -9.73, "left": -9.62, "right": -6.24,
         "top-left": -9.89, "top-right": -10.75, "bottom-left": -10.82, "bottom-right": -4.54}


class FakeUI:
    """Keys from a list; read_number gives what a meter would show at the current place
    (``screen(place)``), or the next value of ``typed`` if that is given."""
    size = (1920.0, 1080.0)

    def __init__(self, keys, screen=None, typed=None):
        self.keys, self.screen, self.typed = list(keys), screen, list(typed or [])
        self.place, self.targets, self.asked = None, [], []

    def set_grey(self, level):
        self.level = level

    def set_ring_mm(self, mm):
        self.ring_mm = mm

    def show_target(self, message, x, y):
        self.place = next(p for p in photometry.PLACES
                          if photometry.place_pixels(p, *self.size, FX, FY) == (x, y))
        self.targets.append(message)

    def wait_key(self):
        return self.keys.pop(0)

    def show_grey(self):
        pass

    def read_number(self, message, x, y):
        self.asked.append(message)
        if self.typed:
            v = self.typed.pop(0)
            return v
        return self.screen(self.place)


def quiet(lines):
    return lambda *a, **k: lines.append(" ".join(str(x) for x in a))


def fake_scale(k: float = 106.2 / 255 ** 1.9) -> LuminanceCalibration:
    grey = np.arange(TABLE_SIZE) / 100.0 * 255.0
    return LuminanceCalibration.from_table(k * grey ** 1.9, "fake gamma-1.9 scale")


print("1. typing a number")
t = ""
for key in ["1", "num_2", "period", "5", "comma", "backspace", "7"]:
    t, action = edit_number(t, key)
require(t == "12.7", f"digits, keypad, one point only, BACKSPACE: '{t}'")
require(edit_number("", "return") == ("", "") and edit_number("0", "return") == ("0", "")
        and edit_number("0.0", "num_enter") == ("0.0", ""),
        "ENTER with nothing or 0 is ignored (a reading can't be saved empty or 0)")
require(edit_number("3.2", "return") == ("3.2", "enter")
        and edit_number("3.2", "escape") == ("3.2", "escape")
        and edit_number("3.2", "a") == ("3.2", ""), "ENTER, ESC, other keys")

print("2. the rounds are combined by the mean, each against its own centre")
r1 = {"centre": (0, 0, 0.0), "top": (0, FY, -12.0), "bottom": (0, -FY, -9.0)}
r2 = {"centre": (0, 0, 0.0), "top": (0, FY, -14.0), "bottom": (0, -FY, -10.0)}
r3 = {"centre": (0, 0, 0.0), "top": (0, FY, -10.0), "bottom": (0, -FY, -11.0)}
places, notes = flatfield.combine_rounds([r1, r2, r3])
top = next(p for p in places if p["place"] == "top")
require(top["pct"] == -12.0 and top["values"] == [-12.0, -14.0, -10.0]
        and top["range_pct"] == 4.0 and top["n"] == 3 and not notes,
        "top: mean -12 % of -12, -14, -10 (range 4)")
places, _ = flatfield.combine_rounds([r1, r2, r3], how="median")
require(next(p for p in places if p["place"] == "bottom")["pct"] == -10.0, "median still there")
pct = flatfield.pct_vs_centre({"centre": 31.4, "top": 27.6})
require(abs(pct["top"] - 100 * (27.6 - 31.4) / 31.4) < 1e-9 and pct["centre"] == 0.0,
        "readings in any unit -> % vs the centre")

print("3. the typed places: ENTER, ENTER, type; R goes back; ESC while typing = ring again")
screen = lambda place: 30.0 * (1 + SHAPE[place] / 100)                    # noqa: E731
keys = ["enter", "enter",            # centre
        "enter", "enter",            # top: ESC while typing (typed None) -> its ring again
        "enter", "enter",            # top again
        "repeat",                    # at bottom's ring: back to top
        "enter", "enter",            # top a third time
        ] + ["enter", "enter"] * 7
ui = FakeUI(keys, typed=[30.0, None, 26.0, 26.3] + [screen(p) for p in photometry.PLACES[2:]])
lines = []
res, stopped = type_places(ui, list(photometry.PLACES), FX, FY, 87, log=quiet(lines))
require(not stopped and list(res) == list(photometry.PLACES)
        and res["top"] == [26.3] and res["centre"] == [30.0],
        "9 places; top's last typed value kept after R")
require(any("R = go back to CENTRE" in m for m in ui.targets)
        and all("ring" in m.lower() for m in ui.targets), "the ring screens explain the keys")
ui = FakeUI(["enter", "enter", "escape"], screen=screen)
res, stopped = type_places(ui, list(photometry.PLACES), FX, FY, 87, log=quiet([]))
require(stopped and list(res) == ["centre"], "ESC at a ring stops; what was typed is kept")

print("4. the tool: --typed --rounds 3 -> 3 CSVs and the mean map")
with tempfile.TemporaryDirectory() as tmp0:
    tmp = pathlib.Path(tmp0)
    screen_uniformity.OUT_DIR = tmp / "uniformity"
    args = screen_uniformity.parse_args(["uniformity", "--typed", "--rounds", "3",
                                         "--label", "Jodhpur", "--grey", "90",
                                         "--result-json", str(tmp / "r.json")])
    # each round placed a little differently: the whole round brighter or dimmer, and
    # the top differing by round
    per_round = [dict(gain=1.00, top=-11.0), dict(gain=1.04, top=-13.0),
                 dict(gain=0.97, top=-12.0)]
    typed = []
    for r in per_round:
        typed += [40.0 * r["gain"] * (1 + (r["top"] if p == "top" else SHAPE[p]) / 100)
                  for p in photometry.PLACES]
    ui = FakeUI(["enter", "enter"] * 27, typed=typed)
    lines = []
    rc = screen_uniformity.run_rounds(args, None, ui, {}, log=quiet(lines))
    result = json.loads((tmp / "r.json").read_text(encoding="utf-8"))
    csvs = sorted((tmp / "uniformity").glob("*.csv"))
    require(rc == 0 and len(csvs) == 3 and all(f"_round{i}of3" in c.name
                                               for i, c in enumerate(csvs, 1)),
            f"3 CSVs, one per round: {[c.name[-16:] for c in csvs]}")
    top = next(p for p in result["places"] if p["place"] == "top")
    left = next(p for p in result["places"] if p["place"] == "left")
    require(abs(top["pct"] - (-12.0)) < 0.01 and abs(left["pct"] - SHAPE["left"]) < 0.01,
            f"top = mean of -11, -13, -12 = {top['pct']}; a round's overall brightness "
            "doesn't matter (each against its own centre)")
    require(result["rounds_done"] == 3 and result["typed"] and result["grey"] == 90
            and len(result["readings"]) == 3 and result["unit"] == "cd/m2",
            "result file: rounds, grey, typed, unit")
    info = json.loads(next((tmp / "uniformity").glob("*round1of3_summary.json"))
                      .read_text(encoding="utf-8"))
    require(info["meter_serial"] == "typed" and info["typed"] and info["repeats"] == 1,
            "each round's summary says the readings were typed")
    require(any("ROUND 2 of 3" in m and "place it again" in m for m in ui.targets),
            "round 2 asks to place the meter again")
    # the map made from the CSVs by the command line gives the same numbers
    a = ff_tool.parse_args(["--mean", *map(str, csvs), "--name", "Jodhpur 9 Dec"])
    store = flatfield.FlatFieldStore(tmp / "maps.json")
    m = ff_tool.import_map(a, store, log=quiet([]))
    require(abs(next(p for p in m.places if p["place"] == "top")["pct"] - (-12.0)) < 0.01
            and store.find("Jodhpur 9 Dec") is not None, "--mean import: the same map")

    print("5. stopped in round 2: round 1 is kept, the run says so")
    screen_uniformity.OUT_DIR = tmp / "u2"
    args = screen_uniformity.parse_args(["--typed", "--rounds", "3", "--grey", "90",
                                         "--result-json", str(tmp / "r2.json")])
    ui = FakeUI(["enter", "enter"] * 9 + ["enter", "enter", "escape"], screen=screen)
    rc = screen_uniformity.run_rounds(args, None, ui, {}, log=quiet([]))
    r2 = json.loads((tmp / "r2.json").read_text(encoding="utf-8"))
    require(rc == 1 and r2["rounds_done"] == 1 and r2["stopped"] and len(r2["places"]) == 9,
            "1 of 3 rounds done, stopped, the round's places kept")

print("6. the check with the correction on: before, after, expected")
cal = fake_scale()
from specvis.core.gabor import snap_background  # noqa: E402
_, bg = snap_background(cal, 10.0)


def jmap(strength):
    places = []
    for p, pct in SHAPE.items():
        x, y = photometry.place_offset(p, FX, FY)
        places.append(dict(place=p, x_frac=x, y_frac=y, pct=pct))
    return flatfield.FlatFieldMap(id="FF_j", name="Jodhpur", places=places, strength=strength)


for strength, limit in ((1.0, 0.6), (0.8, 3.5)):
    fcorr = flatfield.FlatField(jmap(strength), cal, bg, 1920, 1080)
    exp = {p: flatfield.expected_after(fcorr, p, SHAPE[p], FX, FY) for p in SHAPE}
    worst = max(abs(v) for v in exp.values())
    left_over = (1 + SHAPE["top"] / 100) / (1 + strength * SHAPE["top"] / 100) - 1
    require(worst < limit and abs(exp["top"] - 100 * left_over) < 0.5,
            f"strength {strength:g}: expected leftover at most {worst:.2f} % "
            f"(top {exp['top']:+.2f} %, by formula {100 * left_over:+.2f} %)")

with tempfile.TemporaryDirectory() as tmp0:
    tmp = pathlib.Path(tmp0)
    ff_tool.OUT_DIR = tmp
    fmap = jmap(0.8)
    fcorr = flatfield.FlatField(fmap, cal, bg, 1920, 1080)
    # what a meter would read on the corrected screen: the screen's own darkening times
    # the lift drawn there -- which is exactly what 'expected' predicts
    on_screen = {p: 20.0 * (1 + flatfield.expected_after(fcorr, p, SHAPE[p], FX, FY) / 100)
                 for p in SHAPE}
    args = ff_tool.parse_args(["--check", "Jodhpur", "--scale", "x", "--typed",
                               "--result-json", str(tmp / "c.json")])
    ui = FakeUI(["enter", "enter"] * 9, screen=lambda p: on_screen[p])
    lines = []
    rc = ff_tool.check_typed(args, fmap, type("S", (), {"name": "Jodhpur scale"})(), cal,
                             ui=ui, log=quiet(lines))
    res = json.loads((tmp / "c.json").read_text(encoding="utf-8"))
    rows = {r["place"]: r for r in res["rows"]}
    require(rc == 0 and len(rows) == 9 and rows["top"]["before_pct"] == SHAPE["top"]
            and abs(rows["top"]["after_pct"] - rows["top"]["expected_after_pct"]) < 0.02,
            f"top: before {rows['top']['before_pct']} %, after {rows['top']['after_pct']} %, "
            f"expected {rows['top']['expected_after_pct']} %")
    require(res["largest_before_pct"] > 12 and res["largest_after_pct"] < 3.5
            and list(tmp.glob("flatfield_check_typed_FF_j_*.csv")),
            f"largest difference {res['largest_before_pct']} % before -> "
            f"{res['largest_after_pct']} % after; CSV saved")
    require(all("CHECK (correction ON)" in m for m in ui.targets),
            "the check's rings say the correction is on")

print("7. refused combinations")
for argv in (["--typed", "--simulate"], ["--typed", "--auto-zero"], ["--rounds", "0"]):
    try:
        screen_uniformity.parse_args(argv)
        require(False, f"{argv} refused")
    except SystemExit:
        require(True, f"{argv} refused")


print("8. the app: Step 2 New -> measure (typed, 3 rounds) -> save -> chosen -> Check")
import os  # noqa: E402
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtWidgets import QApplication, QInputDialog, QMessageBox  # noqa: E402
from specvis.app import specvis_ui, store as app_store  # noqa: E402

qapp = QApplication.instance() or QApplication([])
QMessageBox.information = staticmethod(lambda *a, **k: None)
QMessageBox.warning = staticmethod(lambda *a, **k: None)
with tempfile.TemporaryDirectory() as tmp0:
    tmp = pathlib.Path(tmp0)
    (tmp / "perimetry").mkdir()
    win = specvis_ui.SpecvisWindow(perimetry_dir=tmp / "perimetry",
                                   participants_file=tmp / "people.json",
                                   presets_dir=tmp / "presets",
                                   prior_table_file=tmp / "prior.json",
                                   scales_file=tmp / "scales.json",
                                   flatfield_file=tmp / "maps.json")
    asked = []
    win.flat_field_new()
    require(not win.flat_maps.all(), "New without a measured scale: refused, nothing made")
    # Jodhpur's scale: six readings typed by hand (their meter, converted to cd/m2)
    jscale = app_store.LuminanceScale(app_store.new_scale_id(), "Jodhpur typed",
                                      [0.4, 6.0, 21.0, 46.0, 80.0, 125.0])
    win.scales.put(jscale)
    win.scale_id = jscale.id
    win._refresh()

    def new_exec(self):
        self.f_name.setText("Jodhpur 9 Dec")
        self.f_monitor.setText("Their monitor")
        self.f_note.setText("Brightness 30; SIGMA 101 converted")
        return 1

    specvis_ui.FlatFieldNewDialog.exec = new_exec
    shown_measured = []
    specvis_ui.FlatFieldMeasuredDialog.exec = lambda self: shown_measured.append(self) or 1
    launched = []
    screen_uniformity.OUT_DIR = tmp / "uniformity"

    def fake_tool(script, args, on_done):
        launched.append((script, list(args)))
        if script == "screen_uniformity.py":
            a = screen_uniformity.parse_args(args)
            ui = FakeUI(["enter", "enter"] * 9 * a.rounds, screen=lambda pl: 31.0 * (1 + SHAPE[pl] / 100))
            rc = screen_uniformity.run_rounds(a, None, ui, {}, log=quiet([]))
        else:
            a = ff_tool.parse_args(args)
            fm = win.flat_maps.get(a.check)
            sc = win.scales.get(a.scale)
            fc = flatfield.FlatField(fm, sc.calibration(), snap_background(sc.calibration(), a.cd)[1],
                                     1920, 1080)
            ui = FakeUI(["enter", "enter"] * 9, screen=lambda pl: 31.0 * (
                1 + flatfield.expected_after(fc, pl, SHAPE[pl], FX, FY) / 100))
            rc = ff_tool.check_typed(a, fm, sc, sc.calibration(), ui=ui, log=quiet([]))
        on_done(rc)

    win._launch_tool = fake_tool
    ff_tool.OUT_DIR = tmp / "checks"
    win.flat_field_new()
    script, args = launched[-1]
    require(script == "screen_uniformity.py" and "--typed" in args
            and args[args.index("--rounds") + 1] == "3",
            "New runs the measuring tool: typed readings, 3 rounds")
    _, bright = specvis_ui.background_for(win.settings, jscale.calibration())
    require(args[args.index("--grey") + 1] == str(int(round(bright * 255))),
            f"on the test's own background grey ({args[args.index('--grey') + 1]})")
    maps = win.flat_maps.all()
    require(len(maps) == 1 and maps[0].name == "Jodhpur 9 Dec" and win.flat_field_id == maps[0].id
            and abs(maps[0].strength - 0.8) < 1e-9 and "meter: typed readings" in maps[0].note
            and len(shown_measured) == 1,
            f"map saved, chosen, strength 80 %: note '{maps[0].note if maps else ''}'")
    top = next(p for p in maps[0].places if p["place"] == "top")
    require(abs(top["pct"] - SHAPE["top"]) < 0.01, f"top {top['pct']} % as measured")
    require("Jodhpur 9 Dec" in win.f_flat_field.text(), f"Step 2 shows it: {win.f_flat_field.text()}")
    require(json.loads((tmp / "maps.json").read_text(encoding="utf-8"))[0]["name"] == "Jodhpur 9 Dec",
            "stored in this PC's map file (the lab's maps untouched)")

    QInputDialog.getItem = staticmethod(lambda *a, **k: (specvis_ui.METER_TYPED, True))
    checked = []
    specvis_ui.FlatFieldCheckDialog.exec = lambda self: checked.append(self) or 0
    win.flat_field_check()
    script, args = launched[-1]
    require(script == "flatfield.py" and "--typed" in args and args[args.index("--check") + 1]
            == maps[0].id and args[args.index("--scale") + 1] == jscale.id,
            "Check runs the check tool with the chosen map and scale, typed")
    require(len(checked) == 1 and checked[0].findChild(specvis_ui.QTableWidget).rowCount() == 9,
            "the check's table: 9 places (before / after / expected)")
    require(win.process is None, "nothing left running")

    print("9. values already measured, typed into a table (IIT Jodhpur's 8 Dec readings)")
    # their monitor at PsychoPy grey [0,0,0], as written on their sheet, seen from the front
    JODHPUR = {"top-left": 66.8, "top": 69.2, "top-right": 71.2, "left": 59.5,
               "centre": 69.1, "right": 67.0, "bottom-left": 50.2, "bottom": 59.2,
               "bottom-right": 56.8}

    def table_new_exec(self):
        self.f_meter.setCurrentText(specvis_ui.METER_TABLE)
        self.f_name.setText("Jodhpur table")
        self.f_rounds.setValue(1)
        return 1

    def values_exec(self):
        require(self.tabs.count() == 1, "one round asked for -> one 3 x 3 table")
        for place, v in JODHPUR.items():
            self.boxes[0][place].setValue(v)
        self._accept()
        return self.result() and 1

    specvis_ui.FlatFieldNewDialog.exec = table_new_exec
    specvis_ui.FlatFieldValuesDialog.exec = values_exec
    n_launched = len(launched)
    win.flat_field_new()
    require(len(launched) == n_launched, "no measuring screen opened (values typed in the app)")
    m = win.flat_maps.find("Jodhpur table")
    pct = {p["place"]: p["pct"] for p in m.places} if m else {}
    want = {p: round(100 * (v - 69.1) / 69.1, 3) for p, v in JODHPUR.items()}
    require(m is not None and all(abs(pct[p] - want[p]) < 1e-3 for p in want)
            and win.flat_field_id == m.id and "table" in m.note,
            f"map saved and chosen: bottom-left {pct.get('bottom-left')} %, top-right "
            f"{pct.get('top-right')} % (from 50.2 and 71.2 against 69.1)")
    names = [x.name for x in win.flat_maps.all()]
    require(names == ["Jodhpur 9 Dec", "Jodhpur table"],
            f"both maps offered in Choose: {names}")
    fc = flatfield.FlatField(m, jscale.calibration(), 0.3, 1920, 1080)
    bl = flatfield.expected_after(fc, "bottom-left", pct["bottom-left"], FX, FY)
    require(abs(bl - 100 * ((1 + pct["bottom-left"] / 100)
                            / (1 + 0.8 * pct["bottom-left"] / 100) - 1)) < 1.0,
            f"at 80 %, bottom-left should go from {pct['bottom-left']:.1f} % to about "
            f"{bl:.1f} %")

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
