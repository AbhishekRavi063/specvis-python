"""Manual meter flat-field (9 Dec 2026, IIT Jodhpur: a handheld lux meter, no ColorCAL).

Typed readings come from a list (ScriptedUI, the same as --readings FILE), so nothing
opens a window and no person is needed. Built from Jodhpur's own plain-grey readings
(lux, 3 x 3 places):  66.8 69.2 71.2 / 59.5 69.1 67.0 / 50.2 59.2 56.8.

1. a manual round: 3 readings per place averaged; pct_vs_centre = (reading / centre - 1)
   x 100; a place whose readings differ > 5 % is flagged, and R measures it again;
2. its CSV (reading + unit columns) is read by places_from_csvs and flatfield --median;
3. 3 manual rounds -> average_map -> a saved map whose surface goes through all 9;
4. no text within 80 mm of the place while a reading is typed;
5. the manual check: every place within 3 % of the centre -> PASS; a -6 % place -> FAIL
   naming it; strength preview; what is left after correction;
6. the Measure screen dialog: manual options passed to the tools; the map is chosen only
   on Keep; Measure again keeps the old map; Delete removes only that map.
"""

from __future__ import annotations

import csv
import json
import os
import pathlib
import statistics
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tools")]

import flatfield as fftool  # noqa: E402  (tools/flatfield.py)
import screen_uniformity as su  # noqa: E402
import uniformity_targets as ut  # noqa: E402
from specvis.app import store  # noqa: E402
from specvis.core import flatfield, photometry  # noqa: E402
from specvis.core.gabor import snap_background  # noqa: E402

ok = True


def require(condition, what: str) -> None:
    global ok
    print(("  ok    " if condition else "  FAIL  ") + what)
    ok = ok and bool(condition)


JODHPUR = {"top-left": 66.8, "top": 69.2, "top-right": 71.2,
           "left": 59.5, "centre": 69.1, "right": 67.0,
           "bottom-left": 50.2, "bottom": 59.2, "bottom-right": 56.8}
PX_PER_MM = 1920.0 / 542.3


def triple(v: float, spread: float = 0.01):
    return [v * (1 - spread), v, v * (1 + spread)]


def round_numbers(values=JODHPUR, scale: float = 1.0):
    out = []
    for place in photometry.PLACES:
        out += triple(values[place] * scale)
    return out


def manual_args(extra=(), label="IITJ_test"):
    return su.parse_args(["--manual", "--unit", "lux", "--grey", "87", "--label", label,
                          "--width-mm", "542.3", "--height-mm", "305"] + list(extra))


with tempfile.TemporaryDirectory() as t:
    tmp = pathlib.Path(t)
    su.OUT_DIR = tmp / "uniformity"
    fftool.PY = tmp                                     # check CSVs go to tmp/output/...
    log = []

    print("1. a manual round")
    ui = ut.ScriptedUI(round_numbers(), size=(1920.0, 1920.0 * 305 / 542.3),
                       px_per_mm=PX_PER_MM)
    rc = su.run(manual_args(), None, ui, {}, log=lambda *a, **k: log.append(" ".join(map(str, a))))
    csvs = sorted(su.OUT_DIR.glob("uniformity_IITJ_test_grey87_*.csv"))
    require(rc == 0 and len(csvs) == 1, f"manual round finished and saved one CSV (rc {rc})")
    rows = list(csv.DictReader(open(csvs[0], encoding="utf-8")))
    require(list(rows[0]) == ["place", "x_frac", "y_frac", "reading", "min", "max", "sd",
                              "pct_vs_centre", "unit"] and rows[0]["unit"] == "lux",
            f"CSV columns: reading (not cd_m2) and unit lux: {list(rows[0])}")
    good = True
    for r in rows:
        want = (JODHPUR[r["place"]] / JODHPUR["centre"] - 1) * 100
        good = good and abs(float(r["pct_vs_centre"]) - want) <= 0.01 \
            and abs(float(r["reading"]) - JODHPUR[r["place"]]) < 1e-3
    require(good, "each place: the mean of its 3 readings, and pct_vs_centre = "
                  "(reading / centre - 1) x 100 to 0.01")
    bl = next(r for r in rows if r["place"] == "bottom-left")
    require(abs(float(bl["pct_vs_centre"]) - (-27.35)) < 0.01,
            f"bottom-left {bl['pct_vs_centre']} % (Jodhpur: about -27 %)")
    summary = json.loads(csvs[0].with_name(csvs[0].stem + "_summary.json")
                         .read_text(encoding="utf-8"))
    require(summary["manual"] and summary["unit"] == "lux" and summary["relative_only"]
            and summary["spread_flagged"] == [] and summary["meter_serial"] == "manual (typed)",
            "summary: manual, lux, relative only, nothing flagged")

    spread_log = []
    nums = triple(69.1, 0.05) + triple(69.1) + triple(69.2)     # centre 10 % apart, again
    ui2 = ut.ScriptedUI(nums, keys=["enter", "enter", "enter", "repeat"])
    res, stopped, spreads = ut.type_places(ui2, ["centre", "top"], 0.4, 0.4, 87,
                                           log=lambda *a, **k: spread_log.append(a[0]))
    require(any("differ by 10.0 %" in m for m in ui2.shown),
            "readings 10 % apart at one place: the screen says so and offers R")
    require(not stopped and res["centre"] == triple(69.1) and spreads["centre"] < 5,
            "R measured that place again; the new readings are kept")
    ui3 = ut.ScriptedUI(triple(69.1, 0.05) + triple(69.2))
    res3, _, sp3 = ut.type_places(ui3, ["centre", "top"], 0.4, 0.4, 87, log=lambda *a, **k: None)
    require(res3["centre"] == triple(69.1, 0.05) and sp3["centre"] == 10.0,
            "ENTER keeps them, with their 10 % spread recorded")
    flagged_run = su.run(manual_args(), None, ut.ScriptedUI(
        triple(69.1, 0.05) + round_numbers()[3:], px_per_mm=PX_PER_MM), {},
        log=lambda *a, **k: None)
    newest = max(su.OUT_DIR.glob("*_summary.json"), key=lambda p: p.stat().st_mtime_ns)
    require(json.loads(newest.read_text(encoding="utf-8"))["spread_flagged"] == ["centre"],
            "a kept > 5 % place is listed in the summary (spread_flagged)")
    ui4 = ut.ScriptedUI(round_numbers()[:5])                    # runs out mid-place: ESC
    res4, stopped4, _ = ut.type_places(ui4, list(photometry.PLACES), 0.4, 0.4, 87,
                                       log=lambda *a, **k: None)
    require(stopped4 is False or list(res4) == ["centre"],
            "readings that run out stop like ESC; finished places are kept")

    print("2. the CSV is read by the map tools")
    places, notes = flatfield.places_from_csvs([csvs[0]])
    require(len(places) == 9 and not notes, "places_from_csvs reads the manual CSV")
    store_ff = flatfield.FlatFieldStore(tmp / "maps.json")
    m1 = fftool.import_map(fftool.parse_args(["--median", str(csvs[0]), str(csvs[0]),
                                              str(csvs[0]), "--name", "IITJ median"]),
                           store=store_ff, log=lambda *a: None)
    require(store_ff.get(m1.id) is not None and len(m1.places) == 9,
            "flatfield --median makes a map from manual CSVs")

    print("3. three manual rounds -> the averaged map")
    for k, scale in enumerate((1.0, 1.02, 0.98)):       # the meter reads a bit differently
        su.run(manual_args(label=f"IITJ_round{k + 1}"), None,
               ut.ScriptedUI(round_numbers(scale=scale),
                                                  px_per_mm=PX_PER_MM), {},
               log=lambda *a, **k: None)
    rounds = [next(su.OUT_DIR.glob(f"uniformity_IITJ_round{k}_grey87_*.csv"))
              for k in (1, 2, 3)]
    from specvis.app import screen_measure as sm  # noqa: E402
    m, mplaces, flagged = sm.average_map(rounds, "IITJ average", "IITJ", "lux", store_ff,
                                         strength=1.0)
    require(store_ff.get(m.id) is not None and m.strength == 1.0 and flagged == []
            and {p["place"] for p in m.places} == set(photometry.PLACES),
            "map saved with all 9 places, strength 1.0, rounds agree (scale cancels)")
    surf = m.surface()
    through = all(abs(float(surf(p["x_frac"], p["y_frac"])) - p["pct"]) < 1e-6 for p in m.places)
    require(surf.kind == "exact 3x3 biquadratic" and through,
            "its surface goes through all 9 places")
    require("bottom-left -27.4 %" in sm.strength_preview(mplaces)
            and "strength 0.8 leaves -7.0 %" in sm.strength_preview(mplaces)
            and "strength 1 leaves +0.0 %" in sm.strength_preview(mplaces),
            f"strength preview: {sm.strength_preview(mplaces)}")
    require(abs(flatfield.left_after(-27.0, 0.8) - (-6.9)) < 0.1,
            "left_after: -27 % at strength 0.8 leaves about -7 %")

    print("4. no text near the meter while a reading is typed")
    near = [(x, y, cx, cy) for x, y, cx, cy in ui.typed_text_at
            if not ut.text_clear_of((x, y), (cx, cy), PX_PER_MM)]
    least = min(((cx - x) ** 2 + (cy - y) ** 2) ** 0.5 / PX_PER_MM
                for x, y, cx, cy in ui.typed_text_at)
    require(len(ui.typed_text_at) == 27 and not near,
            f"27 readings; the typed digits always >= 80 mm from the place (least "
            f"{least:.0f} mm)")

    print("5. the manual check")
    scale = store.LuminanceScale(store.new_scale_id(), "IITJ (lux, relative)",
                                 [1.0, 12.0, 35.0, 70.0, 115.0, 170.0])
    cal = scale.calibration()
    _, bg = snap_background(cal, 10.0)
    ff = flatfield.FlatField(m, cal, bg, 1920, 1080)
    fx, fy = photometry.place_fractions()

    def check_numbers(off: dict = None):
        out = []
        for place in photometry.PLACES:
            plain = JODHPUR[place] / 6.9
            corr = JODHPUR["centre"] / 6.9 * (1 + (off or {}).get(place, 0.0) / 100)
            out += [plain, corr, plain]
        return out

    for off, want, what in (({"left": 2.0, "top": -2.5}, True, "within 3 %: PASS"),
                            ({"bottom-left": -6.0}, False, "a -6 % place: FAIL")):
        cui = ut.ScriptedUI(check_numbers(off))
        rows_c, stopped_c = fftool.manual_check_places(cui, ff, list(photometry.PLACES), fx, fy,
                                                       lambda: None, lambda: None,
                                                       log=lambda *a, **k: None)
        verdict = fftool.judge_manual(rows_c)
        require(not stopped_c and len(rows_c) == 9 and verdict["passed"] is want
                and (want or verdict["failing"] == ["bottom-left"]),
                f"{what} ({verdict.get('failing')})")
    row = next(r for r in rows_c if r["place"] == "bottom-left")
    require(abs(row["measured_lift_pct"] - 100 * (row["corrected"] / row["plain_1"] - 1)) < 0.01
            and "planned_lift_pct" in row, "each place: measured lift vs planned lift")

    # the whole --check --manual path, with --readings (map and scale handed in)
    rfile = tmp / "check.txt"
    rfile.write_text("\n".join(f"{v:.4f}" for v in check_numbers({"top": 1.0})) + "\n",
                     encoding="utf-8")
    fftool._map_and_scale = lambda args, manual: (m, scale, cal, bg, int(round(bg * 255)))
    rjson = tmp / "result.json"
    rc = fftool.check_manual(fftool.parse_args(["--check", m.id, "--manual", "--readings",
                                                str(rfile), "--places",
                                                ",".join(photometry.PLACES),
                                                "--result-json", str(rjson)]))
    result = json.loads(rjson.read_text(encoding="utf-8"))
    require(rc == 0 and result["passed"] and len(result["rows"]) == 9
            and pathlib.Path(result["csv"]).exists(),
            "flatfield --check --manual --readings: PASS, 9 places, CSV saved")
    rfile.write_text("\n".join(f"{v:.4f}" for v in check_numbers()[:12]) + "\n",
                     encoding="utf-8")
    rc = fftool.check_manual(fftool.parse_args(["--check", m.id, "--manual", "--readings",
                                                str(rfile), "--result-json", str(rjson)]))
    result = json.loads(rjson.read_text(encoding="utf-8"))
    require(rc == 1 and not result["passed"] and result["rows"][0]["place"] == "centre",
            "stopped part-way: not a PASS; the centre is checked first even if not listed")

    print("6. the Measure screen dialog, manual meter")
    from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402
    from specvis.app import specvis_ui  # noqa: E402
    app = QApplication.instance() or QApplication([])
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes)
    QMessageBox.information = staticmethod(lambda *a, **k: None)
    calls, chosen, deleted, typed = [], [], [], []
    scales = store.ScaleStore(tmp / "scales.json")
    dstore = flatfield.FlatFieldStore(tmp / "dialog_maps.json")
    old = flatfield.FlatFieldMap(id="FF_old", name="old map", places=m.places)
    dstore.put(old)
    d = sm.ScreenMeasureDialog(None, 1, 10.0, 542.3, 305.0, lambda: None, lambda: None,
                               chosen.append, fmaps=dstore, scales=scales,
                               any_scale_name=lambda: None, on_typed_scale=typed.append,
                               on_map_deleted=deleted.append)
    d._run = lambda tool, args, done: calls.append((tool, args, done))
    d.f_monitor.setText("IITJ")
    d.f_manual.setChecked(True)
    require(not d.f_port.isEnabled() and not d.f_sim.isEnabled() and d.f_unit.isEnabled()
            and "Type" in d.b_scale.text(), "manual: no port / zeroing / pretend meter; unit")
    specvis_ui.ScaleDialog.exec = lambda self: 1
    d.measure_scale()
    require(typed and scales.get(typed[0]) is not None and "(lux, relative)" in d.typed_scale_name,
            f"step 1 opens the typed scale, unit in its name: {d.typed_scale_name!r}")
    for i in range(3):
        d.measure_round(i)
        tool, args, done = calls[-1]
        require(tool == "screen_uniformity.py" and "--manual" in args
                and args[args.index("--unit") + 1] == "lux" and "--simulate" not in args
                and "--port" not in args and args[args.index("--scale") + 1] == d.typed_scale_name,
                f"round {i + 1}: uniformity --manual --unit lux on the typed scale")
        done(0, f"Saved {rounds[i]} and x_summary.json")
    require("strength 0.8 leaves" in d.s_strength.text(),
            "all rounds in: the strengths' effect at the darkest place is shown")
    d.f_strength.setCurrentIndex(1)
    d.make_map()
    made = dstore.get(d.map_id)
    require(made is not None and made.strength == 1.0 and not chosen
            and "manual" in made.name, "map made at strength 1.0, NOT chosen yet")
    d.check_map()
    tool, args, done = calls[-1]
    require(tool == "flatfield.py" and "--manual" in args and args[args.index("--check") + 1]
            == d.map_id and "--result-json" in args and "centre" in args[args.index("--places") + 1],
            "step 4: flatfield --check --manual on that map, result written for the dialog")
    pathlib.Path(args[args.index("--result-json") + 1]).write_text(json.dumps(dict(
        passed=False, failing=["bottom-left"], limit_pct=3.0, rows=[{"place": "centre"}])),
        encoding="utf-8")
    done(1, "")
    require("FAIL" in d.s_check.text() and "bottom-left" in d.s_check.text()
            and d.b_keep.isEnabled() and d.b_delete.isEnabled(),
            "check result shown: FAIL at bottom-left; Keep / Measure again / Delete")
    d.show_corrected()
    require(calls[-1][0] == "flatfield.py" and calls[-1][1][:2] == ["--show", d.map_id],
            "Show the corrected grey runs flatfield --show on the map")
    first = d.map_id
    d.measure_again()
    require(d.map_id is None and not any(d.rounds) and dstore.get(first) is not None
            and not chosen, "Measure again: back to step 2; the map stays in the list")
    for i in range(3):
        d.measure_round(i)
        calls[-1][2](0, f"Saved {rounds[i]} and x_summary.json")
    d.make_map()
    d.keep_map()
    require(chosen == [d.map_id], "Keep: the new map is chosen in the app")
    keep_id = d.map_id
    d.delete_map()
    require(dstore.get(keep_id) is None and deleted == [keep_id]
            and dstore.get(first) is not None and dstore.get("FF_old") is not None,
            "Delete (confirmed): only that map is removed from the list")
    reread = flatfield.FlatFieldStore(tmp / "dialog_maps.json")
    require(reread.get(keep_id) is None and reread.get("FF_old") is not None,
            "... also in flatfield_maps.json on disk")
    d.f_manual.setChecked(False)
    d.measure_round(0)
    require("--manual" not in calls[-1][1], "ColorCAL path unchanged when not ticked")

print()
print("ALL OK" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
