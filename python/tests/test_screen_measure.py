"""The app's "Measure screen" window (Dec 2026): the screen evenness measured 3 times and
AVERAGED into the flat-field map, a place whose rounds disagree flagged, the map saved
and chosen in the app; the tools are started with the right options."""

from __future__ import annotations

import csv
import os
import pathlib
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from PyQt6.QtWidgets import QApplication  # noqa: E402

from specvis.app import screen_measure as sm  # noqa: E402
from specvis.app.specvis_ui import SpecvisWindow  # noqa: E402
from specvis.core import flatfield, photometry  # noqa: E402

ok = True


def require(condition, what: str) -> None:
    global ok
    print(("  ok    " if condition else "  FAIL  ") + what)
    ok = ok and bool(condition)


def write_round(path: pathlib.Path, pct: dict) -> pathlib.Path:
    fx, fy = photometry.place_fractions()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["place", "x_frac", "y_frac", "cd_m2", "pct_vs_centre"])
        for place in photometry.PLACES:
            x, y = photometry.place_offset(place, fx, fy)
            w.writerow([place, x, y, 10 * (1 + pct[place] / 100), pct[place]])
    return path


app = QApplication.instance() or QApplication([])
with tempfile.TemporaryDirectory() as t:
    tmp = pathlib.Path(t)
    base = {p: (0.0 if p == "centre" else -6.0) for p in photometry.PLACES}

    print("1. reading what a uniformity run saved")
    out = "blah\nSaved C:\\x\\output\\uniformity\\uniformity_BenQ_grey87_20261207_101010.csv and uniformity_..._summary.json\n"
    require(sm.saved_csv(out) is not None and sm.saved_csv(out).name.endswith("101010.csv"),
            "the CSV path is found in the tool's output")
    require(sm.saved_csv("Stopped; nothing measured.") is None, "no CSV when nothing saved")

    print("2. three rounds averaged, spread shown, a bad place flagged")
    r1 = write_round(tmp / "r1.csv", base)
    r2 = write_round(tmp / "r2.csv", dict(base, left=-8.0))
    r3 = write_round(tmp / "r3.csv", dict(base, left=-16.0))
    store = flatfield.FlatFieldStore(tmp / "maps.json")
    m, places, flagged = sm.average_map([r1, r2, r3], "BenQ test", "BenQ", "Brightness 20",
                                        store)
    left = next(p for p in places if p["place"] == "left")
    require(abs(left["pct"] - (-10.0)) < 1e-6 and left["rounds"] == [-6.0, -8.0, -16.0],
            f"left = average of -6, -8, -16 = -10 (not the median -8): {left['pct']}")
    require(abs(left["spread"] - 10.0) < 1e-6 and flagged == ["left"],
            f"left's rounds differ by 10 % > {sm.SPREAD_LIMIT_PCT:g}: flagged {flagged}")
    require(store.get(m.id) is not None and "average of 3 rounds" in m.note
            and len(m.sources) == 3, "map saved, says it is an average of 3 rounds")
    _, _, none = sm.average_map([r1, r1, r1], "even", fmaps=store)
    require(none == [], "rounds that agree: nothing flagged")
    med, _ = flatfield.places_from_csvs([r1, r2, r3])
    require(next(p for p in med if p["place"] == "left")["pct"] == -8.0,
            "the command-line tool's median is unchanged")

    print("3. the window")
    win = SpecvisWindow(perimetry_dir=tmp / "perimetry", participants_file=tmp / "p.json",
                        scales_file=tmp / "scales.json", flatfield_file=tmp / "ff.json")
    calls = []
    chosen = []
    d = sm.ScreenMeasureDialog(win, 1, 10.0, 542.3, 305.0, lambda: "Lab screen",
                               lambda: None, chosen.append,
                               fmaps=flatfield.FlatFieldStore(tmp / "ff.json"))
    d._run = lambda tool, args, done: calls.append((tool, args, done))
    d.f_monitor.setText("BenQ")
    d.f_port.setText("COM9")
    d.f_zero.setChecked(True)
    d.measure_scale()
    tool, args, _ = calls[-1]
    require(tool == "calibrate_photometer.py" and "--no-wait" in args
            and args[args.index("--port") + 1] == "COM9" and "--auto-zero" in args
            and args[args.index("--screen") + 1] == "1",
            "step 1 runs the luminance-scale tool on the test screen, port, zero")
    for i in range(3):
        d.measure_round(i)
        tool, args, done = calls[-1]
        require(tool == "screen_uniformity.py" and args[args.index("--scale") + 1]
                == "Lab screen" and args[args.index("--cd") + 1] == "10"
                and ("--auto-zero" in args) == (i == 0),
                f"round {i + 1}: uniformity tool at 10 cd/m2 by the measured scale"
                + (", zeroed" if i == 0 else ", not zeroed again"))
        done(0, f"Saved {[r1, r2, r3][i]} and x_summary.json")
        d._update()
    require(all(d.rounds) and d.b_map.isEnabled(), "3 rounds done: the map can be made")
    d.make_map()
    require(chosen and d.map_name and d.table.rowCount() == 9
            and "left" in d.s_map.text(), "map made, chosen in the app, table of 9 places, "
            "left flagged")
    d.check_map()
    tool, args, _ = calls[-1]
    require(tool == "flatfield.py" and args[args.index("--check") + 1] == d.map_name,
            "step 4 checks that map")
    d.f_sim.setChecked(True)
    d.measure_round(0)
    require("--simulate" in calls[-1][1] and "--auto-zero" not in calls[-1][1],
            "practice mode: pretend meter, no zeroing")
    from PyQt6.QtWidgets import QPushButton
    require(any("Measure screen" in b.text() for b in win.findChildren(QPushButton)),
            "Step 2 has the Measure screen button")

print()
print("ALL OK" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
