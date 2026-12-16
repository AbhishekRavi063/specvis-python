"""Lab, 10 Dec 2026 (Aflah): the blind spot mapped afresh in EVERY session, and Block 1
tests it at its centre only (blind_spot_map_every_session, blind_spot_centre_threshold)."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from specvis.procedure import maps  # noqa: E402
from specvis.procedure.perimetry import (BLIND_SPOT_CENTRE, BLIND_SPOT_MAP,  # noqa: E402
                                         PerimetrySettings, settings_from_dict,
                                         settings_to_dict, write_outputs)
from sim_observer import healthy, run  # noqa: E402

ok = True
TRUE_HALF = (2.75, 3.75)
PRESETS = pathlib.Path(__file__).resolve().parents[1] / "presets"


def require(condition: bool, what: str) -> None:
    global ok
    print(("  ok    " if condition else "  FAIL  ") + what)
    ok = ok and bool(condition)


def mapped_run(seed, extra=None, **kw):
    overrides = dict(blind_spot_map=True, fixation_monitoring="none", strategy="full_threshold")
    overrides.update(extra or {})
    return run(healthy, seed, eye="R", settings_overrides=overrides, blind_spot=(15.5, -1.5),
               blind_spot_half=TRUE_HALF, blind_spot_oval=True, **kw)


print("1. defaults: off, and the settings round-trip")
d = PerimetrySettings()
require(d.blind_spot_map_every_session is False and d.blind_spot_centre_threshold is False,
        "off by default (old sessions unchanged)")
s2 = settings_from_dict(settings_to_dict(PerimetrySettings(
    blind_spot_map_every_session=True, blind_spot_centre_threshold=True)))
require(s2.blind_spot_map_every_session is True and s2.blind_spot_centre_threshold is True,
        "saved and loaded")

print("2. a saved map is reused without the setting, mapped afresh with it")
first, _ = mapped_run(7)
saved = dict(first.blind_spot_map)
again, _ = mapped_run(8, saved_blind_spot=saved)
require(again.blind_spot_map.get("status") == "reused", "without: the saved map is reused")
fresh, _ = mapped_run(8, extra=dict(blind_spot_map_every_session=True),
                      saved_blind_spot=saved)
require(fresh.blind_spot_map.get("status") != "reused"
        and fresh.blind_spot_map.get("fresh_every_session") is True
        and sum(r["kind"] == BLIND_SPOT_MAP for r in fresh.trial_rows) > 10,
        f"with: mapped again ({fresh.blind_spot_map.get('status')}, "
        f"{sum(r['kind'] == BLIND_SPOT_MAP for r in fresh.trial_rows)} map patches)")

print("3. Block 1 tests the blind spot's centre with a Full Threshold staircase")
out, _ = mapped_run(11, extra=dict(blind_spot_centre_threshold=True))
rows = [r for r in out.trial_rows if r["kind"] == BLIND_SPOT_CENTRE]
ct = out.blind_spot_map.get("centre_test") or {}
cx, cy = out.blind_spot_map["centre_xy"]
require(3 <= len(rows) <= 12 and ct.get("trials") == len(rows), f"a staircase ({len(rows)} patches)")
require(all(abs(float(r["x_deg"]) - cx) < 1e-3 and abs(float(r["y_deg"]) - cy) < 1e-3
            for r in rows), "all at the mapped centre, nowhere else in the blind spot")
levels = [float(r["requested_contrast"]) for r in rows]
require(len(set(levels)) >= 2 and max(levels) >= out.settings.zest.max_contrast - 1e-6,
        f"the contrast climbs to the maximum like a staircase {[round(v, 3) for v in levels]}")
require(ct.get("finished") and ct.get("termination") == "ceiling_not_seen"
        and ct.get("threshold_db") is None, f"ends not seen at maximum contrast {ct}")
require(ct.get("start", "").startswith(("growth pattern", "fixed start")),
        f"starts like other points: {ct.get('start')}")
idx = [i for i, r in enumerate(out.trial_rows) if r["kind"] == BLIND_SPOT_CENTRE]
others = [i for i, r in enumerate(out.trial_rows) if r["kind"] == "staircase"]
require(idx and others and idx[0] > others[0] and any(i > idx[0] for i in others),
        "interleaved with the grid points")
require(not any(float(r["x_deg"]) == cx and float(r["y_deg"]) == cy
                for r in out.trial_rows if r["kind"] == "staircase"), "not a grid point")
pts = {(p.x_deg, p.y_deg) for p in out.points}
require((cx, cy) not in pts and len(out.dropped_points) >= 1,
        f"not in points / summary; grid spots inside still left out {out.dropped_points}")
none, _ = mapped_run(11)
require(not any(r["kind"] == BLIND_SPOT_CENTRE for r in none.trial_rows),
        "off: no centre patches (the old test exactly)")
starts_on = {p.index: p.prior_source for p in out.points}
starts_off = {p.index: p.prior_source for p in none.points}
require(len(out.points) == len(none.points), "same grid points with and without")

print("4. on the maps and in session.json")
with tempfile.TemporaryDirectory() as tmp:
    folder = write_outputs(out, pathlib.Path(tmp))
    js = json.loads((pathlib.Path(folder) / "session.json").read_text(encoding="utf-8"))
    require((js["blind_spot"]["map"].get("centre_test") or {}).get("finished") is True,
            "session.json: blind_spot.map.centre_test")
    import csv
    srows = list(csv.DictReader(open(pathlib.Path(folder) / "summary.csv", encoding="utf-8")))
    require(len(srows) == len(out.points) and not any(
        abs(float(r["x_deg"]) - cx) < 1e-3 and abs(float(r["y_deg"]) - cy) < 1e-3 for r in srows),
        "summary.csv: only the grid points")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    text = maps.draw_blind_spot_oval(ax, js)
    plt.close(fig)
    require("centre: not seen at maximum contrast" in text, f"map label: {text!r}")
    require((pathlib.Path(folder) / "map.png").exists()
            and (pathlib.Path(folder) / "contour_map.png").exists(), "both maps drawn")

no_map, _ = run(healthy, 12, eye="R", settings_overrides=dict(
    blind_spot_map=False, fixation_monitoring="none", strategy="full_threshold",
    blind_spot_centre_threshold=True))
require((no_map.blind_spot_map.get("centre_test") or {}).get("status", "").startswith("not tested")
        and not any(r["kind"] == BLIND_SPOT_CENTRE for r in no_map.trial_rows),
        "no mapped blind spot: not tested, and says so")

print("5. the study preset (and old presets 4-6) have both on")
for f in sorted(PRESETS.glob("*.json")) + sorted((pathlib.Path(__file__).parent / "old_presets").glob("[456]_*.json")):
    p = json.loads(f.read_text(encoding="utf-8"))
    s = p.get("settings", p)
    require(s.get("blind_spot_map_every_session") is True and s.get("blind_spot_centre_threshold") is True,
            f"{f.name}")

print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
