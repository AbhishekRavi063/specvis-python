"""Lab, 10 Dec 2026 (Aflah): the blind spot mapped afresh in EVERY session, and Block 1
tests it at its centre only (blind_spot_map_every_session, blind_spot_centre_trials)."""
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
    overrides = dict(blind_spot_map=True, fixation_monitoring="none")
    overrides.update(extra or {})
    return run(healthy, seed, eye="R", settings_overrides=overrides, blind_spot=(15.5, -1.5),
               blind_spot_half=TRUE_HALF, blind_spot_oval=True, **kw)


print("1. defaults: off, and the settings round-trip")
d = PerimetrySettings()
require(d.blind_spot_map_every_session is False and d.blind_spot_centre_trials == 0,
        "off by default (old sessions unchanged)")
s2 = settings_from_dict(settings_to_dict(PerimetrySettings(
    blind_spot_map_every_session=True, blind_spot_centre_trials=3)))
require(s2.blind_spot_map_every_session is True and s2.blind_spot_centre_trials == 3,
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

print("3. Block 1 tests the blind spot at its centre")
out, _ = mapped_run(11, extra=dict(blind_spot_centre_trials=3))
rows = [r for r in out.trial_rows if r["kind"] == BLIND_SPOT_CENTRE]
ct = out.blind_spot_map.get("centre_test") or {}
cx, cy = out.blind_spot_map["centre_xy"]
require(len(rows) == 3 and ct.get("shown") == 3, f"3 patches shown ({len(rows)})")
require(all(abs(float(r["x_deg"]) - cx) < 1e-3 and abs(float(r["y_deg"]) - cy) < 1e-3
            for r in rows), "all at the mapped centre, nowhere else in the blind spot")
require(all(abs(float(r["requested_contrast"]) - out.settings.zest.max_contrast) < 1e-6
            for r in rows), "at the strongest contrast")
require(ct.get("seen") == sum(r["seen"] in (True, "True", 1) for r in rows) == 0,
        f"not seen in the blind spot (seen {ct.get('seen')})")
idx = [i for i, r in enumerate(out.trial_rows) if r["kind"] == BLIND_SPOT_CENTRE]
first_test = next(i for i, r in enumerate(out.trial_rows) if r.get("point") not in (None, ""))
require(idx and idx[0] > first_test + 20 and len(set(idx)) == 3,
        f"spread through the test, not at the start (rows {idx})")
require(len(out.dropped_points) >= 1, f"grid spots inside still left out {out.dropped_points}")
none, _ = mapped_run(11)
require(not any(r["kind"] == BLIND_SPOT_CENTRE for r in none.trial_rows),
        "off: no centre patches (the old test exactly)")

print("4. on the maps and in session.json")
with tempfile.TemporaryDirectory() as tmp:
    folder = write_outputs(out, pathlib.Path(tmp))
    js = json.loads((pathlib.Path(folder) / "session.json").read_text(encoding="utf-8"))
    require((js["blind_spot"]["map"].get("centre_test") or {}).get("shown") == 3,
            "session.json: blind_spot.map.centre_test")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    text = maps.draw_blind_spot_oval(ax, js)
    plt.close(fig)
    require("centre tested: seen 0 of 3" in text, f"map label: {text!r}")
    require((pathlib.Path(folder) / "map.png").exists()
            and (pathlib.Path(folder) / "contour_map.png").exists(), "both maps drawn")

print("5. presets 4-7 have both on")
for f in sorted(PRESETS.glob("[4567]_*.json")):
    p = json.loads(f.read_text(encoding="utf-8"))
    s = p.get("settings", p)
    require(s.get("blind_spot_map_every_session") is True and s.get("blind_spot_centre_trials") == 3,
            f"{f.name}")

print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
