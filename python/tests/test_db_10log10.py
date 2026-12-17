"""Contrast dB = 10 x log10(1/C) (Aflah, 8 Dec 2026): Full Threshold "4-2" with the same
patches as the old "8-4" (20 x log10), and old saved files converted, never misread."""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from specvis.app import store  # noqa: E402
from specvis.core.contrast_db import (DB_SCALE, FORMULA, db_to_log10, from_db,  # noqa: E402
                                      log10_to_db, to_db, upgrade_settings)
from specvis.procedure.maps import point_values  # noqa: E402
from specvis.procedure.perimetry import (PerimetrySettings, settings_from_dict,  # noqa: E402
                                         settings_to_dict)
from specvis.procedure.prior_table import PriorEntry, PriorTable  # noqa: E402
from specvis.procedure.session import SessionError  # noqa: E402
from specvis.threshold.full_threshold import (FullThresholdLocation,  # noqa: E402
                                              FullThresholdSettings)

ok = True


def require(condition: bool, what: str) -> None:
    global ok
    print(("  ok    " if condition else "  FAIL  ") + what)
    ok = ok and bool(condition)


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


print("1. the formula")
require(DB_SCALE == 10.0 and "10*log10" in FORMULA, "dB = 10 x log10(1/C)")
require(close(to_db(0.1), 10.0) and close(to_db(0.01), 20.0) and close(to_db(1.0), 0.0),
        "10 % contrast = 10 dB, 1 % = 20 dB, 100 % = 0 dB")
require(close(from_db(4.0), 1 / 2.51188643, 1e-8) and close(from_db(2.0), 1 / 1.58489319, 1e-8),
        "4 dB = contrast /2.512, 2 dB = /1.585")
require(all(close(from_db(to_db(c)), c) for c in (0.003, 0.05, 0.7)), "to_db and from_db undo each other")
require(close(log10_to_db(-1.2), 12.0) and close(db_to_log10(12.0), -1.2), "log10 <-> dB")

print("2. Full Threshold: 4-2 now, the same patches as the old 8-4")
d = FullThresholdSettings()
require((d.coarse_step_db, d.fine_step_db, d.retest_db) == (4.0, 2.0, 4.0),
        "defaults: steps 4 then 2, second staircase if more than 4 from the start")
loc = FullThresholdLocation(FullThresholdSettings(min_contrast=1e-4), start_contrast=0.05)
shown = [loc.next_level()]
for seen in (True, True, False, True):          # fainter, fainter, (reversal) stronger, ...
    loc.record(seen)
    if not loc.finished():
        shown.append(loc.next_level())
ratios = [shown[i] / shown[i + 1] for i in range(len(shown) - 1)]
old = [10 ** (8 / 20), 10 ** (8 / 20), 1 / 10 ** (4 / 20)]   # the old 8-4 in 20 x log10
require(len(ratios) >= 3 and all(close(r, o, 1e-9) for r, o in zip(ratios, old)),
        f"contrast steps x{ratios[0]:.3f}, x{ratios[1]:.3f}, then x{1 / ratios[2]:.3f} "
        "stronger: exactly the old 8-4")


def staircase(answers, start=0.05):
    loc = FullThresholdLocation(FullThresholdSettings(min_contrast=1e-4), start_contrast=start)
    for a in answers:
        if loc.finished():
            break
        loc.record(a)
    return loc


# seen, missed (rev 1), seen (rev 2): last seen = start + 4 - 2 = 2 dB from the start
a = staircase([True, False, True])
require(a.finished() and not a.retested, "2 dB from the start: no second staircase")
# seen, seen, missed, seen: last seen = start + 4 + 4 - 2 = 6 dB away -> second staircase
b = staircase([True, True, False, True])
require(b.retested and not b.finished(), "6 dB from the start (more than 4): second staircase")
# missed, seen (rev), ... exactly 4 dB is not more than 4
c = staircase([True, True, False, False, True])   # +4 +4 (miss) -2 (miss) -2 seen -> 4 away
require(c.finished() and not c.retested, "exactly 4 dB from the start: no second staircase")

print("3. saved Block 1 settings from before 8 Dec are converted, not misread")
new = settings_to_dict(PerimetrySettings())
require(new.get("db_scale") == 10.0, "new settings are tagged db_scale 10")
back = settings_from_dict(new)
require((back.ft_coarse_step_db, back.ft_fine_step_db, back.ft_retest_db) == (4.0, 2.0, 4.0),
        "new settings round trip unchanged")
old_dict = {k: v for k, v in new.items() if k != "db_scale"}
old_dict.update(ft_coarse_step_db=8.0, ft_fine_step_db=4.0, ft_retest_db=8.0,
                blind_spot_probe_db_below_max=[0.0, 6.0, 12.0, 18.0])
conv = settings_from_dict(old_dict)
require((conv.ft_coarse_step_db, conv.ft_fine_step_db, conv.ft_retest_db) == (4.0, 2.0, 4.0),
        "old 8-4 (retest 8), no db_scale -> 4-2 (retest 4)")
require(not hasattr(conv, "blind_spot_probe_db_below_max"),
        "an old file's blind-spot probe contrasts load and are ignored (probe removed 16 Dec)")
require(settings_from_dict(dict(old_dict, db_scale=20.0)).ft_coarse_step_db == 4.0,
        "db_scale 20 written out is converted too")
require(settings_from_dict({}).ft_coarse_step_db == 4.0, "an empty dict keeps the defaults")
try:
    PerimetrySettings(db_scale=20.0).validate()
    require(False, "settings still in 20 x log10 are refused")
except SessionError:
    require(True, "settings still in 20 x log10 are refused")
require(upgrade_settings({"ft_coarse_step_db": 4.0, "db_scale": 10.0})["ft_coarse_step_db"] == 4.0,
        "already-new values are never halved twice")

print("3b. steps converted twice (lab PC 8 Dec: tagged 10 but 2/1/2) are refused")
from specvis.procedure.perimetry import FT_MIN_STEPS_DB, ft_step_problem  # noqa: E402
twice = settings_from_dict(dict(new, ft_coarse_step_db=2.0, ft_fine_step_db=1.0,
                                ft_retest_db=2.0, db_scale=10.0))
require((twice.ft_coarse_step_db, twice.ft_fine_step_db) == (2.0, 1.0),
        "the tag is kept as written (no guessing on load)")
try:
    twice.validate()
    require(False, "2/1 dB, retest 2, tagged db_scale 10: refused")
except SessionError as e:
    require("converted" in str(e) and "preset" in str(e),
            "2/1 dB, retest 2, tagged db_scale 10: refused, and says to load a preset")
for bad in (dict(ft_coarse_step_db=2.5), dict(ft_fine_step_db=1.0), dict(ft_retest_db=2.0)):
    try:
        PerimetrySettings(**bad).validate()
        require(False, f"refuses {bad}")
    except SessionError:
        require(True, f"refuses {bad}")
require(ft_step_problem(*FT_MIN_STEPS_DB) == "" and ft_step_problem(4.0, 2.0, 4.0) == "",
        "the minimums themselves and the standard 4/2/4 are accepted")
PerimetrySettings(strategy="zest", ft_coarse_step_db=2.0).validate()
require(True, "only checked when Full Threshold is the method")

print("3c. healing remembered values; the live method label; presets hold the steps")
from specvis.procedure.perimetry import heal_ft_steps, strategy_label  # noqa: E402
healed, note = heal_ft_steps(twice)
require((healed.ft_coarse_step_db, healed.ft_fine_step_db, healed.ft_retest_db) == (4.0, 2.0, 4.0)
        and "set back" in note, "2/1/2 healed to 4/2/4, with a note")
healed.validate()
require(True, "the healed settings pass validate()")
same, note = heal_ft_steps(PerimetrySettings(ft_coarse_step_db=6.0))
require(same.ft_coarse_step_db == 6.0 and note == "", "usable steps are never touched")
require(strategy_label(PerimetrySettings()) == "Full Threshold 4-2 (Humphrey, as in OPI)"
        and strategy_label(twice).startswith("Full Threshold 2-1"),
        "the method label shows the live steps, not a fixed 4-2")
for q in store.list_presets(store.PRESETS_DIR):
    st = q.settings
    require((st.get("ft_coarse_step_db"), st.get("ft_fine_step_db"), st.get("ft_retest_db"),
             st.get("db_scale")) == (4.0, 2.0, 4.0, 10.0), f"preset holds 4/2/4, db_scale 10: {q.name}")
    from_bad = settings_from_dict(dict(settings_to_dict(twice), **st))
    require((from_bad.ft_coarse_step_db, from_bad.ft_fine_step_db) == (4.0, 2.0),
            f"loading it over 2/1/2 gives 4/2: {q.name}")

print("4. preset / settings files")
with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    (tmp / "old.json").write_text(json.dumps(dict(
        name="old", settings=dict(ft_coarse_step_db=8.0, ft_fine_step_db=4.0,
                                  ft_retest_db=8.0))), encoding="utf-8")
    p = store.load_settings_file(tmp / "old.json")
    require(p.settings["ft_coarse_step_db"] == 4.0 and p.settings["ft_retest_db"] == 4.0
            and p.settings["db_scale"] == 10.0, "an old settings file loads as 4-2")
    listed = [q for q in store.list_presets(tmp) if q.name == "old"]
    require(listed and listed[0].settings["ft_fine_step_db"] == 2.0, "listed presets are converted too")
    saved = store.save_settings_file(tmp / "new.json", "new", "", settings_to_dict(PerimetrySettings()))
    require(store.load_settings_file(saved).settings["ft_coarse_step_db"] == 4.0,
            "a file saved now loads unchanged")

print("5. the normal table")
with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    old_table = tmp / "old.csv"
    old_table.write_text("# ReFreM perimetry normal table. old\n"
                         "x_temporal_deg,y_deg,n_participants,n_sessions,normal_db,sd_db,"
                         "normal_contrast,plain_average_db,hill_db\n"
                         "3.0,3.0,5,5,24.0,4.0,0.06310,24.0,24.0\n", encoding="utf-8")
    t = PriorTable.load(old_table)
    e = t.entries[(3.0, 3.0)]
    require(close(e.mean_log10, -1.2) and close(e.sd_log10, 0.2),
            "an old table (no db_scale line, 20 x log10): 24 dB -> log10 -1.2")
    t2 = PriorTable({(3.0, 3.0): PriorEntry(5, 5, -1.2, 0.2, -1.2, -1.2)}, "new")
    path = t2.save(tmp / "new.csv")
    text = path.read_text(encoding="utf-8")
    require("# db_scale 10" in text and ",12.0," in text, "a new table says db_scale 10; -1.2 is 12 dB")
    e2 = PriorTable.load(path).entries[(3.0, 3.0)]
    require(close(e2.mean_log10, -1.2) and close(e2.sd_log10, 0.2), "new table round trip")

print("6. maps")
pts = point_values([dict(x_deg=3, y_deg=3, threshold_contrast="0.01", category="normal")])
require(close(pts[0][2], 20.0), "a 1 % threshold is drawn as 20 dB (was 40)")

print("7. flicker Blocks 2-3: the same patches as before 8 Dec, numbers halved")
from specvis.procedure import flicker as fl  # noqa: E402

fd = fl.FlickerSettings()
require((fd.ud_coarse_db, fd.ud_fine_db) == (4.0, 2.0) and fd.db_scale == 10.0,
        "2-down-1-up steps 4 then 2 dB in today's 10 log10, as Block 1 (Aflah, 16 Dec)")
# the 7 Dec-16 Dec steps (2 then 1 dB) = the old 20 log10 "4 then 2":
u = dataclasses.replace(fd, quick=False, ud_coarse_db=2.0,
                        ud_fine_db=1.0).new_location(0.05, top=0.9, floor=0.002)
lv = [u.next_level()]
for a in (True, True, False, True, True):
    u.record(a)
    lv.append(u.next_level())
# right, right (-> fainter 4 old dB), wrong (reversal -> stronger 2), right, right (-> fainter 2)
old = [1, 10 ** (4 / 20), 10 ** (-2 / 20), 1, 10 ** (2 / 20)]   # in the old 20 log10 dB
require(all(close(lv[i] / lv[i + 1], old[i], 1e-9) for i in range(5)),
        "contrasts shown: exactly the old 4-then-2 (x1.585 then x1.259)")
require((fd.coarse_step_db, fd.fine_step_db, fd.retest_db) == (4.0, 2.0, 4.0),
        "its 4-2 option: 4 / 2 / 4 (was 8 / 4 / 8)")
require(close(fd.zest_sd_stop_db / DB_SCALE, 0.15) and close(fd.zest_prior_sd_db / DB_SCALE, 0.7),
        "ZEST stop SD and prior SD unchanged in log10 contrast (0.15, 0.7)")
with tempfile.TemporaryDirectory() as tmp:
    folder = pathlib.Path(tmp) / "old_run"
    folder.mkdir()
    old_settings = {k: v for k, v in __import__("dataclasses").asdict(fd).items()
                    if k != "db_scale"}
    (folder / "session.json").write_text(json.dumps(dict(kind="flicker", aborted=True,
                                                         settings=old_settings)), encoding="utf-8")
    (folder / "trials.csv").write_text("place\n", encoding="utf-8")
    try:
        fl.continue_settings(folder)
        require(False, "a stopped run saved before 8 Dec is not continued")
    except SessionError as e:
        require("old dB formula" in str(e), "a stopped run saved before 8 Dec is not continued")

print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
