"""1 Dec: the blind-spot map no longer gives up on healthy eyes (A), and people who wear
glasses (B). A healthy observer whose seen-probability for a strong patch falls from
~100 % at 10 deg to 50 % at 17 deg (logistic), as measured on the lab PC on 30 Nov."""

from __future__ import annotations

import csv
import json
import math
import pathlib
import random
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))

from specvis.app import store  # noqa: E402
from specvis.procedure import maps  # noqa: E402
from specvis.procedure.perimetry import (BLIND_SPOT_MAP, PRACTICE, SEARCH_CHECK,  # noqa: E402
                                         VISIBILITY, PerimetrySettings, SessionError,
                                         run_perimetry, settings_from_dict, settings_to_dict,
                                         write_outputs)
from specvis.stimulus.backend import NullBackend  # noqa: E402

ok = True
W, H = 1920, 1080
WIDTH_MM, DIST_MM = 542.3, 600.0
TRUE_CENTRE, TRUE_HALF = (15.5, -1.5), (2.75, 3.75)      # temporal deg; the patch centre


def require(condition, what: str) -> None:
    global ok
    print(("  ok    " if condition else "  FAIL  ") + what)
    ok = ok and bool(condition)


def fading(ecc: float) -> float:
    """Seen-probability of a strong patch: ~98 % at 10 deg, 50 % at 17 deg."""
    return 1.0 / (1.0 + math.exp((ecc - 17.0) / 1.8))


class Person(NullBackend):
    """Sees by position only (strong patches: ``fading``; faint ones less); blind in the
    blind spot and wherever ``blind(temporal x, y)`` says. Scripted answers to screens;
    misses the first ``miss_first`` patches; presses Escape when ``escape_now`` is set."""

    def __init__(self, seed, eye="L", blind=lambda tx, y: False, see=fading, miss_first=0,
                 screens=None):
        super().__init__(refresh_hz=239.76)
        self.rng, self.eye, self.blind, self.see = random.Random(seed + 1000), eye, blind, see
        self.miss_first, self.n = miss_first, 0
        self.script = list(screens or [])
        self.escape_now = False

    def deg(self, px, py):
        mm_x, mm_y = (px - W / 2) * WIDTH_MM / W, (H / 2 - py) * WIDTH_MM / W
        return (math.degrees(math.atan(mm_x / DIST_MM)), math.degrees(math.atan(mm_y / DIST_MM)))

    def present_train(self, polarities, fpr, total, fixation=None, response_keys=()):
        r = super().present_train(polarities, fpr, total, fixation, response_keys)
        self.n += 1
        if self.escape_now:
            r.keys = [("escape", 50.0)]
            return r
        b = polarities[0].brightness
        c = float(b.max() - b.min())
        x, y = self.deg(*polarities[0].centre_px)
        tx = x if self.eye == "R" else -x
        in_spot = (((tx - TRUE_CENTRE[0]) / TRUE_HALF[0]) ** 2
                   + ((y - TRUE_CENTRE[1]) / TRUE_HALF[1]) ** 2) <= 1.0
        if c < 1e-6 or in_spot or self.blind(tx, y) or self.n <= self.miss_first:
            p = 0.01
        else:
            p = self.see(math.hypot(x, y)) * min(1.0, c / 0.25)
        if self.rng.random() < p:
            r.keys = [("space", 400.0)]
        return r

    def show_screen(self, text, marks=(), keys=("space",)):
        self.screens.append(text)
        for i, (needle, key) in enumerate(self.script):
            if needle in text and key in keys:
                self.script.pop(i)
                return key
        return keys[0]


def settings(**kw) -> PerimetrySettings:
    values = dict(participant_id="ROBUST", eye="L", screen_width_mm=WIDTH_MM,
                  screen_height_mm=305.0, viewing_distance_mm=DIST_MM,
                  extent="24-2 within 9", fixation_monitoring="none", blind_spot_map=True,
                  dithering=False)
    values.update(kw)
    return PerimetrySettings(**values)


def run(person, seed=0, show=False, saved=None, on_trial=None, **kw):
    person.open(W, H, 0.5)
    return run_perimetry(settings(**kw), person, rng=random.Random(seed),
                         show_instructions=show, saved_blind_spot=saved, on_trial=on_trial)


def temporal_half_blind(tx, y):                # a true hemianopia on the blind spot's side
    return tx > 1.0


print("A1-A2. a healthy eye whose strong-patch vision fades at 17 deg")
results = []
for seed in range(10):
    out = run(Person(seed), seed)
    m = out.blind_spot_map
    results.append((m.get("status"), m.get("reason", "")))
mapped = sum(s == "mapped" for s, _ in results)
hemi = sum("hemianopia" in r for _, r in results)
require(hemi <= 1 and all(s and (s == "mapped" or s.startswith("not mapped"))
                          for s, _ in results),
        f"no hemianopia stop in {10 - hemi} of 10 runs ({mapped} mapped, the rest the "
        f"average): {[s for s, _ in results]}")
old = []
for seed in range(10):
    out = run(Person(seed), seed, blind_spot_map_contrast=0.8, blind_spot_map_cpd=4.0,
              blind_spot_edge_two_of_three=False)
    old.append(out.blind_spot_map.get("status"))
require(sum(s == "mapped" for s in old) <= mapped,
        f"the new rules map at least as often as twice-running ({sum(s == 'mapped' for s in old)} "
        f"vs {mapped})")

print("A3. a true blind half on the blind spot's side: the early stop stays")
for seed in (1, 2, 3):
    out = run(Person(seed, blind=temporal_half_blind), seed)
    m, bs = out.blind_spot_map, out.blind_spot_search
    require(m.get("status", "").startswith("not mapped") and "hemianopia" in m.get("reason", ""),
            f"seed {seed}: {m.get('reason')} (strong checks {bs.get('strong_patches')})")

print("A4. strong checks only near the +")
out = run(Person(4), 4)
checks = [r for r in out.trial_rows if r["kind"] == SEARCH_CHECK]
far = [r for r in checks if math.hypot(float(r["x_deg"]), float(r["y_deg"])) > 15.0 + 1e-9]
require(checks and not far, f"{len(checks)} strong checks, none beyond 15 deg")
out = run(Person(4), 4, strong_check_max_ecc_deg=10.0)
checks = [r for r in out.trial_rows if r["kind"] == SEARCH_CHECK]
require(all(math.hypot(float(r["x_deg"]), float(r["y_deg"])) <= 10.0 + 1e-9 for r in checks),
        "the limit is a setting (10 deg)")

print("A5. Escape during the map keeps what was done")
person = Person(5)
seen_map = [0]


def stop_after_map_patches(row):
    if row["kind"] == BLIND_SPOT_MAP:
        seen_map[0] += 1
        if seen_map[0] >= 14:
            person.escape_now = True


out = run(person, 5, on_trial=stop_after_map_patches)
m = out.blind_spot_map
found = [e for e in m.get("edges", []) if e.get("xy")]
require(out.aborted and m.get("status") == "aborted" and found
        and m.get("map_patches", 0) >= 14 and m.get("map_cpd") == 1.5,
        f"aborted: status {m.get('status')}, {len(found)} edge(s) kept, "
        f"{m.get('map_patches')} map patches, the map stimulus logged")
with tempfile.TemporaryDirectory() as d:
    folder = write_outputs(out, pathlib.Path(d) / "aborted")
    meta = json.loads((folder / "session.json").read_text())
    require(meta["blind_spot"]["map"]["status"] == "aborted", "in session.json")
    plt = maps._matplotlib()
    fig, ax = plt.subplots()
    text = maps.draw_blind_spot_oval(ax, meta)
    require(text.startswith("blind spot stopped") and not ax.patches
            and len(ax.lines) == len(found),
            f"redraw-maps draws the edges found as dots, no oval: {text!r}")
    plt.close("all")
    require(all(p.exists() for p in maps.save_session_maps(folder)), "redraw-maps works")

print("A6. Escape on the could-not-map screen asks first")
script = [("could not be mapped", "escape"), ("Stop the whole test", "n"),
          ("could not be mapped", "escape"), ("Stop the whole test", "y")]
person = Person(6, blind=temporal_half_blind, screens=script)
out = run(person, 6)
asked = [t for t in person.screens if t.startswith("Stop the whole test")]
again = [t for t in person.screens if "could not be mapped" in t]
require(len(asked) == 2 and len(again) == 2 and out.aborted
        and out.blind_spot_map.get("status") == "aborted",
        "N went back to the screen; Y stopped (and the map was kept)")
require("Healthy eyes can miss the faint patch far out" in again[0]
        and "standard blind spot (recommended)" in again[0], "the screen's new words")
person = Person(6, blind=temporal_half_blind)
out = run(person, 6)
require(not out.aborted and out.points and any(p.zest.finished() for p in out.points),
        "SPACE (the default): the test goes on to a threshold map")

print("A7. practice: 2 of 3 missed -> instructions again, practice once more")
person = Person(7, miss_first=3)
out = run(person, 7, show=True)
prac = [r for r in out.trial_rows if r["kind"] == PRACTICE]
require(len(prac) == 6 and sum("practice again" in r["note"] for r in prac) == 3
        and out.practice.get("repeated")
        and sum("Let's practise once more" in t for t in person.screens) == 1,
        f"{len(prac)} practice patches, the instructions shown again once")
out = run(Person(7, see=lambda ecc: 1.0), 7)
require(len([r for r in out.trial_rows if r["kind"] == PRACTICE]) == 3,
        "all seen: no repeat")

print("B1. the correction: participant store, session.json, summary.csv, presets")
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    people = store.ParticipantStore(d / "p.json")
    people.add(store.Participant("G01", age="45", correction="own glasses",
                                 lens_power="-6.00", sphere_l="-6.00", cyl_l="-0.50",
                                 axis_l="180"))
    back = store.ParticipantStore(d / "p.json").get("G01")
    corr = back.correction_for("L")
    require(corr == dict(worn="own glasses", lens_power_d="-6.00", sphere_d="-6.00",
                         cylinder_d="-0.50", axis_deg="180"), f"store round trip: {corr}")
    require("+1.5 D add" in back.presbyopia_hint(), "age 45 + own glasses: the hint")
    out = run(Person(8), 8, correction=corr)
    folder = write_outputs(out, d / "s")
    meta = json.loads((folder / "session.json").read_text())
    require(meta["correction"]["worn"] == "own glasses"
            and meta["settings"]["correction"]["sphere_d"] == "-6.00", "in session.json")
    with (folder / "summary.csv").open() as f:
        row = next(csv.DictReader(f))
    require(row["correction"].startswith("own glasses -6.00 D"), f"summary.csv: {row['correction']}")
    require("own glasses" in maps._title(meta)[1] and maps.framed(meta),
            "on the maps' heading; points beyond 20 deg flagged")
    store.save_settings_file(d / "preset.json", "p", "", settings_to_dict(out.settings))
    require("correction" not in json.loads((d / "preset.json").read_text())["settings"],
            "never written into a (shared, pushed) preset")
    old = settings_to_dict(PerimetrySettings())
    old.pop("correction")
    require(settings_from_dict(old).correction == {}, "old settings without it still load")
    old_meta = dict(meta)
    old_meta.pop("correction")
    old_meta["settings"] = {k: v for k, v in meta["settings"].items() if k != "correction"}
    require(not maps.framed(old_meta) and maps._title(old_meta)[0], "old sessions still draw")

print("B2. the visibility check")


def blurred(ecc):                              # uncorrected high myopia: nothing at 4 c/deg
    return 0.05


person = Person(9, see=blurred, screens=[("VISIBILITY CHECK", "escape"),
                                         ("Stop the whole test", "y")])
out = run(person, 9)
require(out.aborted and out.visibility.get("result") == "failed"
        and not [r for r in out.trial_rows if r["kind"] == BLIND_SPOT_MAP]
        and any("Check glasses / lens power for 60 cm" in t for t in person.screens),
        f"blurred: stopped before the map ({out.visibility.get('seen')}/6 seen)")
out = run(Person(9), 9)
vis = [r for r in out.trial_rows if r["kind"] == VISIBILITY]
require(out.visibility.get("result") == "passed" and len(vis) >= 6, "normal: passes, logged")
out = run(Person(9, blind=lambda tx, y: tx < 0), 9)     # nasal half blind (left eye: x > 0)
require("one side only" in out.visibility.get("result", ""),
        f"a blind half: noted, goes on ({out.visibility.get('result')})")
person = Person(9, see=blurred, screens=[("VISIBILITY CHECK", "r")])
out = run(person, 9)
require(out.visibility.get("attempts") == 2
        and out.visibility.get("operator_choice", "").startswith("went on"),
        "R repeats the check; SPACE then goes on (recorded)")

print("B3. a saved map is reused only with the same map stimulus")
saved = dict(status="mapped", eye="L", centre_xy=[-15.5, -1.5], half_width_deg=2.75,
             half_height_deg=3.75, patch_diameter_deg=2.0, map_cpd=4.0,
             map_diameter_deg=2.0, contrast=0.8, mapped_on="2026-11-30 10:00")
out = run(Person(10), 10, saved=saved)
require(out.blind_spot_map.get("status") != "reused"
        and out.blind_spot_map.get("saved_map_not_reused"),
        f"another stimulus: not reused ({out.blind_spot_map.get('status')})")
same = dict(saved, map_cpd=1.5, contrast=out.blind_spot_map.get("contrast"))
out = run(Person(10), 10, saved=same)
require(out.blind_spot_map.get("status") == "reused", "the same stimulus: reused")

print("C. settings validation")
for bad, what in ((dict(blind_spot_map_contrast=0.0), "map contrast 0"),
                  (dict(blind_spot_map_contrast=1.2), "map contrast above 1"),
                  (dict(blind_spot_map_cpd=0.0), "map stripes 0"),
                  (dict(blind_spot_map_diameter_deg=-1.0), "a negative map size"),
                  (dict(strong_check_max_ecc_deg=0.0), "strong checks at 0 deg"),
                  (dict(correction=dict(worn="sunglasses")), "an unknown correction")):
    try:
        PerimetrySettings(**bad).validate()
        require(False, f"{what} refused")
    except SessionError as e:
        require(True, f"{what} refused: {e}")
s = PerimetrySettings()
require(s.blind_spot_map_contrast == 0.99 and s.blind_spot_map_cpd == 1.5
        and s.blind_spot_edge_two_of_three and s.strong_check_max_ecc_deg == 15.0
        and s.visibility_check and s.blind_spot_contrast == 0.80,
        "defaults: map 0.99 at 1.5 c/deg, 2 of 3, checks within 15 deg, visibility on; "
        "the catch trials' 0.80 unchanged")

print()
print("ALL OK" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
