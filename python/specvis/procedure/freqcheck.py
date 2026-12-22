"""Freqcheck (Aflah, 22 Dec 2026): which flicker frequencies are worth using later?

A separate, short-patch forced-choice test on a finished Block 1 run. Fixed contrast, a
fixed number of trials (no staircase): % right per frequency = a frequency tuning curve.

* **Conditions**: 6, 10, 20, 30, 40 Hz (on/off) and static (on for the whole 200 ms).
* **Places**: 8 spots of Block 1's grid: the 4 nearest the +, and the 4 nearest this
  person's own blind-spot centre. The map says which of those 4 lie inside the blind spot;
  spots inside and beside it are never pooled.
* **Contrast**: each spot's own Block 1 threshold, unchanged, the same for every
  condition. A spot without one (not seen, or left out as blind spot) gets the strongest
  contrast the screen gives.
* **Trials**: 15 per spot and condition, in rounds of all 48 mixed at random.

(22 Dec, after the first build: no control side, no half-contrast static, no added dB.)

**Blind spot**: a small 20 Hz spot (0.38 deg) moves in and out of it, 3 round trips along
a horizontal line, a vertical one, then a horizontal one through the new centre (Ling et
al. 2021, PLoS ONE, doi 10.1371/journal.pone.0254195, "Low" mode; there the person moves
the spot, here it moves by itself). Vanishing is reported late on the way in and late on
the way out, in opposite directions, so the mean of both at one edge cancels the reaction
time. Then the real patch is shown 20 times at the grid spots inside the map, mixed with
10 visible ones near the +: it must never be seen (0 of 20 = seen less than 14 % of the
time). Checked again halfway.

The display, breaks, practice, eye tracker and saving of each trial are
:func:`flicker.run_flicker`'s, through its ``plan`` argument.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import statistics
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core.contrast_db import FORMULA as DB_FORMULA, to_db
from ..core.flatfield import NO_FLAT_FIELD, describe as describe_flat_field
from ..stimulus.backend import Texture, frame_timing_summary
from . import flicker as fl
from .block2 import (BLIND_SPOT, HORIZONTAL, VERTICAL, Place, _write_csv,
                     load_block1, patch_differences)
from .fixation import judge_patch
from .perimetry import binomial_p_at_least
from .session import Aborted, SessionError

METHOD = "constant stimuli (forced choice)"
FREQUENCIES = (6.0, 10.0, 20.0, 30.0, 40.0)
STATIC = "static"
#: BLIND_SPOT = the whole patch is inside the mapped blind spot; BESIDE = it is not.
FOVEA, BESIDE = "fovea", "beside blind spot"
AREAS = (FOVEA, BLIND_SPOT, BESIDE)
SPOTS_PER_AREA = 4

# The moving spot (Ling et al. 2021: 0.38 deg, 20 Hz, 3 round trips).
SPOT_DEG, SPOT_HZ, ROUND_TRIPS = 0.38, 20.0, 3
#: Ours: about 2 deg/s, in steps of 0.2 deg.
SPOT_STEP_DEG, SPOT_STEP_MS = 0.2, 100.0
#: Ours: how far each way from the expected centre a pass goes.
SPOT_REACH_DEG = 6.5
#: Ours: a pass with other than 2 presses is shown again, at most this many times.
PASS_REPEATS = 2
#: Ours: a mapped size outside this is not believed (the smallest in Ling et al. was
#: 5.4 x 5.9 deg; the patch itself is 2 deg).
SIZE_LIMITS_DEG = (3.0, 12.0)


@dataclass
class FreqcheckSettings(fl.FlickerSettings):
    frequencies: Tuple[float, ...] = FREQUENCIES
    train_ms: float = 200.0
    break_every: int = 72
    trials_per_spot: int = 15
    map_blind_spot: bool = True
    check_patches: int = 20
    check_visible: int = 10
    check_window_ms: float = 1000.0
    #: Gaze limit for the 4 spots near the blind spot (eye tracker only); elsewhere the
    #: usual one.
    blind_spot_tolerance_deg: float = 1.0

    def validate(self, refresh_hz: Optional[float] = None) -> None:
        super().validate(refresh_hz)
        if self.trials_per_spot < 1:
            raise SessionError("Freqcheck: 1 or more trials per spot")
        if self.check_patches < 0 or self.check_visible < 0:
            raise SessionError("Freqcheck: the blind-spot check needs 0 or more patches")
        if not self.block1_folder:
            raise SessionError("Freqcheck needs a finished Block 1 run (its thresholds set "
                               "the contrast)")

    def block1_centre(self) -> Tuple[float, float]:
        """Where Block 1 put the blind spot (else the average eye's)."""
        used = (load_block1(self.block1_folder)[1].get("blind_spot") or {}).get("used_xy")
        return (tuple(map(float, used)) if used else
                (self.temporal_sign * self.blind_spot_temporal_deg, -self.blind_spot_below_deg))

    def places(self, centre: Optional[Tuple[float, float]] = None,
               size: Optional[Tuple[float, float]] = None) -> List[Place]:
        """The 4 grid spots nearest the + and the 4 nearest the blind-spot ``centre``, with
        Block 1's contrasts (0 = none). ``size``: the mapped width and height; without it
        only the grid spot nearest the centre is taken as inside."""
        cx, cy = centre or self.block1_centre()
        grid = [dataclasses.replace(p, name=f"({p.x_deg:+g}, {p.y_deg:+g})")
                for p in load_block1(self.block1_folder)[0]]

        def nearest(x, y, pool):
            return sorted(pool, key=lambda p: (round(math.hypot(p.x_deg - x, p.y_deg - y), 3),
                                               p.x_deg, p.y_deg))[:SPOTS_PER_AREA]
        fovea = nearest(0.0, 0.0, grid)
        near = nearest(cx, cy, [p for p in grid if p not in fovea])
        if len(near) < SPOTS_PER_AREA:
            raise SessionError("Freqcheck needs a Block 1 grid with 8 or more spots")

        def inside(p) -> bool:
            if size is None:
                return p is near[0]
            r = self.diameter_degrees / 2.0
            return all(((p.x_deg + r * math.cos(a) - cx) / (size[0] / 2)) ** 2
                       + ((p.y_deg + r * math.sin(a) - cy) / (size[1] / 2)) ** 2 <= 1.0
                       for a in (math.radians(d) for d in range(0, 360, 15)))
        return ([dataclasses.replace(p, kind=FOVEA) for p in fovea]
                + [dataclasses.replace(p, kind=BLIND_SPOT if inside(p) else BESIDE)
                   for p in near])

    def conditions(self) -> List[Tuple[str, float]]:
        """(label, Hz with 0 = static)."""
        return [(fl.rate_label(f), float(f)) for f in self.frequencies] + [(STATIC, 0.0)]

    def trials_total(self) -> int:
        return 2 * SPOTS_PER_AREA * self.trials_per_spot * len(self.conditions())

    def minutes(self) -> float:
        """Our estimate, from 1.6-1.9 s per trial measured with 500 ms patches, less the
        shorter patch; the mapping and the two checks ~6 min."""
        n = self.trials_total()
        breaks = n // self.break_every if self.break_every else 0
        return (n * 1.5 + breaks * 20) / 60.0 + (6 if self.map_blind_spot else 2)


class FixedTrials:
    """A "staircase" that never moves: one contrast, ``n`` counted answers."""

    retested = False

    def __init__(self, contrast: float, n: int):
        self.contrast, self.n, self.answers = contrast, n, []

    def next_level(self) -> float:
        return self.contrast

    def record(self, right: bool) -> None:
        self.answers.append(bool(right))

    def finished(self) -> bool:
        return len(self.answers) >= self.n


class FreqcheckPlan:
    """What run_flicker does differently for Freqcheck (its ``plan`` argument)."""

    name = "Freqcheck"

    def __init__(self, settings: FreqcheckSettings):
        self.s = settings
        self.half_checked = False

    def static_row(self, total_frames: int) -> dict:
        return dict(requested_hz=0.0, frames_per_state=total_frames, shown_hz=0.0,
                    off_by_hz=0.0, exact=True, flicker=STATIC)

    def make_tracks(self, places, top: float, floor: float, rng) -> list:
        s, self.top, self.floor = self.s, top, floor
        tracks = []
        for pl in places:
            c = max(floor, min(top, pl.contrast)) if pl.contrast > 0 else top
            tracks += [fl.Track(pl, hz, FixedTrials(c, s.trials_per_spot),
                                rng.choice((HORIZONTAL, VERTICAL)), c, label=label)
                       for label, hz in s.conditions()]
        return tracks

    def choose(self, open_tracks, rng):
        """Rounds: every spot and condition once in each, mixed at random."""
        now = min(len(t.loc.answers) for t in open_tracks)
        return rng.choice([t for t in open_tracks if len(t.loc.answers) == now])

    def tolerance(self, track) -> float:
        s = self.s
        return (s.fixation_tolerance_deg if track.place.kind == FOVEA else
                min(s.blind_spot_tolerance_deg, s.fixation_tolerance_deg))

    def operator_text(self, refresh: float, rates) -> str:
        s = self.s
        shown = ", ".join("static" if not r["requested_hz"] else
                          f"{r['requested_hz']:g} Hz" + ("" if r["exact"] else
                                                         f" (shown {r['shown_hz']:g})")
                          for r in rates)
        near = [p for p in s.places() if p.kind == FOVEA]
        return (f"For the operator. FREQCHECK, screen {refresh:.2f} Hz.\n\n{shown}\n"
                f"{s.trials_total()} trials of {s.train_ms:g} ms, about {s.minutes():.0f} min.\n"
                "8 grid spots: 4 near the +, 4 near the blind spot. Contrast: each spot's "
                "own Block 1 threshold\n(near the +: " + ", ".join(
                    f"{100 * p.contrast:.1f} %" if p.contrast > 0 else "not seen"
                    for p in near)
                + f"); a spot without one gets {100 * self.top:.0f} %.\n"
                + ("" if s.fixation_monitoring != "none" else
                   "NO EYE TRACKER: a try-out. Blind-spot results are not proof.\n")
                + "".join(f"NOTE: {x}.\n" for x in patch_differences(s))
                + f"Cover the {'LEFT' if s.eye == 'R' else 'RIGHT'} eye.\n\nSPACE = go on")

    def task_text(self) -> str:
        s = self.s
        cue = f"When the  +  turns {s.answer_cue_colour.upper()}, answer" \
            if s.answer_cue_colour else "After EVERY patch, answer"
        return ("WHICH WAY DO THE STRIPES GO?\n\nKeep looking at the  +  in the middle all "
                "the time.\n\nA striped patch flashes very briefly somewhere around it.\n"
                f"{cue}:\n\nLEFT arrow  =  horizontal stripes  (like  =  )\n"
                "UP arrow  =  vertical stripes  (like  ||  )\n\n"
                "Always answer. Often you will see NOTHING: then just guess.")

    # -- the blind spot -------------------------------------------------------------------

    def before_trials(self, ctx, tracks) -> None:
        """Map the blind spot, take the 4 grid spots nearest its centre, and check the ones
        inside it with the real patch."""
        s = self.s
        start = centre = s.block1_centre()
        record = ctx.setup["blind_spot_mapping"] = dict(
            method="moving spot, 3 round trips x 3 lines (after Ling et al. 2021)",
            start_xy=list(start), attempts=[], checks=[], status="not mapped (switched off)")
        while True:
            size = None
            if s.map_blind_spot:
                m = self._map(ctx, start)
                record["attempts"].append(m)
                if m["ok"]:
                    centre = tuple(m["centre_xy"])
                    size = (m["width_deg"], m["height_deg"])
                    record["status"] = "mapped"
                else:
                    centre = start
                    record["status"] = "mapping failed: Block 1's position used"
                    if self._ask(ctx, f"The blind spot could not be mapped: {m['why']}.\n\n"
                                 "R = map again     SPACE = use Block 1's position", "r"):
                        continue
            places = s.places(centre, size)
            self.fovea = [p for p in places if p.kind == FOVEA]
            self.inside = [p for p in places if p.kind == BLIND_SPOT]
            self._check_fits(ctx, places)
            record.update(centre_xy=list(centre), spots=[
                dict(name=p.name, area=p.kind) for p in places if p.kind != FOVEA])
            res = self._check(ctx, "before the test")
            record["checks"].append(res)
            if res["ok"] or not self._ask(
                    ctx, res["text"] + "\n\n"
                    + ("R = map again (suggested)" if s.map_blind_spot else "R = check again")
                    + "     SPACE = go on anyway (saved as NOT SAFE)", "r"):
                break
        record["safe"] = bool(res["ok"])
        tracks[:] = self.make_tracks(places, self.top, self.floor, ctx.rng)

    def between(self, ctx, tracks) -> None:
        """The same blind-spot check again halfway through."""
        done = sum(len(t.loc.answers) for t in tracks)
        if self.half_checked or not self.inside or done * 2 < sum(t.loc.n for t in tracks):
            return
        self.half_checked = True
        record = ctx.setup["blind_spot_mapping"]
        while True:
            res = self._check(ctx, "halfway")
            record["checks"].append(res)
            if res["ok"] or not self._ask(ctx, res["text"] + "\n\nR = check again     "
                                          "SPACE = go on (saved as NOT SAFE)", "r"):
                break
        record["safe"] = record["safe"] and bool(res["ok"])
        ctx.screen_key("Now the stripes again.\n\nLEFT arrow = horizontal     UP arrow = "
                       "vertical\nAlways answer; guess if you saw nothing.\n\nPress SPACE.")

    def _ask(self, ctx, text: str, again: str) -> bool:
        key = ctx.backend.show_screen("For the operator. " + text + f"     "
                                      f"{ctx.abort_key.upper()} = stop",
                                      keys=["space", again, ctx.abort_key])
        if key == ctx.abort_key:
            raise Aborted
        ctx.wait(self.s.resume_delay_ms)
        return key == again

    def _check_fits(self, ctx, places) -> None:
        for p in places:
            if not ctx.fits(p.x_deg, p.y_deg, self.s.diameter_degrees / 2.0):
                raise SessionError(f"the patch at {p.name} deg does not fit on this screen")

    def _spot(self, ctx) -> List[np.ndarray]:
        """The spot, light and dark by the same amount around the background (so little
        stray light), at the strongest contrast the screen gives."""
        n = int(math.ceil(SPOT_DEG * ctx.ppd)) + 4
        n += 1 - n % 2
        r = np.hypot(*(np.mgrid[:n, :n] - (n - 1) / 2.0))
        disc = np.clip(SPOT_DEG * ctx.ppd / 2.0 - r + 0.5, 0.0, 1.0)
        return [np.clip(ctx.calibration.brightness_for(
            ctx.mean_luminance * (1 + sign * self.top * disc)) / 100.0, 0.0, 1.0)
            for sign in (1, -1)]

    def _pass(self, ctx, images, line: str, fixed: float, a: float, b: float) -> dict:
        """One pass from ``a`` to ``b`` along a line: where the spot vanished and came
        back (deg), or why the pass does not count."""
        half = max(1, round(ctx.refresh / (2 * SPOT_HZ)))
        frames = max(1, round(SPOT_STEP_MS / 1000.0 * ctx.refresh / (2 * half))) * 2 * half
        keys = ["space", ctx.abort_key]

        def show(v: float, n: int = frames) -> Optional[str]:
            x, y = (v, fixed) if line == "horizontal" else (fixed, v)
            if ctx.fits(x, y, SPOT_DEG):
                pos = ctx.to_px(x, y)
                ctx.backend.present_train([Texture(i, pos) for i in images], half, n,
                                          fixation=ctx.fixation)
            # Not present_train's own keys: it clears the presses made between two steps.
            key, _ = ctx.backend.wait_for_key(keys, 0, fixation=ctx.fixation,
                                              clear_events=False)
            if key == ctx.abort_key:
                raise Aborted
            return key

        ctx.wait(400)                                     # also clears old presses
        for _ in range(8):
            show(a)                                       # stands still: "there it is"
        ctx.wait(1)
        t0 = time.perf_counter()
        steps = int(round(abs(b - a) / SPOT_STEP_DEG))
        presses, extra = [], 0
        for i in range(steps + 1):
            v = a + (b - a) * i / max(1, steps)
            if show(v) == "space":
                presses.append(round(v, 2))
            extra += len(presses) >= 2
            if extra > 5:
                break
        out = dict(line=line, fixed_deg=round(fixed, 2), direction=1 if b > a else -1,
                   presses_deg=presses, ok=True, why="")
        if len(presses) != 2:
            out.update(ok=False, why=f"{len(presses)} presses instead of 2")
        elif abs(presses[1] - presses[0]) < 1.0:
            out.update(ok=False, why="the two presses were less than 1 deg apart")
        elif ctx.watching:
            steady, worst, _ = judge_patch(ctx.monitor.between(t0, time.perf_counter()),
                                           self.s.fixation_tolerance_deg,
                                           max_out_frac=self.s.fixation_max_out_frac)
            if not steady:
                out.update(ok=False, why="the eye left the +")
        return out

    def _line(self, ctx, images, line: str, fixed: float, middle: float, passes: list
              ) -> Optional[Tuple[float, float]]:
        """The two edges along a line (deg, low and high), each the mean of its going-in
        and coming-out reports; None if some pass never worked."""
        lows, highs = {1: [], -1: []}, {1: [], -1: []}
        for trip in range(ROUND_TRIPS):
            for direction in (1, -1):
                for _ in range(1 + PASS_REPEATS):
                    # a random start, so the presses cannot follow a rhythm
                    reach = SPOT_REACH_DEG + ctx.rng.uniform(-0.5, 0.5)
                    p = self._pass(ctx, images, line, fixed, middle - direction * reach,
                                   middle + direction * SPOT_REACH_DEG)
                    passes.append(p)
                    if p["ok"]:
                        break
                    ctx.backend.show_message(
                        "Press SPACE when it vanishes and again when it comes back", 1500.0,
                        fixation=ctx.fixation)
                else:
                    return None
                lo, hi = sorted(p["presses_deg"])
                lows[direction].append(lo)
                highs[direction].append(hi)
        mean = statistics.fmean
        return ((mean(lows[1]) + mean(lows[-1])) / 2, (mean(highs[1]) + mean(highs[-1])) / 2)

    def _map(self, ctx, start) -> dict:
        ctx.screen_key(
            "FINDING YOUR BLIND SPOT\n\nEveryone has a small blind spot. Keep looking at the "
            " +  all the time.\n\nA small flickering spot moves slowly out at the side.\n"
            "Press SPACE when it VANISHES, and SPACE again when it COMES BACK.\n"
            "Do not follow it with your eye.\n\nPress SPACE to start.")
        images, passes = self._spot(ctx), []
        out = dict(ok=False, why="", passes=passes)
        x, y = start
        h1 = self._line(ctx, images, "horizontal", y, x, passes)
        v = h1 and self._line(ctx, images, "vertical", sum(h1) / 2, y, passes)
        h2 = v and self._line(ctx, images, "horizontal", sum(v) / 2, sum(h1) / 2, passes)
        if not h2:
            out["why"] = f"{passes[-1]['line']} line: {passes[-1]['why']}"
            return out
        w, h = h2[1] - h2[0], v[1] - v[0]
        out.update(centre_xy=[round(sum(h2) / 2, 2), round(sum(v) / 2, 2)],
                   width_deg=round(w, 2), height_deg=round(h, 2))
        lo, hi = SIZE_LIMITS_DEG
        if not (lo <= w <= hi and lo <= h <= hi):
            out["why"] = f"its size came out as {w:.1f} x {h:.1f} deg, not believable"
            return out
        out["ok"] = True
        return out

    def _check(self, ctx, when: str) -> dict:
        """The real patch at the grid spots inside the blind spot, mixed with visible ones
        near the +, all at the strongest contrast."""
        s = self.s
        if not s.check_patches:
            return dict(when=when, shown=0, seen=0, visible_shown=0, visible_seen=0,
                        ok=False, text="The blind-spot check is switched off")
        if not self.inside:
            return dict(when=when, shown=0, seen=0, visible_shown=0, visible_seen=0, ok=False,
                        text="No grid spot lies fully inside the mapped blind spot, so there "
                             "is no blind-spot patch to check")
        ctx.screen_key("Short check.\n\nKeep looking at the  +.\nPress SPACE every time you "
                       "see ANYTHING flash.\nIf you see nothing, do not press.\n\n"
                       "Press SPACE to start.")
        kinds = [True] * s.check_patches + [False] * s.check_visible
        ctx.rng.shuffle(kinds)
        turn = 0
        seen_at = {p.name: 0 for p in self.inside}
        seen = {True: 0, False: 0}
        shown = {True: 0, False: 0}
        breaks = 0
        while kinds:
            inside = kinds.pop()
            place = (self.inside[turn % len(self.inside)] if inside else
                     ctx.rng.choice(self.fovea))
            turn += inside
            _, hz = ctx.rng.choice(s.conditions())
            ctx.wait(ctx.rng.uniform(s.iti_min_ms, s.iti_max_ms))
            tex = ctx.textures(place, ctx.rng.choice((HORIZONTAL, VERTICAL)), self.top)
            t0 = time.perf_counter()
            rep = ctx.backend.present_train(tex if hz else tex[:1], ctx.k_of[hz],
                                            ctx.total_frames, fixation=ctx.fixation,
                                            response_keys=["space", ctx.abort_key])
            t1 = time.perf_counter()
            keys = [k for k, _ in rep.keys]
            if not keys:
                key, _ = ctx.backend.wait_for_key(["space", ctx.abort_key],
                                                  s.check_window_ms, fixation=ctx.fixation,
                                                  clear_events=False)
                keys = [key] if key else []
            if ctx.abort_key in keys:
                raise Aborted
            if ctx.watching:
                limit = s.blind_spot_tolerance_deg if inside else s.fixation_tolerance_deg
                if not judge_patch(ctx.monitor.between(t0, t1), limit,
                                   max_out_frac=s.fixation_max_out_frac)[0]:
                    breaks += 1
                    if breaks <= s.check_patches + s.check_visible:
                        kinds.insert(ctx.rng.randrange(len(kinds) + 1), inside)
                    continue                          # shown again, but not for ever
            shown[inside] += 1
            seen[inside] += "space" in keys
            if inside:
                seen_at[place.name] += "space" in keys
        ok = shown[True] == s.check_patches and seen[True] == 0 and seen[False] >= 0.8 * shown[False]
        text = (f"Blind-spot check ({when}): the patch was seen {seen[True]} of "
                f"{shown[True]} times (should be 0);\nvisible patches seen {seen[False]} of "
                f"{shown[False]}" + ("." if seen[False] >= 0.8 * shown[False] else
                                     " (too few: was the task clear?)."))
        return dict(when=when, seen_at=seen_at, shown=shown[True], seen=seen[True],
                    visible_shown=shown[False], visible_seen=seen[False], eye_off=breaks,
                    ok=ok, text=text)


def run_freqcheck(settings: FreqcheckSettings, backend, **kw) -> fl.FlickerOutcome:
    from .block2 import settings_from_block1
    settings = settings_from_block1(settings)
    return fl.run_flicker(settings, backend, plan=FreqcheckPlan(settings), **kw)


# -------------------------------------------------------------------------- outputs

def wilson(k: int, n: int) -> Tuple[float, float]:
    """95 % interval of k right out of n (Wilson)."""
    z, p = 1.959964, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)


def _score(rows, **labels) -> dict:
    n, k = len(rows), sum(r["outcome"] == "right" for r in rows)
    lo, hi = wilson(k, n) if n else (float("nan"),) * 2
    rts = [float(r["reaction_ms_from_onset"]) for r in rows
           if r["reaction_ms_from_onset"] != ""]
    pct = (lambda v: round(100 * v, 1)) if n else (lambda v: "")
    return dict(labels, right=k, trials=n, right_pct=pct(k / n if n else 0), ci_low=pct(lo),
                ci_high=pct(hi),
                p_vs_50=round(binomial_p_at_least(k, n), 4) if n else "",
                median_reaction_ms=round(statistics.median(rts)) if rts else "")


def _places(outcome) -> List[Place]:
    return list({t.place.name: t.place for t in outcome.tracks}.values())


def summary(outcome: fl.FlickerOutcome, by_place: bool = False) -> List[dict]:
    """% right per area (or spot) and condition, over the trials that count."""
    rows = [r for r in outcome.rows if r["counts"]]
    places, key = _places(outcome), "place" if by_place else "kind"
    groups = ([dict(place=p.name, area=p.kind) for p in places] if by_place else
              [dict(area=a, spots=sum(p.kind == a for p in places)) for a in AREAS
               if any(p.kind == a for p in places)])
    return [_score([r for r in rows if r[key] == g["place" if by_place else "area"]
                    and r["condition"] == label], **g, condition=label)
            for g in groups for label, _ in outcome.settings.conditions()]


def draw_curve(outcome: fl.FlickerOutcome, path: pathlib.Path) -> None:
    from . import maps
    plt = maps._matplotlib()
    s, summ = outcome.settings, summary(outcome)
    labels = [c[0] for c in s.conditions()]
    areas = list(dict.fromkeys(r["area"] for r in summ))
    fig, axes = plt.subplots(1, len(areas), figsize=(4.6 * len(areas), 4.4), sharey=True)
    for ax, area in zip(np.atleast_1d(axes), areas):
        rows = [r for r in summ if r["area"] == area]
        pts = [(i, r["right_pct"], r["ci_low"], r["ci_high"]) for i, r in enumerate(rows)
               if r["trials"]]
        flick = [p for p in pts if p[0] < len(s.frequencies)]
        ax.axhline(50, color="#8a8a86", lw=1, ls="--")
        ax.plot([p[0] for p in flick], [p[1] for p in flick], color="#2a78d6", lw=2)
        for i, y, lo, hi in pts:
            ax.errorbar(i, y, [[y - lo], [hi - y]], fmt="o", ms=8, color="#2a78d6",
                        mfc="#2a78d6" if i < len(s.frequencies) else "white", capsize=3)
        ax.set_xticks(range(len(labels)), [x.replace(" Hz", "") for x in labels])
        n = rows[0]["spots"]
        ax.set_title(f"{area}: {n} spot{'s' * (n > 1)}, {rows[0]['trials']} trials per point",
                     fontsize=11)
        ax.set_xlabel("Flicker (Hz)")
        ax.set_ylim(0, 103)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Right answers (%)")
    fig.suptitle(f"Freqcheck  {s.participant_id}  {s.eye} eye"
                 + ("  STOPPED EARLY" if outcome.aborted else "")
                 + "    dashed = guessing, bars = 95 % interval", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def write_outputs(outcome: fl.FlickerOutcome, directory: pathlib.Path,
                  extra: Optional[dict] = None) -> pathlib.Path:
    directory.mkdir(parents=True, exist_ok=True)
    s = outcome.settings
    if outcome.rows:
        _write_csv(directory / "trials.csv", outcome.rows)
    _write_csv(directory / "summary.csv", summary(outcome))
    _write_csv(directory / "by_place.csv", summary(outcome, by_place=True))
    if outcome.practice_rows:
        _write_csv(directory / "practice.csv", outcome.practice_rows)
    meta = dict(
        block="Freqcheck (Aflah, 22 Dec 2026)", kind="freqcheck", started=outcome.started,
        duration_s=round(outcome.duration_s, 1), aborted=outcome.aborted,
        session_valid=not outcome.aborted, method=METHOD, settings=dataclasses.asdict(s),
        places=[dict(name=p.name, area=p.kind, x_deg=p.x_deg, y_deg=p.y_deg)
                for p in _places(outcome)],
        contrasts=[dict(place=k, contrast=round(v, 5), db=round(to_db(v), 2))
                   for k, v in {t.place.name: t.start_contrast
                                for t in outcome.tracks}.items()],
        db_formula=DB_FORMULA, measured_refresh_hz=round(outcome.refresh_hz, 3),
        rates=outcome.rates, frame_timing=frame_timing_summary(outcome.rows,
                                                               outcome.refresh_hz),
        background_cd_m2=round(outcome.background_cd_m2, 3),
        contrast_range=outcome.contrast_range,
        calibration=dict(source=outcome.calibration_source, calibrated=outcome.calibrated),
        flat_field=outcome.flat_field or dict(NO_FLAT_FIELD), counts=outcome.counts,
        fixation_monitor=outcome.fixation_monitor, setup=outcome.setup,
        block1_folder=s.block1_folder or "", patch_differs_from_block1=patch_differences(s),
        **(extra or {}),
        honest_limits=[
            "Timing is software self-report, not photodiode-validated.",
            "200 ms holds only 1.2 cycles of 6 Hz and 2 of 10 Hz.",
            "One person's best frequency can be chance: choose from the group average."]
        + ([] if s.fixation_monitoring != "none" else
           ["No eye tracker: nothing shows that the blind-spot patch stayed in the blind "
            "spot. A try-out, not study data."]))
    (directory / "session.json").write_text(json.dumps(meta, indent=2, default=str),
                                            encoding="utf-8")
    try:
        if any(r["counts"] for r in outcome.rows):
            draw_curve(outcome, directory / "curve.png")
    except Exception as error:                      # the data are saved; the figure is extra
        print(f"(Freqcheck curve not drawn: {error})", flush=True)
    return directory


def results_text(outcome: fl.FlickerOutcome) -> str:
    s, summ = outcome.settings, summary(outcome)
    lines = ["Freqcheck" + ("  (STOPPED EARLY)" if outcome.aborted else ""), ""]
    areas = list(dict.fromkeys(r["area"] for r in summ))
    for label, _ in s.conditions():
        lines.append(f"{label}:   " + "   ".join(
            f"{a} {r['right']}/{r['trials']}" for a in areas
            for r in summ if r["area"] == a and r["condition"] == label))
    m = outcome.setup.get("blind_spot_mapping") or {}
    lines += ["", f"Blind spot: {m.get('status', 'not reached')}"
              + (f", centre {tuple(m['centre_xy'])}" if m.get("centre_xy") else "")
              + ("" if "safe" not in m else ", check passed" if m["safe"] else
                 ", CHECK NOT PASSED"),
              f"Eye off the +: {outcome.counts['fixation_breaks']}   wrong flicker speed: "
              f"{outcome.counts.get('wrong_rate', 0)}   dropped frames: "
              f"{outcome.counts['dropped_frames']}", describe_flat_field(outcome.flat_field)]
    return "\n".join(lines)


#: What the app's Freqcheck settings hold (and the last-used file keeps).
APP_FIELDS = ("trials_per_spot", "map_blind_spot", "break_every", "practice_trials")


def app_settings(saved: Optional[dict]) -> Dict[str, object]:
    d = FreqcheckSettings()
    return {k: (saved or {}).get(k, getattr(d, k)) for k in APP_FIELDS}


def freqcheck_settings(app: Optional[dict], **fixed) -> FreqcheckSettings:
    d = app_settings(app)
    d["practice_pass"] = math.ceil(0.75 * d["practice_trials"])       # 6 of 8, as Block 2
    return FreqcheckSettings(**dict(d, **fixed))
