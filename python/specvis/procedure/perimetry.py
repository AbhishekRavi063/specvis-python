"""Monocular perimetry: a threshold at every point of a grid, to map the visual field.

This is Phase 1 of ReFreM: map each eye, so the EEG Gabors can be placed in truly
blind and truly seeing parts of the field. It is the method Pragathi proposed -- a
SITA-style Bayesian search -- built without Zeiss's normative database:

1. **Seed points first.** One point per quadrant is finished before the rest start.
2. **Starting guesses** come from our own table of normal thresholds (built from
   pilot sessions with :mod:`specvis.procedure.prior_table`) and from finished
   neighbours -- **in the same quadrant only**. Stroke field defects have sharp
   borders at the vertical and horizontal midlines; borrowing across them would
   blur exactly the border the map is for.
3. **ZEST** at every point (:mod:`specvis.threshold.zest`), with the quick blind rule.
4. **Pilot mode** switches the starting guesses off, so the 15-20 table
   people (tested with ZEST (full)) give clean, independent thresholds for the table.
5. **SITA Fast** (``strategy``, the default) puts SITA Fast's published rules around
   ZEST (see :mod:`specvis.threshold.zest`): level-dependent stopping, early stop
   after one "seen" at normal points, a two-model starting guess, a second search at
   points far from their guess, quicker blind confirmation, pacing that follows the
   participant's reaction times, presses too fast to be real counted as false, and a
   final re-estimate with the measured false-answer rates. The four seed points keep
   the strict search, as SITA's primary points do.

**Background** (Padmini, after SITA): 10 cd/m^2, the Humphrey's. Without a
photometer scale the display is *assumed* (gamma 2.2, 300 cd/m^2 peak) and every
result says so. On an 8-bit screen so dark a background cannot draw faint patches
(one grey step is ~4% contrast), so patches are **dithered** (noisy-bit method).

Catch trials, as in ``untitled.py``: blank presentations (false alarms), strong
presentations at points already seen well (misses), and presentations at the
blind spot (fixation losses -- only meaningful with the other eye covered).

**Coordinates.** Points are in visual-field degrees, **x right and y up**, relative to
fixation, as on a clinical printout. They are placed on the flat screen with the
tangent (``d * tan``) model, so a point labelled 21 degrees really is 21 degrees.
The patch itself is drawn at the central pixels-per-degree, as PsychoPy's
``degFlatPos`` units do.

**Fixation** (``fixation_monitoring``): the blind-spot check (Heijl-Krakau), none, or
gaze -- an eye tracker (Tobii Pro Fusion, :mod:`specvis.procedure.fixation`), or the
mouse standing in for one in testing. With gaze, a patch is shown only once the eye has
held the + for ``fixation_hold_ms``; a trial in which the eye left the + during the
patch is thrown away and the point is tested again later. The blind-spot trials are
then dropped, and their share goes to the other two checks.

**Honest limits.** Contrast is nominal unless the luminance scale came from a
photometer; timing is software self-report. Both are written into every session.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import pathlib
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.contrast_db import (DB_SCALE, FORMULA as DB_FORMULA, from_db, to_db,
                                upgrade_settings as upgrade_db_settings)
from ..core.flatfield import NO_FLAT_FIELD, describe as describe_flat_field
from ..core.gabor import (GaborParameters, dither_8bit, measure_contrast,
                          minimum_renderable_contrast, nominal_contrast, render_brightness,
                          snap_background)
from ..core.geometry import PhysicalScreen
from ..core.luminance import LuminanceCalibration
from ..stimulus.backend import Mark, StimulusBackend, Texture, frame_timing_summary
from ..threshold.base import Termination
from ..threshold.full_threshold import FullThresholdLocation, FullThresholdSettings
from ..threshold.zest import ZEST, ZestLocationThreshold, ZestSettings
from .fixation import (FIX_BLIND_SPOT, FIX_NONE, FIX_TRACKER, FIXATION_MODES, GAZE_MODES,
                       FixationMonitor, LiveFixation, gaze_offset_now, judge_patch,
                       monitor_for)
from .prior_table import PriorTable
from .session import Aborted, SessionError

SEEN_KEY = "space"
ABORT_KEY = "escape"

#: Tobii's standard 5-point calibration (Tobii Pro SDK calibration example): the centre
#: and 4 points 10% in from the corners, as fractions of the display area (top-left 0,0).
TRACKER_CAL_POINTS = ((0.5, 0.5), (0.1, 0.1), (0.1, 0.9), (0.9, 0.1), (0.9, 0.9))
#: Validation as in Titta (Niehorster et al. 2020): a diamond between the calibration
#: points, plus the centre (where the + is). The centre comes first in reports.
TRACKER_VAL_POINTS = ((0.5, 0.5), (0.5, 0.25), (0.75, 0.5), (0.5, 0.75), (0.25, 0.5))

#: Aflah's 72-point grid (untitled.py): 4 deg apart across, 6 deg up/down, no point on
#: a midline.
GRID_X = (1, 5, 9, 13, 17, 21)
GRID_Y = (1, 7, 13)
FULL, CENTRAL, H24_2 = "full", "central", "24-2"
#: The 24-2 without its top and bottom rows (+/-21 deg) and its 2 nasal 27-deg points:
#: what fits a 24.5" screen at 50-53 cm, the Tobii Pro Fusion's range (50-80 cm).
H24_2_CENTRAL = "24-2 central"
#: The 24-2 positions within +/-15 deg in every direction (3, 9, 15 on both axes): 6 deg
#: apart everywhere and equal on all sides (Padmini, 14 Nov). 36 points; the 2 blind-spot
#: points left out -> 34 tested. Fits the 24.5" BenQ at 50-52.8 cm (the Tobii: 50-80 cm).
H24_2_15 = "24-2 within 15"
#: The 24-2 positions within +/-9 deg up/down (rows at 3 and 9 deg), out to 21 deg across
#: (16 Nov, for the meeting with Elliott): 32 points; the 2 blind-spot points left out
#: -> 30 tested. Fits the 24.5" BenQ at 57 cm with room to spare (up to ~67 cm), where the
#: Tobii Pro Fusion tracks well; the +/-15 deg rows do not fit beyond 53.2 cm.
H24_2_9 = "24-2 within 9"
#: A 5-deg grid (15 Nov, our own; not a clinical grid): 5 deg apart everywhere, 2.5 deg
#: off both midlines (like the 24-2's 3 deg), out to 22.5 deg across and 12.5 deg up/down.
#: 60 positions; those whose patch overlaps the blind spot are left out (4) -> 56 tested.
#: Made for the Tobii Pro Fusion at 55-62 cm on the 24.5" BenQ (it does not track
#: properly at 50-52 cm), with the + in the centre.
GRID_5 = "5 deg grid"
GRID_5_X = (2.5, 7.5, 12.5, 17.5, 22.5)
GRID_5_Y = (2.5, 7.5, 12.5)
GRID_5_SEEDS = ((-7.5, 7.5), (7.5, 7.5), (-7.5, -7.5), (7.5, -7.5))
#: The physiological blind spot's usual size, for leaving out grid points: about 5.5 deg
#: wide and 7.5 deg high (textbook average; its centre is set by blind_spot_temporal_deg /
#: blind_spot_below_deg). A point is left out when its patch centre is within this box
#: widened by 0.5 deg.
BLIND_SPOT_HALF_W, BLIND_SPOT_HALF_H, BLIND_SPOT_MARGIN = 2.75, 3.75, 0.5
EXTENTS = (H24_2_15, H24_2_9, H24_2, H24_2_CENTRAL, GRID_5, FULL, CENTRAL)
#: The grids offered in the app (15 Nov: only the study grid, so nobody picks another by
#: mistake). The others stay in the code so older sessions and settings still load.
APP_EXTENTS = (H24_2_CENTRAL, H24_2_9, GRID_5)
#: What the grid choices are called in the app, so they can be compared at a glance.
EXTENT_NAMES = {
    H24_2_15: "24-2 within +/-15 deg: 34 spots, 6 deg apart, equal on all sides (50-52.8 cm)",
    H24_2_9: "24-2: 30 spots, 6 deg apart, rows at 3 and 9 deg only (57 cm, eye tracker)",
    H24_2: "24-2: 52 spots, 6 deg apart (needs ~33-37 cm; too close for the eye tracker)",
    H24_2_CENTRAL: "24-2: 42 points, 6 deg apart, without the top/bottom rows (51 cm)",
    GRID_5: "5 deg grid: 56 points, 5 deg apart everywhere (up to 62 cm, eye tracker)",
    FULL: "Aflah grid: 68 spots, 4 x 6 deg apart (50-60 cm)",
    CENTRAL: "Aflah grid, central: 46 spots (+/-13 deg)",
}
#: The Humphrey 24-2 (the clinical standard; also used on flat screens, e.g. Melbourne
#: Rapid Fields): points 6 deg apart, 3 deg off both midlines, out to 21 deg, plus two
#: nasal points at 27 deg. 54 points; the 2 at 15 deg temporal, 3 deg above and below,
#: lie in the blind spot and are left out, as in the Humphrey's analysis -> 52 tested.
H24_2_ROWS = {3: (3, 9, 15, 21), 9: (3, 9, 15, 21), 15: (3, 9, 15), 21: (3, 9)}
H24_2_15_ROWS = {3: (3, 9, 15), 9: (3, 9, 15), 15: (3, 9, 15)}
H24_2_9_ROWS = {3: (3, 9, 15, 21), 9: (3, 9, 15, 21)}
H24_2_NASAL = 27
H24_2_SEEDS = ((-9, 9), (9, 9), (-9, -9), (9, -9))   # the Humphrey's primary points

# Point and trial kinds, as written to trials.csv
ZEST_TRIAL, PROBE_TRIAL = "zest", "zest_probe_max"
STAIRCASE_TRIAL = "staircase"             # a Full Threshold (4-2) trial
BLANK, HIGH, BLIND_SPOT, PRACTICE = "blank_catch", "high_catch", "blind_spot", "practice"
BLIND_SPOT_SEARCH, SEARCH_CHECK = "blind_spot_search", "blind_spot_search_check"
BLIND_SPOT_MAP, BLIND_SPOT_VERIFY = "blind_spot_map", "blind_spot_verify"
#: Block 1's staircase at the centre of the mapped blind spot (blind_spot_centre_threshold).
BLIND_SPOT_CENTRE = "blind_spot_centre"
VISIBILITY = "visibility_check"
#: The visibility check (1 Dec): strong test patches near the centre, before the map.
VISIBILITY_PLACES = ((2.12, 2.12), (-2.12, 2.12), (-2.12, -2.12), (2.12, -2.12),
                     (9.0, 0.0), (-9.0, 0.0))
#: The correction worn for the test (Step 1). Glasses and trial lenses have a frame.
CORRECTIONS = ("none", "own glasses", "contact lenses", "trial lens")
FRAMED = ("own glasses", "trial lens")
FIXATION_BREAK = "FIXATION_BREAK"
#: The mapped blind spot must be at least this big and at most this big (half widths,
#: deg) to be believed. Our suggestion: the textbook blind spot is ~5.5 x 7.5 deg, and
#: the oval of a 2-deg patch's centre is smaller by about the patch radius.
BLIND_SPOT_MIN_HALF, BLIND_SPOT_MAX_HALF = 0.75, 6.0
#: Of the 8 directions, for an oval (1 Dec: 5, was 6 -- with up and down too faint, the
#: two sides and the diagonals still fit an upright oval, which needs 4).
BLIND_SPOT_MIN_EDGES = 5

# Strategies
SITA_FAST, ZEST_FULL, FULL_THRESHOLD = "sita_fast", "zest", "full_threshold"
STRATEGIES = (SITA_FAST, ZEST_FULL, FULL_THRESHOLD)
STRATEGY_NAMES = {SITA_FAST: "SITA Fast (ZEST engine)", ZEST_FULL: "ZEST (full)",
                  FULL_THRESHOLD: "Full Threshold 4-2 (Humphrey, as in OPI)"}

# Map categories
SEEN, WEAK, BLIND, NOT_FINISHED = "seen", "weak", "blind", "not_finished"


#: The standard Full Threshold steps in today's dB (10 x log10, since 8 Dec 2026): the
#: same patches as the old 8-4 steps with retest 8.
FT_STANDARD_STEPS_DB = (4.0, 2.0, 4.0)
#: Smallest steps the app accepts (coarse, fine, retest). Below these the steps were
#: almost certainly converted twice -- an old build saved 4/2/4 without the db_scale
#: tag, a newer one halved them again to 2/1/2 and tagged them (lab PC, 8 Dec 2026) --
#: so the tag alone cannot be trusted.
FT_MIN_STEPS_DB = (3.0, 1.5, 3.0)


def ft_step_problem(coarse: float, fine: float, retest: float) -> str:
    """'' when the Full Threshold steps are usable, else why not (plain words)."""
    if all(v >= m for v, m in zip((coarse, fine, retest), FT_MIN_STEPS_DB)):
        return ""
    std = "/".join(f"{v:g}" for v in FT_STANDARD_STEPS_DB)
    lo = "/".join(f"{v:g}" for v in FT_MIN_STEPS_DB)
    return (f"Full Threshold steps {coarse:g}/{fine:g} dB, retest {retest:g} dB are below "
            f"the smallest sensible ({lo}); they were probably converted to 10 x log10 dB "
            f"twice. In Step 4 -> Procedure -> Settings set coarse {FT_STANDARD_STEPS_DB[0]:g}, "
            f"fine {FT_STANDARD_STEPS_DB[1]:g}, retest {FT_STANDARD_STEPS_DB[2]:g} (the standard "
            f"{std}), or load a lab preset (presets hold the steps since 8 Dec 2026).")


def heal_ft_steps(settings: "PerimetrySettings") -> tuple:
    """Remembered or loaded settings -> (settings, note). Steps below FT_MIN_STEPS_DB are
    a conversion artefact (halved twice), not anyone's choice: they go back to the
    standard FT_STANDARD_STEPS_DB and the note says so. Usable steps come back unchanged
    with note ''. Values typed in the app are NOT healed: validate() refuses them."""
    steps = (settings.ft_coarse_step_db, settings.ft_fine_step_db, settings.ft_retest_db)
    if not ft_step_problem(*steps):
        return settings, ""
    c, f, r = FT_STANDARD_STEPS_DB
    healed = dataclasses.replace(settings, ft_coarse_step_db=c, ft_fine_step_db=f,
                                 ft_retest_db=r)
    return healed, (f"Full Threshold steps {steps[0]:g}/{steps[1]:g} dB, retest {steps[2]:g} "
                    f"were below the smallest sensible (converted to 10 x log10 dB twice): "
                    f"set back to the standard {c:g}/{f:g}, retest {r:g}.")


def strategy_label(settings: "PerimetrySettings") -> str:
    """The method as the app shows it, with the live Full Threshold steps (not a fixed
    '4-2')."""
    if settings.strategy == FULL_THRESHOLD:
        return (f"Full Threshold {settings.ft_coarse_step_db:g}-{settings.ft_fine_step_db:g} "
                "(Humphrey, as in OPI)")
    return STRATEGY_NAMES[settings.strategy]


@dataclass
class PerimetrySettings:
    participant_id: str = "pilot"
    eye: str = "R"                        # the eye tested; the other is covered
    #: The lab setup (BenQ 24.5", Tobii Pro Fusion 50-80 cm): the 24-2 without its top/bottom
    #: rows at 52 cm. H24_2 = the full 24-2 (52 points, ~33-37 cm); FULL = Aflah's +/-21 x +/-13
    #: (68 points, 50-60 cm); CENTRAL = +/-13 x +/-13
    extent: str = H24_2_CENTRAL
    pilot_mode: bool = True               # no starting guesses: clean data for the table
    strategy: str = FULL_THRESHOLD        # the team's choice (2026-11-13): no normal table

    # Screen, measured
    screen_width_mm: float = 542.3        # the lab BenQ 24.5" 16:9: 542.3 x 305.0 mm, the size
                                          # a 24.5" 16:9 panel has and the eye tracker uses
                                          # (the monitor reports a rounded 544 x 303)
    viewing_distance_mm: float = 510.0    # in the eye tracker's 50-80 cm; the study grid
                                          # fits up to 52.8 cm on the BenQ
    #: The screen's height as measured or reported (BenQ: 305.0 mm). Used, when smaller than
    #: width x pixel ratio, for the "does it fit" check (the safe side); spots are placed
    #: with square pixels, as the panel's are. 0 = from the width and the pixels.
    screen_height_mm: float = 305.0

    # Stimulus: the ReFreM SSVEP Gabor, shown static
    diameter_degrees: float = 2.0
    spatial_frequency_cpd: float = 4.0
    orientation_degrees: float = 45.0
    mean_luminance: float = 50.0          # on the calibration's own scale; used only
                                          # when background_cd_m2 is 0
    # Background (Padmini, after SITA/Humphrey)
    background_cd_m2: float = 10.0        # 0 = use mean_luminance as given
    assumed_max_cd_m2: float = 300.0      # display model when there is no photometer scale
    assumed_gamma: float = 2.2
    dithering: bool = True                # noisy-bit: faint patches on a dark background

    # Timing (untitled.py)
    stimulus_ms: float = 200.0
    fixation_ms: float = 0.0              # extra wait before each patch (the + is always on)
    response_window_ms: float = 1200.0    # after the stimulus ends (the most it can be)
    iti_ms: Tuple[float, float] = (300.0, 600.0)
    # SITA-style pacing
    adaptive_window: bool = True          # the window follows the participant's reaction times
    min_response_window_ms: float = 500.0
    miss_extra_pause_ms: float = 300.0    # SITA Fast's extra pause after a "not seen"
    early_press_ms: float = 180.0         # a press sooner than this after onset is a false press
    post_process: bool = True             # re-estimate with the measured false-answer rates
    #: The practice block after the calibration and instructions (1 Dec, late): this
    #: many trials (0-10; 0 = none) of the test patch near the + -- about half at the
    #: strongest contrast, half 6 dB fainter, plus 1-2 blanks -- with feedback after
    #: each. Never used in thresholds or the reliability checks.
    practice_trials: int = 8
    break_every_trials: int = 60

    # Catch trials and validity (untitled.py)
    p_blank: float = 0.05                 # fewer: early presses also count as false presses
    p_high: float = 0.05
    p_blind_spot: float = 0.05
    high_contrast: float = 0.90
    high_catch_max_threshold: float = 0.30
    blind_spot_contrast: float = 0.80
    blind_spot_temporal_deg: float = 15.5  # Rohrschneider 2004: 15.5 deg temporal,
    blind_spot_below_deg: float = 1.5      # 1.5 deg below fixation
    #: Find this person's blind spot before the test (as the Humphrey does), starting at
    #: the average position above, instead of using the average for everyone (Padmini).
    blind_spot_search: bool = True
    blind_spot_search_step_deg: float = 1.5   # spacing of the positions tried
    blind_spot_search_repeats: int = 2        # a position must be missed this many times
    blind_spot_search_attempts: int = 3       # searches before the average is used
    #: Map this person's own blind spot (23 Nov, our addition). After the search finds a
    #: point inside it, the patch steps outward from there in 4 directions (8 if one
    #: fails) until it is seen twice running; an oval through the edges gives its centre
    #: and size, and the centre is checked (missed every time). The oval is where THIS
    #: patch's centre is missed, so it is smaller than the anatomical blind spot by about
    #: the patch radius -- exactly the region a grid patch cannot be seen in. Then:
    #: grid points inside the oval (+ BLIND_SPOT_MARGIN) are left out, instead of the
    #: average box; the blind-spot checks and the probe block use its centre. Runs with
    #: any fixation monitor. Saved per participant and eye (python/output, never pushed):
    #: a later session only checks the saved centre and maps again if it is seen.
    blind_spot_map: bool = False
    #: 26 Nov (lab: the first map took ~4 min, 112 patches, mostly misses): each
    #: direction starts 2.5 deg out (the smallest edge seen was 3.75; the average spot
    #: puts every edge at 3.75 or more), walks out in 1 deg steps until seen twice, then
    #: one patch half way back gives the edge to 0.5 deg. Seen already at the start: it
    #: walks inward in 0.5 deg steps to the first miss. Before 26 Nov: start 1.0, steps
    #: of 0.5 (coarse = step), out to 7.0, 8 directions.
    blind_spot_map_start_deg: float = 2.5     # first step out from the point found
    blind_spot_map_step_deg: float = 0.5      # the edge's final resolution
    blind_spot_map_coarse_step_deg: float = 1.0   # the outward steps
    blind_spot_map_max_deg: float = 6.0       # no edge by here: that direction failed
    #: 4: right, up, left, down first; the 4 diagonals only when one of those finds no
    #: edge (then 6 of the 8 are needed). 8: all 8 always (the old way).
    blind_spot_map_directions: int = 4
    #: Map again from the oval's centre when it is further than this from the point the
    #: search found (the search's point can sit near an edge).
    blind_spot_remap_deg: float = 1.0
    blind_spot_verify_repeats: int = 3        # the centre must be missed this many times
    #: Lab, 10 Dec 2026 (Aflah): map the blind spot afresh at the start of EVERY session
    #: (a saved map of this person is never reused), so all sessions are done the same way.
    blind_spot_map_every_session: bool = False
    #: Lab, 10 Dec 2026 (Aflah): Block 1 also tests the blind spot -- at the CENTRE of this
    #: session's mapped blind spot only (the grid spots inside it stay left out), with a
    #: Full Threshold staircase like every other point (same steps, same growth-pattern
    #: start from its finished neighbours, interleaved with them). It is never used as a
    #: neighbour by other points, is not in summary.csv / the grid (so Block 2 and the
    #: contour are unchanged), and its result is in session.json
    #: blind_spot.map.centre_test and in the maps' blind-spot label. Needs a mapped blind
    #: spot (blind_spot_map); Full Threshold only.
    blind_spot_centre_threshold: bool = False
    #: The contrast of the search, map, centre-check and probe patches (1 Dec): the
    #: strongest the screen gives (clipped to it). They are the TEST patch (1 Dec, late:
    #: one stimulus only, the study's own -- the separate 1.5 c/deg map patch is gone);
    #: only the contrast differs. (Old settings files with blind_spot_map_cpd /
    #: blind_spot_map_diameter_deg still load: unknown keys are ignored.)
    blind_spot_map_contrast: float = 0.99
    #: The stripes of the search, map, centre-check and side-check patches (10 Dec,
    #: agreed with Aflah): 2 c/deg, coarser than the 4 c/deg test patch, because 4 c/deg
    #: is near the resolution limit 15-20 deg out (the map missed the top edge in every
    #: 4 c/deg run; one person saw no strong patch near the blind spot at all). Same
    #: size (the test's diameter). Only the blind spot's shape uses it: the grid points
    #: and the blind-spot centre staircase stay on the test patch. A new name, so old
    #: settings files with blind_spot_map_cpd = 1.5 cannot bring that patch back.
    blind_spot_patch_cpd: float = 2.0
    #: An edge needs the patch seen 2 of 3 times at the same spot (was: twice running,
    #: which a near-threshold patch rarely manages before 6 deg). False = twice running.
    blind_spot_edge_two_of_three: bool = True
    #: The search's strong checks and the map's keep-pressing patches only at test points
    #: this close to the + (healthy eyes saw 0 of 7 strong patches at 21-24 deg).
    strong_check_max_ecc_deg: float = 15.0
    #: Before the map: strong test patches at 3 deg (4 quadrants) and 9 deg (left and
    #: right). More than one missed, on both sides, stops with an operator screen
    #: (glasses / lens power, the patch on the other eye, the chin rest). Misses on one
    #: side only are recorded (hemianopia) and the test goes on.
    visibility_check: bool = True
    #: Display only (1 Dec, late; off = 0): points at or beyond this eccentricity that
    #: were not seen at the strongest contrast are drawn hatched grey, "beyond test
    #: range", instead of red -- a healthy eye does not see a 4 c/deg patch out there
    #: either. Thresholds, dB values, summary.csv and validity are unchanged.
    healthy_limit_ecc_deg: float = 0.0
    #: The correction worn for this test (Step 1, the participant's record): worn (one
    #: of CORRECTIONS), lens_power_d, and the tested eye's sphere_d, cylinder_d,
    #: axis_deg. Recorded only; it changes no score. Never saved in presets.
    correction: Dict[str, str] = field(default_factory=dict)
    #: The blind-spot probe block (23 Nov, our design, before the test): two flashes marked
    #: 1 and 2, the patch in one of them, at the mapped blind spot's centre (and a few at
    #: the mirror point on the other side, as a check the task works). The person says
    #: which flash had it (guessing if need be), then whether they saw anything. Above
    #: chance there = light reaching the eye's seeing retina (scatter) or more; the
    #: healthy blind spot is the control for patients' blind-field answers. Needs
    #: blind_spot_map. Contrasts: dB below the strongest the screen can show.
    blind_spot_probe: bool = False
    blind_spot_probe_db_below_max: Tuple[float, ...] = (0.0, 3.0, 6.0, 9.0)
    blind_spot_probe_trials: int = 20         # per contrast, at the blind spot
    blind_spot_probe_control_trials: int = 5  # per contrast, at the mirror point
    #: Stricter than the test's: the blind spot is only ~5 x 7 deg, so a small eye
    #: movement puts the patch on seeing retina. Trials outside it are repeated.
    blind_spot_probe_tolerance_deg: float = 1.5
    blind_spot_probe_cue_ms: float = 400.0    # "1" / "2" shown before each flash
    blind_spot_probe_gap_ms: float = 500.0    # between the two flashes
    blind_spot_probe_break_every: int = 50
    max_false_alarm_rate: float = 0.15
    max_miss_rate: float = 0.10
    max_fixation_loss_rate: float = 0.20
    #: A check fails only with at least this many bad answers as well as a rate over its
    #: limit. With ~10 catch trials of each kind (SITA Fast keeps them few), one or two
    #: chance lapses would otherwise fail a good session about 1 time in 6.
    min_failures: int = 3

    # Speed-ups
    seed_points: Tuple[Tuple[int, int], ...] = ((-9, 7), (9, 7), (-9, -7), (9, -7))
    #: Neighbours for starting guesses / the growth pattern: same quadrant, this close.
    #: 8.5 takes in the 24-2's diagonal neighbours (8.49 deg); on the old grid it picks
    #: exactly the same neighbours as 8.0 did.
    neighbour_radius_deg: float = 8.5
    prior_sd_log: float = 0.5             # deliberately broad
    prior_flat_weight: float = 0.2
    # SITA Fast's starting guess: narrower (a normal table is trusted more), with SITA's
    # "abnormal" model in place of most of the flat part. Tuned by simulation.
    fast_prior_sd_log: float = 0.25
    fast_prior_flat_weight: float = 0.05
    fast_prior_sd_better_log: float = 0.12   # nobody is much better than normal
    prior_abnormal_weight: float = 0.2    # Turpin et al. 2003: abnormal:normal 1:4
    #: SITA's 12 dB rule: reopen a point this far from its guess. 12 dB is about a third
    #: of the Humphrey's normal range; our contrast range is ~2.5 log units, so 0.8.
    retest_log: float = 0.8
    #: Without a normal table, a threshold above this counts as "weak" on the map.
    #: Provisional: replace with the table's normal range once it exists.
    weak_contrast: float = 0.20

    # Fixation and keys (Specvis step 4)
    fixation_colour: str = "white"
    fixation_monitoring: str = FIX_BLIND_SPOT  # "none", "eye tracker" or "mouse" (testing)
    # With gaze (eye tracker / mouse)
    fixation_tolerance_deg: float = 2.5   # the eye must stay within this of the +
    fixation_hold_ms: float = 200.0       # held this long before a patch is shown
    fixation_wait_ms: float = 5000.0      # then a "look at the +" reminder
    #: Forgiveness (our suggestions, to tune on the lab PC; patients find it hard to hold
    #: the + exactly). A tracker gap up to dropout_ms keeps the last on/off state (the lab
    #: PC fix, 15 Nov); gaze off the + for no longer than off_grace_ms (noise, a flick of
    #: the eye) does not count as off; and a patch is a fixation break only when more than
    #: break_max_out_frac of its valid gaze samples are off the + (0 = any one sample).
    fixation_dropout_ms: float = 100.0
    fixation_off_grace_ms: float = 0.0
    fixation_break_max_out_frac: float = 0.0
    #: Blinks (our suggestions). The eye not seen is never "looking away": no red +, no
    #: fixation break. A gap in the tracked eye of at least blink_min_ms during a patch
    #: that was not seen = the patch may have fallen in a blink: it is repeated (0 = only
    #: when the eye was missing for most of the patch). After the eye comes back from a
    #: gap longer than fixation_dropout_ms, the next patch waits post_blink_delay_ms more
    #: (on top of the hold), so the lid and the eye settle first.
    blink_min_ms: float = 0.0
    post_blink_delay_ms: float = 0.0
    #: Lab report 16 Nov (our choice): no patch straight after SPACE or after looking
    #: back. After any screen closed with a key (start, break, pause, reminder) only the +
    #: shows, and the eye must be on it for resume_delay_ms before the next patch. After
    #: the eye was off the + (red +, or a trial thrown away for an eye movement) it must
    #: be back on it for look_away_settle_ms. Both come on top of fixation_hold_ms; without
    #: an eye tracker resume_delay_ms is a plain wait.
    resume_delay_ms: float = 1200.0
    look_away_settle_ms: float = 600.0
    #: Only the setup, no threshold test (Block 2, 17 Nov): head position, tracker
    #: calibration and accuracy check, the instructions, and the blind-spot search (with
    #: or without the eye tracker); the outcome's gaze_check and blind_spot_search say
    #: what was found.
    setup_only: bool = False
    #: Feedback to the person (our addition; Sanchez-Lopez et al. gave constant feedback
    #: on fixation): the + turns red while the eye is off it, and after a trial thrown
    #: away for an eye movement "Keep looking at the +" shows for a moment.
    fixation_feedback: bool = True
    fixation_off_colour: str = "red"
    #: Text about fixation during the test ("Keep looking at the +" after an eye
    #: movement; a "Please look at the +" screen after fixation_wait_ms without it). Off
    #: (6 Dec, the user): the red + is enough -- people read the text, and reading moves
    #: the eye off the +. Practice feedback is not affected.
    fixation_messages: bool = False
    #: Eye tracker: calibrate each person at the start, Tobii-style (a dot that shrinks
    #: and bursts at the centre and near the 4 corners), then measure the accuracy at 5
    #: dots with the tested eye. The accuracy limits are our suggestion (not from a
    #: published source): well under the 2.5 deg fixation window.
    tracker_calibrate: bool = True
    tracker_validate: bool = True
    tracker_max_centre_error_deg: float = 1.0
    tracker_max_mean_error_deg: float = 1.5
    tracker_max_data_loss_pct: float = 20.0     # our suggestion
    #: Tobii's monocular calibration of the tested eye only (lab report 16 Nov, B4; Tobii
    #: Pro SDK ScreenBasedMonocularCalibration). Off by default until the lab compares the
    #: validation accuracy with it on and off.
    tracker_monocular_calibration: bool = False
    #: The calibration / accuracy-check target (lab, 10 Dec): "tobii" = Tobii's default,
    #: a white disc with a black centre dot that glides to each place, shrinks there and
    #: then slowly "breathes" while the data are collected; "abc" = the bull's-eye with a
    #: cross of Thaler et al. (2013), shown still (the target before 10 Dec).
    tracker_target_style: str = "tobii"
    #: After the instruction screen: a blank pause, then the target always starts at the
    #: centre (lab, 10 Dec: a target appearing at once somewhere else was missed).
    tracker_start_pause_ms: float = 2000.0
    #: After the accuracy check (lab, 10 Dec): a dot leaves the + to the right, up, left
    #: and down and the person follows it with the eye; where the app first calls the
    #: eye "off the +" (the same rule as in the test) is marked around the +, with the
    #: set window (fixation_tolerance_deg) as a circle, so the operator sees the window
    #: the tracker really gives. Eye tracker with calibration only.
    tracker_window_check: bool = True
    window_check_speed_deg_s: float = 2.0       # how fast the dot moves out
    window_check_max_deg: float = 6.0           # the furthest it goes
    #: After each break (lab, 10 Dec): 1 s of gaze at the + when the person goes on.
    #: Only if it is further than this from the + (the head moved, the calibration no
    #: longer fits) does the operator get a screen, a suggestion only (11 Dec): SPACE goes
    #: on, C calibrates again, R checks again. 1.5: offsets were 0.5-0.7 after good breaks.
    #: 0 = no check. Eye tracker only.
    break_gaze_check_deg: float = 1.5
    #: Eye openness (Tobii Pro Fusion; lab report B3). A gap in the gaze during which the
    #: lid fell below this share of the person's own median opening is a blink; a gap with
    #: the lid open throughout is lost tracking (not the person's fault, logged apart).
    #: 0.5 is our suggestion, to tune from the pilot's eye_openness_min_mm column. Without
    #: valid openness the earlier rule (any long gap = a blink) is used.
    blink_openness_frac: float = 0.5
    #: The tracker's own idea of the screen size (its display area) must match the
    #: settings, or every gaze position is off; checked at the start (tolerance in mm).
    display_area_tolerance_mm: float = 3.0
    #: How high the eyes sit above the tracker when they are level with the screen centre
    #: (half the screen height + the bezel): the middle of the positioning screen.
    tracker_eye_height_mm: float = 170.0
    #: The head-positioning screen judges the eyes LEFT-RIGHT only (26 Nov, user): the
    #: eyes must be centred horizontally, the distance right and the eyes inside the
    #: tracker's view left-right. Their height is shown and recorded, not judged.
    #: True: the eyes must be inside the circle, height too (the way before 26 Nov).
    head_check_vertical: bool = False
    #: Lab, 11 Dec: the eye height the circle's middle stands for, in mm above the screen
    #: centre. The study sits with the eyes ~9-10 cm above it (tape 46 cm vs 37 cm; the
    #: tracker logged 82-122 mm), so the eyes no longer show at the top of the circle.
    #: Still not judged; shown so each session can match the same height.
    head_target_eye_up_mm: float = 95.0
    #: The tracker measures how far the eye is (Tobii gaze origin). At the start the test
    #: asks to move the chin rest when it is further than this from the set viewing
    #: distance (our suggestion); every trial records the distance measured.
    check_eye_distance: bool = True
    eye_distance_tolerance_mm: float = 10.0
    answer_key: str = "space"
    pause_key: str = "p"
    cancel_key: str = "escape"
    background_brightness_pct: float = 50.0   # with a luminance scale, sets the mean

    zest: ZestSettings = field(default_factory=ZestSettings)

    # Full Threshold (strategy FULL_THRESHOLD): the Humphrey 4-2 staircase as in OPI.
    # No normal table: seed points start at ft_start_contrast, the rest from finished
    # neighbours (the growth pattern). The contrast range is the ZEST one above.
    #: 0 = the middle of the measurable range in dB (strongest the screen can show at
    #: this background, to the faintest: one grey step, or the search floor when
    #: dithered). No normal values are needed; the start does not change the results
    #: (simulation), only the time. A positive value is used as given.
    ft_start_contrast: float = 0.0
    ft_coarse_step_db: float = 4.0        # contrast dB: x2.512 (Humphrey 4)
    ft_fine_step_db: float = 2.0          # x1.585 (Humphrey 2)
    ft_retest_db: float = 4.0             # second staircase if this far from the start
    #: dB per factor of 10 in contrast (core.contrast_db): 10 since 8 Dec 2026. Saved so
    #: settings from before (20, or missing) are converted when loaded, never misread:
    #: an old "8 dB" step read as today's dB would be x6.3 instead of x2.512.
    db_scale: float = DB_SCALE
    ft_max_presentations: int = 30        # safety net per point
    #: NOT part of the Humphrey/OPI method (our suggestion, off by default): a point
    #: whose finished neighbours are all blind starts at the maximum contrast.
    ft_blind_neighbour_start: bool = False

    def full_threshold_settings(self) -> FullThresholdSettings:
        return FullThresholdSettings(self.zest.min_contrast, self.zest.max_contrast,
                                     self.ft_coarse_step_db, self.ft_fine_step_db,
                                     self.ft_retest_db, self.ft_max_presentations)

    def validate(self) -> None:
        if len({self.answer_key, self.pause_key, self.cancel_key}) != 3:
            raise SessionError("the answer, pause and cancel keys must be different")
        if self.eye not in ("L", "R"):
            raise SessionError("perimetry is monocular: eye must be 'L' or 'R'")
        if self.extent not in EXTENTS:
            raise SessionError(f"extent must be one of {EXTENTS}")
        if self.fixation_monitoring not in FIXATION_MODES:
            raise SessionError(f"fixation monitoring must be one of {FIXATION_MODES}")
        if self.strategy not in STRATEGIES:
            raise SessionError(f"strategy must be one of {STRATEGIES}")
        if self.strategy == FULL_THRESHOLD:
            problem = ft_step_problem(self.ft_coarse_step_db, self.ft_fine_step_db,
                                      self.ft_retest_db)
            if problem:
                raise SessionError(problem)
            try:
                self.full_threshold_settings().validate()
            except ValueError as e:
                raise SessionError(f"Full Threshold: {e}") from None
            if self.ft_start_contrast and not (self.zest.min_contrast <= self.ft_start_contrast
                                               <= self.zest.max_contrast):
                raise SessionError("Full Threshold: the start contrast must be inside "
                                   "the contrast range")
        if self.p_blank + self.p_high + self.p_blind_spot >= 0.5:
            raise SessionError("catch trials must be under half of all trials")
        if self.stimulus_ms <= 0 or self.viewing_distance_mm <= 0 or self.screen_width_mm <= 0:
            raise SessionError("stimulus time, distance and screen width must be positive")
        if (self.blind_spot_search_repeats < 1 or self.blind_spot_search_attempts < 1
                or self.blind_spot_search_step_deg <= 0):
            raise SessionError("the blind-spot search needs at least 1 repeat, 1 attempt "
                               "and a positive step")
        if self.blind_spot_map and (self.blind_spot_map_step_deg <= 0
                                    or self.blind_spot_map_start_deg <= 0
                                    or self.blind_spot_map_coarse_step_deg
                                    < self.blind_spot_map_step_deg
                                    or self.blind_spot_map_max_deg < self.blind_spot_map_start_deg
                                    or self.blind_spot_map_directions not in (4, 8)
                                    or self.blind_spot_remap_deg <= 0
                                    or self.blind_spot_verify_repeats < 1):
            raise SessionError("the blind-spot map needs a start above 0, positive steps "
                               "(the coarse step at least the step), a largest step beyond "
                               "the first, 4 or 8 directions and at least 1 check")
        if not 0 < self.blind_spot_map_contrast <= 1:
            raise SessionError("the map patch's contrast must be above 0 and at most 1")
        if self.healthy_limit_ecc_deg < 0:
            raise SessionError("the test-range limit must be 0 (off) or a distance in deg")
        if not 0 <= self.practice_trials <= 10:
            raise SessionError("practice trials must be 0 to 10 (0 = no practice)")
        if self.strong_check_max_ecc_deg <= 0:
            raise SessionError("the strong checks' largest distance from the + must be "
                               "above 0")
        if self.db_scale != DB_SCALE:
            raise SessionError(f"settings in {self.db_scale:g} x log10 dB: load them with "
                               "settings_from_dict, which converts them")
        worn = (self.correction or {}).get("worn", "")
        if worn and worn not in CORRECTIONS:
            raise SessionError(f"the correction worn must be one of {list(CORRECTIONS)}")
        if self.blind_spot_probe:
            if not self.blind_spot_map:
                raise SessionError("the blind-spot probe block needs the blind-spot map")
            if (not self.blind_spot_probe_db_below_max or self.blind_spot_probe_trials < 1
                    or self.blind_spot_probe_control_trials < 0
                    or any(db < 0 for db in self.blind_spot_probe_db_below_max)):
                raise SessionError("the blind-spot probe needs contrasts (dB below the "
                                   "strongest, 0 or more) and at least 1 trial each")

    @property
    def watches_gaze(self) -> bool:
        return self.fixation_monitoring in GAZE_MODES

    def catch_rates(self) -> Tuple[float, float, float]:
        """(blank, strong, blind spot) shares. With gaze there are no blind-spot trials;
        their share goes half to each of the other two checks."""
        if self.fixation_monitoring == FIX_BLIND_SPOT:
            return self.p_blank, self.p_high, self.p_blind_spot
        if self.watches_gaze:
            return self.p_blank + self.p_blind_spot / 2, self.p_high + self.p_blind_spot / 2, 0.0
        return self.p_blank, self.p_high, 0.0

    @property
    def temporal_sign(self) -> int:
        """The blind spot is on the temporal side: right for the right eye."""
        return 1 if self.eye == "R" else -1


@dataclass
class PerimetryPoint:
    index: int
    x_deg: float                       # right +
    y_deg: float                       # up +
    #: The point's threshold search: ZEST, or a Full Threshold staircase (same questions).
    zest: ZestLocationThreshold
    started: bool = False
    prior_source: str = ""
    expected_log: Optional[float] = None   # the starting guess, for SITA's retest rule
    seed: bool = False

    @property
    def quadrant(self) -> Tuple[bool, bool]:
        return (self.x_deg > 0, self.y_deg > 0)

    @property
    def quadrant_name(self) -> str:
        return ("upper" if self.y_deg > 0 else "lower") + "-" + \
            ("right" if self.x_deg > 0 else "left")

    def neighbour_value_log(self) -> Optional[float]:
        """What a finished point tells its neighbours, on the log10 contrast axis."""
        if not self.zest.finished():
            return None
        r = self.zest.result()
        if r.valid:
            return math.log10(r.value)
        if r.termination is Termination.CEILING_NOT_SEEN:
            return float(self.zest.grid[-1])
        if r.termination is Termination.FLOOR_ALWAYS_SEEN:
            return float(self.zest.grid[0])
        return self.zest.estimate_log


def seeds_for(settings: PerimetrySettings) -> Tuple[Tuple[float, float], ...]:
    """One seed (primary) point per quadrant: the settings' own when they are on the
    grid, else the grid's standard ones (the Humphrey's (+/-9, +/-9) on the 24-2)."""
    kept, _ = grid_points(settings)
    on_grid = {(float(x), float(y)) for x, y in kept}
    own = tuple((float(x), float(y)) for x, y in settings.seed_points)
    if all(p in on_grid for p in own):
        return own
    if settings.extent in (H24_2, H24_2_CENTRAL, H24_2_15, H24_2_9):
        return tuple((float(x), float(y)) for x, y in H24_2_SEEDS)
    if settings.extent == GRID_5:
        return GRID_5_SEEDS
    return own


def contrast_range_db(settings: PerimetrySettings, calibration: LuminanceCalibration
                      ) -> Dict[str, float]:
    """The measurable range in contrast dB (larger = fainter) at this background.

    strongest: the largest contrast the screen can show around the background without
    clipping (and not above the search maximum). faintest: one 8-bit grey step at the
    background; with dithering, the search floor (``zest.min_contrast``), which must
    be checked with the photometer. middle: halfway, in dB -- the Full Threshold seeds'
    start when ``ft_start_contrast`` is 0.
    """
    mean, _ = background_for(settings, calibration)
    strong = min(settings.zest.max_contrast, calibration.max_achievable_contrast(mean))
    step = minimum_renderable_contrast(calibration, mean)
    faint = settings.zest.min_contrast if settings.dithering else max(step, settings.zest.min_contrast)
    strong = max(strong, faint)
    s_db, f_db = to_db(strong), to_db(faint)
    return dict(strongest_db=round(s_db, 2), faintest_db=round(f_db, 2),
                middle_db=round((s_db + f_db) / 2, 2), grey_step_db=round(to_db(step), 2),
                strongest_contrast=strong, faintest_contrast=faint,
                background_cd_m2=round(mean, 3), calibrated=calibration.calibrated)


def grid_points(settings: PerimetrySettings) -> Tuple[List[Tuple[int, int]],
                                                       List[Tuple[int, int]]]:
    """The test points, and the grid points dropped because they fall in the blind spot.

    Returned as (x, y) in field degrees. The dropped points lie in the physiological
    blind spot (temporal 12-18 deg, 3 below to 1 above), where every eye is blind;
    they are checked by the blind-spot catch trials instead.
    """
    if settings.extent == GRID_5:
        bx, by = settings.temporal_sign * settings.blind_spot_temporal_deg, -settings.blind_spot_below_deg
        pts = sorted(((sx * x, sy * y) for x in GRID_5_X for y in GRID_5_Y
                      for sx in (-1, 1) for sy in (-1, 1)), key=lambda p: (math.hypot(*p), p))
        kept, dropped = [], []
        for x, y in pts:
            in_spot = (abs(x - bx) <= BLIND_SPOT_HALF_W + BLIND_SPOT_MARGIN
                       and abs(y - by) <= BLIND_SPOT_HALF_H + BLIND_SPOT_MARGIN)
            (dropped if in_spot else kept).append((x, y))
        return kept, dropped
    if settings.extent in (H24_2, H24_2_CENTRAL, H24_2_15, H24_2_9):
        central = settings.extent != H24_2
        rows = {H24_2_15: H24_2_15_ROWS, H24_2_9: H24_2_9_ROWS}.get(settings.extent, H24_2_ROWS)
        pts = [(sx * x, sy * y) for y, row in rows.items() for x in row
               for sx in (-1, 1) for sy in (-1, 1) if not (central and y == 21)]
        if not central:
            nasal = -settings.temporal_sign * H24_2_NASAL
            pts += [(nasal, 3), (nasal, -3)]
        pts.sort(key=lambda p: (math.hypot(*p), p))
        kept, dropped = [], []
        for x, y in pts:
            (dropped if x * settings.temporal_sign == 15 and abs(y) == 3 else kept).append((x, y))
        return kept, dropped
    xs = [s * x for x in GRID_X for s in (-1, 1)]
    ys = [s * y for y in GRID_Y for s in (-1, 1)]
    if settings.extent == CENTRAL:
        xs = [x for x in xs if abs(x) <= 13]
    pts = sorted(((x, y) for x in xs for y in ys), key=lambda p: (math.hypot(*p), p))
    kept, dropped = [], []
    for x, y in pts:
        temporal = x * settings.temporal_sign
        (dropped if 12 <= temporal <= 18 and -3 <= y <= 1 else kept).append((x, y))
    return kept, dropped


#: An upright oval in field degrees: (centre x, centre y, half width, half height).
Oval = Tuple[float, float, float, float]


def fit_blind_spot_oval(edges: Sequence[Tuple[float, float]]) -> Optional[Oval]:
    """The upright oval through the blind spot's edge points (least squares).

    Fits A x^2 + C y^2 + D x + E y = 1, which is an upright ellipse when A and C are
    both positive. Needs at least 4 points; returns None when they make no ellipse.
    """
    if len(edges) < 4:
        return None
    pts = np.asarray(edges, dtype=float)
    x, y = pts[:, 0], pts[:, 1]
    # Centred first: the blind spot sits ~15 deg out, and the fit is better conditioned
    # around its own middle.
    mx, my = float(x.mean()), float(y.mean())
    u, v = x - mx, y - my
    design = np.column_stack([u * u, v * v, u, v])
    if np.linalg.matrix_rank(design) < 4:
        return None                                   # e.g. all on one line
    try:
        (a_, c_, d_, e_), *_ = np.linalg.lstsq(design, np.ones_like(u), rcond=None)
    except np.linalg.LinAlgError:
        return None
    if a_ <= 0 or c_ <= 0:
        return None
    cu, cv = -d_ / (2 * a_), -e_ / (2 * c_)
    rhs = 1 + d_ * d_ / (4 * a_) + e_ * e_ / (4 * c_)
    if rhs <= 0:
        return None
    return (round(float(mx + cu), 3), round(float(my + cv), 3),
            round(float(math.sqrt(rhs / a_)), 3), round(float(math.sqrt(rhs / c_)), 3))


def in_oval(x: float, y: float, oval: Oval, margin: float = 0.0) -> bool:
    cx, cy, hw, hh = oval
    return ((x - cx) / (hw + margin)) ** 2 + ((y - cy) / (hh + margin)) ** 2 <= 1.0


def calibration_offsets(cal_points: Sequence[dict], to_deg, width_px: float,
                        height_px: float) -> List[dict]:
    """Tobii's calibration result per point in degrees: where the target was, and how far
    each eye's mean gaze there landed from it (None: the tracker used no data of that eye
    there). ``cal_points`` as FixationMonitor.cal_compute gives them (display-area
    fractions, top-left 0,0); ``to_deg`` turns screen pixels into degrees."""
    rows = []
    for p in cal_points:
        tx, ty = to_deg(p["x"] * width_px, p["y"] * height_px)
        row = dict(x_deg=round(tx, 2), y_deg=round(ty, 2))
        for side in ("left", "right"):
            e = p.get(side)
            if e:
                gx, gy = to_deg(e[0] * width_px, e[1] * height_px)
                row[f"{side}_xy_deg"] = [round(gx, 2), round(gy, 2)]
                row[f"{side}_offset_deg"] = round(math.hypot(gx - tx, gy - ty), 2)
                row[f"{side}_samples_used"] = f"{e[2]}/{e[3]}"
            else:
                row[f"{side}_xy_deg"] = row[f"{side}_offset_deg"] = None
        rows.append(row)
    return rows


def split_by_oval(positions: Sequence[Tuple[float, float]], oval: Oval,
                  margin: float = BLIND_SPOT_MARGIN
                  ) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """(kept, dropped): a grid point is left out when its patch centre is inside this
    person's blind-spot oval widened by ``margin`` (the same margin as the average box)."""
    kept, dropped = [], []
    for x, y in sorted(positions, key=lambda p: (math.hypot(*p), p)):
        (dropped if in_oval(x, y, oval, margin) else kept).append((x, y))
    return kept, dropped


def binomial_p_at_least(k: int, n: int, p: float = 0.5) -> float:
    """One-sided: the chance of k or more right out of n by guessing alone."""
    if n <= 0:
        return float("nan")
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def probe_summary(rows: Sequence[dict]) -> List[dict]:
    """The probe block per place and contrast: how often the right flash was picked
    (chance 50 %), with and without the person saying they saw something. Trials thrown
    away for an eye movement are left out."""
    groups: Dict[Tuple[str, float], List[dict]] = {}
    for r in rows:
        if r.get("gaze_ok", 1):
            groups.setdefault((r["location"], float(r["db_below_max"])), []).append(r)
    out = []
    for (location, db), rs in sorted(groups.items(), key=lambda kv: (kv[0][0] != "blind_spot",
                                                                    kv[0][1])):
        n, k = len(rs), sum(int(r["correct"]) for r in rs)
        unaware = [r for r in rs if not int(r["aware"])]
        nu, ku = len(unaware), sum(int(r["correct"]) for r in unaware)
        out.append(dict(
            location=location, db_below_max=db, contrast=rs[0]["contrast"], trials=n,
            correct=k, pct_correct=round(100.0 * k / n, 1),
            p_above_chance=round(binomial_p_at_least(k, n), 4),
            said_seen=n - nu, unaware_trials=nu, unaware_correct=ku,
            unaware_pct_correct=round(100.0 * ku / nu, 1) if nu else "",
            unaware_p_above_chance=round(binomial_p_at_least(ku, nu), 4) if nu else ""))
    return out



def flat_field_info(backend) -> dict:
    """The flat-field correction the backend draws with, or 'none'."""
    info = getattr(backend, "flat_field_info", None)
    return dict(info) if isinstance(info, dict) else dict(NO_FLAT_FIELD)


@dataclass
class PerimetryOutcome:
    settings: PerimetrySettings
    points: List[PerimetryPoint]
    dropped_points: List[Tuple[int, int]]
    trial_rows: List[dict]
    counts: Dict[str, int]
    screen: PhysicalScreen
    measured_refresh_hz: float
    calibration_source: str
    calibrated: bool
    prior_table_source: str
    aborted: bool
    started: str
    duration_s: float
    point_px: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    patch_radius_px: float = 0.0
    background_cd_m2: float = float("nan")
    post_processing: Dict[str, float] = field(default_factory=dict)
    fixation_monitor: str = ""
    gaze_check: Dict[str, object] = field(default_factory=dict)
    gaze_samples: List[Tuple[float, Optional[float], Optional[float]]] = field(default_factory=list)
    #: Where the blind-spot catch trials went (found by the search, or the average).
    blind_spot_xy: Optional[Tuple[float, float]] = None
    blind_spot_search: Dict[str, object] = field(default_factory=dict)
    #: The measurable contrast range at this background and the seeds' start (dB).
    contrast_range: Dict[str, object] = field(default_factory=dict)
    #: This person's mapped blind spot (status, centre, size, edges): what is saved for
    #: their later sessions. Empty when the map was off.
    blind_spot_map: Dict[str, object] = field(default_factory=dict)
    #: The probe block's trials and its summary per place and contrast.
    probe_rows: List[dict] = field(default_factory=list)
    probe_status: str = ""
    #: The flat-field (screen evenness) correction used: map, strength, dither seed,
    #: luminance scale; {"name": "none"} when off.
    flat_field: Dict[str, object] = field(default_factory=dict)
    #: The visibility check before the map (1 Dec), and whether the practice repeated.
    visibility: Dict[str, object] = field(default_factory=dict)
    practice: Dict[str, object] = field(default_factory=dict)

    @property
    def early_press_rate(self) -> float:
        """Presses too soon after onset to be a response to the patch, per patch shown."""
        n = self.counts.get("presentations", 0)
        return self.counts.get("early_presses", 0) / n if n else float("nan")

    @property
    def false_alarm_rate(self) -> float:
        n = self.counts["blank"]
        return self.counts["false_alarms"] / n if n else float("nan")

    @property
    def miss_rate(self) -> float:
        n = self.counts["high"]
        return self.counts["misses"] / n if n else float("nan")

    @property
    def fixation_loss_rate(self) -> float:
        """Blind-spot patches seen, or with gaze, patches thrown away for an eye movement."""
        if self.settings.watches_gaze:
            n = self.counts.get("gaze_checked", 0)
            return self.counts.get("fixation_breaks", 0) / n if n else float("nan")
        n = self.counts["blind_spot"]
        return self.counts["blind_spot_seen"] / n if n else float("nan")

    @property
    def fixation_failures(self) -> int:
        return self.counts.get("fixation_breaks" if self.settings.watches_gaze
                               else "blind_spot_seen", 0)

    @property
    def checks(self) -> Dict[str, bool]:
        """Each reliability check, True when passed. A check with no trials fails."""
        s = self.settings

        def under(rate: float, limit: float, bad: int) -> bool:
            return not math.isnan(rate) and (rate <= limit or bad < s.min_failures)

        c = self.counts
        return {
            "false_alarms": under(self.false_alarm_rate, s.max_false_alarm_rate,
                                  c["false_alarms"]),
            "misses": under(self.miss_rate, s.max_miss_rate, c["misses"]),
            # Fixation monitoring switched off: not checked, so not failed. session.json
            # records that it was off.
            "fixation": (s.fixation_monitoring == FIX_NONE
                         or under(self.fixation_loss_rate, s.max_fixation_loss_rate,
                                  self.fixation_failures)),
            "completed": not self.aborted,
        }

    @property
    def valid(self) -> bool:
        return all(self.checks.values())


def blind_spot_position(settings: PerimetrySettings) -> Tuple[float, float]:
    """The average blind spot (where the search starts), in field degrees (x right,
    y up)."""
    return (settings.temporal_sign * settings.blind_spot_temporal_deg,
            -settings.blind_spot_below_deg)


def blind_spot_candidates(settings: PerimetrySettings) -> List[Tuple[float, float]]:
    """The positions the blind-spot search tries, nearest the average first.

    A grid ``blind_spot_search_step_deg`` apart, up to two steps each way from the
    average (a 5 x 5 square without its corners), kept where blind spots lie: 11-20 deg
    temporal, at most 1 deg above the + (the blind spot is centred slightly below it).
    With the defaults: 18 positions, 12.5 to 18.5 deg temporal and 0 to 4.5 deg below.
    """
    x0, y0 = blind_spot_position(settings)
    step, sign = settings.blind_spot_search_step_deg, settings.temporal_sign
    found = []
    for i in range(-2, 3):
        for j in range(-2, 3):
            if abs(i) == abs(j) == 2:          # a 5 x 5 square without its corners
                continue
            x, y = x0 + sign * i * step, y0 + j * step
            if 11.0 <= sign * x <= 20.0 and y <= 1.0:
                found.append((round(x, 3), round(y, 3)))
    return sorted(found, key=lambda p: (round(math.hypot(p[0] - x0, p[1] - y0), 6),
                                        abs(p[1] - y0), p))


def background_for(settings: PerimetrySettings, calibration: LuminanceCalibration
                   ) -> Tuple[float, float]:
    """(mean luminance, brightness 0-1) of the background, on a real 8-bit grey level."""
    target = settings.background_cd_m2 if settings.background_cd_m2 > 0 else \
        settings.mean_luminance
    return snap_background(calibration, target)


def default_calibration(settings: PerimetrySettings) -> LuminanceCalibration:
    """Without a photometer scale: an assumed display when the background is asked for
    in cd/m^2, else the old linear 0-100 scale."""
    if settings.background_cd_m2 > 0:
        return LuminanceCalibration.assumed_display(settings.assumed_max_cd_m2,
                                                    settings.assumed_gamma)
    return LuminanceCalibration.uncalibrated()


def zest_settings_for(settings: PerimetrySettings, seed: bool) -> ZestSettings:
    """Seeds keep the strict search (SITA's primary points); the rest run SITA Fast."""
    if settings.strategy != SITA_FAST or seed:
        return settings.zest
    return dataclasses.replace(settings.zest, fast_stop=True)


def fit_height_mm(settings: PerimetrySettings, width_px: int, height_px: int) -> float:
    """The screen height used to check that the grid fits: the measured / reported height
    when it is the smaller (the safe side), else width x the pixels' aspect ratio."""
    from_pixels = settings.screen_width_mm * height_px / width_px
    if settings.screen_height_mm > 0:
        return min(from_pixels, settings.screen_height_mm)
    return from_pixels


def field_half_degrees(settings: PerimetrySettings, width_px: int, height_px: int
                       ) -> Tuple[float, float]:
    """Half the field the screen covers, horizontally and vertically, in degrees."""
    height_mm = fit_height_mm(settings, width_px, height_px)
    d = settings.viewing_distance_mm
    return (math.degrees(math.atan(settings.screen_width_mm / 2.0 / d)),
            math.degrees(math.atan(height_mm / 2.0 / d)))


def fit_problem(settings: PerimetrySettings, width_px: int, height_px: int) -> Optional[str]:
    """Why the grid does not fit on this screen, or None when it does.

    Uses the same tangent placement as the test, so a grid that passes here is drawn
    wholly on screen. Only the physical width, distance and aspect ratio matter.
    """
    if width_px <= 0 or height_px <= 0 or settings.screen_width_mm <= 0 \
            or settings.viewing_distance_mm <= 0:
        return "the screen width, viewing distance and resolution must all be set"
    d = settings.viewing_distance_mm
    half_w_mm = settings.screen_width_mm / 2.0
    half_h_mm = fit_height_mm(settings, width_px, height_px) / 2.0
    radius_mm = d * math.radians(settings.diameter_degrees / 2.0)   # central scale
    kept, _ = grid_points(settings)
    hx, hy = field_half_degrees(settings, width_px, height_px)
    extra = [blind_spot_position(settings)]
    if settings.blind_spot_search and settings.fixation_monitoring == FIX_BLIND_SPOT:
        extra = blind_spot_candidates(settings)
    for x, y in kept + extra:
        mx = abs(d * math.tan(math.radians(x)))
        my = abs(d * math.tan(math.radians(y)))
        if mx + radius_mm > half_w_mm or my + radius_mm > half_h_mm:
            return (f"the point ({x:+g}, {y:+g}) deg does not fit on this screen "
                    f"({settings.screen_width_mm:.0f} mm wide at {d:.0f} mm covers "
                    f"+/-{hx:.1f} x +/-{hy:.1f} deg). Check the screen width and viewing "
                    "distance, sit closer, or use the central grid.")
    return None


def settings_to_dict(settings: PerimetrySettings) -> dict:
    """Plain JSON-ready settings, for presets, settings files and the test process."""
    return dataclasses.asdict(settings)


def settings_from_dict(values: dict) -> PerimetrySettings:
    """The inverse of :func:`settings_to_dict`. Unknown keys are ignored and missing
    ones keep their defaults, so settings files from older versions still load."""
    # dB values saved before 8 Dec 2026 (20 x log10, no db_scale) are halved here.
    values = upgrade_db_settings(values)
    known = {f.name for f in dataclasses.fields(PerimetrySettings)}
    kwargs = {k: v for k, v in values.items() if k in known}
    if "blind_spot_map_directions" not in values:
        # Saved before 26 Nov (the app keeps the last settings in full): the map's old
        # start and largest step were defaults, never chosen in the app. Use the faster
        # map's defaults instead of quietly keeping the slow one.
        kwargs.pop("blind_spot_map_start_deg", None)
        kwargs.pop("blind_spot_map_max_deg", None)
    if isinstance(kwargs.get("zest"), dict):
        zest_known = {f.name for f in dataclasses.fields(ZestSettings)}
        kwargs["zest"] = ZestSettings(**{k: v for k, v in kwargs["zest"].items()
                                         if k in zest_known})
    if "iti_ms" in kwargs:
        kwargs["iti_ms"] = tuple(kwargs["iti_ms"])
    if "seed_points" in kwargs:
        kwargs["seed_points"] = tuple(tuple(p) for p in kwargs["seed_points"])
    if "blind_spot_probe_db_below_max" in kwargs:
        kwargs["blind_spot_probe_db_below_max"] = tuple(
            float(v) for v in kwargs["blind_spot_probe_db_below_max"])
    return PerimetrySettings(**kwargs)


# ------------------------------------------------------------------------------
# The session
# ------------------------------------------------------------------------------

def run_perimetry(settings: PerimetrySettings, backend: StimulusBackend,
                  calibration: Optional[LuminanceCalibration] = None,
                  prior_table: Optional[PriorTable] = None,
                  rng: Optional[random.Random] = None,
                  show_instructions: bool = True,
                  on_trial: Optional[Callable[[dict], None]] = None,
                  fixation_monitor: Optional[FixationMonitor] = None,
                  saved_blind_spot: Optional[dict] = None) -> PerimetryOutcome:
    """Run one eye on an already-open backend and return what it produced.

    ``fixation_monitor`` overrides the one ``settings.fixation_monitoring`` names (tests
    pass a scripted one). ``saved_blind_spot``: this person's blind-spot map from an
    earlier session (``outcome.blind_spot_map``), checked and reused when it holds."""
    settings.validate()
    seen_key, abort_key, pause_key = settings.answer_key, settings.cancel_key, settings.pause_key
    calibration = calibration or default_calibration(settings)
    if hasattr(backend, "fixation_colour"):
        backend.fixation_colour = settings.fixation_colour
    rng = rng or random.Random()
    use_table = prior_table if (prior_table is not None and not settings.pilot_mode) else None
    no_table_note = ""
    if use_table is not None and abs(table_cpd(use_table) - settings.spatial_frequency_cpd) > 1e-9:
        # A normal table belongs to one stimulus: never use a 4 c/deg table for another.
        no_table_note = (f"no normal table for {settings.spatial_frequency_cpd:g} c/deg (the "
                         f"table is for {table_cpd(use_table):g} c/deg)")
        print(no_table_note, flush=True)
        use_table = None

    # -- geometry: tangent placement, central scale for the patch -----------------
    width_px, height_px = backend.size_px
    if width_px <= 0 or height_px <= 0:
        raise SessionError("the display reported no size; was it opened?")
    screen = PhysicalScreen(width_px, height_px, settings.screen_width_mm,
                            settings.screen_width_mm * height_px / width_px,
                            settings.viewing_distance_mm)
    ppd_x, ppd_y = screen.local_px_per_degree_x(0.0), screen.local_px_per_degree_y(0.0)
    centre = (width_px / 2.0, height_px / 2.0)
    d = settings.viewing_distance_mm

    def to_px(x_deg: float, y_deg: float) -> Tuple[float, float]:
        return (centre[0] + d * math.tan(math.radians(x_deg)) * screen.px_per_mm_x,
                centre[1] - d * math.tan(math.radians(y_deg)) * screen.px_per_mm_y)

    radius_px = settings.diameter_degrees / 2.0 * max(ppd_x, ppd_y)
    kept, dropped = grid_points(settings)
    blind_spot_xy = blind_spot_position(settings)
    problem = fit_problem(settings, width_px, height_px)
    if problem:
        raise SessionError(problem)

    # -- timing ----------------------------------------------------------------------
    refresh = backend.refresh_hz
    if not refresh or math.isnan(refresh):
        raise SessionError("the display's refresh rate could not be measured")
    stim_frames = max(1, round(settings.stimulus_ms / 1000.0 * refresh))
    display_ms = stim_frames * 1000.0 / refresh

    # -- stimulus ------------------------------------------------------------------------
    sigma = settings.diameter_degrees / 6.0
    mean_luminance, background = background_for(settings, calibration)
    base = GaborParameters(settings.diameter_degrees, settings.spatial_frequency_cpd,
                           settings.orientation_degrees, 0.0, sigma, mean_luminance, 1.0)
    # Dithered patches are shown correctly on average below one grey step; the floor is
    # then the search range, not the 8-bit step.
    floor = (0.0 if settings.dithering
             else minimum_renderable_contrast(calibration, mean_luminance))
    blank = np.full(render_brightness(base, calibration, ppd_x, ppd_y).shape, background)
    fixation = (centre, max(12.0, 0.5 * ppd_x))
    # Full Threshold: never ask for more contrast than the screen can show at this
    # background (a clipped patch would be logged at a contrast it never had); the seeds
    # start at the middle of the range unless a start is given.
    db_range = contrast_range_db(settings, calibration)
    ft_settings = dataclasses.replace(settings.full_threshold_settings(),
                                      max_contrast=db_range["strongest_contrast"])
    ft_start = (settings.ft_start_contrast if settings.ft_start_contrast
                else from_db(db_range["middle_db"]))
    ft_start = min(ft_settings.max_contrast, max(ft_settings.min_contrast, ft_start))
    db_range["ft_start_db"] = round(to_db(ft_start), 2)
    db_range["ft_start_rule"] = ("given" if settings.ft_start_contrast
                                 else "middle of the measurable range")
    noise = np.random.default_rng(rng.randrange(2 ** 32))

    def texture(x: float, y: float, contrast: float, stim: Optional[GaborParameters] = None
                ) -> Texture:
        image = render_brightness((stim or base).with_contrast(contrast), calibration,
                                  ppd_x, ppd_y)
        if settings.dithering:
            image = dither_8bit(image, noise)
        return Texture(image, to_px(x, y))

    # The search, map, centre check, side checks and probe: the test patch's size but
    # 2 c/deg stripes (blind_spot_patch_cpd, 10 Dec), at the map's contrast. Logged with the saved map, so a map made
    # with another patch is never reused.
    map_contrast = min(settings.blind_spot_map_contrast, float(db_range["strongest_contrast"]))
    map_base = dataclasses.replace(base, spatial_frequency_cpd=settings.blind_spot_patch_cpd)
    map_stimulus = dict(map_cpd=settings.blind_spot_patch_cpd,
                        map_diameter_deg=settings.diameter_degrees,
                        contrast=round(map_contrast, 4))

    def map_texture(x: float, y: float, contrast: Optional[float] = None) -> Texture:
        return texture(x, y, map_contrast if contrast is None else contrast, map_base)

    # -- fixation monitor ---------------------------------------------------------------
    def to_deg(px: float, py: float) -> Tuple[float, float]:
        return (math.degrees(math.atan((px - centre[0]) / screen.px_per_mm_x / d)),
                math.degrees(math.atan((centre[1] - py) / screen.px_per_mm_y / d)))

    monitor = fixation_monitor or monitor_for(settings.fixation_monitoring, settings.eye)
    watching = settings.watches_gaze
    p_blank, p_high, p_blind_spot = settings.catch_rates()
    gaze_check: Dict[str, object] = {}

    # -- state -------------------------------------------------------------------------
    seed_set = {(float(x), float(y)) for x, y in seeds_for(settings)}

    def make_points(positions) -> List[PerimetryPoint]:
        made = []
        for i, (x, y) in enumerate(positions):
            is_seed = (float(x), float(y)) in seed_set
            if settings.strategy == FULL_THRESHOLD:
                finder = FullThresholdLocation(ft_settings, ft_start, renderable_floor=floor)
            else:
                finder = ZestLocationThreshold(zest_settings_for(settings, is_seed),
                                               renderable_floor=floor)
            made.append(PerimetryPoint(i, float(x), float(y), finder, seed=is_seed))
        return made

    points = make_points(kept)
    seeds = [p for p in points if p.seed]
    all_positions = list(kept) + list(dropped)      # before any blind spot is left out
    counts = dict(trials=0, blank=0, false_alarms=0, high=0, misses=0, blind_spot=0,
                  blind_spot_seen=0, dropped_frames=0, presentations=0, early_presses=0,
                  retests=0, gaze_checked=0, fixation_breaks=0)
    gaze_info: Dict[str, object] = {}      # about the last patch, for its trials.csv row
    last_timing: Dict[str, object] = {}    # the last patch's frame timing, for the same row
    reaction_times: List[float] = []
    rows: List[dict] = []
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    t0 = time.perf_counter()
    aborted = False

    def wait_key(keys, ms, clear_events=True, on_frame=None):
        """wait_for_key, with ``on_frame`` called every refresh where the screen can."""
        watching_wait = getattr(backend, "wait_for_key_watching", None)
        if on_frame is not None and watching_wait is not None:
            return watching_wait(keys, ms, fixation=fixation, clear_events=clear_events,
                                 on_frame=on_frame)
        return backend.wait_for_key(keys, ms, fixation=fixation, clear_events=clear_events)

    # Settle time (ms) the next patch must wait, with the eye on the +, before it comes:
    # set after key screens (resume_delay_ms) and after the eye was off the + (look_away_settle_ms).
    pending_settle = [0.0]

    def need_settle(ms: float) -> None:
        pending_settle[0] = max(pending_settle[0], float(ms))

    def wait(ms: float, on_frame=None) -> None:
        key, _ = wait_key([abort_key, pause_key], ms, on_frame=on_frame)
        if key == abort_key:
            raise Aborted
        if key == pause_key:
            key = backend.show_screen(
                f"PAUSED.\n\nPress {seen_key.upper()} to continue   ({abort_key.upper()} stops).",
                keys=[seen_key, abort_key])
            if key == abort_key:
                raise Aborted
            need_settle(settings.resume_delay_ms)

    def response_window() -> float:
        """SITA's timing: after a few answers the window follows this participant's
        reaction times (mean + 2.5 SD), never above the set window."""
        if not settings.adaptive_window or len(reaction_times) < 6:
            return settings.response_window_ms
        recent = reaction_times[-30:]
        limit = float(np.mean(recent) + 2.5 * np.std(recent)) - display_ms
        return float(np.clip(limit, settings.min_response_window_ms,
                             settings.response_window_ms))

    POLL_MS = 16.0
    BOX_EDGE = 0.15                 # our choice: the eyes kept off the outer 15 % of the box

    def fixation_colour(colour: str) -> None:
        """The + in red while the eye is off it (feedback on); back to normal on it."""
        if settings.fixation_feedback and hasattr(backend, "fixation_colour"):
            backend.fixation_colour = colour

    def wait_for_fixation() -> None:
        """Hold the patch back until the eye has been on the + for ``fixation_hold_ms``.
        Time is counted in the waits asked for, so a test without a screen runs at
        full speed; on a real screen each wait is at least that long."""
        held = waited = 0.0
        # Lab PC, 15 Nov: a time buffer. The tracker drops single samples very
        # often at 50 cm (19 % missing, >1000 gaps under 0.1 s in a minute), and each one
        # turned the + red and restarted the hold. Now a gap of up to DROPOUT_MS keeps the
        # last valid state; only gaze seen outside the tolerance, or lost for longer, is "off".
        # A trial that starts inside a gap is "not known yet", not "off": no red + until
        # the gap is longer than DROPOUT_MS (but no hold time is counted either).
        # A gap longer than that (a blink, or the eye out of the tracker's view) is not
        # "looking away" either: the + stays as it is, the hold starts again, and when the
        # eye is back the patch waits post_blink_delay_ms more.
        DROPOUT_MS = settings.fixation_dropout_ms
        last_on, missing, off_for = None, 0.0, 0.0
        settle, pending_settle[0] = pending_settle[0], 0.0
        came_back = False
        while True:
            if pending_settle[0] > 0:                 # e.g. P pressed during a poll below
                settle, pending_settle[0] = max(settle, pending_settle[0]), 0.0
            trouble = monitor.problem()
            if trouble:
                # Lab report B6: pause rather than test on without a working tracker.
                counts["tracker_pauses"] = counts.get("tracker_pauses", 0) + 1
                key = backend.show_screen(
                    f"PAUSED: {trouble}.\n\nCheck the eye tracker (and the bridge window), "
                    f"then press {seen_key.upper()} to go on   ({abort_key.upper()} stops).",
                    keys=[seen_key, abort_key])
                if key == abort_key:
                    raise Aborted
                held = waited = 0.0
                settle = max(settle, settings.resume_delay_ms)
                continue
            g = monitor.current()
            if g is not None:
                if missing > DROPOUT_MS:              # back from a blink
                    settle = max(settle, settings.post_blink_delay_ms)
                    counts["blinks_between"] = counts.get("blinks_between", 0) + 1
                missing = 0.0
                if math.hypot(*g) <= settings.fixation_tolerance_deg:
                    if last_on is False and not came_back:   # back from looking away
                        came_back = True             # once per patch: flicks cannot stall it
                        settle = max(settle, settings.look_away_settle_ms)
                    last_on, off_for = True, 0.0
                else:
                    off_for += POLL_MS
                    if off_for > settings.fixation_off_grace_ms:
                        last_on = False
                on = bool(last_on)
            else:
                missing += POLL_MS
                if missing > DROPOUT_MS:
                    last_on, off_for = None, 0.0      # not known: a blink, not looking away
                on = bool(last_on) and missing <= DROPOUT_MS
            unknown = last_on is None and off_for <= settings.fixation_off_grace_ms
            fixation_colour(settings.fixation_colour if on or unknown
                            else settings.fixation_off_colour)
            if on and settle > 0:
                settle -= POLL_MS                     # the eye is back: let it settle
                on = False
            if on:
                held += POLL_MS
                if held >= settings.fixation_hold_ms:
                    return
            else:
                held = 0.0
            waited += POLL_MS
            if settings.fixation_messages and waited >= settings.fixation_wait_ms:
                key = backend.show_screen(
                    f"Please look at the  +  in the middle.\n\nPress {seen_key.upper()} "
                    f"to go on   ({abort_key.upper()} stops).", keys=[seen_key, abort_key])
                if key == abort_key:
                    raise Aborted
                counts["fixation_reminders"] = counts.get("fixation_reminders", 0) + 1
                waited = held = 0.0
                settle = max(settle, settings.resume_delay_ms)
            wait(POLL_MS)

    def frames(ms: float) -> int:
        return max(1, int(round(ms / 1000.0 * refresh)))

    def abc_target() -> np.ndarray:
        """The calibration / validation target of Thaler et al. (2013, Vision Res 76:31):
        a bull's-eye with a cross ('ABC'), which gave the steadiest fixation; Titta's
        default. Outer disc 0.6 deg, cross and inner dot 0.2 deg, on the background."""
        r_out = max(4.0, 0.3 * ppd_x)
        half_bar = max(1.0, 0.1 * ppd_x)
        r_in = max(1.5, 0.1 * ppd_x)
        r = int(math.ceil(r_out)) + 1
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
        dist = np.hypot(xx, yy)
        img = np.full(dist.shape, background, dtype=float)
        img[dist <= r_out] = 1.0
        img[(np.abs(xx) <= half_bar) | (np.abs(yy) <= half_bar)] = background
        img[dist > r_out] = background
        img[dist <= r_in] = 1.0
        return img

    TARGET = None
    tobii_style = settings.tracker_target_style == "tobii"
    # Tobii's target: big when it arrives, shrinks to the small size, then breathes.
    T_BIG, T_SMALL, T_BREATHE = 0.9, 0.3, 0.12            # radius, deg (breathing +- amplitude)
    T_STEP_MS, T_GLIDE_MS, T_SHRINK_MS, T_PERIOD_MS = 25.0, 450.0, 700.0, 1200.0
    tobii_cache: Dict[int, np.ndarray] = {}

    def tobii_target(radius_deg: float) -> np.ndarray:
        """A white disc with a black centre dot (0.1 deg), on the background."""
        r_out = max(3.0, radius_deg * ppd_x)
        key = int(round(r_out * 2))
        if key not in tobii_cache:
            r_out = key / 2.0
            r = int(math.ceil(r_out)) + 2
            yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
            dist = np.hypot(xx, yy)
            img = np.full(dist.shape, background, dtype=float)
            edge = np.clip(r_out + 0.5 - dist, 0.0, 1.0)    # a smooth (anti-aliased) edge
            img = background + (1.0 - background) * edge
            dot = np.clip(max(1.5, 0.1 * ppd_x) + 0.5 - dist, 0.0, 1.0)
            img = img * (1.0 - dot)
            tobii_cache[key] = img
        return tobii_cache[key]

    def show_target(centre: Tuple[float, float], ms: float, radius_deg: float = T_SMALL) -> None:
        nonlocal TARGET
        if tobii_style:
            img = tobii_target(radius_deg)
        else:
            if TARGET is None:
                TARGET = abc_target()
            img = TARGET
        backend.present_train([Texture(img, centre)], 0, frames(ms), fixation=None)

    target_at: List[Optional[Tuple[float, float]]] = [None]

    def bring_target(centre: Tuple[float, float]) -> None:
        """Move the target to ``centre`` and let the eye settle there (0.7 s). Tobii
        style: it glides there from where it was, big, then shrinks; the first one of a
        round appears at the centre after a blank pause."""
        if not tobii_style:
            show_target(centre, 700.0)
            target_at[0] = centre
            return
        start = target_at[0]
        if start is not None and start != centre:
            n = max(1, int(T_GLIDE_MS / T_STEP_MS))
            for i in range(1, n + 1):
                f = i / n
                f = f * f * (3 - 2 * f)                       # ease in and out
                show_target((start[0] + (centre[0] - start[0]) * f,
                             start[1] + (centre[1] - start[1]) * f), T_STEP_MS, T_BIG)
        n = max(1, int(T_SHRINK_MS / T_STEP_MS))
        for i in range(n + 1):
            f = i / n
            f = f * f * (3 - 2 * f)
            show_target(centre, T_STEP_MS, T_BIG + (T_SMALL - T_BIG) * f)
        target_at[0] = centre

    def breathe(centre: Tuple[float, float], t0: float) -> None:
        """One step of the target while data are collected (Tobii: slowly pulsing)."""
        if not tobii_style:
            show_target(centre, 50.0)
            return
        phase = (time.perf_counter() - t0) * 1000.0 / T_PERIOD_MS * 2 * math.pi
        show_target(centre, T_STEP_MS, T_SMALL + T_BREATHE * 0.5 * (1 - math.cos(phase)))

    def start_round() -> None:
        """A blank pause after the instruction screen; the next target starts fresh."""
        target_at[0] = None
        if settings.tracker_start_pause_ms > 0:
            backend.present_train([Texture(np.full((3, 3), background), (0.0, 0.0))], 0,
                                  frames(settings.tracker_start_pause_ms), fixation=None)

    def centre_first(points) -> list:
        """The centre first (lab, 10 Dec), the others in random order (as Titta)."""
        pts = [p for p in points if p != (0.5, 0.5)]
        rng.shuffle(pts)
        return ([(0.5, 0.5)] if (0.5, 0.5) in points else []) + pts

    def hold_target_while(centre: Tuple[float, float], job) -> object:
        """Keep the target on screen while ``job`` runs (the tracker collects data)."""
        out = {}

        def run():
            try:
                out["value"] = job()
            except BaseException as e:                 # noqa: BLE001 -- raised below
                out["error"] = e
        th = threading.Thread(target=run, daemon=True)
        th.start()
        t0 = time.perf_counter()
        while th.is_alive():
            breathe(centre, t0)
        if "error" in out:
            raise out["error"]
        return out.get("value")

    def calibrate_tracker() -> dict:
        """Tobii's standard 5-point calibration (Tobii Pro SDK example): the centre and 4
        points 10% in from the corners, in random order (as Titta); at each, the target is
        shown and, after 0.7 s ('wait a little for user to focus'), the data collected.
        Since 10 Dec: a blank pause first and the centre first (centre_first)."""
        w, h = width_px, height_px
        pts = centre_first(TRACKER_CAL_POINTS)
        if settings.tracker_monocular_calibration:
            monitor.cal_enter(settings.eye)        # the tested eye only (lab report B4)
        else:
            monitor.cal_enter()
        accepted = []
        start_round()
        try:
            for fx, fy in pts:
                centre = (fx * w, fy * h)
                monitor.target_shown(*to_deg(*centre))
                bring_target(centre)
                accepted.append(bool(hold_target_while(centre,
                                                       lambda: monitor.cal_point(fx, fy))))
            result = monitor.cal_compute()
        finally:
            monitor.cal_leave()
            monitor.target_shown(0.0, 0.0)
        result["points"] = result.get("points", 0)
        result["points_accepted"] = accepted
        result["order"] = pts
        return result

    def validate_tracker() -> dict:
        """Titta's validation: points between the calibration points (a diamond, plus the
        centre: the + matters most here), random order; 0.7 s to settle, then 500 ms of
        gaze. Accuracy = mean offset (deg); precision = RMS sample-to-sample (deg);
        data loss = share of samples without gaze."""
        w, h = width_px, height_px
        pts = centre_first(TRACKER_VAL_POINTS)
        results = {}
        start_round()
        for fx, fy in pts:
            centre = (fx * w, fy * h)
            xd, yd = to_deg(*centre)
            monitor.target_shown(xd, yd)
            bring_target(centre)
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 0.5:
                breathe(centre, t0)
                monitor.current()
            got = monitor.between(t0, time.perf_counter())
            valid = [g for g in got if g is not None]
            offs = [math.hypot(g[0] - xd, g[1] - yd) for g in valid]
            s2s = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(valid, valid[1:])]
            results[(fx, fy)] = dict(
                x_deg=round(xd, 2), y_deg=round(yd, 2),
                accuracy_deg=round(float(np.mean(offs)), 2) if offs else None,
                precision_rms_deg=(round(float(math.sqrt(np.mean(np.square(s2s)))), 3)
                                   if s2s else None),
                data_loss_pct=round(100.0 * (1 - len(valid) / len(got)), 1) if got else 100.0)
        monitor.target_shown(0.0, 0.0)
        points = [results[p] for p in TRACKER_VAL_POINTS]          # fixed order to report
        centre = points[0]
        accs = [p["accuracy_deg"] for p in points if p["accuracy_deg"] is not None]
        mean_acc = float(np.mean(accs)) if accs else float("nan")
        loss = float(np.mean([p["data_loss_pct"] for p in points]))
        passed = (len(accs) == len(points) and centre["accuracy_deg"] is not None
                  and centre["accuracy_deg"] <= settings.tracker_max_centre_error_deg
                  and mean_acc <= settings.tracker_max_mean_error_deg
                  and loss <= settings.tracker_max_data_loss_pct)
        precs = [p["precision_rms_deg"] for p in points if p["precision_rms_deg"] is not None]
        return dict(points=points, centre_accuracy_deg=centre["accuracy_deg"],
                    mean_accuracy_deg=round(mean_acc, 2),
                    precision_rms_deg=round(float(np.mean(precs)), 3) if precs else None,
                    data_loss_pct=round(loss, 1), passed=passed,
                    # kept under the earlier names too
                    centre_error_deg=centre["accuracy_deg"], mean_error_deg=round(mean_acc, 2))

    def validation_marks(val: dict) -> List[Mark]:
        marks = []
        for p in val["points"]:
            # Lab, 11 Dec: the centre has its own, stricter limit (1.0°); it was coloured
            # by the 1.5° limit, so a green centre could still fail the check.
            centre_pt = abs(p["x_deg"]) < 1e-6 and abs(p["y_deg"]) < 1e-6
            lim = (settings.tracker_max_centre_error_deg if centre_pt
                   else settings.tracker_max_mean_error_deg)
            ok = p["accuracy_deg"] is not None and p["accuracy_deg"] <= lim
            label = "no data" if p["accuracy_deg"] is None else f"{p['accuracy_deg']:.2f}°"
            marks.append(Mark(to_px(p["x_deg"], p["y_deg"]), max(10.0, 0.4 * ppd_x), label,
                              "lightgreen" if ok else "orange"))
        return marks

    def show_calibration_result(cal: dict) -> str:
        """Tobii's calibration plot (as Eye Tracker Manager shows it): at each of the 5
        targets, where each eye's gaze landed (green = right eye, red = left eye, Tobii's
        colours), with the offset in degrees. Measured on the calibration targets
        themselves, so it looks better than the real accuracy: the accuracy check after it
        gives that. Saved in session.json under gaze_check.calibration.per_point."""
        rows = calibration_offsets(cal["cal_points"], to_deg, width_px, height_px)
        one_eye = "only" in str(cal.get("mode", ""))
        own = "right" if settings.eye == "R" else "left"
        expected = [own] if one_eye else ["left", "right"]
        limit = settings.tracker_max_mean_error_deg
        means = {}
        for side in ("left", "right"):
            offs = [r[f"{side}_offset_deg"] for r in rows if r[f"{side}_offset_deg"] is not None]
            if offs:
                means[side] = round(float(np.mean(offs)), 2)
        cal["per_point"] = rows
        cal["mean_offset_deg"] = means
        gaze_check["calibration"] = dict(gaze_check.get("calibration", {}), per_point=rows,
                                         mean_offset_deg=means)
        dot = max(4.0, 0.15 * ppd_x)
        marks, flagged = [], 0
        for r in rows:
            bad = any(r[f"{s}_offset_deg"] is None or r[f"{s}_offset_deg"] > limit
                      for s in expected)
            flagged += int(bad)
            label = "   ".join(
                f"{s[0].upper()} " + ("no data" if r[f"{s}_offset_deg"] is None
                                      else f"{r[f'{s}_offset_deg']:.2f}°")
                for s in ("right", "left") if s in expected)
            marks.append(Mark(to_px(r["x_deg"], r["y_deg"]), max(10.0, 0.4 * ppd_x), label,
                              "orange" if bad else "lightgreen"))
            # Lab, 11 Dec: rings green / orange as on the accuracy screen, for one eye
            # and both; so the right eye's dot is blue (not Tobii's green).
            for s, colour in (("right", "deepskyblue"), ("left", "red")):
                if r[f"{s}_xy_deg"] is not None:
                    marks.append(Mark(to_px(*r[f"{s}_xy_deg"]), dot, "", colour))
        avg = "   ".join(f"{s} eye {means[s]:.2f}°" for s in ("right", "left")
                         if s in means and s in expected) or "no data"
        used = total = 0
        for r in rows:
            for s_ in expected:
                u = r.get(f"{s_}_samples_used")
                if u:
                    a, b = (int(v) for v in str(u).split("/"))
                    used, total = used + a, total + b
        valid_pct = round(100.0 * used / total) if total else None
        gaze_check["calibration"]["valid_samples_pct"] = valid_pct
        if valid_pct is not None:
            avg += f"   ·   valid samples {valid_pct} %"
        # Lab, 10 Dec: three short lines only, so the text stays above the top targets.
        return backend.show_screen(
            "Calibration result (" + ("tested eye only" if one_eye else "both eyes") + ")"
            "   ·   ring green = good, orange = off   ·   dot: blue = right eye, red = left eye\n"
            f"Average offset: {avg}"
            + (f"   ·   {flagged} target(s) over {limit:g}°: calibrate again" if flagged else "")
            + "\n"
            f"{seen_key.upper()} = go on      R = calibrate again      {abort_key.upper()} = stop",
            marks=marks, keys=[seen_key, "r", abort_key])

    framed = (settings.correction or {}).get("worn") in FRAMED

    def check_fixation_window() -> bool:
        """Lab, 10 Dec: show the operator the fixation window the tracker really gives.
        A dot starts on the +, moves out slowly to the right, up, left and down; the
        person follows it with the eye. Where the test's own rule (LiveFixation: gaze
        beyond fixation_tolerance_deg for longer than the grace time) first says "off",
        the dot's place and the gaze are recorded. The result screen draws the set
        window as a circle and the 4 detected places; it should be close to the circle.
        Saved in session.json under gaze_check.window_check."""
        tol = settings.fixation_tolerance_deg
        while True:
            key = backend.show_screen(
                "Fixation window check.\n\nKeep the other eye covered.\n"
                "A dot will move slowly away from the  +  in 4 directions.\n"
                "Follow the dot with your eye each time.\n\n"
                f"Press {seen_key.upper()} to start   ({abort_key.upper()} stops).",
                keys=[seen_key, abort_key])
            if key == abort_key:
                raise Aborted
            start_round()
            results = []
            for name, (ux, uy) in (("right", (1, 0)), ("up", (0, 1)), ("left", (-1, 0)),
                                   ("down", (0, -1))):
                bring_target(to_px(0.0, 0.0))
                live = LiveFixation(tol, settings.fixation_off_grace_ms,
                                    settings.fixation_dropout_ms)
                hit = None
                step = 0
                while True:
                    # time counted in shown steps (25 ms each), so a fast fake screen in
                    # the tests moves the dot the same way
                    t = step * T_STEP_MS / 1000.0
                    step += 1
                    r = settings.window_check_speed_deg_s * t
                    if r > settings.window_check_max_deg:
                        break
                    monitor.target_shown(ux * r, uy * r)
                    show_target(to_px(ux * r, uy * r), T_STEP_MS)
                    g = monitor.current()
                    if live.update(t, g) == LiveFixation.OFF:
                        hit = dict(dot_deg=round(r, 2),
                                   gaze_xy_deg=[round(g[0], 2), round(g[1], 2)] if g else None,
                                   gaze_deg=round(math.hypot(*g), 2) if g else None)
                        break
                target_at[0] = to_px(ux * min(r, settings.window_check_max_deg),
                                     uy * min(r, settings.window_check_max_deg))
                results.append(dict(direction=name, **(hit or dict(
                    dot_deg=None, gaze_xy_deg=None, gaze_deg=None,
                    note=f"not called off up to {settings.window_check_max_deg:g}°"))))
            monitor.target_shown(0.0, 0.0)
            bring_target(to_px(0.0, 0.0))
            gaze_check["window_check"] = dict(tolerance_deg=tol, directions=results,
                                              grace_ms=settings.fixation_off_grace_ms)
            # Lab, 11 Dec: the GAZE where the eye was called off (on / just outside the
            # circle by design: beyond the window for the grace time) in green; the
            # moving dot's place then in grey. The gap between them is the tracker's
            # offset for this person (what calibration leaves), not a fault.
            ring_px = tol * ppd_x
            marks = [Mark(to_px(0.0, 0.0), ring_px, "", "white")]
            parts, shifts = [], []
            for r_, (ux, uy) in zip(results, ((1, 0), (0, 1), (-1, 0), (0, -1))):
                d, gxy = r_["dot_deg"], r_["gaze_xy_deg"]
                if d is None or gxy is None:
                    parts.append(f"{r_['direction'][0].upper()} -")
                    continue
                # Lab, 11 Dec: the dot's place orange when the fence is far off there
                # (an eye movement under 1.5° already "off", or over 5.5° not caught).
                far = d < 1.5 or d > 5.5
                marks.append(Mark(to_px(ux * d, uy * d), max(4.0, 0.12 * ppd_x), "",
                                  "orange" if far else "grey"))
                ok = r_["gaze_deg"] <= tol + 1.0
                marks.append(Mark(to_px(*gxy), max(6.0, 0.2 * ppd_x), f"{r_['gaze_deg']:.1f}°",
                                  "lightgreen" if ok else "orange"))
                parts.append(f"{r_['direction'][0].upper()} {r_['gaze_deg']:.1f}°")
                shifts.append((ux * d - gxy[0], uy * d - gxy[1]))
            if shifts:
                sx = sum(a for a, _ in shifts) / len(shifts)
                sy = sum(b for _, b in shifts) / len(shifts)
                gaze_check["window_check"]["tracker_offset_deg"] = [round(sx, 2), round(sy, 2)]
                off = math.hypot(sx, sy)
                off_txt = f"   ·   tracker offset {off:.1f}°"
                far_dots = sum(1 for r_ in results if r_["dot_deg"] is not None
                               and (r_["dot_deg"] < 1.5 or r_["dot_deg"] > 5.5))
                big = off > 2.0 or far_dots > 0
                gaze_check["window_check"]["offset_warning"] = big
                if big:
                    off_txt += "   ·   TOO BIG: C = calibrate again"
            else:
                off_txt = ""
            key = backend.show_screen(
                f"Fixation window check ({tol:g}° circle)   ·   green = gaze when called off, "
                "grey = the dot\n"
                + "   ".join(parts) + off_txt + "\n"
                f"{seen_key.upper()} = go on      R = check again      C = calibrate again      "
                f"{abort_key.upper()} = stop",
                marks=marks, keys=[seen_key, "r", "c", abort_key])
            if key == abort_key:
                raise Aborted
            if key == "c":
                gaze_check["window_check"]["operator_choice"] = "calibrated again"
                return True
            if key != "r":
                return False

    def calibrate_and_validate() -> None:
        other = "LEFT" if settings.eye == "R" else "RIGHT"
        attempt = 0
        do_cal = settings.tracker_calibrate and monitor.calibration_supported
        while True:
            attempt += 1
            if do_cal:
                key = backend.show_screen(
                    "Eye tracker calibration.\n\nKeep BOTH eyes open, chin on the chin rest.\n"
                    "A target will appear in 5 places. Look at its centre each time "
                    "until it moves.\n\n"
                    + ("Glasses: tilt the frame slightly forward if the tracker loses the "
                       "eye.\n\n" if framed else "")
                    + f"Press {seen_key.upper()} to start   ({abort_key.upper()} stops).",
                    keys=[seen_key, abort_key])
                if key == abort_key:
                    raise Aborted
                cal = calibrate_tracker()
                gaze_check["calibration"] = dict(cal, attempt=attempt)
                if not cal.get("ok"):
                    key = backend.show_screen(
                        f"Calibration did not work ({cal.get('status')}).\n\nCheck the chin "
                        "rest and that "
                        + ("the test eye is" if "only" in str(cal.get("mode", "")) else "both eyes are")
                        + " seen by the tracker.\n\n"
                        f"{seen_key.upper()} = go on anyway   R = calibrate again   "
                        f"{abort_key.upper()} = stop", keys=[seen_key, "r", abort_key])
                    if key == abort_key:
                        raise Aborted
                    if key == "r":
                        continue
                elif cal.get("cal_points"):
                    key = show_calibration_result(cal)
                    if key == abort_key:
                        raise Aborted
                    if key == "r":
                        continue
            if not settings.tracker_validate:
                gaze_check["passed"] = True
                return
            while True:
                key = backend.show_screen(
                    f"Now cover your {other} eye.\n\nThe target will appear 5 more times. "
                    "Look at its centre each time.\n\n"
                    f"Press {seen_key.upper()} to start   ({abort_key.upper()} stops).",
                    keys=[seen_key, abort_key])
                if key == abort_key:
                    raise Aborted
                val = validate_tracker()
                gaze_check["validation"] = dict(val, attempt=attempt)
                gaze_check["passed"] = bool(val["passed"])
                gaze_check["offset_deg"] = val["centre_accuracy_deg"]
                verdict = "GOOD" if val["passed"] else "NOT GOOD ENOUGH"
                acc = (f"{val['mean_accuracy_deg']:.2f}" if val["mean_accuracy_deg"] ==
                       val["mean_accuracy_deg"] else "-")
                key = backend.show_screen(
                    f"Eye tracker accuracy: {verdict}"
                    + ("   ·   glasses worn" if framed else "") + "\n"
                    f"Accuracy {acc}° (centre {val['centre_accuracy_deg']}°, limit "
                    f"{settings.tracker_max_mean_error_deg:g}° / "
                    f"{settings.tracker_max_centre_error_deg:g}°)   ·   "
                    f"precision {val['precision_rms_deg']}°   ·   "
                    f"data loss {val['data_loss_pct']:.0f} % (limit "
                    f"{settings.tracker_max_data_loss_pct:g} %)\n"
                    f"{seen_key.upper()} = start the test      V = check again      "
                    f"R = calibrate again      {abort_key.upper()} = stop",
                    marks=validation_marks(val), keys=[seen_key, "v", "r", abort_key])
                if key == abort_key:
                    raise Aborted
                if key == "v":
                    continue
                break
            if key == seen_key and not val["passed"]:
                # The operator went on although the check failed: say so in session.json.
                gaze_check["operator_choice"] = "went on although the accuracy check failed"
            if key == "r" and do_cal:
                continue
            return

    def distance_now():
        """The eye's distance from the screen now (mm, rounded), or '' when not measured."""
        if not watching:
            return ""
        d = monitor.eye_distance_mm(0.3)
        return "" if d is None else round(d, 1)

    def check_display_area() -> None:
        """Does the eye tracker know the screen at the size the test uses? (On the lab PC
        it was still set for an older 27" monitor.)"""
        try:
            da = monitor.display_area()
        except RuntimeError:
            da = None
        if not da:
            return
        gaze_check["tracker_display_area"] = da
        if hasattr(monitor, "set_screen_plane"):
            # From now on the eye's distance is measured square on to the screen, not to
            # the (tilted) tracker, which read ~4-5 cm more on the lab PC.
            monitor.set_screen_plane(da)
        dw = da["width_mm"] - settings.screen_width_mm
        dh = da["height_mm"] - settings.screen_height_mm if settings.screen_height_mm > 0 else 0
        tol = settings.display_area_tolerance_mm
        if abs(dw) <= tol and abs(dh) <= tol:
            return
        gaze_check["tracker_display_area_mismatch_mm"] = [round(dw, 1), round(dh, 1)]
        key = backend.show_screen(
            f"The eye tracker has the screen as {da['width_mm']:.1f} x {da['height_mm']:.1f} mm, "
            f"but these settings say {settings.screen_width_mm:.1f} x "
            f"{settings.screen_height_mm:.1f} mm.\nEvery gaze position will be off.\n\n"
            "Set the tracker's screen with:  python\\specvis.bat tracker-display\n\n"
            f"{seen_key.upper()} = go on anyway   {abort_key.upper()} = stop",
            keys=[seen_key, abort_key])
        if key == abort_key:
            raise Aborted

    def position_head() -> None:
        """Live head positioning (as Tobii Eye Tracker Manager and Titta show it): the eyes
        drawn where the tracker sees them, against a target circle, with the distance
        live; green when the distance is right. The operator presses SPACE when it is."""
        set_mm, tol = settings.viewing_distance_mm, settings.eye_distance_tolerance_mm
        cx, cy = width_px / 2.0, height_px / 2.0
        scale = 3.0                               # screen px per mm of head movement
        ring = max(60.0, 0.12 * height_px)
        eye_y0 = settings.tracker_eye_height_mm   # eye height above the tracker, centred
        # Lab PC, 15 Nov: Tobii's y axis follows the tracker's tilt (20 deg
        # here), so "170 mm above the tracker" is not "level with the screen centre". When
        # the tracker's display area is known, place each eye by its offset from the screen
        # centre measured along the screen's own right / up directions.
        plane = None
        da = gaze_check.get("tracker_display_area") or {}
        try:
            tl, tr_, bl = (np.array(da[k], dtype=float)
                           for k in ("top_left", "top_right", "bottom_left"))
            right_v, up_v = tr_ - tl, tl - bl
            right_v, up_v = right_v / np.linalg.norm(right_v), up_v / np.linalg.norm(up_v)
            centre = bl + (tr_ - tl) / 2.0 + (tl - bl) / 2.0
            plane = (centre, right_v, up_v)
        except (KeyError, TypeError, ValueError):
            plane = None

        up0 = 0.0 if settings.head_check_vertical else settings.head_target_eye_up_mm

        def eye_px(o):
            if plane is None:
                return (cx + o[0] * scale, cy - (o[1] - eye_y0 - up0) * scale)
            v = np.array(o[:3], dtype=float) - plane[0]
            return (cx + float(v @ plane[1]) * scale,
                    cy - (float(v @ plane[2]) - up0) * scale)

        last_d = None
        last_good = False
        while True:
            head = monitor.head_position() or {}
            d = head.get("distance_mm")
            marks = [Mark((cx, cy), ring, "", "grey")]
            dist_ok = d is not None and abs(d - set_mm) <= tol
            # Lab report 15 Nov: green must also mean "both eyes inside the circle", and
            # (our addition) inside the tracker's track box, not at its edge.
            placed = []
            for side in ("left", "right"):
                o = head.get(side)
                if o is not None:
                    placed.append((side, eye_px(o), o))
            vertical = settings.head_check_vertical
            inside = bool(placed) and all(
                (math.hypot(px - cx, py - cy) if vertical else abs(px - cx)) <= ring
                for _, (px, py), _ in placed)
            # Lab report 16 Nov, B2: where each eye is in the tracker's view (Tobii's user
            # position guide). No data is not "fine": the check could not run.
            boxes = [head.get(f"{side}_box") for side, _, _ in placed]
            box_known = bool(placed) and all(b is not None for b in boxes)
            in_box = box_known and all(BOX_EDGE <= c <= 1 - BOX_EDGE
                                       for b in boxes for c in b[:2 if vertical else 1])
            box_y_edge = box_known and not vertical and not all(
                BOX_EDGE <= b[1] <= 1 - BOX_EDGE for b in boxes)
            if placed:
                eyes_up_mm = up0 - (sum(p[1][1] for p in placed) / len(placed) - cy) / scale
            good = dist_ok and inside and in_box
            for side, pos, o in placed:
                r = max(8.0, 0.22 * ring * set_mm / max(o[2], 1.0))
                marks.append(Mark(pos, r, "L" if side == "left" else "R",
                                  "lightgreen" if good else "orange"))
            if d is None:
                line = "Eyes not found: sit with the chin on the chin rest, look at the screen."
            else:
                line = (f"Distance {d / 10:.1f} cm  (set {set_mm / 10:.1f} cm)  -  " +
                        ("good" if dist_ok else
                         f"move {'closer' if d > set_mm else 'back'} by "
                         f"{abs(d - set_mm) / 10:.1f} cm"))
                if placed and not inside:
                    mx = sum(p[1][0] for p in placed) / len(placed) - cx
                    my = sum(p[1][1] for p in placed) / len(placed) - cy
                    if vertical and abs(my) >= abs(mx):
                        line += ("\nEyes too high: lower the chin rest" if my < 0 else
                                 "\nEyes too low: raise the chin rest")
                    else:
                        line += ("\nEyes too far right: move the head to the left" if mx > 0
                                 else "\nEyes too far left: move the head to the right")
                elif placed and not box_known:
                    line += ("\nThe tracker does not say where the head is in its view: "
                             "restart the tracker bridge (python\\specvis.bat tracker-bridge)")
                elif not in_box:
                    line += "\nEyes near the edge of the tracker's view: centre the head"
                if placed and not vertical:
                    line += (f"\nEye height {eyes_up_mm / 10:.1f} cm above the screen centre "
                             f"(study {up0 / 10:.1f} cm = the circle's middle; not judged)")
                if good:
                    line += "\nPosition good"
                if good and box_y_edge:
                    line += ("  (the eyes are near the top or bottom of the tracker's "
                             "view: tracking may drop out)")
            key = backend.show_status(
                ("Position the head: both eyes inside the circle.\n" if vertical else
                 "Position the head: both eyes centred left-right (between the circle's "
                 "sides).\n") + line +
                f"\n\n{seen_key.upper()} = continue   {abort_key.upper()} = stop",
                marks, 100.0, keys=[seen_key, abort_key])
            last_d = d if d is not None else last_d
            last_good = good
            if placed:
                gaze_check["eyes_above_screen_centre_mm"] = round(eyes_up_mm, 1)
            if key == abort_key:
                raise Aborted
            if key == seen_key:
                gaze_check["eye_distance_mm"] = None if last_d is None else round(last_d, 1)
                if last_d is not None and abs(last_d - set_mm) > tol:
                    gaze_check["eye_distance_accepted_off_by_mm"] = round(last_d - set_mm, 1)
                if not last_good:                  # the operator went on anyway
                    gaze_check["head_position_accepted_off"] = True
                return

    def check_eye_distance() -> None:
        """The eye distance, for trackers that report it but no head position."""
        d = None
        for _ in range(int(1000 / POLL_MS)):
            monitor.current()
            wait(POLL_MS)
            d = monitor.eye_distance_mm(0.5)
        gaze_check["eye_distance_mm"] = None if d is None else round(d, 1)
        if d is not None and abs(d - settings.viewing_distance_mm) > \
                settings.eye_distance_tolerance_mm:
            gaze_check["eye_distance_accepted_off_by_mm"] = round(
                d - settings.viewing_distance_mm, 1)

    def check_gaze_at_start() -> None:
        """Before the test: is the tracker's gaze on the + when the person looks at it?
        A large offset means the calibration is off."""
        while True:
            key = backend.show_screen(
                "Eye tracker check.\n\nLook at the  +  in the middle and keep looking "
                f"at it.\n\nPress {seen_key.upper()} when ready   ({abort_key.upper()} stops).",
                keys=[seen_key, abort_key])
            if key == abort_key:
                raise Aborted
            got = []
            for _ in range(int(1500 / POLL_MS)):
                got.append(monitor.current())
                wait(POLL_MS)
            valid = [g for g in got if g is not None]
            frac = len(valid) / len(got)
            offset = (float(np.median([math.hypot(*g) for g in valid])) if valid
                      else float("nan"))
            gaze_check.update(offset_deg=round(offset, 2) if valid else None,
                              valid_fraction=round(frac, 2))
            if frac >= 0.5 and offset <= settings.fixation_tolerance_deg / 2.0:
                gaze_check["passed"] = True
                return
            gaze_check["passed"] = False
            reason = ("the eye was not tracked" if frac < 0.5 else
                      f"gaze is {offset:.1f} deg away from the +")
            key = backend.show_screen(
                f"Eye tracker check FAILED: {reason}.\n\nRecalibrate in Tobii Pro Eye "
                "Tracker Manager (and check the chin rest and the eye patch).\n\n"
                f"Press {seen_key.upper()} to check again   ({abort_key.upper()} stops).",
                keys=[seen_key, abort_key])
            if key == abort_key:
                raise Aborted

    def check_after_break() -> None:
        """Lab, 10 Dec: 1 s at the + after a break; a screen only when the gaze is off
        by more than break_gaze_check_deg (the head moved). Kept in
        gaze_check.break_checks."""
        limit = settings.break_gaze_check_deg
        if not (watching and settings.fixation_monitoring == FIX_TRACKER and limit > 0):
            return
        while True:
            off, frac = gaze_offset_now(monitor, wait, 1000.0, POLL_MS)
            rec = dict(trial=counts["trials"], offset_deg=None if off is None else round(off, 2),
                       valid_fraction=round(frac, 2))
            gaze_check.setdefault("break_checks", []).append(rec)
            if off is not None and off <= limit and frac >= 0.5:
                return
            what = ("the eye was not tracked" if off is None or frac < 0.5 else
                    f"the gaze is {off:.1f}° from the +  (limit {limit:g}°)")
            # Lab, 11 Dec: only a suggestion; SPACE goes on (calibrating takes time).
            key = backend.show_screen(
                f"For the operator: after the break {what}.\n"
                "The head may have moved. Suggested: put it back as before, or calibrate "
                "again.\n\n"
                f"{seen_key.upper()} = go on      C = calibrate again      R = check again      "
                f"{abort_key.upper()} = stop",
                keys=[seen_key, "c", "r", abort_key])
            if key == abort_key:
                raise Aborted
            if key == seen_key:
                rec["operator_choice"] = "went on"
                return
            if key == "c":
                rec["operator_choice"] = "calibrated again"
                if hasattr(monitor, "enable_drift_correction"):
                    monitor.enable_drift_correction(False)
                calibrate_and_validate()
                if hasattr(monitor, "enable_drift_correction"):
                    monitor.enable_drift_correction(True)
                return

    blink_repeats: Dict[Tuple[float, float], int] = {}
    MAX_BLINK_REPEATS = 3          # then a not-seen answer stands (a blind point never ends)

    def present(tex: Texture, where: Optional[Tuple[float, float]] = None
                ) -> Tuple[Optional[bool], float]:
        """One presentation. Returns (seen, reaction ms from stimulus onset); seen is
        None when the trial was thrown away because the eye left the +.

        A press sooner than ``early_press_ms`` after onset cannot be an answer to this
        patch (SITA counts it as a false positive): it is recorded, not taken as seen.
        """
        if settings.fixation_ms > 0:
            wait(settings.fixation_ms)
        if watching:
            wait_for_fixation()
        elif pending_settle[0] > 0:
            # No tracker: a plain + only lead-in. Taken before the wait, so a pause (P)
            # during it asks for a fresh lead-in instead of being wiped out.
            lead_in, pending_settle[0] = pending_settle[0], 0.0
            wait(lead_in)
        counts["presentations"] += 1
        t_on = time.perf_counter()
        monitor.current()
        report = backend.present_train([tex], 0, stim_frames, fixation=fixation,
                                       response_keys=[seen_key, abort_key])
        monitor.current()
        t_off = time.perf_counter()
        monitor.patch_shown(t_on, t_off)
        counts["dropped_frames"] += report.dropped_frames
        last_timing.clear()
        last_timing.update(report.timing_columns())
        if any(k == abort_key for k, _ in report.keys):
            raise Aborted
        presses = [t for k, t in report.keys if k == seen_key]
        early = [t for t in presses if t < settings.early_press_ms]
        presses = [t for t in presses if t >= settings.early_press_ms]
        # Lab report 16 Nov, B1: the + also turns red while the person answers and between
        # patches when the eye leaves it (feedback only: the answer still counts, the eye
        # was on the + while the patch was shown, as with the Humphrey).
        live = LiveFixation(settings.fixation_tolerance_deg, settings.fixation_off_grace_ms,
                            settings.fixation_dropout_ms)

        def watch_frame() -> None:
            state = live.update(time.perf_counter(), monitor.current())
            off = state == LiveFixation.OFF
            if off:
                need_settle(settings.look_away_settle_ms)
            fixation_colour(settings.fixation_off_colour if off else settings.fixation_colour)

        # Lab report 16 Nov: the patch is judged as soon as its gaze samples are in (a few
        # tens of ms after it ends), not after the answer window. A clear eye movement
        # during the patch ends the window at once, so "Keep looking at the +" comes
        # straight away; the trial is thrown away and repeated later in any case.
        JUDGE_AFTER_S = 0.05
        early_break = [False, False]                 # [judged yet, broken]

        def answer_frame() -> Optional[bool]:
            watch_frame()
            if not early_break[0] and time.perf_counter() >= t_off + JUDGE_AFTER_S:
                early_break[0] = True
                ok, _, f = judge_patch(monitor.between(t_on, t_off),
                                       settings.fixation_tolerance_deg,
                                       max_out_frac=settings.fixation_break_max_out_frac)
                early_break[1] = (not ok) and f >= 0.5
            return True if early_break[1] else None

        on_frame = watch_frame if watching else None
        if not presses:
            key, latency = wait_key([seen_key, abort_key], response_window(),
                                    clear_events=False,
                                    on_frame=answer_frame if watching else None)
            if key == abort_key:
                raise Aborted
            if key == seen_key:
                presses.append(display_ms + latency)
        if early:
            counts["early_presses"] += 1
        seen = bool(presses)

        gaze_info.clear()
        fixated = True
        if watching:
            fixated, worst, frac = judge_patch(monitor.between(t_on, t_off),
                                               settings.fixation_tolerance_deg,
                                               max_out_frac=settings.fixation_break_max_out_frac)
            if early_break[1] and fixated:
                # The answer window was cut short for this break: a late sample must not
                # turn it back into a valid "not seen" the person had no time to answer.
                fixated, frac = False, max(frac, 0.5)
            counts["gaze_checked"] += 1
            gaze_info.update(gaze_max_deg="" if math.isnan(worst) else round(worst, 2),
                             gaze_valid_pct=round(100 * frac))
            # A blink: the patch is repeated, but the person is not told off for it.
            blink = not fixated and frac < 0.5
            gap_blink = (not blink and not seen and settings.blink_min_ms > 0
                         and where is not None
                         and blink_repeats.get(where, 0) < MAX_BLINK_REPEATS
                         and monitor.longest_gap_ms(t_on, t_off) >= settings.blink_min_ms)
            if gap_blink:
                blink, fixated = True, False          # the patch may have fallen in a blink
                blink_repeats[where] = blink_repeats.get(where, 0) + 1
            # Lab report B3: eye openness tells a real blink (lid closed) from lost
            # tracking with the lid open. Both repeat the patch; they are logged apart.
            lids = monitor.openness_between(t_on - 0.05, t_off + 0.05)
            valid_lids = [v for v in lids if v is not None]
            if valid_lids:
                gaze_info["eye_openness_min_mm"] = round(min(valid_lids), 2)
            tracking_lost = False
            if blink:
                typical = monitor.typical_openness()
                if valid_lids and typical and len(valid_lids) == len(lids) and \
                        min(valid_lids) >= settings.blink_openness_frac * typical:
                    tracking_lost = True              # the lid stayed open
            # The eye not seen for most of the patch is a blink, not a look away.
            counts["fixation_breaks"] += int(not fixated and frac >= 0.5 and not gap_blink)
            if tracking_lost:
                gaze_info["tracking_lost"] = 1
                counts["tracking_lost"] = counts.get("tracking_lost", 0) + 1
            elif blink:
                gaze_info["blink"] = 1
                counts["blinks"] = counts.get("blinks", 0) + 1
            if blink and settings.post_blink_delay_ms > 0:
                wait(settings.post_blink_delay_ms, on_frame)
            if not fixated and not blink and settings.fixation_feedback:
                # Right away, so the person knows; the next patch waits for the eye anyway.
                fixation_colour(settings.fixation_off_colour)
                if settings.fixation_messages:
                    backend.show_message("Keep looking at the  +", 1000.0, fixation=fixation)
                counts["fixation_feedback"] = counts.get("fixation_feedback", 0) + 1
            if not fixated and not blink:
                need_settle(settings.look_away_settle_ms)

        gap = rng.uniform(*settings.iti_ms) + (0.0 if seen else settings.miss_extra_pause_ms)
        wait(gap, on_frame)
        if watching:
            # B1 (b): where the eye went after the patch (answer time and the pause), for
            # analysis; whether it should void the answer is for the team (C3).
            after_max, after_ms = monitor.look_away(t_off, time.perf_counter(),
                                                    settings.fixation_tolerance_deg)
            gaze_info.update(gaze_max_after_deg="" if math.isnan(after_max)
                             else round(after_max, 2),
                             look_away_after_ms=round(after_ms))
            if after_ms > max(settings.fixation_off_grace_ms, 0.0):
                counts["look_aways_after_patch"] = counts.get("look_aways_after_patch", 0) + 1
        return (seen if fixated else None), (presses[0] if presses else float("nan"))

    def log(kind: str, point: Optional[PerimetryPoint], x: Optional[float],
            y: Optional[float], contrast: float, seen: bool, rt: float, note: str = "",
            stim: Optional[GaborParameters] = None) -> None:
        measure = nominal_contrast if settings.dithering else measure_contrast
        rendered = (measure((stim or base).with_contrast(contrast), calibration, ppd_x, ppd_y)
                    if contrast > 0 else 0.0)
        row = dict(trial=len(rows) + 1, ms_from_start=int((time.perf_counter() - t0) * 1000),
                   kind=kind, point=point.index if point else "",
                   x_deg="" if x is None else x, y_deg="" if y is None else y,
                   requested_contrast=round(contrast, 5), rendered_contrast=round(rendered, 5),
                   seen=int(seen), reaction_ms="" if math.isnan(rt) else round(rt, 1),
                   estimate_contrast=(round(10 ** point.zest.estimate_log, 5) if point else ""),
                   posterior_sd_log10=_sd(point),
                   gaze_max_deg=gaze_info.get("gaze_max_deg", ""),
                   eye_distance_mm=distance_now(),
                   gaze_valid_pct=gaze_info.get("gaze_valid_pct", ""),
                   gaze_max_after_deg=gaze_info.get("gaze_max_after_deg", ""),
                   look_away_after_ms=gaze_info.get("look_away_after_ms", ""),
                   eye_openness_min_mm=gaze_info.get("eye_openness_min_mm", ""),
                   median_frame_ms=last_timing.get("median_frame_ms", ""),
                   shown_ms=last_timing.get("shown_ms", ""),
                   late_frames=last_timing.get("late_frames", ""),
                   note=note)
        last_timing.clear()             # one patch's timing, on the row of that patch
        rows.append(row)
        if on_trial is not None:
            on_trial(row)

    def neighbours(p: PerimetryPoint) -> List[PerimetryPoint]:
        """Finished points near p, in its own quadrant."""
        return [q for q in points
                if q is not p and q.quadrant == p.quadrant and q.zest.finished()
                and math.hypot(q.x_deg - p.x_deg, q.y_deg - p.y_deg) <= settings.neighbour_radius_deg]

    def start_full_threshold(p: PerimetryPoint) -> None:
        """The growth pattern: seeds start at ft_start (the middle of the range unless
        given); other points at the
        median of their finished neighbours' thresholds (blind neighbours are not
        used unless ft_blind_neighbour_start is on). No table."""
        if p.seed:
            p.prior_source = "fixed start (seed point)"
            return
        near = neighbours(p)
        measured = [q.neighbour_value_log() for q in near
                    if q.zest.result().termination is not Termination.CEILING_NOT_SEEN]
        measured = [v for v in measured if v is not None]
        blind = len(near) - len(measured)
        if measured:
            p.zest.set_start(10 ** float(np.median(measured)))
            p.expected_log = p.zest.prior_centre_log
            p.prior_source = f"growth pattern: {len(measured)} neighbours"
        elif blind and settings.ft_blind_neighbour_start:
            p.zest.set_start(ft_settings.max_contrast)
            p.expected_log = p.zest.prior_centre_log
            p.prior_source = f"maximum: {blind} blind neighbours (our rule)"
        else:
            p.prior_source = "fixed start (no measured neighbour)"

    def start_point(p: PerimetryPoint) -> None:
        """Give a point its starting guess, at its first presentation."""
        p.started = True
        if settings.strategy == FULL_THRESHOLD:
            start_full_threshold(p)
            return
        if settings.pilot_mode:
            p.prior_source = "none (pilot mode)"
            return
        guesses, sources = [], []
        entry = None
        if use_table is not None:
            entry = use_table.lookup(settings.eye, p.x_deg, p.y_deg)
            if entry is not None:
                guesses.append(entry)
                sources.append("table")
        near = [q.neighbour_value_log() for q in points
                if q is not p and q.quadrant == p.quadrant
                and math.hypot(q.x_deg - p.x_deg, q.y_deg - p.y_deg) <= settings.neighbour_radius_deg]
        near = [v for v in near if v is not None]
        if near:
            guesses.append(float(np.median(near)))
            sources.append(f"{len(near)} neighbours")
        if guesses:
            p.expected_log = float(np.mean(guesses))
            if settings.strategy == SITA_FAST:
                p.zest.set_prior(p.expected_log, settings.fast_prior_sd_log,
                                 settings.fast_prior_flat_weight,
                                 settings.prior_abnormal_weight,
                                 sd_better_log=settings.fast_prior_sd_better_log,
                                 normal_log=entry)
            else:
                p.zest.set_prior(p.expected_log, settings.prior_sd_log,
                                 settings.prior_flat_weight)
            p.prior_source = " + ".join(sources)
        else:
            p.prior_source = "none"

    def needs_retest(p: PerimetryPoint) -> bool:
        """SITA's second staircase: a result more than ``retest_log`` from its guess."""
        if settings.strategy != SITA_FAST or p.expected_log is None or p.zest.retested:
            return False
        r = p.zest.result()
        return r.valid and abs(math.log10(r.value) - p.expected_log) > settings.retest_log

    search: Dict[str, object] = {}

    def check_pool(side: int) -> List[PerimetryPoint]:
        """Test points for strong checks on one side (+1 temporal = the blind spot's,
        -1 nasal): only within strong_check_max_ecc_deg of the +, where a healthy eye
        sees a strong patch (1 Dec). None that close: the 2 nearest on that side."""
        pool = [p for p in points if p.x_deg * settings.temporal_sign * side > 0]
        near = [p for p in pool if math.hypot(p.x_deg, p.y_deg)
                <= settings.strong_check_max_ecc_deg + 1e-9]
        return near or sorted(pool, key=lambda p: math.hypot(p.x_deg, p.y_deg))[:2]

    def search_blind_spot() -> None:
        """Find this person's blind spot, as the Humphrey does before its test.

        The average position first: missed ``blind_spot_search_repeats`` times, it is
        the blind spot (most people). Seen, all 17 nearby positions are tried (each until
        seen, or missed that many times) and the missed one nearest the middle of all the
        missed ones is used, so the patch sits well inside the blind spot, not on its
        edge. After every other search patch a strong patch at a test point keeps the
        person pressing, alternately on the blind spot's side and the other side: if the
        blind spot's side misses them all while the other side sees, that half is
        probably blind (hemianopia) and the blind-spot checks cannot show fixation.
        Not found: search again or use the average position (the operator chooses).
        """
        nonlocal blind_spot_xy
        temporal = check_pool(+1)
        nasal = check_pool(-1)
        candidates = blind_spot_candidates(settings)
        attempts = 0
        while True:
            attempts += 1
            shown = {"temporal": 0, "nasal": 0}
            seen_n = {"temporal": 0, "nasal": 0}
            flashes = 0
            side = "temporal"

            def check(which: str) -> None:
                pool = temporal if which == "temporal" else nasal
                if not pool:
                    return
                q = rng.choice(pool)
                seen, rt = present(map_texture(q.x_deg, q.y_deg))
                shown[which] += 1
                seen_n[which] += int(bool(seen))
                log(SEARCH_CHECK, None, q.x_deg, q.y_deg, map_contrast,
                    bool(seen), rt, f"{which} side")

            def missed_every_time(x: float, y: float) -> bool:
                nonlocal flashes, side
                for _ in range(settings.blind_spot_search_repeats):
                    seen, rt = present(map_texture(x, y))
                    flashes += 1
                    log(BLIND_SPOT_SEARCH, None, x, y, map_contrast,
                        bool(seen), rt, f"attempt {attempts}")
                    if flashes % 2 == 1:          # a strong patch after every other one
                        check(side)
                        side = "nasal" if side == "temporal" else "temporal"
                    if seen:
                        return False
                return True

            found = None
            if missed_every_time(*candidates[0]):         # the average: most people
                found = candidates[0]
            else:
                missed = [c for c in candidates[1:] if missed_every_time(*c)]
                if missed:                                # the middle of the missed ones
                    mx = sum(x for x, _ in missed) / len(missed)
                    my = sum(y for _, y in missed) / len(missed)
                    found = min(missed, key=lambda c: (math.hypot(c[0] - mx, c[1] - my), c))
                    search["positions_missed"] = [list(c) for c in missed]
            while temporal and shown["temporal"] < 2:
                check("temporal")
            while nasal and shown["nasal"] < 1:
                check("nasal")
            search.update(attempts=attempts, search_patches=flashes,
                          strong_patches={k: f"{seen_n[k]}/{shown[k]} seen" for k in shown})
            blind_side = (shown["temporal"] >= 2 and seen_n["temporal"] == 0
                          and seen_n["nasal"] >= 1)
            search["blind_spot_side_not_seen"] = blind_side
            if found is not None:
                blind_spot_xy = found
                search.update(status="found", found_xy=list(found))
                break
            if attempts >= settings.blind_spot_search_attempts:
                key = seen_key
            else:
                while True:
                    key = backend.show_screen(
                        "Blind spot NOT found: every position tried was seen.\n\n"
                        "Check that the other eye is FULLY covered, the chin rest, and "
                        "that the participant keeps looking at the  +.\n\n"
                        f"R = search again     {seen_key.upper()} = go on with the average "
                        f"position   ({abort_key.upper()} stops)",
                        keys=[seen_key, "r", abort_key])
                    if key != abort_key or confirm_stop():
                        break
            if key == abort_key:
                raise Aborted
            if key != "r":
                search.update(status="not found: used the average position",
                              found_xy=None)
                break
        if search.get("blind_spot_side_not_seen"):
            key = backend.show_screen(
                "Note for the operator: strong patches on the blind spot's side were all "
                "missed, so that half of the field may be blind.\n\n"
                "Then the blind-spot checks cannot show whether the eye stays on the +. "
                "Use the eye tracker for this eye if possible.\n\n"
                f"Press {seen_key.upper()} to go on   ({abort_key.upper()} stops).",
                keys=[seen_key, abort_key])
            if key == abort_key:
                raise Aborted

    # -- this person's blind spot: mapped (or a saved map checked), then used ---------------
    blind_spot_map: Dict[str, object] = {}
    half_x = math.degrees(math.atan(settings.screen_width_mm / 2.0 / d))
    half_y = math.degrees(math.atan(settings.screen_width_mm * height_px / width_px / 2.0 / d))
    edge_room = settings.diameter_degrees / 2.0         # the whole patch stays on the screen

    def flash(kind: str, x: float, y: float, note: str) -> Optional[bool]:
        """One map-stimulus patch; an eye movement repeats it (up to 3 times, then
        unknown)."""
        for _ in range(3):
            seen, rt = present(map_texture(x, y))
            log(kind, None, x, y, map_contrast, bool(seen), rt,
                note + (" " + FIXATION_BREAK if seen is None else ""))
            if seen is not None:
                return seen
        return None

    def keep_pressing() -> None:
        """A strong patch where the person can see (the other side, near the +), now and
        then, so a map made mostly of misses still keeps them answering."""
        pool = check_pool(-1) or points
        q = rng.choice(pool)
        seen, rt = present(map_texture(q.x_deg, q.y_deg))
        log(SEARCH_CHECK, None, q.x_deg, q.y_deg, map_contrast, bool(seen), rt,
            "map: strong patch on the other side")

    def confirm_stop() -> bool:
        """Escape is often pressed by mistake: ask before stopping the whole test."""
        return backend.show_screen("Stop the whole test?\n\nY = yes, stop      "
                                   "N = no, go back", keys=["n", "y"]) == "y"

    map_progress: Dict[str, list] = dict(rounds=[])     # every round's edges, as they come

    def map_edges(cx: float, cy: float, guess: Optional[Oval] = None) -> List[dict]:
        """From a point inside the blind spot, step outward until the patch is seen
        2 of 3 times at one spot (1 Dec; blind_spot_edge_two_of_three off: twice
        running); the edge is half way back to the last miss.

        When to give up early (1 Dec): only when BOTH horizontal directions (0 and 180
        deg) are missed all the way out -- the blind spot is wider than tall, so a
        healthy eye always gives its left and right edges; a blind half of the field
        does not. Up or down failing with left and right found is a faint patch, not a
        blind area: the diagonals are added (as for any failed direction) and the oval
        is fitted from what was found. (The search's blind_spot_side_not_seen rule,
        from its strong checks near the +, can also stop the map before it starts.)

        26 Nov: each direction starts at blind_spot_map_start_deg and steps out by the
        coarse step; once seen twice, patches half way back (seen once is enough there)
        bring the edge to blind_spot_map_step_deg. Seen twice at the very start: walk
        inward by the step to the first miss. Right, up, left and down first; the
        diagonals only if one of those finds no edge (blind_spot_map_directions 8: all 8
        always). With a first oval (``guess``) each direction starts 1 deg inside its
        expected edge."""
        flashes = [0]
        step = settings.blind_spot_map_step_deg
        coarse = settings.blind_spot_map_coarse_step_deg
        top = settings.blind_spot_map_max_deg

        def show(angle: int, ux: float, uy: float, r: float, note: str = "",
                 count: bool = True):
            """One map patch at distance r; 'off' when it would leave the screen. Every
            6th counted patch is followed by a keep-pressing patch (the repeat of a seen
            spot is not counted, as before 26 Nov)."""
            x, y = round(cx + ux * r, 3), round(cy + uy * r, 3)
            if abs(x) > half_x - edge_room or abs(y) > half_y - edge_room:
                return "off"
            seen = flash(BLIND_SPOT_MAP, x, y, f"direction {angle}{note}")
            if count:
                flashes[0] += 1
                if flashes[0] % 6 == 0:
                    keep_pressing()
            return seen

        def refine(angle, ux, uy, missed: float, seen_at: float) -> float:
            """Halve the gap between a miss and a seen spot down to the step (with
            coarse steps only: stepping by the step itself, the edge is as before)."""
            while coarse > step + 1e-9 and seen_at - missed > step + 1e-9:
                mid = round((missed + seen_at) / 2.0 / step) * step
                if not missed < mid < seen_at:
                    mid = round((missed + seen_at) / 2.0, 6)
                got = show(angle, ux, uy, mid, ", half way back")
                if got is True:
                    seen_at = mid
                elif got is False:
                    missed = mid
                else:
                    break                                 # eye movement / off: stop here
            return (missed + seen_at) / 2.0

        def inward(angle, ux, uy, start: float) -> float:
            """Seen at the start: walk in by the step to the first miss."""
            seen_at, r = start, round(start - step, 6)
            while r >= step - 1e-9:
                got = show(angle, ux, uy, r, ", inward")
                if got is False:
                    return (r + seen_at) / 2.0
                if got is True:
                    seen_at = r
                r = round(r - step, 6)
            return seen_at / 2.0                          # the point found was missed

        def walk(angle: int, start: float, inside: float) -> Optional[float]:
            """The edge in one direction, or None (off the screen, or never seen)."""
            ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            last_missed, r = inside, start
            while True:
                seen = show(angle, ux, uy, r)
                if seen == "off":
                    return None                           # off the screen: no edge here
                confirmed = False
                if seen is True:
                    again = show(angle, ux, uy, r, ", again", count=False)
                    confirmed = again is True
                    if again is False and settings.blind_spot_edge_two_of_three:
                        confirmed = show(angle, ux, uy, r, ", third", count=False) is True
                if confirmed:
                    if r != start:
                        return refine(angle, ux, uy, last_missed, r)
                    if coarse > step + 1e-9:
                        return inward(angle, ux, uy, start)
                    # The old way (coarse step = step): with a guess, walk again from
                    # the usual start; without, the edge is half the start.
                    if start > settings.blind_spot_map_start_deg + 1e-9:
                        return walk(angle, settings.blind_spot_map_start_deg, 0.0)
                    return start / 2.0
                if seen is False:
                    last_missed = r
                if r >= top - 1e-9:
                    break
                r = round(min(r + coarse, top), 6)
            failed.add(angle)                             # missed all the way out
            return None

        def one(angle: int) -> dict:
            ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            start = settings.blind_spot_map_start_deg
            if guess is not None:
                expected = 1.0 / math.hypot(ux / guess[2], uy / guess[3])
                start = max(start, round((expected - 1.0) / step) * step)
            edge = walk(angle, start, max(0.0, start - coarse))
            out = dict(direction_deg=angle, edge_deg=edge,
                       xy=None if edge is None else [round(cx + ux * edge, 3),
                                                     round(cy + uy * edge, 3)])
            if edge is None:
                out["failed"] = ("missed all the way out" if angle in failed
                                 else "off the screen")
            return out

        edges: List[dict] = []
        failed: set = set()
        map_progress["rounds"].append(edges)
        if settings.blind_spot_map_directions == 8:
            order = list(range(0, 360, 45))
        else:
            order = [0, 90, 180, 270]
        k = 0
        while k < len(order):
            angle = order[k]
            k += 1
            if {0, 180} <= failed:
                # Both sides missed all the way out: not a blind spot but a blind area
                # (hemianopia on this side?). Stop: more would be minutes of misses.
                edges.append(dict(direction_deg=angle, edge_deg=None, xy=None,
                                  note="not tried: the area around looked blind"))
                continue
            edges.append(one(angle))
            if k == len(order) == 4 and any(e["xy"] is None for e in edges):
                order += [45, 135, 225, 315]              # one failed: add the diagonals
        return edges

    def centre_missed(x: float, y: float) -> bool:
        """The check: a strong patch at the centre, missed. With 3 or more checks one
        press is forgiven (people press by mistake now and then; a centre that can
        really be seen is seen nearly every time); an eye movement counts as a press."""
        n = settings.blind_spot_verify_repeats
        pressed = 0
        for i in range(n):
            if flash(BLIND_SPOT_VERIFY, x, y, f"check {i + 1}") is not False:
                pressed += 1
                if pressed > (1 if n >= 3 else 0):
                    return False
        return True

    def use_oval(oval: Oval) -> None:
        """Leave out this person's own blind-spot points; the checks go to its centre."""
        nonlocal kept, dropped, blind_spot_xy
        kept, dropped = split_by_oval(all_positions, oval)
        points[:] = make_points(kept)
        seeds[:] = [p for p in points if p.seed]
        blind_spot_xy = (oval[0], oval[1])

    def map_blind_spot() -> Tuple[Optional[Oval], str, List[dict]]:
        """Search, map the edges, fit the oval, check its centre."""
        search_blind_spot()
        found = search.get("found_xy")
        if search.get("blind_spot_side_not_seen"):
            # A blind half around the blind spot: no edge would ever be seen (minutes of
            # misses for nothing). Map the other eye, whose blind spot is on the seeing side.
            return None, "the blind spot's side looked blind (hemianopia?)", []
        if not found:
            return None, "no blind spot found by the search", []
        def edges_and_oval(cx, cy, guess=None):
            edges = map_edges(cx, cy, guess)
            got = [tuple(e["xy"]) for e in edges if e["xy"] is not None]
            sides = {e["direction_deg"] for e in edges
                     if e.get("failed") == "missed all the way out"}
            if {0, 180} <= sides:
                return edges, None, ("missed all the way out to the left and to the right: "
                                     "the area around the blind spot looks blind "
                                     "(hemianopia?)")
            need = 4 if len(edges) == 4 else BLIND_SPOT_MIN_EDGES
            if len(got) < need:
                return edges, None, (f"edges found in only {len(got)} of the {len(edges)} "
                                     "directions tried")
            oval = fit_blind_spot_oval(got)
            return edges, oval, ("" if oval is not None else "the edges make no oval")

        edges, oval, why = edges_and_oval(*found)
        if oval is None:
            return None, why, edges
        # The search's point can sit near an edge (the average position often does):
        # then map once more from the oval's centre, so every direction gets steps.
        if math.hypot(oval[0] - found[0], oval[1] - found[1]) > settings.blind_spot_remap_deg:
            first = edges
            edges, oval, why = edges_and_oval(oval[0], oval[1], oval)
            if oval is None:
                return None, why, first + edges
        if not all(BLIND_SPOT_MIN_HALF <= h <= BLIND_SPOT_MAX_HALF for h in oval[2:]):
            return None, (f"implausible size ({2 * oval[2]:.1f} x {2 * oval[3]:.1f} deg)"), edges
        if math.hypot(oval[0] - found[0], oval[1] - found[1]) > BLIND_SPOT_MAX_HALF:
            return None, "the oval's centre is far from the point found", edges
        if not centre_missed(oval[0], oval[1]):
            return None, "the oval's centre was seen", edges
        return oval, "", edges

    def locate_blind_spot() -> None:
        """This person's blind spot: a saved map whose centre is still missed, or a new
        map. Without one (not found, or a blind half of the field around it) the
        average box and position stay, and the map says why."""
        saved = {} if settings.blind_spot_map_every_session else (saved_blind_spot or {})
        if settings.blind_spot_map_every_session:
            blind_spot_map["fresh_every_session"] = True
        # Reused only if made with this same patch (stripes and size); a map without
        # that record, or made with the 1.5 c/deg map patch (a020a0f), is mapped again.
        same_stimulus = all(
            abs(float(saved.get(k, -1)) - float(v)) < 1e-6
            for k, v in (("map_cpd", settings.blind_spot_patch_cpd),
                         ("map_diameter_deg", settings.diameter_degrees),
                         ("patch_diameter_deg", settings.diameter_degrees)))
        if not same_stimulus and saved.get("status") in ("mapped", "reused"):
            blind_spot_map["saved_map_not_reused"] = "made with another patch"
            print("blind-spot map: saved map was made with another patch: mapping again",
                  flush=True)
        if (saved.get("status") in ("mapped", "reused") and saved.get("eye") == settings.eye
                and same_stimulus):
            cx, cy = saved["centre_xy"]
            if centre_missed(cx, cy):
                oval = (float(cx), float(cy), float(saved["half_width_deg"]),
                        float(saved["half_height_deg"]))
                blind_spot_map.update({k: v for k, v in saved.items() if k != "history"})
                blind_spot_map.update(status="reused", mapped_on=saved.get("mapped_on"),
                                      checked_on=time.strftime("%Y-%m-%d %H:%M"))
                use_oval(oval)
                return
            blind_spot_map["saved_map_failed_check"] = saved.get("mapped_on", "?")
        attempts, why, edges, oval = 0, "", [], None

        def record() -> None:
            blind_spot_map.update(
                participant_id=settings.participant_id, eye=settings.eye, attempts=attempts,
                edges=edges, patch_diameter_deg=settings.diameter_degrees, **map_stimulus,
                viewing_distance_mm=settings.viewing_distance_mm,
                step_deg=settings.blind_spot_map_step_deg,
                start_deg=settings.blind_spot_map_start_deg,
                coarse_step_deg=settings.blind_spot_map_coarse_step_deg,
                max_deg=settings.blind_spot_map_max_deg,
                directions=settings.blind_spot_map_directions,
                edge_rule=("seen 2 of 3" if settings.blind_spot_edge_two_of_three
                           else "seen twice running"),
                remap_deg=settings.blind_spot_remap_deg,
                map_patches=sum(r["kind"] == BLIND_SPOT_MAP for r in rows))

        while True:
            attempts += 1
            try:
                oval, why, edges = map_blind_spot()
            except Aborted:
                # Never lose what was done: the edges so far go into session.json.
                edges = [e for r in map_progress["rounds"] for e in r]
                record()
                blind_spot_map.update(status="aborted",
                                      reason="stopped (escape) during the blind-spot map",
                                      search=dict(search))
                raise
            if oval is not None or attempts >= 2:
                break
            print(f"blind-spot map: could not be mapped ({why}); {seen_key.upper()} = go on "
                  "with the standard blind spot (recommended)", flush=True)
            while True:
                key = backend.show_screen(
                    f"The blind spot could not be mapped: {why}.\n\n"
                    "Healthy eyes can miss the faint patch far out. Press "
                    f"{seen_key.upper()} to run the test with the standard blind spot "
                    "(recommended).\n\n"
                    "R = map again (first check the other eye is FULLY covered and the "
                    f"chin rest)\n{abort_key.upper()} = stop the test",
                    keys=[seen_key, "r", abort_key])
                if key != abort_key:
                    break
                if confirm_stop():
                    edges = edges or [e for r in map_progress["rounds"] for e in r]
                    record()
                    blind_spot_map.update(status="aborted", reason=f"not mapped ({why}); "
                                          "stopped on the could-not-map screen")
                    raise Aborted
            if key != "r":
                break
        record()
        if oval is None:
            blind_spot_map.update(status="not mapped: used the average", reason=why)
            return
        blind_spot_map.update(status="mapped", mapped_on=time.strftime("%Y-%m-%d %H:%M"),
                              centre_xy=[oval[0], oval[1]], half_width_deg=oval[2],
                              half_height_deg=oval[3])
        use_oval(oval)

    # -- the probe block: two flashes, the patch in one, at the blind spot -----------------
    probe_rows: List[dict] = []
    probe_status = [""]

    def probe_interval(tex: Texture, label: str) -> Tuple[bool, float]:
        """One marked flash; (eye stayed on the +, largest offset)."""
        if watching:
            wait_for_fixation()
        elif pending_settle[0] > 0:
            lead_in, pending_settle[0] = pending_settle[0], 0.0
            wait(lead_in)
        backend.show_message(label, settings.blind_spot_probe_cue_ms, fixation=fixation)
        counts["presentations"] += 1
        t_on = time.perf_counter()
        monitor.current()
        report = backend.present_train([tex], 0, stim_frames, fixation=fixation,
                                       response_keys=[abort_key])
        monitor.current()
        t_off = time.perf_counter()
        monitor.patch_shown(t_on, t_off)
        counts["dropped_frames"] += report.dropped_frames
        last_timing.clear()
        last_timing.update(report.timing_columns())
        if any(k == abort_key for k, _ in report.keys):
            raise Aborted
        if not watching:
            return True, float("nan")
        ok, worst, _ = judge_patch(monitor.between(t_on, t_off),
                                   settings.blind_spot_probe_tolerance_deg,
                                   max_out_frac=settings.fixation_break_max_out_frac)
        return ok, worst

    def ask(text: str, keys: Sequence[str]) -> str:
        key = backend.show_screen(text, keys=list(keys) + [abort_key])
        if key == abort_key:
            raise Aborted
        return key

    def run_probe() -> None:
        if not blind_spot_map.get("centre_xy"):
            probe_status[0] = "skipped: this person's blind spot was not mapped"
            return
        cx, cy = blind_spot_map["centre_xy"]
        strongest = float(db_range["strongest_contrast"])
        levels = [(float(db), strongest * from_db(float(db)))
                  for db in settings.blind_spot_probe_db_below_max]
        plan = ([("blind_spot", cx, cy, db, c) for db, c in levels
                 for _ in range(settings.blind_spot_probe_trials)] +
                [("control", -cx, cy, db, c) for db, c in levels
                 for _ in range(settings.blind_spot_probe_control_trials)])
        rng.shuffle(plan)
        ask("A short extra test.\n\nKeep looking at the  +  all the time.\n"
            "You will see '1', a flash, then '2', a flash.\n"
            "A patch is in ONE of the two flashes. Often you will not see it at all.\n\n"
            "Then press 1 or 2 for the flash it was in. If you saw nothing, GUESS.\n"
            "Then press Y if you saw anything at all, N if not.\n\n"
            f"Press {seen_key.upper()} to start.", [seen_key])
        need_settle(settings.resume_delay_ms)
        queue, repeats, done = list(plan), {}, 0
        while queue:
            item = queue.pop(0)
            location, x, y, db, contrast = item
            target = rng.choice((1, 2))
            ok_all, worst_all = True, float("nan")
            for interval in (1, 2):
                tex = (map_texture(x, y, contrast) if interval == target
                       else Texture(blank, centre))
                ok, worst = probe_interval(tex, str(interval))
                ok_all = ok_all and ok
                if not math.isnan(worst):
                    worst_all = worst if math.isnan(worst_all) else max(worst_all, worst)
                if interval == 1:
                    wait(settings.blind_spot_probe_gap_ms)
            answer = int(ask("Which flash had the patch?\n\n"
                             "1 = the first     2 = the second\n\n(Guess if you saw nothing.)",
                             ["1", "2"]))
            aware = ask("Did you see anything at all?\n\nY = yes     N = no", ["y", "n"]) == "y"
            need_settle(settings.resume_delay_ms)
            note = ""
            if not ok_all:
                note = FIXATION_BREAK
                if repeats.get(id(item), 0) < 2:
                    repeats[id(item)] = repeats.get(id(item), 0) + 1
                    queue.append(item)
                    note += " (tested again later)"
                if settings.fixation_feedback and settings.fixation_messages:
                    backend.show_message("Keep looking at the  +", 1000.0, fixation=fixation)
            row = dict(trial=len(probe_rows) + 1,
                       ms_from_start=int((time.perf_counter() - t0) * 1000),
                       location=location, x_deg=x, y_deg=y, db_below_max=db,
                       contrast=round(contrast, 5), target_interval=target, answer=answer,
                       correct=int(answer == target), aware=int(aware), gaze_ok=int(ok_all),
                       gaze_max_deg="" if math.isnan(worst_all) else round(worst_all, 2),
                       eye_distance_mm=distance_now(), note=note)
            probe_rows.append(row)
            if on_trial is not None:
                on_trial(dict(row, kind="blind_spot_probe"))
            done += 1
            every = settings.blind_spot_probe_break_every
            if every and done % every == 0 and queue:
                ask(f"Short break.  {done} done, {len(queue)} to go.\n\n"
                    f"Rest your eye and blink.\n\nPress {seen_key.upper()} to continue.",
                    [seen_key])
                need_settle(settings.resume_delay_ms)
        probe_status[0] = ("done" if watching else
                           "done WITHOUT an eye tracker: the eye position was not checked, "
                           "so answers at the blind spot may come from eye movements")

    practice_note: Dict[str, object] = {}
    visibility: Dict[str, object] = {}
    PRACTICE_MEDIUM_DB = 6.0           # the fainter practice patches: 6 dB (x0.25) below the strongest
    FEEDBACK_MS = 800.0

    def practice_trials_plan() -> List[Tuple[Optional[float], Optional[float], float]]:
        """(x, y, contrast) per practice trial; (None, None, 0) = a blank. Test points
        within strong_check_max_ecc_deg of the +, round the four quadrants, never in the
        blind spot (the grid's blind-spot points are not test points); about half at
        the strongest contrast, half 6 dB fainter; 1 blank (2 from 6 trials on)."""
        n = settings.practice_trials
        blanks = 0 if n < 2 else (1 if n < 6 else 2)
        strongest = float(db_range["strongest_contrast"])
        medium = strongest * from_db(PRACTICE_MEDIUM_DB)
        near = [p for p in points if math.hypot(p.x_deg, p.y_deg)
                <= settings.strong_check_max_ecc_deg + 1e-9]
        near = near or sorted(points, key=lambda p: math.hypot(p.x_deg, p.y_deg))[:4]
        quads: Dict[Tuple[bool, bool], List[PerimetryPoint]] = {}
        for p in near:
            quads.setdefault(p.quadrant, []).append(p)
        order = sorted(quads)
        rng.shuffle(order)
        plan = []
        for i in range(n - blanks):
            q = rng.choice(quads[order[i % len(order)]])
            plan.append((q.x_deg, q.y_deg, strongest if i % 2 == 0 else medium))
        plan += [(None, None, 0.0)] * blanks
        rng.shuffle(plan)
        return plan

    def practice_once(attempt: int) -> Dict[str, int]:
        """One practice round, with feedback after each trial."""
        got = dict(trials=0, seen=0, missed=0, blanks=0, blanks_pressed=0, eye_moved=0)
        for x, y, c in practice_trials_plan():
            blank_trial = x is None
            tex = Texture(blank, centre) if blank_trial else texture(x, y, c)
            seen, rt = present(tex)
            got["trials"] += 1
            if seen is None:
                got["eye_moved"] += 1
                feedback = "Please keep looking at the +"
            elif blank_trial:
                got["blanks"] += 1
                got["blanks_pressed"] += int(seen)
                feedback = "There was no patch that time" if seen else ""
            elif seen:
                got["seen"] += 1
                feedback = "Seen ✓"
            else:
                got["missed"] += 1
                feedback = "There was a patch: you missed it. That's OK, keep looking at the +"
            if feedback and not (seen is None and settings.fixation_feedback and watching):
                backend.show_message(feedback, FEEDBACK_MS, fixation=fixation)
            log(PRACTICE, None, x, y, c, bool(seen), rt,
                " ".join(v for v in (FIXATION_BREAK if seen is None else "",
                                     "blank" if blank_trial else "",
                                     f"attempt {attempt}",
                                     f"feedback: {feedback}" if feedback else "") if v))
        return got

    def practice_block(show_again: Optional[Callable[..., None]]) -> None:
        """The practice block (1 Dec, late), then a clear start of the real test. Passed
        unless 3 or more patches were missed or a blank was pressed twice: then the
        instructions again and one more round; failed again, the operator chooses.
        The main test's random numbers and counts are put back afterwards, so the
        practice never changes thresholds, the catch-trial rates or validity."""
        state, before = rng.getstate(), dict(counts)
        rounds: List[Dict[str, int]] = []

        def passed(r: Dict[str, int]) -> bool:
            return r["missed"] < 3 and r["blanks_pressed"] < 2

        rounds.append(practice_once(1))
        if not passed(rounds[-1]):
            practice_note["repeated"] = True
            if show_again is not None:
                show_again(again=True)
            rounds.append(practice_once(2))
        while not passed(rounds[-1]):
            key = backend.show_screen(
                "For the operator. Practice not passed: explain the task again.\n\n"
                f"{seen_key.upper()} = start anyway     R = practice again     "
                f"{abort_key.upper()} = stop", keys=[seen_key, "r", abort_key])
            if key == abort_key:
                if confirm_stop():
                    practice_note["operator_choice"] = "stopped"
                    raise Aborted
                continue
            if key == seen_key:
                practice_note["operator_choice"] = "started anyway"
                break
            practice_note["operator_choice"] = "practised again"
            rounds.append(practice_once(len(rounds) + 1))
        # Lab, 11 Dec: also after a passed practice the operator may repeat it (some
        # people only understand the task the second time).
        while show_again is not None:
            last = rounds[-1]
            key = backend.show_screen(
                "Practice finished.\n\nThe real test starts now. There will be no more "
                f"messages.\n\nPress {seen_key.upper()} to start.\n\n\n"
                f"(Operator: R = practise once more.  Last round: {last['seen']} seen, "
                f"{last['missed']} missed, {last['blanks_pressed']} false presses.)",
                keys=[seen_key, "r", abort_key])
            if key == abort_key:
                if confirm_stop():
                    raise Aborted
                continue
            if key != "r":
                break
            practice_note["operator_choice"] = "practised again (operator, after the end)"
            show_again(again=True)
            rounds.append(practice_once(len(rounds) + 1))
        dropped_frames = counts["dropped_frames"] - before["dropped_frames"]
        counts.clear()
        counts.update(before, dropped_frames=before["dropped_frames"] + dropped_frames)
        rng.setstate(state)
        practice_note.update(rounds=rounds, trials=sum(r["trials"] for r in rounds),
                             seen=sum(r["seen"] for r in rounds),
                             missed=sum(r["missed"] for r in rounds),
                             blanks_pressed=sum(r["blanks_pressed"] for r in rounds),
                             repeated=len(rounds) > 1, passed=passed(rounds[-1]))
        if show_again is not None:
            need_settle(settings.resume_delay_ms)

    def check_visibility() -> None:
        """Strong test patches (the test's own stripes, the strongest contrast) at 3 deg
        in the four quadrants and 9 deg left and right, before the map (1 Dec): blur
        (glasses too weak or missing, the patch on the wrong eye) shows here in a few
        seconds instead of minutes of failed map patches. All seen but one: go on.
        More missed on BOTH sides: an operator screen. Missed on one side only: that
        half may be blind (hemianopia) -- recorded, the test goes on."""
        c = float(db_range["strongest_contrast"])
        while True:
            results = []
            for x, y in VISIBILITY_PLACES:
                seen = None
                for _ in range(3):                    # an eye movement: show it again
                    seen, rt = present(texture(x, y, c))
                    log(VISIBILITY, None, x, y, c, bool(seen), rt,
                        FIXATION_BREAK if seen is None else "")
                    if seen is not None:
                        break
                results.append((x, y, seen is True))
            missed = [(x, y) for x, y, ok in results if not ok]
            both = any(x > 0 for x, _ in missed) and any(x < 0 for x, _ in missed)
            visibility.update(seen=len(results) - len(missed), shown=len(results),
                              missed=[list(m) for m in missed], contrast=round(c, 4),
                              attempts=int(visibility.get("attempts", 0)) + 1)
            if len(missed) <= 1:
                visibility["result"] = "passed"
                return
            if not both:
                visibility["result"] = "missed on one side only (a blind half?): went on"
                return
            visibility["result"] = "failed"
            while True:
                key = backend.show_screen(
                    f"VISIBILITY CHECK: {len(missed)} of {len(results)} strong patches near "
                    "the centre were missed.\n\nThe participant can't see the stripes near "
                    "the centre. Check glasses / lens power for "
                    f"{settings.viewing_distance_mm / 10:.0f} cm, the other eye's patch, "
                    "and the chin rest.\n\n"
                    f"R = repeat check     {seen_key.upper()} = go on anyway     "
                    f"{abort_key.upper()} = stop", keys=[seen_key, "r", abort_key])
                if key != abort_key:
                    break
                if confirm_stop():
                    raise Aborted
            if key == seen_key:
                visibility["operator_choice"] = "went on although the check failed"
                return

    monitor_started = False
    try:
        if watching:
            try:
                monitor.begin(backend, to_deg)
            except RuntimeError as e:
                raise SessionError(f"Fixation monitor ({settings.fixation_monitoring}): {e}")
            monitor_started = True
        if watching and show_instructions:
            check_display_area()
            if settings.check_eye_distance:
                if monitor.head_position() is not None:
                    position_head()
                else:
                    check_eye_distance()
            if monitor.calibration_supported and (settings.tracker_calibrate
                                                  or settings.tracker_validate):
                calibrate_and_validate()
                while settings.tracker_window_check and check_fixation_window():
                    calibrate_and_validate()          # C on the window check (11 Dec)
            else:
                check_gaze_at_start()
        # Setup only (Block 2) without a blind-spot search: Block 1's instructions would
        # make the person think Block 1 starts again (lab report 17 Nov), so none.
        def instructions(again: bool = False) -> None:
            practising = bool(settings.practice_trials) and not settings.setup_only
            key = backend.show_screen(
                ("Let's practise once more.\n\n" if again else "") +
                f"Cover your {'LEFT' if settings.eye == 'R' else 'RIGHT'} eye.\n\n" +
                (f"PRACTICE ROUND first ({settings.practice_trials} patches, they do not "
                 "count).\nAfter each one you will see whether you pressed correctly.\n\n"
                 if practising and not again else "") +
                "Keep looking at the central +  all the time.\n"
                "Striped patches will flash in different places.\n\n"
                f"Press {seen_key.upper()} as soon as you see one, even if it is faint.\n"
                "If you see nothing, do nothing.\n"
                "Blink just after you press, not while waiting.\n\n"
                f"Press {seen_key.upper()} to start.   ({pause_key.upper()} pauses, "
                f"{abort_key.upper()} stops at any time)",
                keys=[seen_key, abort_key])
            if key == abort_key:
                raise Aborted
            need_settle(settings.resume_delay_ms)

        if show_instructions and not (settings.setup_only and not settings.blind_spot_search):
            instructions()
        # Lab PC, 9 Dec: drift correction from here on (after calibration and validation,
        # which need raw gaze); eye tracker only. See FixationMonitor.enable_drift_correction.
        if (settings.fixation_monitoring == FIX_TRACKER
                and hasattr(monitor, "enable_drift_correction")):
            monitor.enable_drift_correction(True)
        if settings.practice_trials and not settings.setup_only:
            practice_block(instructions if show_instructions else None)

        if settings.visibility_check and not settings.setup_only:
            check_visibility()

        if settings.blind_spot_map and not settings.setup_only:
            locate_blind_spot()                 # search + map, or a saved map checked
            if settings.blind_spot_probe:
                run_probe()
        elif settings.setup_only or (settings.fixation_monitoring == FIX_BLIND_SPOT
                                     and p_blind_spot > 0):
            if settings.blind_spot_search:
                search_blind_spot()
            else:
                search.update(status="off: used the average position")

        last = None
        # Lab, 10 Dec (Aflah): the blind spot's centre tested in Block 1 too, by a Full
        # Threshold staircase like the others. Not in `points` (summary.csv, the grid,
        # Block 2 and neighbours never see it).
        bs_point: Optional[PerimetryPoint] = None
        mapped_oval = (blind_spot_map.get("status") in ("mapped", "reused")
                       and blind_spot_map.get("centre_xy"))
        if settings.blind_spot_centre_threshold and not settings.setup_only:
            if settings.strategy != FULL_THRESHOLD:
                blind_spot_map["centre_test"] = dict(status="off: Full Threshold only")
            elif not mapped_oval:
                blind_spot_map["centre_test"] = dict(status="not tested: no mapped blind spot")
            else:
                bx, by = blind_spot_xy
                bs_point = PerimetryPoint(-1, float(bx), float(by),
                                          FullThresholdLocation(ft_settings, ft_start,
                                                                renderable_floor=floor))

        def bs_pending() -> bool:
            return bs_point is not None and not bs_point.zest.finished()

        def bs_record() -> None:
            if bs_point is None:
                return
            z = bs_point.zest
            rec = dict(xy=[round(bs_point.x_deg, 3), round(bs_point.y_deg, 3)],
                       method="Full Threshold, like the grid points", start=bs_point.prior_source,
                       trials=sum(1 for r in rows if r["kind"] == BLIND_SPOT_CENTRE),
                       finished=z.finished())
            if z.finished():
                r = z.result()
                rec.update(termination=r.termination.value,
                           threshold_contrast=round(r.value, 5) if r.valid else None,
                           threshold_db=round(to_db(r.value), 2) if r.valid else None,
                           category=("not seen at maximum contrast"
                                     if r.termination is Termination.CEILING_NOT_SEEN else
                                     "seen" if r.valid else r.termination.value))
            blind_spot_map["centre_test"] = rec

        while not settings.setup_only:
            pending = [p for p in points if not p.zest.finished()]
            if not pending and not bs_pending():
                break
            pending_seeds = [p for p in seeds if not p.zest.finished()]
            if pending_seeds:
                pending = pending_seeds
            elif settings.strategy == FULL_THRESHOLD:
                # Growth pattern: grow outwards from finished points -- start a point
                # only once a neighbour is finished (points already started go on).
                ready = [p for p in pending if p.started or neighbours(p)]
                pending = ready or pending

            r = rng.random()
            high_candidates = [p for p in points if p.zest.finished() and p.zest.result().valid
                               and p.zest.result().value <= settings.high_catch_max_threshold]
            if r < p_blank:
                seen, rt = present(Texture(blank, centre))
                if seen is not None:
                    counts["blank"] += 1
                    counts["false_alarms"] += int(seen)
                log(BLANK, None, None, None, 0.0, bool(seen), rt,
                    FIXATION_BREAK if seen is None else ("FALSE_ALARM" if seen else ""))
            elif r < p_blank + p_high and high_candidates:
                p = rng.choice(high_candidates)
                seen, rt = present(texture(p.x_deg, p.y_deg, settings.high_contrast))
                if seen is not None:
                    counts["high"] += 1
                    counts["misses"] += int(not seen)
                log(HIGH, None, p.x_deg, p.y_deg, settings.high_contrast, bool(seen), rt,
                    FIXATION_BREAK if seen is None else ("" if seen else "MISS"))
            elif p_blind_spot > 0 and r < p_blank + p_high + p_blind_spot:
                bx, by = blind_spot_xy
                seen, rt = present(texture(bx, by, settings.blind_spot_contrast))
                if seen is not None:
                    counts["blind_spot"] += 1
                    counts["blind_spot_seen"] += int(seen)
                log(BLIND_SPOT, None, bx, by, settings.blind_spot_contrast, bool(seen), rt,
                    FIXATION_BREAK if seen is None else ("FIXATION_LOSS" if seen else ""))
            else:
                pool = list(pending)
                if bs_pending() and (bs_point.started or neighbours(bs_point)
                                     or not pending):
                    pool.append(bs_point)
                choices = [p for p in pool if p is not last] or pool
                p = rng.choice(choices)
                last = p
                if not p.started:
                    start_point(p)
                kind = (BLIND_SPOT_CENTRE if p is bs_point else
                        PROBE_TRIAL if p.zest.probing else
                        STAIRCASE_TRIAL if settings.strategy == FULL_THRESHOLD else ZEST_TRIAL)
                contrast = p.zest.next_level()
                seen, rt = present(texture(p.x_deg, p.y_deg, contrast), (p.x_deg, p.y_deg))
                if seen is None:
                    # The eye left the + (or blinked): the answer says nothing about this point.
                    log(kind, p, p.x_deg, p.y_deg, contrast, False, rt,
                        ("BLINK" if gaze_info.get("blink") else
                         "TRACKING_LOST" if gaze_info.get("tracking_lost") else FIXATION_BREAK)
                        + " (tested again later)")
                else:
                    if seen and not math.isnan(rt):
                        reaction_times.append(rt)
                    p.zest.record(seen)
                    note = p.zest.result().termination.value if p.zest.finished() else ""
                    if p.zest.finished() and needs_retest(p):
                        p.zest.reopen()
                        counts["retests"] += 1
                        note = "RETEST (far from expected)"
                    log(kind, p, p.x_deg, p.y_deg, contrast, seen, rt, note)
                if p is bs_point:
                    bs_record()

            counts["trials"] += 1
            if (settings.break_every_trials and counts["trials"] % settings.break_every_trials == 0
                    and any(not p.zest.finished() for p in points)):
                done = sum(p.zest.finished() for p in points)
                key = backend.show_screen(
                    f"Short break.  {done} of {len(points)} points finished.\n\n"
                    "Rest your eye and blink.\n"
                    "Keep the other eye covered.\n\n"
                    f"Press {seen_key.upper()} to continue.",
                    keys=[seen_key, abort_key])
                if key == abort_key:
                    raise Aborted
                check_after_break()
                need_settle(settings.resume_delay_ms)
    except Aborted:
        aborted = True
    finally:
        if monitor_started:
            monitor.end()
            # Lab report B6: tracker notifications, and how the tracker's clock was put on
            # ours (for lining gaze up with patches, and later with the EEG).
            if getattr(monitor, "events", None):
                gaze_check["tracker_events"] = list(monitor.events)
            drift = getattr(monitor, "drift_summary", lambda: None)()
            if drift:
                gaze_check["drift_correction"] = drift
            clock = getattr(monitor, "clock", None)
            if clock is not None and clock.offset_s is not None:
                gaze_check["tracker_clock"] = dict(
                    rule="sample time = tracker system time stamp + the smallest "
                         "(arrival - tracker time) over the last 1000 samples",
                    offset_s=round(clock.offset_s, 6))

    dists = [r["eye_distance_mm"] for r in rows if r.get("eye_distance_mm") not in ("", None)]
    if dists:
        gaze_check["eye_distance_during_test_mm"] = dict(
            mean=round(float(np.mean(dists)), 1), min=round(float(min(dists)), 1),
            max=round(float(max(dists)), 1), trials=len(dists),
            set_mm=settings.viewing_distance_mm)

    # SITA's post-processing: every estimate again, with the false-answer rates this
    # participant actually showed (blank presses + too-early presses; strong misses).
    post: Dict[str, float] = {}
    if settings.post_process and settings.strategy == SITA_FAST:
        fp_opportunities = counts["blank"] + counts["presentations"]
        fp = ((counts["false_alarms"] + counts["early_presses"]) / fp_opportunities
              if fp_opportunities else settings.zest.guess)
        fn = counts["misses"] / counts["high"] if counts["high"] else settings.zest.lapse
        guess = max(settings.zest.guess, min(fp, 0.3))
        lapse = max(settings.zest.lapse, min(fn, 0.3))
        for p in points:
            if p.zest.trials:
                p.zest.recompute(guess, lapse)
        post = dict(guess=round(guess, 4), lapse=round(lapse, 4))

    return PerimetryOutcome(
        settings=settings, points=points, dropped_points=dropped, trial_rows=rows,
        counts=counts, screen=screen, measured_refresh_hz=refresh,
        calibration_source=calibration.source, calibrated=calibration.calibrated,
        prior_table_source=(use_table.source if use_table is not None else no_table_note or
                            ("not used (pilot mode)" if settings.pilot_mode else "none")),
        aborted=aborted, started=started, duration_s=time.perf_counter() - t0,
        point_px={p.index: to_px(p.x_deg, p.y_deg) for p in points},
        patch_radius_px=radius_px, background_cd_m2=mean_luminance, post_processing=post,
        fixation_monitor=(monitor.describe() if watching else settings.fixation_monitoring),
        gaze_check=gaze_check,
        blind_spot_xy=(blind_spot_xy if (settings.fixation_monitoring == FIX_BLIND_SPOT
                                         or blind_spot_map.get("centre_xy")) else None),
        blind_spot_search=search,
        contrast_range=db_range,
        flat_field=flat_field_info(backend),
        blind_spot_map=blind_spot_map,
        probe_rows=probe_rows, visibility=visibility, practice=practice_note,
        probe_status=probe_status[0] or ("not run (aborted)" if settings.blind_spot_probe
                                         and aborted else ""),
        gaze_samples=([(round(t - t0, 4), None if g is None else round(g[0], 3),
                        None if g is None else round(g[1], 3)) for t, g in monitor.samples]
                      if watching else []))


# ------------------------------------------------------------------------------
# Results
# ------------------------------------------------------------------------------

def _sd(point: Optional[PerimetryPoint]):
    """ZEST's posterior SD for trials.csv / summary.csv; blank for a staircase."""
    if point is None or math.isnan(point.zest.posterior_sd):
        return ""
    return round(point.zest.posterior_sd, 4)


def categorise(outcome: PerimetryOutcome, p: PerimetryPoint,
               table: Optional[PriorTable] = None) -> str:
    """seen / weak / blind / not_finished, for the map.

    With a normal table, 'weak' means worse than the table's mean + 2 SD at that point.
    Without one it is the provisional fixed cut-off ``weak_contrast``.
    """
    if not p.zest.finished():
        return NOT_FINISHED
    r = p.zest.result()
    if r.termination is Termination.CEILING_NOT_SEEN:
        return BLIND
    if r.termination is Termination.FLOOR_ALWAYS_SEEN:
        return SEEN
    value_log = math.log10(r.value) if r.valid else p.zest.estimate_log
    if table is not None:
        entry = table.normal_range(outcome.settings.eye, p.x_deg, p.y_deg)
        if entry is not None:
            mean, sd = entry
            return WEAK if value_log > mean + 2.0 * sd else SEEN
    return WEAK if 10 ** value_log > outcome.settings.weak_contrast else SEEN


def stimulus_text(s) -> str:
    """The patch in a few words: "2° · 4 c/°" (from settings or a settings dict)."""
    get = (lambda k, d: s.get(k, d)) if isinstance(s, dict) else (lambda k, d: getattr(s, k, d))
    return f"{float(get('diameter_degrees', 2.0)):g}° · {float(get('spatial_frequency_cpd', 4.0)):g} c/°"


def table_cpd(table) -> float:
    """The stimulus a normal table was made with (tables before 1 Dec: all 4 c/deg)."""
    v = getattr(table, "spatial_frequency_cpd", None)
    return 4.0 if v is None else float(v)


def correction_text(c: Optional[dict]) -> str:
    """The correction worn, in a few words ("" when not recorded)."""
    c = c or {}
    worn = c.get("worn", "")
    if not worn:
        return ""
    if worn == "none":
        return "no correction"
    out = worn
    if c.get("lens_power_d") not in (None, ""):
        out += f" {c['lens_power_d']} D"
    rx = [c.get(k) for k in ("sphere_d", "cylinder_d", "axis_deg")]
    if rx[0] not in (None, ""):
        out += f" (Rx {rx[0]}" + (f" / {rx[1]} x {rx[2]}" if rx[1] not in (None, "") else "") + ")"
    return out


def summary_rows(outcome: PerimetryOutcome, table: Optional[PriorTable] = None) -> List[dict]:
    s = outcome.settings
    common = dict(participant=s.participant_id, eye=s.eye, pilot_mode=s.pilot_mode,
                  extent=s.extent, session_valid=outcome.valid,
                  method=STRATEGY_NAMES.get(s.strategy, ZEST),
                  correction=correction_text(s.correction), stimulus=stimulus_text(s))
    rows = []
    for p in outcome.points:
        r = p.zest.result()
        rows.append(dict(
            common, point=p.index, x_deg=p.x_deg, y_deg=p.y_deg,
            quadrant=p.quadrant_name,
            eccentricity_deg=round(math.hypot(p.x_deg, p.y_deg), 2),
            category=categorise(outcome, p, table),
            valid=r.valid,
            threshold_contrast=round(r.value, 5) if r.valid else "",
            threshold_log10=round(math.log10(r.value), 4) if r.valid else "",
            threshold_db=round(to_db(r.value), 2) if r.valid else "",
            estimate_contrast=round(10 ** p.zest.estimate_log, 5) if p.zest.trials else "",
            posterior_sd_log10=_sd(p) if p.zest.trials else "",
            trials=r.trials, termination=r.termination.value, note=r.note,
            seed_point=p.seed, retested=p.zest.retested,
            early_stop=p.zest.early_stop,
            starting_guess=p.prior_source,
            starting_guess_contrast=(round(10 ** p.zest.prior_centre_log, 5)
                                     if p.zest.prior_centre_log is not None else "")))
    return rows


#: Why a check failed, and what to do about it -- shown when a session is not valid.
FAILURE_REASONS = {
    "false_alarms": "Too many presses when nothing was shown (guessing). "
                    "Press only when you really see stripes.",
    "misses": "Strong, easy patches were missed (tired or not attending). "
              "Take a break before repeating.",
    "fixation": "The eye left the + too often (or blind-spot patches were seen). Check "
                "the other eye is FULLY covered, the chin rest, and the eye tracker "
                "calibration; remind the participant to keep looking at the +.",
    "completed": "The test was stopped before the end.",
}

#: Keys offered on the results screen by the runner.
OTHER_EYE_KEY, REPEAT_KEY, FINISH_KEY = "o", "r", "space"


def results_text(outcome: PerimetryOutcome, offer_keys: bool = False) -> str:
    c, s = outcome.checks, outcome.settings

    def rate(x: float) -> str:
        return "no trials" if math.isnan(x) else f"{100 * x:.0f}%"

    tick = {True: "ok", False: "FAILED"}
    lines = [
        ("STOPPED EARLY" if outcome.aborted else "Finished") +
        f"  |  {s.participant_id}  {s.eye} eye  |  {outcome.counts['trials']} trials, "
        f"{outcome.duration_s / 60:.1f} min",
        f"False presses {rate(outcome.false_alarm_rate)} [{tick[c['false_alarms']]}]   "
        f"Misses {rate(outcome.miss_rate)} [{tick[c['misses']]}]   "
        + (f"Eye left the + {rate(outcome.fixation_loss_rate)}" if s.watches_gaze else
         f"Blind-spot seen {rate(outcome.fixation_loss_rate)}") + f" [{tick[c['fixation']]}]",
    ]
    bs = outcome.blind_spot_search
    bm = outcome.blind_spot_map
    if bm.get("centre_xy"):
        x, y = bm["centre_xy"]
        lines.append(f"Blind spot {'re-checked (saved map)' if bm['status'] == 'reused' else 'mapped'}"
                     f": centre {abs(x):g} deg {'right' if x > 0 else 'left'}, "
                     f"{abs(y):g} deg {'below' if y < 0 else 'above'}; "
                     f"{2 * float(bm['half_width_deg']):.1f} x "
                     f"{2 * float(bm['half_height_deg']):.1f} deg; "
                     f"{len(outcome.dropped_points)} grid point(s) left out")
    elif bm.get("status"):
        lines.append(f"Blind spot NOT mapped ({bm.get('reason', '?')}): the average "
                     "position and box were used")
    for r in probe_summary(outcome.probe_rows):
        if r["location"] == "blind_spot":
            lines.append(f"Probe, blind spot, {r['db_below_max']:g} dB below max: "
                         f"{r['correct']}/{r['trials']} right (p {r['p_above_chance']:.3f}), "
                         f"said seen {r['said_seen']}")
    if outcome.probe_status and outcome.probe_status != "done":
        lines.append(f"Probe block: {outcome.probe_status}")
    if bm.get("status"):
        pass                                    # the map's line above says it all
    elif bs.get("status") == "found":
        x, y = bs["found_xy"]
        lines.append(f"Blind spot found at {abs(x):g} deg {'right' if x > 0 else 'left'}, "
                     f"{abs(y):g} deg {'below' if y < 0 else 'above'} the +")
    elif bs.get("status"):
        lines.append("Blind spot NOT found: checks used the average position")
    if bs.get("blind_spot_side_not_seen"):
        lines.append("Blind spot's side looked blind: the blind-spot checks cannot show "
                     "fixation for this eye")
    lines.append(describe_flat_field(outcome.flat_field))
    if outcome.valid:
        lines.append("SESSION VALID")
    else:
        lines.append("SESSION NOT VALID - repeat this eye")
        lines += [FAILURE_REASONS[k] for k, passed in c.items() if not passed]
    lines.append("Green = seen   yellow = weak   red = blind   (number = threshold: the contrast "
                 "seen about 6 times in 10)")
    other = "LEFT" if s.eye == "R" else "RIGHT"
    lines.append(f"SPACE = finish     O = test the {other} eye now     R = repeat this eye"
                 if offer_keys else "Press SPACE to finish.")
    return "\n".join(lines)


_MAP_COLOURS = {SEEN: "#1D9E75", WEAK: "#EF9F27", BLIND: "#D85A30", NOT_FINISHED: "#888780"}


def _layout(outcome: PerimetryOutcome) -> Tuple[List[float], List[float]]:
    """Columns (x, left to right) and rows (y, top to bottom) of the grid.

    Maps are drawn as an even grid of these, not at true degrees: the rows at +1 and
    -1 deg are only 2 deg apart and would overlap. Labels give the true degrees.
    """
    xs = sorted({p.x_deg for p in outcome.points} | {float(x) for x, _ in outcome.dropped_points})
    ys = sorted({p.y_deg for p in outcome.points} | {float(y) for _, y in outcome.dropped_points},
                reverse=True)
    return xs, ys


def _label(outcome: PerimetryOutcome, p: PerimetryPoint, cat: str) -> str:
    r = p.zest.result()
    if r.valid:
        return f"{100 * r.value:.0f}%" if r.value >= 0.095 else f"{100 * r.value:.1f}%"
    return {BLIND: "blind", NOT_FINISHED: "-"}.get(cat, "faint")


def results_marks(outcome: PerimetryOutcome, table: Optional[PriorTable] = None) -> List[Mark]:
    """The map on the stimulus screen: one circle per point, on an even grid below the
    text, left/right and up/down as in the field."""
    xs, ys = _layout(outcome)
    w, h = outcome.screen.resolution_x, outcome.screen.resolution_y
    # Symmetric about the screen centre, so the fixation cross the backend draws there
    # sits exactly between the middle columns and rows -- where fixation really was.
    left, right, top, bottom = 0.06 * w, 0.94 * w, 0.22 * h, 0.78 * h
    step_x = (right - left) / max(1, len(xs) - 1)
    step_y = (bottom - top) / max(1, len(ys) - 1)
    radius = 0.22 * min(step_x, step_y)
    marks = []
    for p in outcome.points:
        cat = categorise(outcome, p, table)
        centre = (left + xs.index(p.x_deg) * step_x, top + ys.index(p.y_deg) * step_y)
        marks.append(Mark(centre, radius, _label(outcome, p, cat), _MAP_COLOURS[cat]))
    for x, y in outcome.dropped_points:
        centre = (left + xs.index(float(x)) * step_x, top + ys.index(float(y)) * step_y)
        marks.append(Mark(centre, radius, "blind spot", "lightgrey"))
    return marks


def _meta(outcome: PerimetryOutcome) -> dict:
    """What session.json holds about the run (also what the maps' headings use)."""
    s = outcome.settings
    return dict(
        kind="perimetry", started=outcome.started, duration_s=round(outcome.duration_s, 1),
        aborted=outcome.aborted, session_valid=outcome.valid, checks=outcome.checks,
        false_alarm_rate=outcome.false_alarm_rate, miss_rate=outcome.miss_rate,
        fixation_loss_rate=outcome.fixation_loss_rate, counts=outcome.counts,
        fixation_monitor=outcome.fixation_monitor, gaze_check=outcome.gaze_check,
        measured_refresh_hz=outcome.measured_refresh_hz,
        frame_timing=frame_timing_summary(outcome.trial_rows, outcome.measured_refresh_hz,
                                          asked_ms=s.stimulus_ms),
        db_formula=DB_FORMULA,
        screen=dict(resolution=[outcome.screen.resolution_x, outcome.screen.resolution_y],
                    width_mm=outcome.screen.width_mm, height_mm=outcome.screen.height_mm,
                    viewing_distance_mm=outcome.screen.viewing_distance_mm,
                    field_degrees=[outcome.screen.field_degrees_x,
                                   outcome.screen.field_degrees_y]),
        calibration=dict(source=outcome.calibration_source, calibrated=outcome.calibrated),
        strategy=STRATEGY_NAMES.get(s.strategy, s.strategy),
        background_cd_m2=round(outcome.background_cd_m2, 3),
        dithering=s.dithering,
        flat_field=outcome.flat_field or dict(NO_FLAT_FIELD),
        early_press_rate=outcome.early_press_rate,
        post_processing=outcome.post_processing,
        prior_table=outcome.prior_table_source,
        blind_spot_grid_points_dropped=outcome.dropped_points,
        blind_spot=dict(used_xy=(list(outcome.blind_spot_xy) if outcome.blind_spot_xy
                                 else None),
                        average_xy=list(blind_spot_position(s)),
                        search=outcome.blind_spot_search,
                        map=outcome.blind_spot_map),
        stimulus=stimulus_text(s),
        visibility_check=outcome.visibility,
        practice=outcome.practice,
        correction=dict(s.correction or {}),
        blind_spot_probe=dict(status=outcome.probe_status,
                              summary=probe_summary(outcome.probe_rows)),
        grid=s.extent,
        contrast_range=outcome.contrast_range,
        honest_limits=[
            "Timing is software self-report, not photodiode-validated.",
            "Contrast is nominal unless the luminance scale was photometer-measured.",
        ],
        settings=dataclasses.asdict(s),
    )


def draw_map(outcome: PerimetryOutcome, path: pathlib.Path,
             table: Optional[PriorTable] = None) -> pathlib.Path:
    """The grid map as a picture (see ``maps.draw_grid_map``)."""
    from specvis.procedure import maps
    rows = summary_rows(outcome, table)
    meta = json.loads(json.dumps(_meta(outcome), default=str))
    return maps.draw_grid_map(rows, path, meta=meta)


def write_outputs(outcome: PerimetryOutcome, directory: pathlib.Path,
                  table: Optional[PriorTable] = None) -> pathlib.Path:
    """trials.csv, summary.csv, session.json, map.png (grid) and contour_map.png, and
    gaze.csv when gaze was watched. Returns the folder."""
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    def write_csv(name: str, rows: Sequence[dict]) -> None:
        if not rows:
            return
        with (directory / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv("trials.csv", outcome.trial_rows)
    if outcome.gaze_samples:
        write_csv("gaze.csv", [dict(seconds=t, x_deg="" if x is None else x,
                                    y_deg="" if y is None else y)
                               for t, x, y in outcome.gaze_samples])
    write_csv("summary.csv", summary_rows(outcome, table))
    write_csv("blind_spot_probe.csv", outcome.probe_rows)
    write_csv("blind_spot_probe_summary.csv", probe_summary(outcome.probe_rows))
    (directory / "session.json").write_text(
        json.dumps(_meta(outcome), indent=2, default=str) + "\n", encoding="utf-8")
    from specvis.procedure import maps
    maps.save_session_maps(directory)          # map.png and contour_map.png
    return directory
