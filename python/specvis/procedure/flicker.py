"""Blocks 2 and 3, flicker perimetry (Aflah's design, 5 Dec 2026; split 6 Dec).

Block 1 (the static perimetry) stays as it is. Blocks 2 and 3 are perimetries of their
own with **flickering** stripes: at every spot of the person's Block 1 map, a Full
Threshold (4-2) staircase runs **for each frequency** of the block -- Block 2: 30 and
40 Hz (the professors' priority), Block 3: 6, 10 and 20 Hz -- all interleaved in a random
order, so the block's frequencies are mixed (against neural suppression). The result is
one threshold map per frequency.

**The natural blind spot is tested too** (Aflah, 6 Dec; healthy people and patients): its
spots start at the highest contrast and are mapped like the others; overall.csv counts
them apart (``blind_spot_seen``) and leaves them out of the mean dB.

**Stopped early**: everything done so far is saved and mapped (spots whose staircase did
not end show as "not finished"). :func:`continue_settings` reads a stopped run back, and
``run_flicker(..., resume_rows=...)`` replays its answers into the staircases and goes on
where it stopped, saving everything (old and new trials) in a new folder.

**Default since 7 Dec: forced choice with a 2-down-1-up staircase** (Aflah: 2 right in a
row -> 2 dB fainter, 1 wrong -> 2 dB stronger, 1 dB after the first reversal -- contrast
x1.585 then x1.259, which Aflah wrote "4 then 2" in the app's old 20 log10 dB; stop after 8
reversals, threshold = mean of the last 6, ~71 % correct; see
:mod:`specvis.threshold.updown`). It starts at the strongest contrast and 3 wrong answers
there end it as "not seen at maximum" (our suggestions, so a spot blind to one frequency
is not missed). The ZEST below remains an option.

**Quick 2-down-1-up (default since 11 Dec; user: "as little time as possible")**: same
steps, but on the way down from the strongest contrast ONE right answer is enough for the
next step until the first wrong one; 6 reversals, threshold = mean of the last 4; a
threshold within 2 dB of the strongest contrast counts as "not seen at maximum". Simulated
people: ~26 answers per seen spot instead of ~38 (+-2.4 dB instead of +-1.9; blind spots
found ~90 % instead of ~93-95 %). ``quick=False`` = the 7 Dec rule. Our suggestion; Aflah
to confirm.

**Aflah, 16 Dec 2026 (default since then)**: Block 2/3 = "4-2 dB 2 up 1 down": two right
in a row -> 4 dB fainter, one wrong -> 4 dB stronger, 2 dB after the first reversal -- the
same dB and steps as Block 1's 4-2 (contrast x2.512 then x1.585). Two right answers are
always needed for a step (no quick 1-right descent). The quick stop rule stays (6
reversals, mean of the last 4; within 2 dB of the strongest = not seen): Aflah's message
gave no stop rule.

**Aflah, 17 Dec 2026**: stop after 2 reversals (threshold = mean of the two), and start
each staircase at the spot's Block 1 threshold (spots Block 1 did not see: at the
strongest contrast). Simulated (lab, 17 Dec, 2.1 s/trial): Block 2 ~16 min, Block 3 ~23
min, 77 % of thresholds within 3 dB of the true value; ~14 of 88 visible spot x
frequency wrongly "not seen" (from the strongest: ~7).

**Wrong flicker speed (11 Dec)**: every train's real rate is computed from its own frame
times. A train more than 1 Hz (or 5 %, whichever is smaller; 16 Dec) off does not count (note WRONG_RATE) and its staircase is
not moved, so it is shown again later; 5 in a row stop the block and ask the operator
(ESC = stop, SPACE = count them anyway, WRONG_RATE_COUNTED). The lab PC's frames slow
down after on-screen text (30 Hz ran at ~22 Hz), so this keeps such trials out of the
thresholds. The times are the software's own report, not a photodiode.

**Forced choice with ZEST** (Aflah, 6 Dec: "forced choice ... response
window until they respond"; "go with ZEST"). The stripes are horizontal or vertical; the
person must ALWAYS answer, LEFT arrow = horizontal, UP arrow = vertical, guessing if
they saw nothing, and the next trial waits for the answer (no time limit). A guess is right
half the time, so a 4-2 staircase cannot be used ("right = seen" would let lucky guesses
walk it down). Each spot x frequency runs a **ZEST** search instead (King-Smith et al.
1994) whose model knows the 50 % guess rate: the threshold is the contrast answered right
about 80 % of the time. It starts from the spot's Block 1 threshold, stops after
``zest_max_trials`` answers (or sooner when precise), and stops as "not seen at maximum"
once the evidence says the threshold is at the top of the range (blind areas: ~5-6
answers). No catch trials in this mode (a blank trial would only force a guess).

``method = "4-2 (answer or skip)"`` keeps the earlier task: answer only if seen (nothing =
not seen), a right answer = seen, a Full Threshold 4-2 staircase, 1.2 s answer window.

**Practice** (Aflah, 6 Dec: "easy practice near fovea with feedback"): before the block,
rounds of ``practice_trials`` strong patches 3 deg from the +, with "Right" / "Wrong" after
each answer; the operator repeats a round when fewer than ``practice_pass`` were right.
Practice trials go to practice.csv, never into the staircases.

**Orientation**: each staircase alternates horizontal / vertical from one presentation to
the next (the first one random), so one contrast is never shown in both directions --
orientation is not what the study measures (Aflah, 5 Dec).

**Flicker**: ``on/off`` (default; Aflah, 5 Dec: "no reversal ... flickering the
pattern" -- stripes, then plain background) counts **cycles per second**: frames per
half = refresh / (2 Hz). ``reversal`` (the proposal's pattern reversal, black and white
swap places) counts **reversals per second**: frames per reversal = refresh / Hz. Frames are whole numbers, so
a rate the screen cannot divide becomes the nearest it can (240 Hz: 38 -> 40). Both the
asked-for and the shown rate are written to every row.

**Start of each staircase**: the spot's Block 1 threshold contrast; spots Block 1 did not
see (and try-out spots without a map) start at the highest contrast, where two "not seen"
end the staircase as "not seen at maximum" after 2 patches.

Every trial: a random gap of 400-500 ms (Aflah, 6 Dec), the patch for 0.5 s; an answer
while the patch is up counts too. Forced choice: then wait for the answer. 4-2: 1.2 s more
to answer, every trial the same length; blank **catch trials** mixed in. Only the first
answer counts; a press sooner than 250 ms after onset is ignored (ANTICIPATION). With the
eye tracker, a patch during which the eye left the + does not count and is shown again
later at the same contrast (its staircase is not moved), so no trial is lost.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import pathlib
import random
import statistics
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

from ..core.flatfield import NO_FLAT_FIELD, describe as describe_flat_field
from ..core.gabor import GaborParameters, minimum_renderable_contrast, render_brightness
from ..core.geometry import PhysicalScreen
from ..core.luminance import LuminanceCalibration
from ..stimulus.backend import StimulusBackend, Texture, frame_timing_summary
from ..threshold.base import Termination
from ..core.contrast_db import DB_SCALE, FORMULA as DB_FORMULA, to_db
from ..threshold.full_threshold import FullThresholdLocation, FullThresholdSettings
from ..threshold.updown import UpDownLocation, UpDownSettings
from ..threshold.zest import ZestLocationThreshold, ZestSettings
from .block2 import (ANSWER_KEYS, BLIND_SPOT, HORIZONTAL, NOT_SEEN, ORIENTATION_DEG,
                     THRESHOLD, VERTICAL, Block2Settings, Place, _pct, _write_csv,
                     load_block1, patch_differences, settings_from_block1)
from .fixation import (FIX_NONE, FIX_TRACKER, FixationMonitor, LiveFixation, gaze_offset_now, judge_patch,
                       monitor_for)
from .perimetry import (background_for, default_calibration, eye_lost_text, flat_field_info,
                        run_perimetry)
from .session import Aborted, SessionError

REVERSAL, ON_OFF = "reversal", "on/off"
FLICKERS = (REVERSAL, ON_OFF)
#: Aflah (6 Dec): the frequencies in two blocks, each mixed at random within the block.
#: Block 2 = 30 and 40 Hz (the professors' priority; 40 instead of 38, which a 240 Hz
#: screen cannot show), Block 3 = 6, 10 and 20 Hz.
BLOCK2_FREQUENCIES = (30.0, 40.0)
BLOCK3_FREQUENCIES = (6.0, 10.0, 20.0)
DEFAULT_FREQUENCIES = BLOCK2_FREQUENCIES
FREQUENCIES_OF_BLOCK = {2: BLOCK2_FREQUENCIES, 3: BLOCK3_FREQUENCIES}
CATCH = "catch"
#: The two ways to run a flicker block (see the module notes).
UPDOWN_FC = "2-down-1-up (forced choice)"
ZEST_FC, STAIRCASE_42 = "ZEST (forced choice)", "4-2 (answer or skip)"
METHODS = (UPDOWN_FC, ZEST_FC, STAIRCASE_42)
FORCED_CHOICE = (UPDOWN_FC, ZEST_FC)
#: Typical presentations per staircase (our estimate, for the time shown to the
#: operator): 4-2 ~7 (one staircase plus, often, the second); forced-choice ZEST 12 at
#: seen spots, ~7 at blind ones (simulated people, 6 Dec) -- 12 keeps the estimate on the
#: safe side for a healthy eye.
TYPICAL_PRESENTATIONS = 7
TYPICAL_PRESENTATIONS_ZEST = 12
#: 2-down-1-up from the strongest contrast, 8 reversals: ~32 at seen spots, ~10 at blind
#: ones (simulated people, 7 Dec); 32 keeps the estimate on the safe side.
TYPICAL_PRESENTATIONS_UPDOWN = 32
#: The quick 2-down-1-up (default since 11 Dec): ~26 at seen spots, ~11 at blind ones.
TYPICAL_PRESENTATIONS_QUICK = 8      # 17 Dec: 2 reversals, from Block 1 (was 26)
#: The quick 2-down-1-up (user, 11 Dec: "as little time as possible"). Simulated people
#: (2400 seen spots, 750 blind; slope 3.5, lapse 3 %): the 7 Dec rule needs ~38 answers
#: per seen spot (+-1.9 dB, blind spots found 95 %); the quick one ~26 (-32 %; +-2.4 dB,
#: +0.5 dB bias, blind spots found ~90 %). Our suggestion; Aflah to confirm.
QUICK_REVERSALS, QUICK_USE_LAST, QUICK_NEAR_TOP_DB = 2, 2, 2.0   # Aflah 17 Dec (was 6, 4)
#: Blink repeats per staircase (as Block 1's MAX_BLINK_REPEATS): then a wrong answer stands,
#: so a spot that is never seen still ends.
BLINK_REPEATS_PER_TRACK = 3
#: Wrong flicker speed (11 Dec): a train whose real rate (from its own frame times) is
#: off by more than this does not count and is shown again later; this many in a row
#: stop the block and ask the operator (the lab PC's frames slow down after text).
RATE_TOLERANCE_HZ = 1.0
#: 16 Dec 2026 (lab): ... and at most this % of the frequency, whichever is smaller. 1 Hz
#: alone is 17 % at 6 Hz (a 6 Hz train measured 5.3-5.4 Hz on the lab PC still counted);
#: 5 % makes it 6 Hz +-0.3, 10 Hz +-0.5, 20-40 Hz +-1 as before.
RATE_TOLERANCE_PCT = 5.0
RATE_STOP_AFTER = 5

#: Lab PC timing test, 11 Dec (Intel UHD 630, 240 Hz): with the flat-field ON every
#: frequency played within ~0.1 Hz (median), even after text. With it OFF, after text,
#: frames took 5.7 ms: 30 Hz played as ~22 Hz and 40 Hz as ~29 Hz. So Blocks 2/3 do not
#: start on the real screen without a flat-field map.
FLAT_FIELD_NEEDED = ("Blocks 2/3 need a flat-field map (Step 2). Without it the lab PC "
                     "shows the flicker too slowly (11 Dec test: 30 Hz played as 22 Hz).")
#: Forced choice: the answer typically comes this long after the patch ends (our
#: estimate, to check on the first runs).
TYPICAL_ANSWER_MS = 750.0
PRACTICE = "practice"


@dataclass
class FlickerSettings(Block2Settings):
    """Block 2's screen, seating, places and timing (see block2.Block2Settings), plus the
    flicker perimetry's own choices. ``phases``, ``repeats``, ``forced_choice`` and
    ``awareness_rating`` of Block2Settings are not used here."""
    frequencies: Tuple[float, ...] = DEFAULT_FREQUENCIES
    flicker: str = ON_OFF
    #: Which block this is (2 = 30/40 Hz, 3 = 6/10/20 Hz): names screens and outputs.
    block: int = 2
    #: 2-down-1-up forced choice (default, Aflah 7 Dec), forced-choice ZEST, or the
    #: earlier 4-2 answer-or-skip.
    method: str = UPDOWN_FC
    #: Aflah (6 Dec): 0.5 s patch; gap 400-500 ms ("0.5-0.8 looks long"). The 1.2 s
    #: answer window (``response_ms``) is used only by 4-2; forced choice waits.
    train_ms: float = 500.0
    iti_min_ms: float = 400.0
    iti_max_ms: float = 500.0
    #: The natural blind spot IS tested here (Aflah, 6 Dec), in healthy people and
    #: patients: the hypothesis is that in a blind area some frequencies may be seen and
    #: others not, so the natural blind spot is tested at every frequency too. With a
    #: Block 1 map these are the grid spots Block 1 left out (24-2: (15, -3) and
    #: (15, +3) on the temporal side); they start at the highest contrast.
    blind_spot: bool = True
    #: Catch trials as a share of the patches, 4-2 only (our suggestion: 5 %; Block 1's
    #: rate). Forced choice has none: a blank trial would only force a guess.
    catch_fraction: float = 0.05
    #: The Full Threshold staircase (contrast dB = 10 log10(1/C): steps 4 then 2 = contrast
    #: x2.512 then x1.585, the Humphrey 4-2; written 8-4-8 before 8 Dec, same patches).
    coarse_step_db: float = 4.0
    fine_step_db: float = 2.0
    retest_db: float = 4.0
    max_presentations: int = 30
    #: dB per factor of 10 in contrast (core.contrast_db): 10 since 8 Dec 2026. Saved in
    #: session.json, so a stopped run from before (20 x log10, no db_scale) is never
    #: continued with its dB numbers misread.
    db_scale: float = DB_SCALE
    #: Start each staircase at the spot's Block 1 threshold (off: at the highest contrast).
    start_from_block1: bool = True
    #: Forced-choice ZEST (our suggestion, from simulated people on 6 Dec: 12 answers give
    #: about +-4 dB, no bias). Weibull slope 3.5 (QUEST's usual), guess 50 % (two
    #: directions), lapse 3 %; prior: Block 1's threshold, SD 7 dB, 20 % flat; the first
    #: 2 patches at the maximum, and up to 6 more answers when the result is within 6 dB
    #: (20 log10; 3 dB today) of the maximum. dB here are 10 log10 since 8 Dec: the SDs
    #: were 3 and 14 in 20 log10 dB -- the same in log10 contrast (0.15 and 0.7). A spot Block 1 saw but that is blind to a frequency is then called
    #: "not seen at maximum" ~80-90 % of the time (95 % when Block 1 did not see it either);
    #: a seen spot is called that <= 4 % of the time, near the maximum.
    zest_max_trials: int = 12
    zest_min_trials: int = 6
    zest_sd_stop_db: float = 1.5
    zest_prior_sd_db: float = 7.0
    zest_first_at_max: int = 2
    zest_extra_near_top: int = 6
    #: 16 Dec 2026 (Aflah): the person may fall asleep. When the eye tracker has not seen
    #: the tested eye for this long -- between patches, during a patch, or while the
    #: forced choice waits for an answer -- the block pauses (not stops) and tells the
    #: operator. 0 = never. Only with an eye tracker. Same rule as Block 1's.
    eye_lost_pause_s: float = 10.0
    #: 16 Dec 2026 (lab): the + as in Block 1. With an eye tracker it turns red while the
    #: eye is off it, and the next patch waits until the eye has been back on the + for
    #: fixation_hold_ms; after eye_lost_pause_s off the + (eye seen) the block pauses for
    #: the operator. The answer wait shows red too. Off = the + stays white.
    fixation_feedback: bool = True
    fixation_hold_ms: float = 200.0
    fixation_dropout_ms: float = 100.0
    fixation_colour: str = "white"
    fixation_off_colour: str = "red"
    #: 16 Dec 2026 (lab): after each patch the + turns this colour = "answer now", with no
    #: text to read (reading moved the eye off the +). "" = no cue.
    answer_cue_colour: str = "green"
    #: 16 Dec 2026 (lab, as Block 1's blink_min_ms): a gap in the tracked eye of at least
    #: this long during a patch that was answered WRONG = the patch may have fallen in a
    #: blink: the trial is not counted and is shown again later (at most
    #: BLINK_REPEATS_PER_TRACK times per spot and frequency; then a wrong answer stands).
    #: A right answer always counts. 0 = off. Eye tracker only.
    blink_min_ms: float = 100.0
    #: 16 Dec 2026 (lab, as Block 1's, 10 Dec): after a break -- the pause between Block 1
    #: and 2 (or 2 and 3) and each short break -- 1 s at the +; when the gaze is more than
    #: this far from it, or the eye is not tracked, the operator is told (the head may have
    #: moved): SPACE = go on, R = check again, C = calibrate again. 0 = no check.
    break_gaze_check_deg: float = 1.5
    #: 19 Dec 2026 (Aflah): when this block follows another in the same session (Blocks
    #: 1 + 2, 1 + 2 + 3), calibrate the eye tracker again at its start: the person rested
    #: and moved during the pause. False = only the 1 s gaze check.
    recalibrate_between_blocks: bool = True
    zest_slope: float = 3.5
    zest_lapse: float = 0.03
    zest_blind_prob: float = 0.8
    #: Practice before the block (Aflah, 6 Dec): rounds of this many strong patches at
    #: ``practice_ecc_deg`` from the +, with feedback; fewer than ``practice_pass`` right
    #: -> the operator may repeat the round (our suggestion: 8, 6, 3 deg). 0 = none.
    practice_trials: int = 8
    practice_pass: int = 6
    practice_ecc_deg: float = 3.0

    #: 2-down-1-up (Aflah, 7 Dec): 2 right in a row -> one step fainter, 1 wrong -> one step
    #: stronger, the smaller step after the first reversal. Aflah wrote "4 dB then 2 dB"
    #: when the app's dB was 20 log10; since 8 Dec (10 log10) the same patches are 2 then
    #: 1 dB (contrast x1.585 then x1.259). Keeping these steps is Aflah's open question. Stop after 8
    #: reversals, threshold = mean of the last 6 (user's choice, 7 Dec; ~71 % correct).
    #: Our suggestions, from simulated people: start at the strongest contrast (from Block
    #: 1's threshold a spot blind to one frequency was found "not seen" only ~45 % of the
    #: time; from the top ~93 %) and 3 wrong at the strongest = "not seen at maximum".
    ud_coarse_db: float = 4.0          # Aflah, 16 Dec 2026 (was 2 then 1)
    ud_fine_db: float = 2.0
    ud_reversals: int = 8
    ud_use_last: int = 6
    ud_max_trials: int = 60
    ud_wrong_at_max: int = 3
    ud_start_at_max: bool = False      # Aflah 17 Dec: start at the Block 1 threshold
    #: Quick 2-down-1-up (default since 11 Dec, to save time; see QUICK_REVERSALS):
    #: one right answer per step on the way down until the first wrong one, stop after
    #: 6 reversals (mean of the last 4), and a threshold within 2 dB of the strongest
    #: contrast = "not seen at maximum". Off = the 7 Dec rule (ud_reversals, ud_use_last).
    quick: bool = True
    #: The quick 1-right descent (11 Dec). Off since Aflah's 16 Dec rule: always 2 right.
    ud_quick_descent: bool = False
    #: The real flicker rate of every train is checked (see RATE_TOLERANCE_HZ); 0 = off.
    rate_tolerance_hz: float = RATE_TOLERANCE_HZ
    #: ... and at most this % of the frequency (whichever is smaller); 0 = Hz limit only.
    rate_tolerance_pct: float = RATE_TOLERANCE_PCT

    def rate_limit_hz(self, hz: float) -> float:
        """How far a train's real rate may be from ``hz`` and still count."""
        limit = self.rate_tolerance_hz
        if self.rate_tolerance_pct > 0 and hz > 0:
            limit = min(limit, self.rate_tolerance_pct / 100.0 * hz)
        return limit

    @property
    def forced_choice_zest(self) -> bool:
        return self.method == ZEST_FC

    @property
    def must_answer(self) -> bool:
        """Forced choice: every patch must be answered (2-down-1-up or ZEST). (Block 2's
        own ``forced_choice`` field is not used by the flicker blocks.)"""
        return self.method in FORCED_CHOICE

    @property
    def catch_used(self) -> float:
        """The catch-trial share actually used (forced choice: none)."""
        return 0.0 if self.must_answer else self.catch_fraction

    def validate(self, refresh_hz: Optional[float] = None) -> None:
        if self.eye not in ("L", "R"):
            raise SessionError("the flicker test tests one eye (L or R)")
        if self.block not in FREQUENCIES_OF_BLOCK:
            raise SessionError("the flicker block must be 2 or 3")
        if not self.frequencies or any(f <= 0 for f in self.frequencies):
            raise SessionError("give at least one frequency, each above 0 Hz")
        if len(set(self.frequencies)) != len(self.frequencies):
            raise SessionError("a frequency is listed twice")
        if self.flicker not in FLICKERS:
            raise SessionError(f"flicker must be one of {list(FLICKERS)}")
        if self.method not in METHODS:
            raise SessionError(f"method must be one of {list(METHODS)}")
        if self.eye_lost_pause_s < 0:
            raise SessionError("the eye-lost pause must be 0 (off) or more seconds")
        if self.db_scale != DB_SCALE:
            raise SessionError(f"settings in {self.db_scale:g} x log10 dB, not today's "
                               f"{DB_SCALE:g} x log10")
        if self.method == UPDOWN_FC:
            try:
                self.updown().validate()
            except ValueError as e:
                raise SessionError(f"2-down-1-up: {e}")
        if self.zest_min_trials < 1 or self.zest_max_trials < self.zest_min_trials:
            raise SessionError("ZEST: need 1 <= min answers <= max answers")
        if not 0.5 <= self.zest_blind_prob < 1.0:
            raise SessionError("ZEST: the 'not seen at maximum' certainty must be 0.5-0.99")
        if self.practice_trials < 0 or not 0 <= self.practice_pass <= self.practice_trials:
            raise SessionError("practice: trials 0 or more, the pass mark no more than that")
        if refresh_hz:
            for f in self.frequencies:
                if frames_per_state(f, refresh_hz, self.flicker) < 1 or f > refresh_hz / 2:
                    raise SessionError(f"{f:g} Hz cannot be shown on a {refresh_hz:.1f} Hz "
                                       "screen: each state needs 1 frame or more")
        if self.diameter_degrees <= 0 or self.spatial_frequency_cpd <= 0:
            raise SessionError("patch size and stripe frequency must be above 0")
        if self.train_ms <= 0 or self.response_ms < 0:
            raise SessionError("the patch must be up for more than 0 ms; the answer time "
                               "0 or more")
        if not 0 <= self.catch_fraction <= 0.5:
            raise SessionError("catch trials must be 0 to 50 % of the patches")
        if self.break_every < 0:
            raise SessionError("break every N trials: N must be 0 (no breaks) or more")
        if not 0 <= self.iti_min_ms <= self.iti_max_ms:
            raise SessionError("the gap must be 0 or more, min no larger than max")
        if self.viewing_distance_mm <= 0 or self.screen_width_mm <= 0:
            raise SessionError("distance and screen width must be above 0")
        self.staircase().validate()

    def places(self) -> List[Place]:
        """Block 1's spots and, when ``blind_spot`` is on, its left-out blind-spot grid
        spots; a Block 1 run that left none out gets one patch at the blind spot (this
        person's mapped one if Block 1 found it, else the average)."""
        out = super().places()
        if self.blind_spot and self.block1_folder and not any(
                p.kind == BLIND_SPOT for p in out):
            meta = load_block1(self.block1_folder)[1]
            used = (meta.get("blind_spot") or {}).get("used_xy")
            x, y = (tuple(used) if used else
                    (self.temporal_sign * self.blind_spot_temporal_deg,
                     -self.blind_spot_below_deg))
            out.append(Place(f"blind spot ({float(x):+g}, {float(y):+g})", float(x),
                             float(y), BLIND_SPOT))
        return out

    def staircase(self, top: float = 1.0, floor: float = 0.001) -> FullThresholdSettings:
        return FullThresholdSettings(min_contrast=floor, max_contrast=top,
                                     coarse_step_db=self.coarse_step_db,
                                     fine_step_db=self.fine_step_db,
                                     retest_db=self.retest_db,
                                     max_presentations=self.max_presentations)

    def zest(self, top: float = 1.0, floor: float = 0.001) -> ZestSettings:
        """The forced-choice ZEST of one spot x frequency (log10 contrast axis)."""
        return ZestSettings(min_contrast=floor, max_contrast=top, slope=self.zest_slope,
                            guess=0.5, lapse=self.zest_lapse,
                            min_trials=self.zest_min_trials,
                            max_trials=self.zest_max_trials,
                            sd_stop=self.zest_sd_stop_db / DB_SCALE,
                            quick_blind_trigger=2.0,       # off: see ceiling_stop_prob
                            ceiling_stop_prob=self.zest_blind_prob,
                            beyond_top_log=0.5,
                            extend_near_top_trials=self.zest_extra_near_top,
                            anchor_top_trials=self.zest_first_at_max)

    def updown(self, top: float = 1.0, floor: float = 0.001) -> UpDownSettings:
        q = self.quick
        return UpDownSettings(min_contrast=floor, max_contrast=top,
                              coarse_step_db=self.ud_coarse_db, fine_step_db=self.ud_fine_db,
                              reversals=QUICK_REVERSALS if q else self.ud_reversals,
                              use_last=QUICK_USE_LAST if q else self.ud_use_last,
                              max_trials=self.ud_max_trials,
                              wrong_at_max=self.ud_wrong_at_max,
                              quick_descent=q and self.ud_quick_descent,
                              near_top_db=QUICK_NEAR_TOP_DB if q else 0.0)

    def new_location(self, start: float, top: float = 1.0, floor: float = 0.001):
        """One spot x frequency's threshold search, starting at ``start`` contrast."""
        if self.method == UPDOWN_FC:
            return UpDownLocation(self.updown(top, floor),
                                  start_contrast=top if self.ud_start_at_max else start)
        if self.forced_choice_zest:
            loc = ZestLocationThreshold(self.zest(top, floor))
            loc.set_prior(math.log10(max(floor, min(start, top))),
                          sd_log=self.zest_prior_sd_db / DB_SCALE, flat_weight=0.2)
            return loc
        loc = FullThresholdLocation(self.staircase(top, floor), start_contrast=start)
        loc.set_start(start)
        return loc


def frames_per_state(hz: float, refresh_hz: float, flicker: str = REVERSAL) -> int:
    """Whole frames each picture stays: one reversal (reversal), or one half (on/off)."""
    per = refresh_hz / hz if flicker == REVERSAL else refresh_hz / (2.0 * hz)
    return max(1, int(round(per)))


def shown_hz(k: int, refresh_hz: float, flicker: str = REVERSAL) -> float:
    return refresh_hz / k if flicker == REVERSAL else refresh_hz / (2.0 * k)


def rate_table(settings: FlickerSettings, refresh_hz: float) -> List[dict]:
    """What each asked-for frequency becomes on this screen."""
    rows = []
    for f in settings.frequencies:
        k = frames_per_state(f, refresh_hz, settings.flicker)
        s = shown_hz(k, refresh_hz, settings.flicker)
        rows.append(dict(requested_hz=float(f), frames_per_state=k, shown_hz=round(s, 3),
                         off_by_hz=round(s - f, 3), exact=abs(s - f) < 0.05,
                         flicker=settings.flicker))
    return rows


def rate_label(hz: float) -> str:
    return f"{hz:g} Hz"


def estimate(settings: FlickerSettings, n_places: int) -> Dict[str, float]:
    """Trials and minutes for the operator (our estimate: about 7 patches per 4-2
    staircase, 12 per forced-choice ZEST, 32 per 2-down-1-up, the answer ~0.75 s after a forced-choice patch,
    ~20 s per break, ~15 s per practice round)."""
    zest = settings.must_answer
    per = {UPDOWN_FC: (TYPICAL_PRESENTATIONS_QUICK if settings.quick
                       else TYPICAL_PRESENTATIONS_UPDOWN),
           ZEST_FC: TYPICAL_PRESENTATIONS_ZEST}.get(settings.method, TYPICAL_PRESENTATIONS)
    patches = n_places * len(settings.frequencies) * per
    catches = round(settings.catch_used * patches)
    trials = patches + catches
    answer = TYPICAL_ANSWER_MS if zest else settings.response_ms
    each_s = ((settings.iti_min_ms + settings.iti_max_ms) / 2 + settings.train_ms
              + answer) / 1000.0
    breaks = trials // settings.break_every if settings.break_every else 0
    practice_s = settings.practice_trials * (each_s + 0.8)
    return dict(patches=patches, catches=catches, trials=trials,
                minutes=(trials * each_s + breaks * 20.0 + practice_s) / 60.0)


@dataclass
class Track:
    """One staircase: one place at one frequency."""
    place: Place
    requested_hz: float
    loc: object             # FullThresholdLocation (4-2) or ZestLocationThreshold
    next_orientation: str
    start_contrast: float
    presentations: int = 0
    label: str = ""         # the condition's name when it is not just the frequency


def _category(track: Track, aborted: bool) -> str:
    res = track.loc.result()
    if res.valid or res.termination is Termination.FLOOR_ALWAYS_SEEN:
        return "seen"
    if res.termination is Termination.CEILING_NOT_SEEN:
        return "blind"
    return "not_finished"


@dataclass
class FlickerOutcome:
    settings: FlickerSettings
    rows: List[dict]
    tracks: List[Track]
    rates: List[dict]
    refresh_hz: float
    background_cd_m2: float
    contrast_range: Dict[str, float]
    calibration_source: str
    calibrated: bool
    started: str
    duration_s: float
    aborted: bool
    counts: Dict[str, int]
    fixation_monitor: str
    setup: Dict[str, object] = field(default_factory=dict)
    flat_field: Dict[str, object] = field(default_factory=dict)
    block1_meta: Dict[str, object] = field(default_factory=dict)
    #: The stopped run this one continued ("" = a fresh run).
    continued_from: str = ""
    #: The practice trials (never in the staircases).
    practice_rows: List[dict] = field(default_factory=list)

    def shown_of(self, hz: float) -> float:
        return next((r["shown_hz"] for r in self.rates if r["requested_hz"] == hz), hz)

    def summary(self) -> List[dict]:
        """Per spot and frequency: the threshold (4-2: last contrast answered right; ZEST:
        the contrast answered right ~80 % of the time), how the search ended, and the
        patches it used."""
        out = []
        for t in self.tracks:
            res = t.loc.result()
            out.append(dict(
                place=t.place.name, x_deg=t.place.x_deg, y_deg=t.place.y_deg,
                kind=t.place.kind, block1_db=t.place.block1_db,
                condition=rate_label(t.requested_hz), requested_hz=t.requested_hz,
                shown_hz=self.shown_of(t.requested_hz), flicker=self.settings.flicker,
                start_contrast=round(t.start_contrast, 4),
                threshold_contrast=round(res.value, 5) if res.valid else "",
                threshold_db=round(to_db(res.value), 2) if res.valid else "",
                termination=res.termination.value, trials=res.trials,
                second_staircase=int(t.loc.retested), method=self.settings.method,
                category=_category(t, self.aborted), valid=res.valid, note=res.note))
        return out

    def overall(self) -> List[dict]:
        """Per frequency: spots with a threshold, not seen at the maximum, mean dB; the
        false presses on catch trials and the wrong answers."""
        out = []
        summ = self.summary()
        patches = [r for r in self.rows if r["place"] != CATCH and r["counts"]]
        catches = [r for r in self.rows if r["place"] == CATCH]
        for rate in self.rates + [None]:
            hz = None if rate is None else rate["requested_hz"]
            ss = [r for r in summ if hz is None or r["requested_hz"] == hz]
            ps = [r for r in patches if hz is None or r["requested_hz"] == hz]
            cs = [r for r in catches if hz is None or r["requested_hz"] == hz]
            dbs = [float(r["threshold_db"]) for r in ss if r["threshold_db"] != ""
                   and r["kind"] != BLIND_SPOT]
            bs = [r for r in ss if r["kind"] == BLIND_SPOT]
            wrong = sum(1 for r in ps if r["outcome"] == "wrong")
            answered = sum(1 for r in ps if r["answer"])
            fp = sum(1 for r in cs if r["answer"])
            out.append(dict(condition="all" if hz is None else rate_label(hz),
                            shown_hz="" if rate is None else rate["shown_hz"],
                            spots=len(ss),
                            with_threshold=sum(1 for r in ss if r["threshold_db"] != ""),
                            not_seen_at_max=sum(1 for r in ss if r["category"] == "blind"),
                            better_than_range=sum(1 for r in ss if r["termination"]
                                                  == Termination.FLOOR_ALWAYS_SEEN.value),
                            not_finished=sum(1 for r in ss if r["category"] == "not_finished"),
                            mean_db=round(statistics.fmean(dbs), 1) if dbs else "",
                            blind_spot_spots=len(bs),
                            blind_spot_seen=sum(1 for r in bs if r["category"] == "seen"),
                            patches=len(ps), answered=answered, wrong=wrong,
                            wrong_pct_of_answered=_pct(wrong, answered),
                            catch_trials=len(cs), false_presses=fp,
                            false_press_pct=_pct(fp, len(cs))))
        return out


def run_flicker(settings: FlickerSettings, backend: StimulusBackend,
                calibration: Optional[LuminanceCalibration] = None,
                rng: Optional[random.Random] = None, show_instructions: bool = True,
                fixation_monitor: Optional[FixationMonitor] = None,
                resume_rows: Optional[List[dict]] = None,
                continued_from: str = "", plan=None) -> FlickerOutcome:
    """``resume_rows``: the trials.csv rows of a stopped run with the same settings (see
    :func:`continue_settings`); their answers are replayed into the staircases first.
    ``plan``: another test's own trials on this engine (freqcheck.FreqcheckPlan); None =
    Blocks 2 and 3."""
    settings = settings_from_block1(settings)
    settings.validate(backend.refresh_hz or None)
    rng = rng or random.Random()
    ps = settings.perimetry_settings()
    calibration = calibration or default_calibration(ps)
    abort_key = settings.cancel_key
    monitor = fixation_monitor or monitor_for(settings.fixation_monitoring, settings.eye)
    places = settings.places()
    block1_meta = load_block1(settings.block1_folder)[1] if settings.block1_folder else {}
    zero = dict(trials=0, catch=0, repeated=0, fixation_breaks=0, dropped_frames=0,
                wrong_rate=0)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")

    def stopped(setup=None) -> FlickerOutcome:
        return FlickerOutcome(settings=settings, rows=[], tracks=[], rates=[],
                              refresh_hz=backend.refresh_hz, background_cd_m2=0.0,
                              contrast_range={}, calibration_source=calibration.source,
                              calibrated=calibration.calibrated, started=started,
                              duration_s=0.0, aborted=True, counts=dict(zero),
                              fixation_monitor=settings.fixation_monitoring,
                              setup=setup or {}, block1_meta=block1_meta)

    # -- Block 1's setup: tracker calibration + accuracy check (no perimetry) -------------
    setup: Dict[str, object] = {}
    if settings.setup and show_instructions and (
            settings.fixation_monitoring != FIX_NONE or not settings.block1_folder):
        if settings.block1_folder:
            key = backend.show_screen(
                f"{plan.name if plan else f'Block {settings.block}: the flicker test'}.\n\nFirst a short eye-tracker check "
                "(look at the targets), then the flickering stripes.\n\nPress SPACE to "
                "go on.", keys=["space", abort_key])
            if key == abort_key:
                return stopped()
        first = run_perimetry(settings.setup_settings(), backend, calibration=calibration,
                              rng=rng, show_instructions=True, fixation_monitor=monitor)
        found = (first.blind_spot_search or {}).get("found_xy")
        setup = dict(gaze_check=first.gaze_check, blind_spot_search=first.blind_spot_search)
        if first.aborted:
            return stopped(setup)
        if found and not settings.block1_folder:
            settings = dataclasses.replace(settings, blind_spot_xy=tuple(found))
            places = settings.places()
    setup["places_from"] = (f"Block 1 run {pathlib.Path(settings.block1_folder).name}"
                            if settings.block1_folder else
                            "no Block 1 run: 4 quadrants, starting at the highest contrast")

    # -- geometry: tangent placement, as in Block 1 --------------------------------------
    width_px, height_px = backend.size_px
    if width_px <= 0 or height_px <= 0:
        raise SessionError("the display reported no size; was it opened?")
    height_mm = min(settings.screen_height_mm or 1e9,
                    settings.screen_width_mm * height_px / width_px)
    screen = PhysicalScreen(width_px, height_px, settings.screen_width_mm, height_mm,
                            settings.viewing_distance_mm)
    ppd_x, ppd_y = screen.local_px_per_degree_x(0.0), screen.local_px_per_degree_y(0.0)
    centre = (width_px / 2.0, height_px / 2.0)
    d = settings.viewing_distance_mm
    radius_mm = d * math.radians(settings.diameter_degrees / 2.0)
    for pl in places:
        if (abs(d * math.tan(math.radians(pl.x_deg))) + radius_mm > settings.screen_width_mm / 2
                or abs(d * math.tan(math.radians(pl.y_deg))) + radius_mm > height_mm / 2):
            raise SessionError(f"the patch at ({pl.x_deg:+g}, {pl.y_deg:+g}) deg does not "
                               f"fit on this screen at {d:.0f} mm")

    def to_px(x: float, y: float) -> Tuple[float, float]:
        return (centre[0] + d * math.tan(math.radians(x)) * screen.px_per_mm_x,
                centre[1] - d * math.tan(math.radians(y)) * screen.px_per_mm_y)

    def to_deg(px: float, py: float) -> Tuple[float, float]:
        return (math.degrees(math.atan((px - centre[0]) / screen.px_per_mm_x / d)),
                math.degrees(math.atan((centre[1] - py) / screen.px_per_mm_y / d)))

    fixation = (centre, max(12.0, 0.5 * ppd_x))

    # -- timing, contrast range, staircases -------------------------------------------
    refresh = backend.refresh_hz
    if not refresh or math.isnan(refresh):
        raise SessionError("the display's refresh rate could not be measured")
    if getattr(backend, "flicker_needs_flat_field", False) and backend._flat_field is None:
        raise SessionError(FLAT_FIELD_NEEDED)
    rates = rate_table(settings, refresh)
    k_of = {r["requested_hz"]: r["frames_per_state"] for r in rates}
    total_frames = max(1, round(settings.train_ms / 1000.0 * refresh))
    if plan:
        rates.append(plan.static_row(total_frames))
        k_of[0.0] = total_frames
    mean_luminance, _ = background_for(ps, calibration)
    top = min(1.0, calibration.max_achievable_contrast(mean_luminance))
    floor = min(top, max(0.001, minimum_renderable_contrast(calibration, mean_luminance)))
    contrast_range = dict(strongest_contrast=round(top, 4), faintest_contrast=round(floor, 5),
                          strongest_db=round(to_db(top), 2), faintest_db=round(to_db(floor), 2))
    sigma = settings.diameter_degrees / 6.0
    tracks: List[Track] = plan.make_tracks(places, top, floor, rng) if plan else []
    for pl in () if plan else places:
        start = (min(pl.contrast, top) if settings.start_from_block1 and pl.contrast > 0
                 else top)
        for f in settings.frequencies:
            loc = settings.new_location(start, top=top, floor=floor)
            tracks.append(Track(pl, float(f), loc, rng.choice((HORIZONTAL, VERTICAL)), start))

    cache: Dict[Tuple[str, str, float], List[Texture]] = {}

    def textures(pl: Place, orientation: str, contrast: float) -> List[Texture]:
        key = (pl.name, orientation, round(contrast, 6))
        if key not in cache:
            p = GaborParameters(settings.diameter_degrees, settings.spatial_frequency_cpd,
                                ORIENTATION_DEG[orientation], 0.0, sigma, mean_luminance,
                                contrast)
            other = (p.reversed_phase() if settings.flicker == REVERSAL
                     else p.with_contrast(0.0))
            pos = to_px(pl.x_deg, pl.y_deg)
            cache[key] = [Texture(render_brightness(p, calibration, ppd_x, ppd_y), pos),
                          Texture(render_brightness(other, calibration, ppd_x, ppd_y), pos)]
        return cache[key]

    watching = getattr(monitor, "watches_gaze", False)
    rows: List[dict] = []
    counts = dict(zero)
    if resume_rows:
        rows, counts = replay(tracks, resume_rows)
    t0 = time.perf_counter() - (float(rows[-1]["ms_from_start"]) / 1000.0 if rows else 0.0)
    aborted = False
    answer_keys = list(ANSWER_KEYS)
    forced = settings.must_answer
    practice_rows: List[dict] = []
    #: Wrong flicker speed: trains in a row, and the operator's "count them anyway".
    rate = dict(in_a_row=0, accepted=False, last_real="")

    def wait(ms: float) -> None:
        key, _ = backend.wait_for_key([abort_key], ms, fixation=fixation)
        if key == abort_key:
            raise Aborted

    def screen_key(text: str) -> None:
        if backend.show_screen(text, keys=["space", abort_key]) == abort_key:
            raise Aborted
        wait(settings.resume_delay_ms)

    # 16 Dec 2026 (Aflah): asleep, or eyes closed. Time with the tracked eye not seen is
    # counted in the waits asked for (the gap, the patch, slices of the answer wait), so
    # a test without a screen runs at full speed; on the lab PC each wait is that long.
    pause_after_ms = settings.eye_lost_pause_s * 1000.0
    checking = watching and pause_after_ms > 0
    lost = dict(ms=0.0)
    ANSWER_SLICE_MS = 250.0

    def eye_lost(ms: float, seen: Optional[bool] = None) -> bool:
        """Add ``ms`` of time; the eye was seen in it if ``seen`` (else: seen now). After
        eye_lost_pause_s without the eye, pause for the operator. True = it paused."""
        if not checking:
            return False
        if seen is None:
            seen = monitor.current() is not None
        lost["ms"] = 0.0 if seen else lost["ms"] + ms
        if lost["ms"] < pause_after_ms:
            return False
        counts["eye_lost_pauses"] = counts.get("eye_lost_pauses", 0) + 1
        lost["ms"] = 0.0
        screen_key(eye_lost_text(settings.eye_lost_pause_s, "space", abort_key))
        return True

    has_colour = hasattr(backend, "fixation_colour")
    feedback = watching and settings.fixation_feedback and has_colour

    def plus(colour: str) -> None:
        """The + colour (white; red = eye off it; green = answer now)."""
        if has_colour and colour:
            backend.fixation_colour = colour

    def live_fixation() -> LiveFixation:
        return LiveFixation(settings.fixation_tolerance_deg, 0.0, settings.fixation_dropout_ms)

    HOLD_POLL_MS = 16.0
    off_pause_ms = settings.eye_lost_pause_s * 1000.0

    def hold_fixation() -> bool:
        """Before a patch (16 Dec 2026, lab, as in Block 1): wait until the eye has been
        on the + for fixation_hold_ms; the + is red while the eye is off it. After
        eye_lost_pause_s off the + (eye seen) or not seen, pause for the operator; after
        such a pause the patch goes on (it is judged as usual). True = it paused."""
        if not feedback or settings.fixation_hold_ms <= 0:
            return False
        live = live_fixation()
        held = off_ms = 0.0
        while held < settings.fixation_hold_ms:
            g = monitor.current()
            state = live.update(time.perf_counter(), g)
            if state == LiveFixation.ON:
                held += HOLD_POLL_MS
                off_ms = 0.0
                plus(settings.fixation_colour)
            else:
                held = 0.0
                if state == LiveFixation.OFF:
                    plus(settings.fixation_off_colour)
                    off_ms += HOLD_POLL_MS
            if eye_lost(HOLD_POLL_MS, g is not None):
                plus(settings.fixation_colour)
                return True
            if off_pause_ms > 0 and off_ms >= off_pause_ms:
                counts["look_away_pauses"] = counts.get("look_away_pauses", 0) + 1
                plus(settings.fixation_colour)
                screen_key(look_away_text(settings.eye_lost_pause_s, "space", abort_key))
                return True
            wait(HOLD_POLL_MS)
        plus(settings.fixation_colour)
        return False

    def answer_wait(keys: List[str]) -> Tuple[Optional[str], Optional[float], bool]:
        """Forced choice: wait for an answer, with no time limit, but in slices so a
        person who fell asleep pauses the block (key, ms from the wait's start, paused).
        The + stays green meanwhile (answer now). 16 Dec 2026 (lab): never red here -- the
        patch is gone, so where the eye is does not matter, and blinking while answering
        (to rest the eyes) turned it red. The eye is checked again before the next patch."""
        cue = settings.answer_cue_colour or settings.fixation_colour
        plus(cue)

        def on_frame() -> bool:
            return False

        try:
            if not checking:
                key, rt = backend.wait_for_key_watching(keys, None, fixation=fixation,
                                                        on_frame=on_frame)
                return key, rt, False
            waited, paused = 0.0, False
            while True:
                key, rt = backend.wait_for_key_watching(keys, ANSWER_SLICE_MS,
                                                        fixation=fixation,
                                                        clear_events=waited == 0.0,
                                                        on_frame=on_frame)
                if key is not None:
                    return key, waited + (rt or 0.0), paused
                waited += ANSWER_SLICE_MS
                if eye_lost(ANSWER_SLICE_MS):
                    paused = True
                    plus(cue)
        finally:
            plus(settings.fixation_colour)

    def recalibrate() -> None:
        """Block 1's setup again (head position, calibration, accuracy check), then go on."""
        monitor.end()
        try:
            again = run_perimetry(dataclasses.replace(settings.setup_settings(),
                                                      blind_spot_search=False),
                                  backend, calibration=calibration, rng=rng,
                                  show_instructions=True, fixation_monitor=monitor)
        finally:
            monitor.begin(backend, to_deg)
        setup.setdefault("recalibrations", []).append(
            dict(trial=len(rows), gaze_check=again.gaze_check))
        if again.aborted:
            raise Aborted
        wait(settings.resume_delay_ms)

    def check_after_break(where: str) -> None:
        """16 Dec 2026 (lab): 1 s at the + after a break, as in Block 1. A screen only when
        the gaze is off by more than break_gaze_check_deg or the eye is not tracked. Kept
        in setup.break_checks (session.json)."""
        limit = settings.break_gaze_check_deg
        if not (watching and limit > 0):
            return
        while True:
            off, frac = gaze_offset_now(monitor, wait, 1000.0)
            rec = dict(trial=len(rows), where=where,
                       offset_deg=None if off is None else round(off, 2),
                       valid_fraction=round(frac, 2))
            setup.setdefault("break_checks", []).append(rec)
            if off is not None and off <= limit and frac >= 0.5:
                return
            what = ("the eye was not tracked" if off is None or frac < 0.5 else
                    f"the gaze is {off:.1f} deg from the  +  (limit {limit:g} deg)")
            key = backend.show_screen(
                f"For the operator: after the break {what}.\n"
                "The head may have moved. Suggested: put it back as before, or calibrate "
                "again.\n\n"
                f"SPACE = go on      C = calibrate again      R = check again      "
                f"{abort_key.upper()} = stop", keys=["space", "c", "r", abort_key])
            if key == abort_key:
                rec["operator_choice"] = "stopped"
                raise Aborted
            if key == "space":
                rec["operator_choice"] = "went on"
                wait(settings.resume_delay_ms)
                return
            if key == "c":
                rec["operator_choice"] = "calibrated again"
                recalibrate()
                return
            rec["operator_choice"] = "checked again"

    def one(track: Optional[Track], catch_hz: float) -> dict:
        gap = rng.uniform(settings.iti_min_ms, settings.iti_max_ms)
        wait(gap)
        paused = eye_lost(gap)
        if paused:
            wait(gap)                           # never a patch straight after SPACE
        if hold_fixation():
            paused = True
            wait(gap)
        catch = track is None
        hz = catch_hz if catch else track.requested_hz
        k = k_of[hz]
        contrast = 0.0
        orientation = ""
        if catch:
            t_on = time.perf_counter()
            presses = []
            left = settings.train_ms
            while left > 1:
                key, rt = backend.wait_for_key(answer_keys + [abort_key], left,
                                               fixation=fixation)
                if key == abort_key:
                    raise Aborted
                if key is None:
                    break
                presses.append((key, settings.train_ms - left + rt))
                left = settings.train_ms - presses[-1][1]
            t_off = time.perf_counter()
            frames, dropped, measured = 0, 0, refresh
            timing = dict(median_frame_ms="", shown_ms="", late_frames="", real_hz="")
        else:
            orientation = track.next_orientation
            contrast = track.loc.next_level()
            tex = textures(track.place, orientation, contrast)
            t_on = time.perf_counter()
            report = backend.present_train(tex if hz else tex[:1], k, total_frames,
                                           fixation=fixation,
                                           response_keys=answer_keys + [abort_key])
            t_off = time.perf_counter()
            if any(key == abort_key for key, _ in report.keys):
                raise Aborted
            presses = [(key, rt) for key, rt in report.keys if key in ANSWER_KEYS]
            frames, dropped = report.frames_presented, report.dropped_frames
            measured = report.measured_refresh_hz or refresh
            timing = report.timing_columns()
            # The rate really shown, from this train's own frames (7 Dec 2026: after a
            # TextStim, 30 Hz ran at ~22 Hz while shown_hz still said 30).
            med = timing["median_frame_ms"]
            timing["real_hz"] = (round(shown_hz(k, 1000.0 / med, settings.flicker), 2)
                                 if hz and med and med > 0 else "")
            monitor.patch_shown(t_on, t_off)
            if checking:
                seen = any(g is not None for g in monitor.between(t_on, t_off))
                paused = eye_lost(settings.train_ms, seen) or paused
        wrong_rate = (not catch and settings.rate_tolerance_hz > 0
                      and timing["real_hz"] != ""
                      and abs(timing["real_hz"] - shown_hz(k, refresh, settings.flicker))
                      > settings.rate_limit_hz(shown_hz(k, refresh, settings.flicker)))
        anticipated = any(rt < settings.anticipation_ms for _, rt in presses)
        on_time = [(key, rt) for key, rt in presses if rt >= settings.anticipation_ms]
        if forced:
            # Forced choice: no time limit; the next trial waits for the answer.
            if on_time:
                key, rt = on_time[0]
            else:
                key, rt, paused_now = answer_wait(answer_keys + [abort_key])
                paused = paused or paused_now
                if key == abort_key:
                    raise Aborted
                if key is not None:
                    rt += settings.train_ms
        elif on_time:
            key, rt = on_time[0]
            wait(settings.response_ms)
        else:
            key, rt = backend.wait_for_key(answer_keys + [abort_key], settings.response_ms,
                                           fixation=fixation)
            if key == abort_key:
                raise Aborted
            if key is not None:
                wait(max(0.0, settings.response_ms - rt))
                rt += settings.train_ms
        answer = ANSWER_KEYS.get(key or "", "")
        correct = bool(answer) and answer == orientation
        counts["catch" if catch else "trials"] += 1
        counts["dropped_frames"] += dropped
        notes = ["ANTICIPATION"] if anticipated else []
        if paused:
            notes.append("EYE_LOST_PAUSE")      # the block paused in this trial
        if forced and not answer and not catch:
            notes.append("NO_ANSWER")           # counted as a wrong guess
        row = dict(trial=len(rows) + 1, part=part,
                   method="constant stimuli (forced choice)" if plan else settings.method,
                   ms_from_start=int((time.perf_counter() - t0) * 1000),
                   condition=(track.label if track and track.label else rate_label(hz)),
                   requested_hz=hz,
                   shown_hz=round(shown_hz(k, refresh, settings.flicker), 3) if hz else 0.0,
                   flicker=settings.flicker if hz else "static", frames_per_state=k,
                   place=CATCH if catch else track.place.name,
                   kind=CATCH if catch else track.place.kind,
                   x_deg="" if catch else track.place.x_deg,
                   y_deg="" if catch else track.place.y_deg,
                   orientation=orientation,
                   contrast="" if catch else round(contrast, 5),
                   contrast_db="" if catch else round(to_db(contrast), 2),
                   answer=answer,
                   outcome=(("false press" if answer else "correct rejection") if catch else
                            ("no answer" if not answer else
                             "right" if correct else "wrong")),
                   counted_as_seen="" if catch else int(correct),
                   staircase_patch="" if catch else track.presentations + 1,
                   second_staircase="" if catch else int(track.loc.retested),
                   measured_refresh_hz=round(measured, 3), train_frames=frames,
                   dropped_frames=dropped, **timing, gap_ms=round(gap),
                   reaction_ms_from_onset="" if rt is None else round(rt),
                   gaze_max_deg="", gaze_valid_pct="", counts=1, note=" ".join(notes))
        if wrong_rate:
            counts["wrong_rate"] += 1
            rate["in_a_row"] += 1
            rate["last_real"] = timing["real_hz"]
            if rate["accepted"]:
                row.update(note=" ".join(["WRONG_RATE_COUNTED"] + notes))
            else:
                row.update(counts=0, note=" ".join(["WRONG_RATE"] + notes))
        elif not catch:
            rate["in_a_row"] = 0
        if watching and not catch:
            ok, worst, frac = judge_patch(monitor.between(t_on, t_off),
                                          plan.tolerance(track) if plan else
                                          settings.fixation_tolerance_deg,
                                          max_out_frac=settings.fixation_max_out_frac)
            row.update(gaze_max_deg="" if math.isnan(worst) else round(worst, 2),
                       gaze_valid_pct=round(100 * frac))
            if not ok:
                counts["fixation_breaks"] += 1
                row.update(counts=0, note=" ".join(["FIXATION_BREAK"] + [
                    n for n in str(row["note"]).split() if n.startswith("WRONG_RATE")]
                    + notes))
            elif (row["counts"] and not correct and settings.blink_min_ms > 0
                  and getattr(track, "blink_repeats", 0) < BLINK_REPEATS_PER_TRACK
                  and hasattr(monitor, "longest_gap_ms")
                  and monitor.longest_gap_ms(t_on, t_off) >= settings.blink_min_ms):
                # A blink during the patch, then a wrong answer: it may have been missed
                # because of the blink; shown again later (lab, 16 Dec, as Block 1).
                track.blink_repeats = getattr(track, "blink_repeats", 0) + 1
                counts["blinks"] = counts.get("blinks", 0) + 1
                row.update(counts=0, note=" ".join(["BLINK"] + notes))
        if not catch:
            track.presentations += 1
            track.next_orientation = VERTICAL if orientation == HORIZONTAL else HORIZONTAL
            if row["counts"]:
                track.loc.record(correct)
            else:
                counts["repeated"] += 1
        rows.append(row)
        return row

    def practice() -> None:
        """Rounds of strong patches near the +, with feedback; the operator repeats a
        round that went badly or goes on. Rows go to practice_rows only."""
        rounds = 0
        while True:
            rounds += 1
            right = 0
            for i in range(settings.practice_trials):
                ang = rng.choice((45.0, 135.0, 225.0, 315.0))
                e = settings.practice_ecc_deg
                pl = Place(f"practice {i + 1}", round(e * math.cos(math.radians(ang)), 2),
                           round(e * math.sin(math.radians(ang)), 2), PRACTICE)
                hz = rng.choice(list(settings.frequencies))
                orientation = rng.choice((HORIZONTAL, VERTICAL))
                wait(rng.uniform(settings.iti_min_ms, settings.iti_max_ms))
                report = backend.present_train(textures(pl, orientation, top), k_of[hz],
                                               total_frames, fixation=fixation,
                                               response_keys=answer_keys + [abort_key])
                if any(key == abort_key for key, _ in report.keys):
                    raise Aborted
                presses = [(kk, rt) for kk, rt in report.keys
                           if kk in ANSWER_KEYS and rt >= settings.anticipation_ms]
                if presses:
                    key, rt = presses[0]
                else:
                    plus(settings.answer_cue_colour or settings.fixation_colour)
                    try:
                        key, rt = backend.wait_for_key(
                            answer_keys + [abort_key],
                            None if forced else settings.response_ms, fixation=fixation)
                    finally:
                        plus(settings.fixation_colour)
                    if key == abort_key:
                        raise Aborted
                answer = ANSWER_KEYS.get(key or "", "")
                correct = answer == orientation
                right += correct
                practice_rows.append(dict(round=rounds, trial=i + 1, requested_hz=hz,
                                          x_deg=pl.x_deg, y_deg=pl.y_deg,
                                          orientation=orientation, contrast=round(top, 5),
                                          answer=answer, right=int(correct)))
                backend.show_message("Right" if correct else
                                     ("No answer" if not answer else "Wrong"), 800.0,
                                     fixation=fixation)
            key = backend.show_screen(
                f"For the operator. Practice round {rounds}: {right} of "
                f"{settings.practice_trials} right"
                + ("" if right >= settings.practice_pass else
                   f" (less than {settings.practice_pass}: practise again?)")
                + ".\n\nR = practise again     SPACE = start the test",
                keys=["space", "r", abort_key])
            if key == abort_key:
                raise Aborted
            if key != "r":
                wait(settings.resume_delay_ms)
                return

    ctx = SimpleNamespace(
        backend=backend, monitor=monitor, watching=watching, to_px=to_px, fixation=fixation,
        refresh=refresh, calibration=calibration, mean_luminance=mean_luminance, ppd=ppd_x,
        textures=textures, k_of=k_of, total_frames=total_frames, rng=rng, wait=wait,
        screen_key=screen_key, abort_key=abort_key, setup=setup,
        fits=lambda x, y, r_deg: (
            abs(d * math.tan(math.radians(x))) + d * math.radians(r_deg)
            <= settings.screen_width_mm / 2
            and abs(d * math.tan(math.radians(y))) + d * math.radians(r_deg)
            <= height_mm / 2)) if plan else None

    part = 1 + max((int(r.get("part") or 1) for r in rows), default=0)
    monitor_started = False
    try:
        if watching:
            try:
                monitor.begin(backend, to_deg)
            except RuntimeError as e:
                raise SessionError(f"Eye tracker: {e}")
            monitor_started = True
        # 19 Dec 2026 (Aflah): a block after another one in the same session calibrates
        # again first (the person rested), before its instructions and practice.
        recal_first = (not setup.get("gaze_check") and watching
                       and settings.recalibrate_between_blocks and monitor is not None
                       and settings.fixation_monitoring == FIX_TRACKER)
        if recal_first:
            recalibrate()
        if show_instructions:
            est = estimate(settings, len(places))
            lines = "\n".join(
                f"  {rate_label(r['requested_hz'])} -> {r['shown_hz']:g} Hz "
                f"({r['frames_per_state']} frames per "
                f"{'reversal' if settings.flicker == REVERSAL else 'half'})"
                + ("" if r["exact"] else f"  NOT EXACT ({r['off_by_hz']:+g})")
                for r in rates)
            screen_key(
                plan.operator_text(refresh, rates) if plan else
                f"For the operator. Flicker perimetry ({settings.flicker}), screen "
                f"{refresh:.2f} Hz:\n\n{lines}\n\n{len(places)} spots x "
                f"{len(settings.frequencies)} frequencies = {len(tracks)} staircases, "
                f"about {est['minutes']:.0f} min.\n{setup['places_from']}.\n"
                + "".join(f"NOTE: {x}.\n" for x in patch_differences(settings))
                + (f"CONTINUING a stopped run: {len(rows)} trials already done, "
                   f"{sum(1 for t in tracks if not t.loc.finished())} staircases left.\n"
                   if rows else "")
                + f"Cover the {'LEFT' if settings.eye == 'R' else 'RIGHT'} eye.\n\n"
                "SPACE = go on")
            if plan:
                plan.before_trials(ctx, tracks)
            screen_key((plan.task_text() if plan else task_text(settings))
                       + "\n\nPress SPACE to "
                       + ("start the practice." if settings.practice_trials and not rows
                          else "start."))
            if settings.practice_trials and not rows:
                practice()
        elif plan:
            plan.before_trials(ctx, tracks)
        if not setup.get("gaze_check") and not recal_first:
            check_after_break("start of the block")      # after the pause between blocks
        last_place = None
        p_catch = settings.catch_used / (1.0 + settings.catch_used)
        while True:
            open_tracks = [t for t in tracks if not t.loc.finished()]
            if not open_tracks:
                break
            if plan:
                plan.between(ctx, tracks)
            done = counts["trials"] + counts["catch"]
            if done and settings.break_every and done % settings.break_every == 0:
                left = sum(1 for t in tracks if not t.loc.finished())
                screen_key(f"Short break.  {done} trials done, "
                           + (f"{sum(t.loc.n - len(t.loc.answers) for t in open_tracks)} left."
                              if plan else f"{left} of {len(tracks)} staircases still going.")
                           + "\n\nRest your eye and blink.\n"
                           f"Keep your {'LEFT' if settings.eye == 'R' else 'RIGHT'} eye "
                           "covered.\n\nPress SPACE to go on.")
                check_after_break(f"break after {done} trials")
            if p_catch > 0 and rng.random() < p_catch:
                one(None, rng.choice(settings.frequencies))
                continue
            choice = [t for t in open_tracks if t.place.name != last_place] or open_tracks
            track = plan.choose(open_tracks, rng) if plan else rng.choice(choice)
            last_place = track.place.name
            one(track, 0.0)
            if rate["in_a_row"] >= RATE_STOP_AFTER and not rate["accepted"]:
                asked = shown_hz(k_of[track.requested_hz], refresh, settings.flicker)
                key = backend.show_screen(
                    f"For the operator. The last {rate['in_a_row']} flickers ran at the "
                    f"wrong speed (last one {rate['last_real']} Hz instead of "
                    f"{asked:g} Hz): the screen is too slow.\nThose trials were NOT "
                    "counted.\n\nESC = stop this block (everything so far is saved)\n"
                    "SPACE = go on and count them anyway (marked WRONG_RATE_COUNTED)",
                    keys=["space", abort_key])
                if key == abort_key:
                    raise Aborted
                rate["accepted"] = True
                wait(settings.resume_delay_ms)
    except Aborted:
        aborted = True
    finally:
        if monitor_started:
            monitor.end()

    return FlickerOutcome(settings=settings, rows=rows, tracks=tracks, rates=rates,
                          refresh_hz=refresh, background_cd_m2=mean_luminance,
                          contrast_range=contrast_range,
                          calibration_source=calibration.source,
                          calibrated=calibration.calibrated, started=started,
                          duration_s=time.perf_counter() - t0, aborted=aborted,
                          counts=counts,
                          fixation_monitor=(monitor.describe() if watching
                                            else settings.fixation_monitoring),
                          setup=setup, flat_field=flat_field_info(backend),
                          block1_meta=block1_meta, continued_from=continued_from,
                          practice_rows=practice_rows)


def look_away_text(seconds: float, go_key: str, stop_key: str) -> str:
    """The operator's screen when the eye was seen but off the + for ``seconds``."""
    return (f"PAUSED: the eye has been off the  +  for {seconds:g} s.\n\n"
            "Ask the person to keep looking at the  +  in the middle all the time\n"
            "and to find the patches out of the corner of the eye.\n\n"
            f"Press {go_key.upper()} to go on   ({stop_key.upper()} stops and saves).")


def task_text(settings: FlickerSettings) -> str:
    """What the person is told before the block."""
    head = ("THE FLICKER TEST\n\nKeep looking at the  +  in the middle all the time.\n\n"
            f"A flickering striped patch will appear for {settings.train_ms / 1000:g} "
            "seconds somewhere around it.\n")
    keys = ("LEFT arrow  =  horizontal stripes  (like  =  )\n"
            "UP arrow  =  vertical stripes  (like  ||  )\n\n")
    if settings.must_answer:
        green = (f"When the  +  turns {settings.answer_cue_colour.upper()}, answer"
                 if settings.answer_cue_colour else "After EVERY patch, answer")
        red = ("If the  +  turns RED, your eye has left it: look back at the  + .\n"
               if settings.fixation_feedback else "")
        return (head + green + ": which way did its stripes go?\n\n" + keys
                + "Always answer, even if you saw nothing: then just guess.\n"
                "You may answer while the patch is still on.\n" + red)
    return (head + "If you see it, say which way its stripes go:\n\n" + keys
            + "Answer ONCE. You may answer while the patch is still on.\n"
            "If you see nothing, do not press.")


def replay(tracks: List[Track], old_rows: List[dict]) -> Tuple[List[dict], Dict[str, int]]:
    """Put a stopped run's answers back into fresh staircases, in the order they were
    given. Refuses (SessionError) when a contrast does not match what the staircase
    would have shown -- then the settings or the Block 1 map are not the same."""
    by_key = {(t.place.name, float(t.requested_hz)): t for t in tracks}
    counts = dict(trials=0, catch=0, repeated=0, fixation_breaks=0, dropped_frames=0,
                  wrong_rate=0)
    rows = []
    for r in old_rows:
        r = dict(r)
        r.setdefault("part", 1)
        counts["dropped_frames"] += int(float(r.get("dropped_frames") or 0))
        if r["place"] == CATCH:
            counts["catch"] += 1
            rows.append(r)
            continue
        key = (r["place"], float(r["requested_hz"]))
        track = by_key.get(key)
        if track is None:
            raise SessionError(f"cannot continue: spot {key[0]} at {key[1]:g} Hz is not in "
                               "this run (different Block 1 map or frequencies)")
        if track.loc.finished():
            raise SessionError(f"cannot continue: spot {key[0]} at {key[1]:g} Hz had already "
                               "finished (the saved trials do not fit these settings)")
        expected = track.loc.next_level()
        if abs(to_db(expected) - float(r["contrast_db"])) > 0.05:
            raise SessionError(f"cannot continue: spot {key[0]} at {key[1]:g} Hz was shown at "
                               f"{r['contrast_db']} dB, these settings give "
                               f"{to_db(expected):.2f} dB (different screen scale, Block 1 "
                               "map or staircase)")
        counts["trials"] += 1
        track.presentations += 1
        track.next_orientation = VERTICAL if r["orientation"] == HORIZONTAL else HORIZONTAL
        if int(float(r.get("counts") or 0)):
            track.loc.record(bool(int(float(r["counted_as_seen"] or 0))))
        else:
            counts["repeated"] += 1
            if "FIXATION_BREAK" in str(r.get("note", "")):
                counts["fixation_breaks"] += 1
        if "WRONG_RATE" in str(r.get("note", "")):
            counts["wrong_rate"] += 1
        rows.append(r)
    return rows, counts


def continue_settings(folder) -> Tuple[FlickerSettings, List[dict]]:
    """A stopped flicker run's settings and trials, to continue it exactly as it was set
    up (its frequencies, timing, Block 1 map), whatever the app is set to now."""
    folder = pathlib.Path(folder)
    try:
        meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        with open(folder / "trials.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except (OSError, ValueError) as e:
        raise SessionError(f"cannot read the stopped run {folder.name}: {e}")
    if meta.get("kind") != "flicker":
        raise SessionError(f"{folder.name} is not a flicker run")
    if not meta.get("aborted"):
        raise SessionError(f"{folder.name} finished; nothing to continue (run the block "
                           "again to redo it)")
    names = {f.name: f for f in dataclasses.fields(FlickerSettings)}
    d = {}
    for k, v in (meta.get("settings") or {}).items():
        if k not in names:
            continue
        if isinstance(v, list):
            v = tuple(tuple(x) if isinstance(x, list) else x for x in v)
        d[k] = v
    if "method" not in (meta.get("settings") or {}):
        d["method"] = STAIRCASE_42          # saved before forced choice (6 Dec)
    if "db_scale" not in (meta.get("settings") or {}):
        # Saved before 8 Dec 2026: its staircase settings and every contrast_db in its
        # trials are 20 x log10 numbers. Replaying them as today's dB would be wrong.
        raise SessionError(f"{folder.name} was saved with the old dB formula (20 x log10, "
                           "before 8 Dec 2026), so it cannot be continued: run the block "
                           "again")
    if "quick" not in (meta.get("settings") or {}):
        d["quick"] = False                  # saved before the quick rule (11 Dec)
    d["setup"] = True
    return FlickerSettings(**d), rows


# -------------------------------------------------------------------------- outputs

LEGEND = {"seen": "threshold found",
          "blind": "not seen at maximum contrast",
          "not_finished": "not finished"}


def map_meta(outcome: FlickerOutcome, rate: dict) -> dict:
    """session.json-like facts for one frequency's map (maps.draw_grid_map), with
    Block 1's blind spot so the map shows it as Block 1's does."""
    from .perimetry import stimulus_text
    s = outcome.settings
    hz = rate["requested_hz"]
    meta = {k: v for k, v in outcome.block1_meta.items() if str(k).startswith("blind_spot")}
    meta.update(
        settings=dict(participant_id=s.participant_id, eye=s.eye,
                      blind_spot_temporal_deg=s.blind_spot_temporal_deg,
                      blind_spot_below_deg=s.blind_spot_below_deg),
        started=outcome.started, duration_s=outcome.duration_s, aborted=outcome.aborted,
        session_valid=not outcome.aborted,
        counts=dict(trials=sum(1 for r in outcome.rows if r["requested_hz"] == hz
                               and r["place"] != CATCH)),
        calibration=dict(calibrated=outcome.calibrated),
        stimulus=(f"{stimulus_text(dataclasses.asdict(s))} · {rate_label(hz)} "
                  f"{s.flicker} (shown {rate['shown_hz']:g} Hz)"),
        prior_table="flicker perimetry", legend=dict(LEGEND))
    if s.blind_spot:
        meta["blind_spot_grid_points_dropped"] = []        # tested here, not left out
    else:
        meta.setdefault("blind_spot_grid_points_dropped",
                        outcome.block1_meta.get("blind_spot_grid_points_dropped", []))
    return meta


def draw_maps(outcome: FlickerOutcome, directory: pathlib.Path) -> List[pathlib.Path]:
    """One grid map per frequency (map_<Hz>Hz.png) and all of them side by side
    (maps_all.png)."""
    from . import maps
    summ = outcome.summary()
    paths = []
    for rate in outcome.rates:
        rows = [r for r in summ if r["requested_hz"] == rate["requested_hz"]]
        path = directory / f"map_{rate['requested_hz']:g}Hz.png"
        maps.draw_grid_map(rows, path, meta=map_meta(outcome, rate))
        paths.append(path)
    if len(paths) > 1:
        plt = maps._matplotlib()
        import matplotlib.image as mpimg
        n = len(paths)
        cols = min(3, n)
        rws = math.ceil(n / cols)
        h, w = mpimg.imread(paths[0]).shape[:2]
        fig, axes = plt.subplots(rws, cols, figsize=(7 * cols, 7 * rws * h / w + 0.6 * rws))
        flat = list(axes.flat) if hasattr(axes, "flat") else [axes]
        for ax in flat:
            ax.set_axis_off()
        for ax, path, rate in zip(flat, paths, outcome.rates):
            ax.imshow(mpimg.imread(path))
            ax.set_title(f"{rate_label(rate['requested_hz'])} (shown {rate['shown_hz']:g} Hz)",
                         fontsize=14)
        fig.savefig(directory / "maps_all.png", dpi=100, bbox_inches="tight",
                    facecolor="white")
        plt.close(fig)
        paths.append(directory / "maps_all.png")
    return paths


def unique_dir(directory: pathlib.Path) -> pathlib.Path:
    """``directory``, or ``directory_2``, ``_3`` ... when it already exists (two runs in
    the same second must never share a folder)."""
    directory = pathlib.Path(directory)
    n, out = 1, directory
    while out.exists():
        n += 1
        out = directory.with_name(f"{directory.name}_{n}")
    return out


def write_outputs(outcome: FlickerOutcome, directory: pathlib.Path,
                  extra: Optional[dict] = None, maps: bool = True) -> pathlib.Path:
    directory.mkdir(parents=True, exist_ok=True)
    _write_csv(directory / "trials.csv", outcome.rows)
    _write_csv(directory / "summary.csv", outcome.summary())
    _write_csv(directory / "overall.csv", outcome.overall())
    if outcome.practice_rows:
        _write_csv(directory / "practice.csv", outcome.practice_rows)
    s = outcome.settings
    meta = dict(block=f"{s.block} (flicker perimetry, Aflah's design of 5-6 Dec 2026)",
                kind="flicker", flicker_block=s.block,
                continued_from=outcome.continued_from, started=outcome.started,
                duration_s=round(outcome.duration_s, 1), aborted=outcome.aborted,
                session_valid=not outcome.aborted,
                settings=dataclasses.asdict(s),
                places=[dataclasses.asdict(p) for p in s.places()],
                measured_refresh_hz=round(outcome.refresh_hz, 3), rates=outcome.rates,
                frame_timing=frame_timing_summary(outcome.rows, outcome.refresh_hz),
                db_formula=DB_FORMULA,
                background_cd_m2=round(outcome.background_cd_m2, 3),
                contrast_range=outcome.contrast_range,
                calibration=dict(source=outcome.calibration_source,
                                 calibrated=outcome.calibrated),
                flat_field=outcome.flat_field or dict(NO_FLAT_FIELD),
                counts=outcome.counts, fixation_monitor=outcome.fixation_monitor,
                setup=outcome.setup, overall=outcome.overall(),
                block1_folder=s.block1_folder or "",
                patch_differs_from_block1=patch_differences(s),
                **(extra or {}),
                honest_limits=["Timing is software self-report, not photodiode-validated.",
                               "Frequencies are whole frames: shown_hz, not requested_hz, "
                               "is what was on the screen.",
                               "Hz = reversals per second (reversal) or cycles per second "
                               "(on/off).",
                               {UPDOWN_FC: "Forced choice: every patch answered (guessing if "
                                           "not seen); a 2-down-1-up threshold is the mean of "
                                           "the last reversals, ~71 % right (50 % = guessing).",
                                ZEST_FC: "Forced choice: every patch answered (guessing if not "
                                         "seen); a ZEST threshold is the contrast answered "
                                         "right ~80 % of the time (50 % = guessing)."}.get(
                                    s.method, "Seen = the stripe direction answered right; a "
                                    "wrong answer counts as not seen.")])
    (directory / "session.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    if maps:
        try:
            draw_maps(outcome, directory)
        except Exception as error:                  # the data are saved; maps are extra
            print(f"(flicker maps not drawn: {error})", flush=True)
    return directory


def results_text(outcome: FlickerOutcome) -> str:
    lines = [f"Block {outcome.settings.block}: flicker perimetry"
             + ("  (STOPPED EARLY)" if outcome.aborted else ""),
             f"{outcome.settings.method}"
             + (" quick" if outcome.settings.method == UPDOWN_FC and outcome.settings.quick
                else "") + f", {outcome.settings.flicker}, screen "
             f"{outcome.refresh_hz:.2f} Hz", ""]
    for r in outcome.overall():
        if r["condition"] == "all":
            continue
        lines.append(f"{r['condition']:>6} (shown {r['shown_hz']:g}):  threshold at "
                     f"{r['with_threshold']}/{r['spots']} spots"
                     + (f", mean {r['mean_db']} dB" if r["mean_db"] != "" else "")
                     + f"  |  not seen at max {r['not_seen_at_max']}"
                     + (f"  |  natural blind spot seen {r['blind_spot_seen']}/"
                        f"{r['blind_spot_spots']}" if r["blind_spot_spots"] else "")
                     + (f"  |  not finished {r['not_finished']}" if r["not_finished"] else ""))
    allr = next(r for r in outcome.overall() if r["condition"] == "all")
    lines += ["", f"Wrong direction: {allr['wrong']} of {allr['answered']} answers "
              f"({allr['wrong_pct_of_answered']}%)",
              (f"Catch trials: {allr['catch_trials']}, false presses "
               f"{allr['false_presses']} ({allr['false_press_pct']}%)"
               if allr["catch_trials"] else "No catch trials"),
              f"Eye off the +: {outcome.counts['fixation_breaks']}   blinks repeated: "
              f"{outcome.counts.get('blinks', 0)}   dropped frames: "
              f"{outcome.counts['dropped_frames']}",
              (f"WRONG FLICKER SPEED: {outcome.counts.get('wrong_rate', 0)} trains "
               "(screen too slow; see trials.csv note WRONG_RATE)"
               if outcome.counts.get("wrong_rate") else "Flicker speed: right in every train"),
              (f"PAUSED {outcome.counts['eye_lost_pauses']} time(s): the eye was not seen "
               f"for {outcome.settings.eye_lost_pause_s:g} s (eye closed or out of view)"
               if outcome.counts.get("eye_lost_pauses") else "No pauses for a lost eye")
              + (f"\nPAUSED {outcome.counts['look_away_pauses']} time(s): the eye was off "
                 f"the + for {outcome.settings.eye_lost_pause_s:g} s"
                 if outcome.counts.get("look_away_pauses") else ""),
              describe_flat_field(outcome.flat_field)]
    return "\n".join(lines)


#: What the app's flicker settings hold (and presets store), with their defaults.
#: ``frequencies`` = Block 2's, ``block3_frequencies`` = Block 3's.
APP_FIELDS = ("method", "frequencies", "block3_frequencies", "flicker",
              "spatial_frequency_cpd", "diameter_degrees", "train_ms", "iti_min_ms",
              "iti_max_ms", "response_ms", "catch_fraction", "break_every",
              "start_from_block1", "blind_spot", "repeat_broken", "zest_max_trials",
              "practice_trials", "quick")
_LISTS = ("frequencies", "block3_frequencies")


def app_defaults() -> dict:
    d = FlickerSettings()
    out = {k: getattr(d, k) for k in APP_FIELDS if hasattr(d, k)}
    out["frequencies"] = list(BLOCK2_FREQUENCIES)
    out["block3_frequencies"] = list(BLOCK3_FREQUENCIES)
    return {k: out[k] for k in APP_FIELDS}


def app_settings(saved: Optional[dict]) -> dict:
    """The defaults with a saved set on top. A set saved before the 6 Dec split (no
    ``block3_frequencies``) keeps its other choices but takes the new frequencies and
    the 0.5 s patch; one saved before forced choice (no ``method``) takes the new gap."""
    out = app_defaults()
    saved = dict(saved or {})
    if saved and "block3_frequencies" not in saved:
        for k in ("frequencies", "train_ms"):
            saved.pop(k, None)
    if saved and "method" not in saved:
        for k in ("iti_min_ms", "iti_max_ms"):
            saved.pop(k, None)
    for k, v in saved.items():
        if k in out:
            out[k] = [float(f) for f in v] if k in _LISTS else v
    return out


def flicker_settings(app: Optional[dict], block: int = 2, **fixed) -> FlickerSettings:
    """The FlickerSettings of Block 2 or 3 from the app's choices."""
    d = dict(app_settings(app))
    b3 = d.pop("block3_frequencies")
    d["frequencies"] = tuple(float(f) for f in (b3 if block == 3 else d["frequencies"]))
    d.pop("repeat_broken", None)
    d["block"] = block
    d.update(fixed)
    return FlickerSettings(**d)
