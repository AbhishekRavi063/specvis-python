"""2-down-1-up staircase for a forced-choice task, one visual-field location.

The rule (Aflah, 7 Dec 2026):

* two correct answers in a row -> the next patch ``coarse_step_db`` fainter;
* one incorrect answer -> the next patch ``coarse_step_db`` stronger;
* from the first reversal on the step is ``fine_step_db`` (the reversing move itself
  already uses it, as in Block 1's Full Threshold 4-2).

Steps are in the app's **contrast dB**, ``10 log10(1/contrast)`` (larger = fainter; core.
contrast_db): 2 then 1, i.e. contrast x1.585 then x1.259. Aflah wrote "4 then 2" on 7 Dec,
when the app's dB was 20 log10; 8 Dec the dB formula changed and these numbers were halved
so the patches stay the same. Whether to keep these steps is Aflah's open question.

A 2-down-1-up staircase settles where two right answers in a row are as likely as one
wrong one: p(correct)^2 = 0.5, i.e. **about 71 % correct** (Levitt 1971, J Acoust Soc Am
49:467). With two alternatives guessing gives 50 %, so the staircase sits above chance.

Stopping and reading the threshold (our choice, 7 Dec, the usual one for this rule):
stop after ``reversals`` reversals; the threshold is the mean of the last ``use_last``
reversal levels. ``max_trials`` is a safety net.

**Not seen at the maximum** (our suggestion): at the strongest contrast a person who
cannot see the patch is right only by luck, half the time, so the staircase stays at
the top. ``wrong_at_max`` wrong answers at the maximum (in all) end it as
CEILING_NOT_SEEN. **Seen at the minimum**: two right in a row at the faintest contrast,
twice, ends it as FLOOR_ALWAYS_SEEN (better than the screen can test).

The class answers the same questions the flicker procedure asks of the other methods
(next_level, record, finished, result, retested, estimate_log ...).
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .base import LocationThreshold, Result, Termination
from ..core.contrast_db import db_to_log10, from_db, to_db

UP_DOWN = "2-down-1-up"


@dataclass(frozen=True)
class UpDownSettings:
    min_contrast: float = 0.001
    max_contrast: float = 1.0
    coarse_step_db: float = 2.0         # contrast x1.585 (was "4" in 20 log10 dB)
    fine_step_db: float = 1.0           # contrast x1.259 (was "2")
    reversals: int = 8
    use_last: int = 6
    max_trials: int = 50
    wrong_at_max: int = 4
    #: Quick descent (11 Dec, to save time): until the first wrong answer, ONE right
    #: answer is enough for the next, fainter step (1-down), so a seen spot walks down
    #: from the strongest contrast in half the patches. From the first wrong answer on
    #: it is the normal 2-down-1-up. A blind spot is right only half the time, so it
    #: stays near the top. Off = the 7 Dec rule from the first patch.
    quick_descent: bool = False
    #: Near the top = not seen (11 Dec): a staircase that ends with its threshold less
    #: than this many dB below the strongest contrast is called "not seen at maximum".
    #: A blind spot answers right half the time by luck, so its reversals sit at the
    #: top; this catches the ones that never collect ``wrong_at_max`` wrong answers
    #: there. 0 = off.
    near_top_db: float = 0.0

    def validate(self) -> None:
        if not 0 < self.min_contrast < self.max_contrast <= 1.0:
            raise ValueError("need 0 < min contrast < max contrast <= 1")
        if self.coarse_step_db <= 0 or self.fine_step_db <= 0:
            raise ValueError("steps must be above 0 dB")
        if not 1 <= self.use_last <= self.reversals:
            raise ValueError("need 1 <= reversals used <= reversals")
        if self.near_top_db < 0:
            raise ValueError("near-the-top must be 0 dB (off) or more")
        if self.max_trials < 4 or self.wrong_at_max < 1:
            raise ValueError("allow at least 4 trials, and 1 or more wrong at the maximum")


class UpDownLocation(LocationThreshold):
    """One location, one 2-down-1-up staircase, starting at ``start_contrast``."""

    def __init__(self, settings: Optional[UpDownSettings] = None,
                 start_contrast: float = 0.05):
        s = settings or UpDownSettings()
        s.validate()
        self.s = s
        self.lo_db = to_db(s.max_contrast)          # strongest patch (smallest dB)
        self.hi_db = to_db(s.min_contrast)          # faintest patch
        self.grid = np.array([math.log10(s.min_contrast), math.log10(s.max_contrast)])
        self.start_db = self._clip(to_db(min(max(start_contrast, 1e-6), 1.0)))
        self.prior_centre_log = db_to_log10(self.start_db)
        self._level_db = self.start_db
        self._run_correct = 0                       # correct answers in a row
        self._direction = 0                         # +1 = last move fainter, -1 stronger
        self.reversal_levels: List[float] = []
        self.history: List[tuple] = []              # (contrast dB, correct)
        self._wrong_at_max = 0
        self._floor_pairs = 0
        self._trials = 0
        self._stop: Optional[Termination] = None
        self.retested = False                       # the flicker procedure asks

    def _clip(self, db: float) -> float:
        return min(self.hi_db, max(self.lo_db, db))

    @property
    def step_db(self) -> float:
        return self.s.coarse_step_db if not self.reversal_levels else self.s.fine_step_db

    def next_level(self) -> float:
        return from_db(self._level_db)

    def _move(self, direction: int) -> None:
        if self._direction and direction != self._direction:
            self.reversal_levels.append(self._level_db)
        self._direction = direction
        self._level_db = self._clip(self._level_db + direction * self.step_db)

    def record(self, seen: bool) -> None:
        if self.finished():
            raise RuntimeError("location already finished")
        level = self._level_db
        self._trials += 1
        self.history.append((round(level, 3), bool(seen)))
        at_max, at_min = level <= self.lo_db + 1e-9, level >= self.hi_db - 1e-9
        if seen and self.s.quick_descent and not any(
                not ok for _, ok in self.history):
            self._run_correct = 0           # quick descent: 1 right = one step fainter
            if at_min:
                self._floor_pairs += 1
            self._move(+1)
        elif seen:
            self._run_correct += 1
            if self._run_correct == 2:
                self._run_correct = 0
                if at_min:
                    self._floor_pairs += 1
                self._move(+1)                      # fainter
        else:
            self._run_correct = 0
            if at_max:
                self._wrong_at_max += 1
            self._move(-1)                          # stronger

        if self._wrong_at_max >= self.s.wrong_at_max:
            self._stop = Termination.CEILING_NOT_SEEN
        elif self._floor_pairs >= 2:
            self._stop = Termination.FLOOR_ALWAYS_SEEN
        elif len(self.reversal_levels) >= self.s.reversals:
            db = self._threshold_db()
            near_top = (self.s.near_top_db > 0 and db is not None
                        and db - self.lo_db < self.s.near_top_db)
            self._stop = (Termination.CEILING_NOT_SEEN if near_top
                          else Termination.CONVERGED)
        elif self._trials >= self.s.max_trials:
            self._stop = Termination.BUDGET_EXHAUSTED

    def finished(self) -> bool:
        return self._stop is not None

    def _threshold_db(self) -> Optional[float]:
        last = self.reversal_levels[-self.s.use_last:]
        return statistics.fmean(last) if len(last) >= 2 else None

    def result(self) -> Result:
        n = self._trials
        if self._stop is None:
            return Result.unusable(Termination.NOT_FINISHED, n, "still running")
        if self._stop is Termination.CEILING_NOT_SEEN:
            if self._wrong_at_max < self.s.wrong_at_max:
                return Result.unusable(self._stop, n, "threshold less than "
                                       f"{self.s.near_top_db:g} dB below the maximum "
                                       "contrast")
            return Result.unusable(self._stop, n, f"{self._wrong_at_max} wrong at the "
                                   "maximum contrast")
        if self._stop is Termination.FLOOR_ALWAYS_SEEN:
            return Result.unusable(self._stop, n, "right twice in a row at the minimum "
                                   "contrast, twice: better than the range")
        db = self._threshold_db()
        if db is None:
            return Result.unusable(self._stop, n, "too few reversals for a threshold")
        used = len(self.reversal_levels[-self.s.use_last:])
        note = f"mean of the last {used} reversals"
        if self._stop is Termination.BUDGET_EXHAUSTED:
            note += f"; stopped at {n} trials with {len(self.reversal_levels)} reversals"
        return Result(True, from_db(db), self._stop, n, note)

    @property
    def trials(self) -> int:
        return self._trials

    @property
    def method_name(self) -> str:
        return UP_DOWN

    @property
    def estimate_log(self) -> float:
        db = self._threshold_db()
        return db_to_log10(db if db is not None else self._level_db)

    posterior_sd = float("nan")
    probing = False
    early_stop = False
    blind_by_quick_rule = False

    def recompute(self, guess: float, lapse: float) -> None:
        """Not used by a staircase."""

    def reopen(self) -> None:
        raise RuntimeError("a 2-down-1-up staircase has no second search")
