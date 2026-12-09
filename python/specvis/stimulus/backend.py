"""What the rest of the program needs from a display, and nothing more.

Every module above this line -- the staircases, the Gabor generator, the geometry, the
trial log -- is pure Python and numpy and has no idea what draws anything. This is the
one seam where a presentation framework enters.

The seam exists because the 25-40 Hz reversal requirement is the part of this study
most likely to force a change of toolkit, and discovering that after the UI is written
would be expensive. A backend implements eight methods; swapping one out touches nothing
else.

**Frame counting, not timers.** :meth:`StimulusBackend.present_train` is specified in
*frames*, never milliseconds, and must flip on vsync. A wall-clock timer cannot hold
12.5 ms phases: the jitter is comparable to the interval being measured, and the SSVEP
spectrum smears.
"""

from __future__ import annotations

import abc
import statistics
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

#: A fixation mark to keep on screen: (centre_px, size_px).
Fixation = Tuple[Tuple[float, float], float]


@dataclass(frozen=True)
class Mark:
    """A labelled circle on an operator or results screen, e.g. one tested location."""

    centre_px: Tuple[float, float]
    radius_px: float
    label: str
    colour: str = "white"


#: A frame longer than this many refreshes counts as LATE. Lab PC, 7 Dec 2026: after a
#: PsychoPy TextStim every frame at 240 Hz took ~5.7 ms = 1.37 refreshes -- slow enough to
#: turn 30 Hz into ~22 Hz, yet under the 1.5 refreshes that count as "dropped".
LATE_FACTOR = 1.25

#: A run whose typical patch frame is more than this fraction longer than one refresh is
#: flagged as running slow in session.json.
SLOW_FRACTION = 0.05

#: Written next to the frame timing in session.json, so nobody mistakes it for a
#: photodiode measurement.
SOURCE = "software self-report (flip() times), not photodiode-validated"


@dataclass
class PresentationReport:
    """What the display actually did, as opposed to what it was asked to do.

    Every field here is **software self-report**. None of it is photodiode-validated,
    and until it is, none of it may be presented as verified timing.
    """

    #: Frames actually shown. A static patch may stop early by the clock (9 Dec 2026).
    frames_presented: int
    reversals_presented: int
    measured_refresh_hz: float
    dropped_frames: int
    frame_intervals_ms: List[float] = field(default_factory=list)
    onset_timestamp: float = 0.0
    #: Keys pressed during the train, as (key, ms from the first frame).
    keys: List[Tuple[str, float]] = field(default_factory=list)

    @property
    def dropped_any(self) -> bool:
        return self.dropped_frames > 0

    def actual_reversals_per_second(self, requested_frames_per_reversal: int) -> float:
        if requested_frames_per_reversal <= 0 or self.measured_refresh_hz <= 0:
            return 0.0
        return self.measured_refresh_hz / requested_frames_per_reversal

    def _nominal_ms(self) -> float:
        hz = self.measured_refresh_hz
        return 1000.0 / hz if hz == hz and hz > 0 else float("nan")

    @property
    def median_frame_ms(self) -> float:
        """The typical frame of this patch (ms); one refresh if the display kept up."""
        if not self.frame_intervals_ms:
            return self._nominal_ms()
        return statistics.median(self.frame_intervals_ms)

    @property
    def shown_ms(self) -> float:
        """How long the patch was really on the screen (ms), from the frame times.

        The intervals run from the first flip to the last one; the last frame's own
        length is not measured, so it is taken as the typical frame."""
        if not self.frames_presented:
            return 0.0
        measured = list(self.frame_intervals_ms)[:self.frames_presented]
        missing = self.frames_presented - len(measured)
        return sum(measured) + missing * self.median_frame_ms

    @property
    def late_frames(self) -> int:
        """Frames longer than LATE_FACTOR refreshes (a stricter count than dropped)."""
        nominal = self._nominal_ms()
        if nominal != nominal:
            return 0
        return sum(1 for i in self.frame_intervals_ms if i > LATE_FACTOR * nominal)

    def timing_columns(self) -> dict:
        """The trials.csv columns that make slow frames visible (7 Dec 2026)."""
        return dict(median_frame_ms=round(self.median_frame_ms, 3),
                    shown_ms=round(self.shown_ms, 1), late_frames=self.late_frames)

    def describe(self) -> str:
        return (
            f"{self.frames_presented} frames, {self.reversals_presented} reversals, "
            f"measured {self.measured_refresh_hz:.2f} Hz, "
            f"{self.dropped_frames} dropped"
            + ("  [TIMING IS SOFTWARE SELF-REPORT, NOT PHOTODIODE-VALIDATED]"
               if self.frames_presented else "")
        )


@dataclass(frozen=True)
class Texture:
    """A patch ready to draw: 0-1 brightness, and where it goes.

    The generator produces these; the backend uploads them. Keeping the pixels as a
    plain array means the same patch can be checked numerically in a test that never
    opens a window.
    """

    brightness: np.ndarray          # 2-D, values in [0, 1]
    centre_px: tuple[float, float]

    def __post_init__(self) -> None:
        if self.brightness.ndim != 2:
            raise ValueError("a texture is a 2-D brightness array")
        if self.brightness.min() < 0.0 or self.brightness.max() > 1.0:
            raise ValueError("brightness must be within [0, 1]")


class StimulusBackend(abc.ABC):
    """A full-screen display that can present patches on vsync."""

    #: The flat-field correction in use (specvis.core.flatfield.FlatField), or None.
    #: None is the default, and then nothing is drawn differently.
    _flat_field = None

    def set_flat_field(self, flat_field) -> None:
        """Correct the screen's evenness from now on (None: off). Call after open()."""
        self._flat_field = flat_field

    @property
    def flat_field_info(self) -> dict:
        """What the session records: the map, strength and dither seed, or 'none'."""
        from ..core.flatfield import NO_FLAT_FIELD
        ff = self._flat_field
        return dict(NO_FLAT_FIELD) if ff is None else ff.info()

    def texture_pixels(self, texture: "Texture") -> np.ndarray:
        """The 0-1 brightness actually drawn for a patch: as generated, or corrected for
        the screen's evenness at its place when a flat-field map is in use."""
        if self._flat_field is None:
            return texture.brightness
        return self._flat_field.correct_patch(texture.brightness, texture.centre_px)

    @property
    @abc.abstractmethod
    def refresh_hz(self) -> float:
        """Measured refresh rate.

        Measured, not the rate the operating system claims: an adaptive-refresh panel
        reports a nominal rate it does not hold. The development MacBook's ProMotion
        display measures 118.9 Hz, not the 120 it advertises, and that difference makes
        every "exact" rate inexact.
        """

    @abc.abstractmethod
    def open(self, width_px: int, height_px: int, background_brightness: float) -> None:
        """Open the stimulus window and wait for the display to settle."""

    @abc.abstractmethod
    def close(self) -> None: ...

    @property
    @abc.abstractmethod
    def size_px(self) -> Tuple[int, int]:
        """The window's real size in pixels, which full screen may set differently
        from the size requested in :meth:`open`."""

    @abc.abstractmethod
    def draw_fixation(self, centre_px: tuple[float, float], size_px: float) -> None:
        """Draw the fixation mark. A cross, not a dot -- it gives the eye a vertex."""

    @abc.abstractmethod
    def present_train(self, polarities: Sequence[Texture], frames_per_reversal: int,
                      total_frames: int, fixation: Optional[Fixation] = None,
                      response_keys: Sequence[str] = ()) -> PresentationReport:
        """Present a reversal train, flipping between polarities on vsync.

        :param polarities: two textures of identical mean luminance. A train of one
                           texture is a static patch.
        :param frames_per_reversal: flip every this many frames. Must be an integer so
                                    the two phases are symmetric.
        :param total_frames: how long the train runs, in frames.
        :param fixation: a fixation mark drawn on every frame of the train.
        :param response_keys: keys collected during the train, timed from its first
                              frame, so a press while the stimulus is up is not lost.

        Implementations must count frames, never consult a clock to decide when to
        flip, and must report dropped frames honestly rather than silently catching up.
        """

    @abc.abstractmethod
    def wait_for_key(self, keys: Sequence[str], timeout_ms: Optional[float],
                     fixation: Optional[Fixation] = None, clear_events: bool = True
                     ) -> tuple[Optional[str], Optional[float]]:
        """Wait for one of ``keys``. Returns ``(key, latency_ms)``, or ``(None, None)``.

        Latency is measured from the last flip, so it is comparable across backends.
        It still includes toolkit and keyboard latency and is not a physiological
        reaction time. ``fixation`` stays on screen while waiting; ``clear_events``
        false keeps presses made just before the call.
        """

    def wait_for_key_watching(self, keys: Sequence[str], timeout_ms: Optional[float],
                              fixation: Optional[Fixation] = None, clear_events: bool = True,
                              on_frame=None) -> tuple[Optional[str], Optional[float]]:
        """:meth:`wait_for_key`, calling ``on_frame()`` before every screen refresh (the
        live red / white + while the person answers); ``on_frame()`` returning True ends the
        wait at once with (None, None). Default: no calls, a plain wait --
        screens without a frame loop (tests) behave exactly as before."""
        return self.wait_for_key(keys, timeout_ms, fixation=fixation, clear_events=clear_events)

    @abc.abstractmethod
    def show_screen(self, text: str, marks: Sequence[Mark] = (),
                    keys: Sequence[str] = ("space",)) -> str:
        """Show text (and optional marks) until one of ``keys`` is pressed; return it."""

    def show_message(self, text: str, ms: float, fixation: Optional[Fixation] = None) -> None:
        """A short message for ``ms`` milliseconds, no key needed, with the fixation mark
        still drawn (e.g. 'Keep looking at the +' after the eye moved). Default: nothing."""

    def show_status(self, text: str, marks: Sequence[Mark], ms: float,
                    keys: Sequence[str] = ("space",)) -> Optional[str]:
        """Text and marks for about ``ms`` milliseconds, then return: the key pressed, or
        None. For live screens redrawn in a loop (e.g. head positioning). Default: a
        screen that waits for a key."""
        return self.show_screen(text, marks, keys)

    def pointer_px(self) -> Optional[Tuple[float, float]]:
        """The mouse pointer in screen pixels (top-left, y down), or None when this
        display cannot tell. Used only to stand in for an eye tracker in testing."""
        return None


class NullBackend(StimulusBackend):
    """A backend that draws nothing, for testing everything above the seam.

    Reports a perfect display: the requested frames, no drops, the nominal refresh. A
    test that passes against this proves the logic, never the timing.
    """

    def __init__(self, refresh_hz: float = 120.0,
                 scripted_keys: Optional[List[tuple[str, float]]] = None):
        self._refresh = refresh_hz
        self._scripted = list(scripted_keys or [])
        self.opened = False
        self.trains: List[tuple[int, int]] = []
        self.screens: List[str] = []
        self._size = (0, 0)

    @property
    def refresh_hz(self) -> float:
        return self._refresh

    def open(self, width_px: int, height_px: int, background_brightness: float) -> None:
        self.opened = True
        self._size = (int(width_px), int(height_px))

    def close(self) -> None:
        self.opened = False

    @property
    def size_px(self) -> Tuple[int, int]:
        return self._size

    def draw_fixation(self, centre_px: tuple[float, float], size_px: float) -> None:
        pass

    def show_screen(self, text: str, marks: Sequence[Mark] = (),
                    keys: Sequence[str] = ("space",)) -> str:
        self.screens.append(text)
        return keys[0]

    def show_message(self, text: str, ms: float, fixation: Optional[Fixation] = None) -> None:
        self.messages = getattr(self, "messages", [])
        self.messages.append(text)

    def show_status(self, text: str, marks: Sequence[Mark], ms: float,
                    keys: Sequence[str] = ("space",)) -> Optional[str]:
        self.statuses = getattr(self, "statuses", [])
        self.statuses.append((text, list(marks)))
        return keys[0] if keys else None

    def present_train(self, polarities: Sequence[Texture], frames_per_reversal: int,
                      total_frames: int, fixation: Optional[Fixation] = None,
                      response_keys: Sequence[str] = ()) -> PresentationReport:
        if not polarities:
            raise ValueError("a train needs at least one polarity")
        self.trains.append((frames_per_reversal, total_frames))
        reversals = (total_frames // frames_per_reversal) if frames_per_reversal else 0
        interval = 1000.0 / self._refresh
        return PresentationReport(
            frames_presented=total_frames,
            reversals_presented=reversals,
            measured_refresh_hz=self._refresh,
            dropped_frames=0,
            frame_intervals_ms=[interval] * total_frames,
        )

    def wait_for_key(self, keys: Sequence[str], timeout_ms: Optional[float],
                     fixation: Optional[Fixation] = None, clear_events: bool = True
                     ) -> tuple[Optional[str], Optional[float]]:
        if not self._scripted:
            return (None, None)
        key, latency = self._scripted.pop(0)
        return (key, latency) if key in keys else (None, None)


def frame_timing_summary(rows, refresh_hz: float, asked_ms: Optional[float] = None) -> dict:
    """session.json's view of the frame timing over all patches of a run.

    **Software self-report, not photodiode-validated:** the times are when PsychoPy's
    flip() returned, so they show a display that runs slow (the lab PC's 5.7 ms frames
    after text) but cannot prove what the screen itself showed. 48 frames at the lab's
    239.96 Hz = 200.03 ms; exactly 200.000 ms is not a whole number of frames.

    ``rows`` are trials.csv rows; those with a ``median_frame_ms`` are patches. The
    refresh is the one measured when the window opened, before any text was drawn -- so a
    display that slowed down later shows here as ``slow``, instead of moving the yardstick.

    ``asked_ms`` (static patches, Block 1): also report shown_ms against it, and
    ``duration_ok`` when the median patch is within one refresh of it. ``slow`` still
    means slow frames, which flicker trains (counted in frames) cannot absorb.
    """
    medians = [float(r["median_frame_ms"]) for r in rows
               if str(r.get("median_frame_ms", "")).strip() not in ("", "nan")]
    expected = 1000.0 / refresh_hz if refresh_hz == refresh_hz and refresh_hz > 0 else None
    if not medians:
        return dict(patches=0, expected_frame_ms=expected, slow=None,
                    note="no patch frame times recorded", source=SOURCE)
    typical = statistics.median(medians)
    late = sum(int(float(r.get("late_frames") or 0)) for r in rows
               if str(r.get("median_frame_ms", "")).strip() not in ("", "nan"))
    slow_patches = (sum(1 for m in medians if m > expected * (1 + SLOW_FRACTION))
                    if expected else None)
    out = dict(patches=len(medians), median_frame_ms=round(typical, 3),
               worst_patch_median_frame_ms=round(max(medians), 3),
               expected_frame_ms=None if expected is None else round(expected, 3),
               late_frames=late, late_limit=f"> {LATE_FACTOR} refreshes",
               patches_slow=slow_patches,
               slow=None if expected is None else typical > expected * (1 + SLOW_FRACTION),
               source=SOURCE)
    shown = [float(r["shown_ms"]) for r in rows
             if str(r.get("shown_ms", "")).strip() not in ("", "nan")
             and str(r.get("median_frame_ms", "")).strip() not in ("", "nan")]
    if asked_ms is not None and shown and expected:
        # Static patches (Block 1) stop by the clock since 9 Dec, so slow frames no longer
        # make them long: judge their duration by shown_ms against the asked duration.
        median_shown = statistics.median(shown)
        out.update(asked_ms=round(asked_ms, 1), shown_ms_median=round(median_shown, 1),
                   shown_ms_min=round(min(shown), 1), shown_ms_max=round(max(shown), 1),
                   duration_ok=abs(median_shown - asked_ms) <= expected)
    if out["slow"] and out.get("duration_ok"):
        out["note"] = (f"Frames were slow ({typical:.2f} ms, not {expected:.2f} ms), but the "
                       f"patches were stopped by the clock: median {out['shown_ms_median']} ms "
                       f"for {out['asked_ms']} ms asked, so the duration is right. Judge "
                       "static patches by shown_ms, not by the frame times.")
    elif out["slow"]:
        out["note"] = (f"SLOW: the typical patch frame was {typical:.2f} ms, not "
                       f"{expected:.2f} ms. Patches lasted longer and flickered slower than "
                       "asked (see shown_ms in trials.csv).")
    return out
