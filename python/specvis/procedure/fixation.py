"""Where the eye is looking, during perimetry: the fixation monitor.

The procedure asks a monitor two things: where the eye is **now** (to start a patch
only once the eye is on the +), and where it was **during** a patch (to throw away a
trial in which the eye moved). Gaze is given in visual-field degrees from the +,
x right and y up, or None when there is no usable sample (a blink, tracking lost).

Three monitors:

* :class:`NoMonitor`: assumes perfect fixation. Used with the blind-spot check, or with
  no check at all.
* :class:`MouseMonitor`: the mouse pointer stands in for the eye. Only for trying the
  procedure without a tracker: keep the pointer on the + and the test runs; move it
  away and trials are thrown away.
* :class:`TobiiMonitor`: a Tobii Pro eye tracker (built for the Pro Fusion) through the
  Tobii Pro SDK. **Not yet tried on the device.** The tracker's display area must be
  set up, and the eye calibrated, in Tobii Pro Eye Tracker Manager before the session.
  The SDK (``tobii-research``) is published for **Python 3.10 only**, and the app runs
  on 3.11; so unless the SDK imports here, gaze comes from ``tools/tobii_bridge.py``,
  run in its own Python 3.10 environment, which forwards every sample over UDP on this
  computer (127.0.0.1, port ``BRIDGE_PORT``).

:class:`ScriptedMonitor` gives tests a gaze path without any hardware.
"""

from __future__ import annotations

import collections
import json
import math
import socket
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

Gaze = Optional[Tuple[float, float]]           # field degrees from the +, or None
Sample = Tuple[float, Gaze]                    # (time.perf_counter(), gaze)

FIX_BLIND_SPOT, FIX_NONE, FIX_TRACKER, FIX_MOUSE = "blind spot", "none", "eye tracker", "mouse"
FIXATION_MODES = (FIX_BLIND_SPOT, FIX_NONE, FIX_TRACKER, FIX_MOUSE)
GAZE_MODES = (FIX_TRACKER, FIX_MOUSE)          # the modes that watch the eye
BRIDGE_PORT = 5555                             # tools/tobii_bridge.py -> the app (UDP)
BRIDGE_CMD_PORT = BRIDGE_PORT + 1              # the app -> the bridge: calibration commands


def screen_plane(area: Optional[dict]):
    """(centre, right, up, normal) of the screen from a display area's corners, or None.
    The normal points out of the screen, towards the person."""
    try:
        import numpy as np
        tl, tr_, bl = (np.array(area[k], dtype=float)
                       for k in ("top_left", "top_right", "bottom_left"))
    except (KeyError, TypeError, ValueError):
        return None
    right, up = tr_ - tl, tl - bl
    if not (np.linalg.norm(right) > 0 and np.linalg.norm(up) > 0):
        return None
    right, up = right / np.linalg.norm(right), up / np.linalg.norm(up)
    normal = np.cross(right, up)
    if normal[2] < 0:                       # towards the person (+z in Tobii's UCS)
        normal = -normal
    return (bl + (tr_ - tl) / 2.0 + (tl - bl) / 2.0, right, up, normal)


def distance_to_screen(origin, plane) -> Optional[float]:
    """The eye's square-on distance from the screen plane (mm); with no plane, the
    tracker's z (distance from the tracker, which reads about 4-5 cm more on the lab's
    tilted tracker)."""
    if origin is None:
        return None
    if plane is not None and not any(math.isnan(c) for c in origin[:3]):
        import numpy as np
        return float(abs((np.array(origin[:3], dtype=float) - plane[0]) @ plane[3]))
    z = origin[2]
    return None if math.isnan(z) else float(z)


class LiveFixation:
    """Is the eye on the + right now? For the live red / white + (lab report 16 Nov, B1:
    feedback also while the person answers and between patches, not only before a patch).

    The same rules as before a patch: gaze off the + for longer than ``grace_ms`` is
    "off"; a gap in the gaze of up to ``dropout_ms`` keeps the last state; a longer gap (a
    blink, the eye out of view) is "unknown", never "off". Times are in seconds."""

    ON, OFF, UNKNOWN = "on", "off", "unknown"

    def __init__(self, tolerance_deg: float, grace_ms: float, dropout_ms: float):
        self.tol, self.grace, self.dropout = tolerance_deg, grace_ms / 1000.0, dropout_ms / 1000.0
        self.state = self.UNKNOWN
        self._off_since: Optional[float] = None
        self._lost_since: Optional[float] = None

    def update(self, t: float, g: Gaze) -> str:
        if g is None:
            if self._lost_since is None:
                self._lost_since = t
            if t - self._lost_since > self.dropout:
                self.state, self._off_since = self.UNKNOWN, None
            return self.state
        self._lost_since = None
        if math.hypot(*g) <= self.tol:
            self.state, self._off_since = self.ON, None
        else:
            if self._off_since is None:
                self._off_since = t
            if t - self._off_since > self.grace or self.grace <= 0:
                self.state = self.OFF
        return self.state


class ClockAlign:
    """Tracker time -> this computer's ``time.perf_counter()`` (lab report B6).

    Each sample carries the tracker's own time stamp; its arrival time here is that plus
    a transport delay that varies (the bridge, UDP, Python's threads). The smallest
    (arrival - tracker time) over the last ``window`` samples is the delay with no queueing,
    so ``tracker time + that`` puts every sample at the moment it was taken, to within the
    shortest transport time, and follows slow drift between the two clocks."""

    def __init__(self, window: int = 1000):
        self.window = window
        self._i = 0
        self._mins: collections.deque = collections.deque()      # (index, offset), rising
        self.offset_s: Optional[float] = None

    def stamp(self, device_s: float, arrival_s: float) -> float:
        # A tracker time that does not move on (or jumps back) cannot be trusted: use the
        # arrival time for that sample rather than stamping it in the past.
        last = getattr(self, "_last_device", None)
        self._last_device = device_s
        if last is not None and device_s <= last:
            return arrival_s
        off = arrival_s - device_s
        while self._mins and self._mins[-1][1] >= off:
            self._mins.pop()
        self._mins.append((self._i, off))
        while self._mins[0][0] <= self._i - self.window:
            self._mins.popleft()
        self._i += 1
        self.offset_s = self._mins[0][1]
        aligned = device_s + self.offset_s
        return aligned if arrival_s - aligned <= 0.5 else arrival_s


class FixationMonitor:
    """The interface the procedure uses. Subclasses fill :meth:`_read` or push samples."""

    kind = FIX_NONE
    watches_gaze = False

    def __init__(self) -> None:
        self.samples: List[Sample] = []
        self._to_deg: Optional[Callable[[float, float], Tuple[float, float]]] = None
        self._lock = threading.Lock()
        #: Eye openness of the tested eye: (time, mm or None when not valid).
        self.openness: List[Tuple[float, Optional[float]]] = []
        #: Tracker notifications (connection lost / restored, calibration or display
        #: area changed, buffer overflows, device warnings): {"t", "event", "info"}.
        self.events: List[dict] = []

    def begin(self, backend, to_deg: Callable[[float, float], Tuple[float, float]]) -> None:
        """Start watching. ``to_deg`` turns screen pixels (top-left, y down) into field
        degrees from the +."""
        self._to_deg = to_deg

    def end(self) -> None:
        pass

    def _read(self) -> Gaze:
        return (0.0, 0.0)

    def current(self) -> Gaze:
        """Gaze now. Also kept as a sample, so polled monitors build a record too."""
        g = self._read()
        self._add(time.perf_counter(), g)
        return g

    # -- drift correction (lab PC, 9 Dec 2026) -----------------------------------------
    #: The measured gaze slid ~2.5 deg down-left within 3 min while the person kept
    #: looking at the + (head settling in the chin rest; calibration 1.2 deg), so every
    #: blink dip and small movement crossed the 3 deg limit and turned the + red. Like an
    #: EyeLink drift correction, but continuous: the median gaze of the last
    #: DRIFT_WINDOW_S seconds (only samples within DRIFT_ACCEPT_DEG of the current
    #: estimate, so looks at a patch do not count) is taken as "on the +" and subtracted,
    #: at most DRIFT_MAX_DEG. Off until :meth:`enable_drift_correction` (the procedure
    #: switches it on after calibration and validation, which must see raw gaze). Every
    #: update is kept in ``drift_log`` (time, dx, dy) and saved in session.json; raw gaze
    #: = saved gaze + the drift at that time.
    DRIFT_WINDOW_S = 10.0
    DRIFT_ACCEPT_DEG = 4.0
    DRIFT_MAX_DEG = 2.0
    DRIFT_UPDATE_S = 0.5
    DRIFT_MIN_SAMPLES = 200

    def enable_drift_correction(self, on: bool = True) -> None:
        with self._lock:
            self.drift_on = on
            self._drift = (0.0, 0.0)
            self._drift_recent: collections.deque = collections.deque()
            self._drift_next = 0.0
            if not hasattr(self, "drift_log"):
                self.drift_log: List[Tuple[float, float, float]] = []

    def _correct(self, t: float, g: Gaze) -> Gaze:
        """Called with the lock held."""
        if g is None or not getattr(self, "drift_on", False):
            return g
        x, y = g
        dx, dy = self._drift
        recent = self._drift_recent
        if math.hypot(x - dx, y - dy) <= self.DRIFT_ACCEPT_DEG:
            recent.append((t, x, y))
        while recent and t - recent[0][0] > self.DRIFT_WINDOW_S:
            recent.popleft()
        if t >= self._drift_next and len(recent) >= self.DRIFT_MIN_SAMPLES:
            xs = sorted(p[1] for p in recent)
            ys = sorted(p[2] for p in recent)
            mx, my = xs[len(xs) // 2], ys[len(ys) // 2]
            r = math.hypot(mx, my)
            if r > self.DRIFT_MAX_DEG:
                mx, my = mx * self.DRIFT_MAX_DEG / r, my * self.DRIFT_MAX_DEG / r
            self._drift = (mx, my)
            self._drift_next = t + self.DRIFT_UPDATE_S
            self.drift_log.append((round(t, 3), round(mx, 3), round(my, 3)))
            dx, dy = mx, my
        return (x - dx, y - dy)

    def drift_summary(self) -> Optional[dict]:
        log = getattr(self, "drift_log", None)
        if not log:
            return None
        sizes = [math.hypot(dx, dy) for _, dx, dy in log]
        return dict(rule=(f"continuous drift correction: median gaze of the last "
                          f"{self.DRIFT_WINDOW_S:g} s (samples within {self.DRIFT_ACCEPT_DEG:g} "
                          f"deg) taken as the +, at most {self.DRIFT_MAX_DEG:g} deg; saved gaze "
                          "and all fixation checks are corrected; raw = saved + drift"),
                    max_deg=round(max(sizes), 3), final_deg=round(sizes[-1], 3),
                    log_t_dx_dy=[list(e) for e in log])

    def _add(self, t: float, g: Gaze) -> None:
        with self._lock:
            self.samples.append((t, self._correct(t, g)))

    def between(self, t0: float, t1: float) -> List[Gaze]:
        with self._lock:
            return [g for t, g in self.samples if t0 <= t <= t1]

    def longest_gap_ms(self, t0: float, t1: float) -> float:
        """The longest stretch between t0 and t1 with no valid gaze (ms), from the last
        valid sample before the gap (or t0) to the next valid one (or t1); 0 when no
        sample was missing. A blink lasts roughly 100-400 ms; lost single samples a few ms."""
        with self._lock:
            pts = [(t, g) for t, g in self.samples if t0 <= t <= t1]
        if not any(g is None for _, g in pts):
            return 0.0
        longest, gap_start, last_valid = 0.0, None, t0
        for t, g in pts:
            if g is None:
                if gap_start is None:
                    gap_start = last_valid
            else:
                if gap_start is not None:
                    longest, gap_start = max(longest, t - gap_start), None
                last_valid = t
        if gap_start is not None:
            longest = max(longest, t1 - gap_start)
        return 1000.0 * longest

    def look_away(self, t0: float, t1: float, tolerance_deg: float) -> Tuple[float, float]:
        """Between t0 and t1: (largest offset of the gaze from the + in degrees, nan when
        no valid sample; the longest stretch off the + in ms, from the first sample outside
        the tolerance to the next one back inside it, or t1). Gaps neither end nor start a
        stretch."""
        with self._lock:
            pts = [(t, g) for t, g in self.samples if t0 <= t <= t1 and g is not None]
        if not pts:
            return float("nan"), 0.0
        worst = max(math.hypot(*g) for _, g in pts)
        longest, since = 0.0, None
        for t, g in pts:
            if math.hypot(*g) > tolerance_deg:
                if since is None:
                    since = t
            elif since is not None:
                longest, since = max(longest, t - since), None
        if since is not None:
            longest = max(longest, t1 - since)
        return worst, 1000.0 * longest

    def openness_between(self, t0: float, t1: float) -> List[Optional[float]]:
        """The tested eye's lid opening (mm; None = not valid) between t0 and t1; empty
        when the tracker does not report it."""
        with self._lock:
            return [v for t, v in self.openness if t0 <= t <= t1]

    def typical_openness(self) -> Optional[float]:
        """The median valid lid opening so far (mm): this person's 'open'."""
        with self._lock:
            vals = sorted(v for _, v in self.openness[-5000:] if v is not None)
        return vals[len(vals) // 2] if vals else None

    def problem(self) -> Optional[str]:
        """Why the tracker cannot be trusted right now (connection lost, no data), or None."""
        return None

    def patch_shown(self, t0: float, t1: float) -> None:
        """Called after every patch with its start and end (time.perf_counter())."""

    # -- calibration (eye trackers that can be calibrated from the app) -----------------
    calibration_supported = False

    def cal_enter(self, eye: Optional[str] = None) -> None:
        """Start calibrating; ``eye`` 'L' or 'R' calibrates only that eye (monocular)."""
        raise NotImplementedError

    def cal_point(self, x: float, y: float) -> bool:
        """Collect calibration data while the person looks at (x, y): fractions of the
        display area, from the top-left. True when the tracker accepted the point."""
        raise NotImplementedError

    def cal_compute(self) -> dict:
        """Compute and apply the calibration: {"ok": bool, "status": str, "points": n,
        "cal_points": Tobii's result per point (tobii_calibration_points), or []}."""
        raise NotImplementedError

    def cal_leave(self) -> None:
        raise NotImplementedError

    def eye_distance_mm(self, window_s: float = 0.5) -> Optional[float]:
        """How far the tested eye is from the screen (mm), if the tracker can tell."""
        return None

    def display_area(self) -> Optional[dict]:
        """Where the tracker thinks the screen is: {"width_mm", "height_mm", corners}.
        None when there is no tracker to ask."""
        return None

    def set_screen_plane(self, area: Optional[dict]) -> None:
        """Tell the monitor where the screen is (the tracker's display area: corners in
        mm, User Coordinate System), so the eye's distance is measured to the screen
        plane, square on, rather than to the tracker. Ignored without corners."""
        self._plane = screen_plane(area)

    def head_position(self) -> Optional[dict]:
        """For the positioning screen: {"left": (x, y, z) mm or None, "right": ...,
        "distance_mm"}, in Tobii's User Coordinate System (origin at the tracker's front
        centre, x to the person's right, y up, z towards the person). None when the
        tracker cannot tell."""
        return None

    def target_shown(self, x_deg: float, y_deg: float) -> None:
        """A calibration / validation dot is now at (x_deg, y_deg). Real trackers ignore
        this; simulated observers use it to look there."""

    def describe(self) -> str:
        return "no eye tracking"


class NoMonitor(FixationMonitor):
    """Perfect fixation assumed; records nothing."""

    def current(self) -> Gaze:
        return (0.0, 0.0)

    def between(self, t0: float, t1: float) -> List[Gaze]:
        return [(0.0, 0.0)]


class MouseMonitor(FixationMonitor):
    """The mouse pointer as the eye -- for trying the procedure without a tracker.

    A polled monitor: it has samples only when asked, so the procedure polls it just
    before and just after each patch."""

    kind = FIX_MOUSE
    watches_gaze = True

    def begin(self, backend, to_deg) -> None:
        super().begin(backend, to_deg)
        self._backend = backend
        if backend.pointer_px() is None:
            raise RuntimeError("this display cannot report the mouse position")

    def _read(self) -> Gaze:
        px = self._backend.pointer_px()
        return None if px is None else self._to_deg(*px)

    def describe(self) -> str:
        return "MOUSE stands in for the eye (testing only, not a real fixation check)"


class ScriptedMonitor(FixationMonitor):
    """For tests: gaze from a function of the number of patches shown so far."""

    kind = FIX_TRACKER
    watches_gaze = True

    def __init__(self, gaze_for_patch: Callable[[int], Gaze]):
        super().__init__()
        self.gaze_for_patch = gaze_for_patch
        self.patch = 0

    def current(self) -> Gaze:
        return (0.0, 0.0)                       # always back on the + between patches

    def patch_shown(self, t0: float, t1: float) -> None:
        self._add((t0 + t1) / 2.0, self.gaze_for_patch(self.patch))
        self.patch += 1

    def describe(self) -> str:
        return "scripted gaze (test)"


def tobii_calibration_ok(tr, status, eye) -> bool:
    """Whether a Tobii calibration answer is a success. Lab report 16 Nov: a monocular
    calibration answers "success, left/right eye", never plain "success", so comparing with
    plain success marked every one-eye calibration as failed. ``eye`` is the eye being
    calibrated (tr.SELECTED_EYE_*), None for both; a success for the other eye is not one.
    The same rule as calibration_ok in tools/tobii_bridge.py (which runs without this
    package, on Python 3.10); tests check both."""
    if status == tr.CALIBRATION_STATUS_SUCCESS:
        return True
    if eye is not None and eye == getattr(tr, "SELECTED_EYE_LEFT", object()):
        return status == getattr(tr, "CALIBRATION_STATUS_SUCCESS_LEFT_EYE", object())
    if eye is not None and eye == getattr(tr, "SELECTED_EYE_RIGHT", object()):
        return status == getattr(tr, "CALIBRATION_STATUS_SUCCESS_RIGHT_EYE", object())
    return False


def tobii_calibration_points(tr, res) -> list:
    """Tobii's calibration result, per point (what its calibration plot draws): where the
    target was, and for each eye the mean of the samples the tracker used there, as
    display-area fractions (top-left 0,0): {"x", "y", "left": [x, y, used, total] or None,
    "right": ...}. The same rule as calibration_points in tools/tobii_bridge.py; tests
    check both."""
    used_flag = getattr(tr, "VALIDITY_VALID_AND_USED", "validity_valid_and_used")
    out = []
    for point in getattr(res, "calibration_points", None) or ():
        x, y = point.position_on_display_area
        row = {"x": round(float(x), 4), "y": round(float(y), 4)}
        samples = list(point.calibration_samples)
        for side in ("left", "right"):
            used = [getattr(s, side + "_eye") for s in samples]
            used = [e.position_on_display_area for e in used if e.validity == used_flag]
            row[side] = ([round(sum(u[0] for u in used) / len(used), 4),
                          round(sum(u[1] for u in used) / len(used), 4), len(used), len(samples)]
                         if used else None)
        out.append(row)
    return out


class TobiiMonitor(FixationMonitor):
    """A Tobii Pro screen-based eye tracker (Pro Fusion) via the Tobii Pro SDK.

    Gaze arrives on the SDK's own thread (120 or 250 samples a second) and is stamped
    with ``time.perf_counter()`` on arrival, so it lines up with the procedure's clock to
    within the SDK's latency (a few ms). Only the tested eye is used: the other eye is
    patched, and its samples are invalid anyway.

    The SDK reports gaze as a fraction of the *display area* set up in Tobii Pro Eye
    Tracker Manager; that area must be the stimulus screen, exactly.
    """

    kind = FIX_TRACKER
    watches_gaze = True

    def __init__(self, eye: str = "R", serial: Optional[str] = None):
        super().__init__()
        self.eye = eye
        self.serial = serial
        self._tracker = None
        self._size = (0, 0)
        self._depths: List[Tuple[float, float]] = []
        self.model = ""
        self.clock = ClockAlign()
        self._upg: Tuple[float, Dict[str, Optional[tuple]]] = (0.0, {})
        self._last_packet = 0.0
        self._connection_lost = False
        self._sdk_subs: List[tuple] = []

    #: Tobii notifications worth keeping (lab report B6); those this SDK lacks are skipped.
    NOTIFICATIONS = ("CONNECTION_LOST", "CONNECTION_RESTORED", "CALIBRATION_CHANGED",
                     "DISPLAY_AREA_CHANGED", "GAZE_OUTPUT_FREQUENCY_CHANGED",
                     "EYE_TRACKING_MODE_CHANGED", "DEVICE_FAULTS", "DEVICE_WARNINGS")

    def begin(self, backend, to_deg) -> None:
        super().begin(backend, to_deg)
        self._size = backend.size_px
        try:
            import tobii_research as tr          # noqa: F401
        except ImportError:
            self._begin_bridge()
            return
        self._tr = tr
        found = tr.find_all_eyetrackers()
        if self.serial:
            found = [t for t in found if t.serial_number == self.serial]
        if not found:
            raise RuntimeError("No Tobii eye tracker found. Check the USB cable and that "
                               "Tobii Pro Eye Tracker Manager can see it.")
        self._tracker = found[0]
        self.model = f"{self._tracker.model} ({self._tracker.serial_number})"
        self._subscribe(tr.EYETRACKER_GAZE_DATA, self._on_sdk_gaze)
        self._subscribe(getattr(tr, "EYETRACKER_USER_POSITION_GUIDE", None),
                        self._on_user_position)
        if getattr(tr, "CAPABILITY_HAS_EYE_OPENNESS_DATA", None) in getattr(
                self._tracker, "device_capabilities", ()):
            self._subscribe(getattr(tr, "EYETRACKER_EYE_OPENNESS_DATA", None),
                            self._on_sdk_openness)
        for name in self.NOTIFICATIONS:
            self._subscribe(getattr(tr, "EYETRACKER_NOTIFICATION_" + name, None),
                            lambda d, n=name: self._on_event(n.lower(), d))
        self._subscribe(getattr(tr, "EYETRACKER_STREAM_ERRORS", None),
                        lambda d: self._on_event("stream_error", d))

    def _subscribe(self, stream, callback) -> None:
        if stream is None:
            return
        try:
            self._tracker.subscribe_to(stream, callback, as_dictionary=True)
            self._sdk_subs.append((stream, callback))
        except Exception:                              # noqa: BLE001 -- not on this model
            pass

    def _sdk_time(self, data: dict) -> float:
        """A sample's own time (the tracker's system time stamp, us), on our clock."""
        ts = data.get("system_time_stamp")
        now = time.perf_counter()
        return now if ts is None else self.clock.stamp(ts / 1e6, now)

    def _on_sdk_gaze(self, data: dict) -> None:
        self._on_gaze(data, self._sdk_time(data))

    def _on_sdk_openness(self, data: dict) -> None:
        side = "right" if self.eye == "R" else "left"
        v = data.get(f"{side}_eye_openness_value")
        ok = data.get(f"{side}_eye_validity") and v is not None and not math.isnan(v)
        self._on_openness(float(v) if ok else None, self._sdk_time(data))

    def _on_openness(self, mm: Optional[float], t: float) -> None:
        with self._lock:
            self.openness.append((t, mm))
            if len(self.openness) > 200000:
                del self.openness[:100000]

    def _on_user_position(self, data: dict) -> None:
        """Tobii's user position guide: each eye's place in the tracker's view, 0-1 on
        each axis, 0.5 = the middle (lab report B2: SDK 2.1 no longer sends track-box
        coordinates with the gaze)."""
        pos = {}
        for s in ("left", "right"):
            p = data.get(f"{s}_user_position")
            pos[s] = (None if not data.get(f"{s}_user_position_validity") or not p
                      or any(math.isnan(c) for c in p) else tuple(float(c) for c in p))
        with self._lock:
            self._upg = (time.perf_counter(), pos)

    def _on_event(self, name: str, info) -> None:
        if name == "connection_lost":
            self._connection_lost = True
        elif name == "connection_restored":
            self._connection_lost = False
        try:
            info = json.loads(json.dumps(info, default=str))
        except (TypeError, ValueError):
            info = str(info)
        with self._lock:
            self.events.append(dict(t=round(time.perf_counter(), 3), event=name, info=info))

    def problem(self) -> Optional[str]:
        if self._connection_lost:
            return "the eye tracker lost its connection"
        if getattr(self, "_sock", None) is not None and \
                time.perf_counter() - self._last_packet > 2.0:
            return "no data from the eye-tracker bridge for over 2 s (is it still running?)"
        return None

    def _on_gaze(self, data: dict, t: Optional[float] = None) -> None:
        t = time.perf_counter() if t is None else t
        side = "right" if self.eye == "R" else "left"
        other = "left" if side == "right" else "right"
        # Eye distance: the z of the gaze origin (mm from the tracker). The tracker sits on
        # the screen's bottom bezel, so this is the eye's distance from the screen plane.
        for s in (side, other):
            if data.get(f"{s}_gaze_origin_validity"):
                d = distance_to_screen(
                    data.get(f"{s}_gaze_origin_in_user_coordinate_system",
                             (float("nan"),) * 3), getattr(self, "_plane", None))
                if d is not None:
                    with self._lock:
                        self._depths.append((time.perf_counter(), d))
                        if len(self._depths) > 2000:
                            del self._depths[:1000]
                    break
        eyes, boxes = {}, {}
        for s in ("left", "right"):
            o = data.get(f"{s}_gaze_origin_in_user_coordinate_system")
            eyes[s] = (None if not data.get(f"{s}_gaze_origin_validity") or not o
                       or any(math.isnan(c) for c in o) else tuple(float(c) for c in o))
            # Track-box coordinates, from SDKs that still send them with the gaze.
            b = data.get(f"{s}_gaze_origin_in_trackbox_coordinate_system")
            boxes[s] = (None if eyes[s] is None or not b or any(math.isnan(c) for c in b)
                        else tuple(float(c) for c in b))
        with self._lock:
            self._eyes = (time.perf_counter(), eyes, boxes)
        g: Gaze = None
        if data.get(f"{side}_gaze_point_validity"):
            fx, fy = data[f"{side}_gaze_point_on_display_area"]
            if not (math.isnan(fx) or math.isnan(fy)):
                g = self._to_deg(fx * self._size[0], fy * self._size[1])
        self._add(t, g)

    def head_position(self) -> Optional[dict]:
        """Both eyes (mm), the distance, and where each eye is in the tracker's view
        (``left_box`` / ``right_box``: 0-1 per axis, from the user position guide; None
        when the tracker does not say)."""
        now = time.perf_counter()
        with self._lock:
            stamp, eyes, boxes = getattr(self, "_eyes", (0.0, {}, {}))
            upg_t, upg = self._upg
        if now - stamp > 0.2:
            eyes, boxes = {}, {}
        if now - upg_t <= 0.5:
            boxes = {s: upg.get(s) or boxes.get(s) for s in ("left", "right")}
        return dict(left=eyes.get("left"), right=eyes.get("right"),
                    left_box=boxes.get("left"), right_box=boxes.get("right"),
                    distance_mm=self.eye_distance_mm(0.3))

    def eye_distance_mm(self, window_s: float = 0.5) -> Optional[float]:
        """Median eye-to-screen distance over the last ``window_s`` seconds (mm), from the
        tracker; the tested eye, or the other one when the tested eye is not seen. Square
        on to the screen once :meth:`set_screen_plane` has been given the display area;
        before that, the distance from the tracker."""
        now = time.perf_counter()
        with self._lock:
            zs = [z for t, z in self._depths if now - t <= window_s]
        if not zs:
            return None
        zs.sort()
        return zs[len(zs) // 2]

    def current(self) -> Gaze:
        """The latest sample, if it is fresh (under 50 ms old)."""
        with self._lock:
            if not self.samples:
                return None
            t, g = self.samples[-1]
        return g if time.perf_counter() - t < 0.05 else None

    # -- the Python 3.10 bridge ----------------------------------------------------------

    calibration_supported = True

    # -- calibration: through the SDK here, or through the bridge -------------------------

    def _cmd(self, cmd: str, timeout_s: float = 15.0, **kw) -> dict:
        """Send a command to the bridge and wait for its answer."""
        self._cmd_id = getattr(self, "_cmd_id", 0) + 1
        msg = dict(id=self._cmd_id, cmd=cmd, **kw)
        sock = self._cmd_sock
        sock.settimeout(0.5)
        sock.sendto(json.dumps(msg).encode("utf-8"), ("127.0.0.1", self._cmd_port))
        end = time.perf_counter() + timeout_s
        while time.perf_counter() < end:
            try:
                reply = json.loads(sock.recv(4096).decode("utf-8"))
            except socket.timeout:
                continue
            if reply.get("id") == self._cmd_id:
                return reply
        raise RuntimeError(f"the eye-tracker bridge did not answer '{cmd}' "
                           "(is python/specvis.sh tracker-bridge still running?)")

    def display_area(self) -> Optional[dict]:
        if getattr(self, "_sock", None) is not None:
            r = self._cmd("display_area", timeout_s=3.0)
            return r if r.get("ok") else None
        da = self._tracker.get_display_area()
        return dict(width_mm=round(float(da.width), 1), height_mm=round(float(da.height), 1),
                    top_left=list(da.top_left), top_right=list(da.top_right),
                    bottom_left=list(da.bottom_left))

    def cal_enter(self, eye: Optional[str] = None) -> None:
        """``eye`` 'L' / 'R': Tobii's monocular calibration of that eye only (lab report
        B4); the tracker falls back to both eyes when it cannot (``cal_mode`` says which)."""
        side = {"L": "left", "R": "right"}.get(eye or "")
        if getattr(self, "_sock", None) is not None:
            r = self._cmd("cal_enter", **({"eye": side} if side else {}))
            self.cal_mode = r.get("mode", "both eyes")
            return
        tr = self._tr
        self._cal_eye = None
        if side and hasattr(tr, "ScreenBasedMonocularCalibration"):
            self._calib = tr.ScreenBasedMonocularCalibration(self._tracker)
            self._cal_eye = tr.SELECTED_EYE_LEFT if side == "left" else tr.SELECTED_EYE_RIGHT
            self.cal_mode = f"{side} eye only"
        else:
            self._calib = tr.ScreenBasedCalibration(self._tracker)
            self.cal_mode = "both eyes"
        self._calib.enter_calibration_mode()

    def cal_point(self, x: float, y: float) -> bool:
        if getattr(self, "_sock", None) is not None:
            return bool(self._cmd("cal_point", x=x, y=y).get("ok"))
        tr = self._tr
        args = (x, y) if getattr(self, "_cal_eye", None) is None else (x, y, self._cal_eye)
        eye = getattr(self, "_cal_eye", None)
        status = self._calib.collect_data(*args)
        if not tobii_calibration_ok(tr, status, eye):
            status = self._calib.collect_data(*args)
        return tobii_calibration_ok(tr, status, eye)

    def cal_compute(self) -> dict:
        mode = getattr(self, "cal_mode", "both eyes")
        if getattr(self, "_sock", None) is not None:
            r = self._cmd("cal_compute", timeout_s=30.0)
            return dict(ok=bool(r.get("ok")), status=r.get("status", r.get("error", "")),
                        points=r.get("points", 0), mode=mode,
                        cal_points=r.get("cal_points") or [])
        res = self._calib.compute_and_apply()
        return dict(ok=tobii_calibration_ok(self._tr, res.status, getattr(self, "_cal_eye", None)),
                    status=str(res.status), points=len(res.calibration_points), mode=mode,
                    cal_points=tobii_calibration_points(self._tr, res))

    def cal_leave(self) -> None:
        if getattr(self, "_sock", None) is not None:
            self._cmd("cal_leave")
            return
        self._calib.leave_calibration_mode()

    def _begin_bridge(self, port: int = BRIDGE_PORT, wait_s: float = 3.0) -> None:
        """Gaze from tools/tobii_bridge.py over UDP. Fails if nothing arrives in time."""
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._sock.bind(("127.0.0.1", port))
        except OSError as e:
            self._sock.close()
            raise RuntimeError(f"Port {port} is in use: is another ReFreM test running?") from e
        self._sock.settimeout(0.2)
        first = None
        deadline = time.perf_counter() + wait_s
        while first is None and time.perf_counter() < deadline:
            try:
                first = self._sock.recv(4096)
            except socket.timeout:
                pass
        if first is None:
            self._sock.close()
            raise RuntimeError(
                "No gaze from the eye tracker. Start the bridge first, in its own "
                "terminal:  python/specvis.sh tracker-bridge   (it needs Python 3.10 and "
                "tobii-research: python/specvis.sh tracker-setup)")
        self._handle_packet(first)
        self._cmd_port = port + 1
        self._cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._running = True
        self._thread = threading.Thread(target=self._listen, daemon=True)
        self._thread.start()

    def _handle_packet(self, data: bytes) -> None:
        try:
            msg = json.loads(data.decode("utf-8"))
        except ValueError:
            return
        now = time.perf_counter()
        self._last_packet = now
        if msg.get("event"):                       # a tracker notification
            self._on_event(str(msg["event"]), msg.get("info"))
            return
        # The sample's own time: the tracker's system time stamp (us), put on our clock.
        t = now if msg.get("t") is None else self.clock.stamp(float(msg["t"]) / 1e6, now)
        if msg.get("model") and not self.model:
            self.model = f"{msg['model']} ({msg.get('serial', '?')}) via bridge"
        upg = {long: msg.get(short + "u") for short, long in (("l", "left"), ("r", "right"))}
        if any(k in msg for k in ("lu", "ru")):
            self._on_user_position({f"{s}_user_position": v for s, v in upg.items()} |
                                   {f"{s}_user_position_validity": v is not None
                                    for s, v in upg.items()})
        own = "r" if self.eye == "R" else "l"
        if own + "op" in msg:                      # eye openness (mm), null when not valid
            v = msg[own + "op"]
            self._on_openness(None if v is None else float(v), t)
        data = {}
        for short, long in (("r", "right"), ("l", "left")):
            x, y, valid = msg.get(short) or (None, None, 0)
            data[f"{long}_gaze_point_validity"] = valid
            data[f"{long}_gaze_point_on_display_area"] = (
                float("nan") if x is None else float(x), float("nan") if y is None else float(y))
            z = msg.get(short + "z")
            data[f"{long}_gaze_origin_validity"] = z is not None
            o = msg.get(short + "o")
            data[f"{long}_gaze_origin_in_user_coordinate_system"] = (
                tuple(float(c) for c in o) if o else
                (float("nan"), float("nan"), float("nan") if z is None else float(z)))
            b = msg.get(short + "b")
            data[f"{long}_gaze_origin_in_trackbox_coordinate_system"] = (
                tuple(float(c) for c in b) if b else (float("nan"),) * 3)
        self._on_gaze(data, t)

    def _listen(self) -> None:
        while self._running:
            try:
                self._handle_packet(self._sock.recv(4096))
            except socket.timeout:
                continue
            except OSError:
                break

    def end(self) -> None:
        if getattr(self, "_sock", None) is not None:
            self._running = False
            self._thread.join(timeout=1.0)
            self._sock.close()
            self._sock = None
            self._cmd_sock.close()
        if self._tracker is not None:
            for stream, callback in self._sdk_subs:
                try:
                    self._tracker.unsubscribe_from(stream, callback)
                except Exception:                      # noqa: BLE001
                    pass
            self._sdk_subs = []
            self._tracker = None

    def describe(self) -> str:
        return f"Tobii eye tracker {self.model}".strip()


def monitor_for(mode: str, eye: str) -> FixationMonitor:
    if mode == FIX_TRACKER:
        return TobiiMonitor(eye)
    if mode == FIX_MOUSE:
        return MouseMonitor()
    return NoMonitor()


def gaze_offset_now(monitor, wait_ms, total_ms: float = 1000.0, poll_ms: float = 50.0):
    """After a break (lab, 10 Dec): the person looks at the +; the median distance of the
    gaze from it (deg) over ``total_ms``, and the share of samples with gaze.
    ``wait_ms(ms)`` keeps the + on the screen meanwhile. (None, frac) without gaze."""
    got = []
    for _ in range(max(1, int(total_ms / poll_ms))):
        got.append(monitor.current())
        wait_ms(poll_ms)
    valid = [g for g in got if g is not None]
    frac = len(valid) / len(got)
    if not valid:
        return None, frac
    return float(np.median([math.hypot(*g) for g in valid])), frac


def judge_patch(gaze: Sequence[Gaze], tolerance_deg: float, min_valid: float = 0.5,
                max_out_frac: float = 0.0) -> Tuple[bool, float, float]:
    """Was the eye on the + during a patch? Returns (ok, largest offset in degrees,
    fraction of valid samples). Too few valid samples (a blink) is not ok either: the
    patch may have been missed with the eye shut. With ``max_out_frac`` > 0, up to that
    share of the valid samples may be off the + (tracker noise, a brief flick) and the
    patch still counts; 0 = every sample must be on it."""
    if not gaze:
        return False, float("nan"), 0.0
    valid = [g for g in gaze if g is not None]
    frac = len(valid) / len(gaze)
    offsets = [math.hypot(*g) for g in valid]
    worst = max(offsets, default=float("nan"))
    out = sum(o > tolerance_deg for o in offsets) / len(offsets) if offsets else 1.0
    ok = frac >= min_valid and bool(offsets) and out <= max_out_frac
    return ok, worst, frac
