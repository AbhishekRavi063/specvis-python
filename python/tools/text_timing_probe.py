"""Measure, on the real screen, what PsychoPy text does to the frame time -- before
choosing a fix for Block 1's 200 ms patch. Plain PsychoPy; changes nothing in the app.

Lab PC (Intel UHD 630, BenQ 1920 x 1080 at 239.96 Hz, background grey 0.353):
* after ONE visual.TextStim, every later frame took ~5.7 ms instead of 4.17, so a 48-frame
  "200 ms" patch lasted ~280 ms (7 Dec); ImageText instead made the screen flicker grey;
* the app's window uses useFBO=True, and the flat-field background relies on it.

First run, 8 Dec 22:09 (480 frames each; before text -> after one TextStim):
  A useFBO=True,  plain                         4.166 -> 5.468 ms  (479 late)
  B useFBO=False, plain                         4.165 -> 4.163 ms  (1 late)
  C useFBO=False, full-screen picture/frame     4.164 -> 5.092 ms  (201 late)
So without the FBO a TextStim costs nothing (B), and redrawing the whole background every
frame is fast (C before text) -- only text plus that picture path is slow (C after).

Cases (one window each unless said; each times a small square flashed every frame):
  A  useFBO=True                                   before / after one TextStim
  B  useFBO=False                                  before / after one TextStim
  C  useFBO=False + full-screen picture each frame before / after one TextStim
  D  useFBO=False + full-screen picture each frame, NO text at all (first / second half)
     -> the design "no FBO, flat-field redrawn every frame, text kept out of the window"
  E  useFBO=True; the TextStim is drawn in a SECOND, small window that is then closed;
     the square is timed in the first window before / after
     -> whether text in its own window leaves the test window alone

Nothing needs pressing; ESC stops. About 2 minutes in all.

Run on the lab PC, from the repo folder, in your own PowerShell window:
    python\\.venv\\Scripts\\python.exe python\\tools\\text_timing_probe.py
    (only some cases: add  --only DE)
Results are printed and saved to python/output/text_timing_probe_<time>.json
(never in git). Timing is software self-report (flip() times), not a photodiode.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from specvis.console import use_utf8_console  # noqa: E402

use_utf8_console()

FRAMES = 480            # 2 s at 240 Hz per measurement
PATCH_FRAMES = 48       # Block 1's 200 ms patch at 240 Hz
TEXT = "Probe: one line of PsychoPy text  ✓"

#: name: (useFBO, full-screen picture every frame, where the text goes)
CASES = {"A": (True, False, "here"),
         "B": (False, False, "here"),
         "C": (False, True, "here"),
         "D": (False, True, "none"),
         "E": (True, False, "second window")}


def summary(intervals_ms, refresh_ms):
    med = statistics.median(intervals_ms)
    return dict(median_frame_ms=round(med, 3),
                late_frames=sum(1 for i in intervals_ms if i > 1.25 * refresh_ms),
                frames=len(intervals_ms) + 1,
                patch_48_frames_ms=round(med * PATCH_FRAMES, 1))


def run_case(name, grey, screen, fullscreen, size, frames, log):
    """One case: frames before, the text step (or none), frames after. Returns a dict."""
    import numpy as np
    from psychopy import core, event, visual

    use_fbo, full_redraw, text_where = CASES[name]
    bg = grey * 2.0 - 1.0
    win = visual.Window(size=size, screen=screen, fullscr=fullscreen, allowGUI=False,
                        color=bg, colorSpace="rgb", units="pix", waitBlanking=True,
                        useFBO=use_fbo, checkTiming=False)
    win.mouseVisible = False
    out = dict(name=name, useFBO=use_fbo, full_screen_picture_every_frame=full_redraw,
               text=text_where, window_size=[int(v) for v in win.size])
    try:
        w, h = int(win.size[0]), int(win.size[1])
        rng = np.random.default_rng(1)
        square = visual.ImageStim(win, image=np.full((64, 64), bg + 0.1), units="pix",
                                  size=(200, 200), interpolate=False, colorSpace="rgb")
        picture = None
        if full_redraw:
            # A full-screen static picture around the grey, like the flat-field image.
            levels = np.clip(bg + rng.uniform(-0.02, 0.02, (h, w)), -1, 1)
            picture = visual.ImageStim(win, image=levels, units="pix", size=(w, h),
                                       interpolate=False, colorSpace="rgb")

        def measure():
            stamps = []
            for _ in range(frames):
                if picture is not None:
                    picture.draw()
                square.draw()
                win.flip()
                stamps.append(time.perf_counter())
                if event.getKeys(["escape"]):
                    raise KeyboardInterrupt
            return [(b - a) * 1000.0 for a, b in zip(stamps, stamps[1:])]

        measure()                                   # settle
        before = measure()
        refresh_ms = statistics.median(before)
        out["refresh_hz_measured"] = round(1000.0 / refresh_ms, 3)
        out["before"] = summary(before, refresh_ms)
        if text_where == "here":                    # ONE TextStim, as one instruction screen
            visual.TextStim(win, text=TEXT, height=30, color="white", units="pix").draw()
            if picture is not None:
                picture.draw()
            win.flip()
        elif text_where == "second window":         # text in its own small window, closed
            other = visual.Window(size=(500, 200), screen=screen, fullscr=False,
                                  allowGUI=False, color=bg, colorSpace="rgb", units="pix",
                                  waitBlanking=True, useFBO=use_fbo, checkTiming=False)
            visual.TextStim(other, text=TEXT, height=30, color="white", units="pix").draw()
            other.flip()
            core.wait(0.5)
            other.close()
            win.flip()
        core.wait(1.0)
        after = measure()
        out["after"] = summary(after, refresh_ms)
        step = {"here": "after one TextStim", "none": "second half, no text",
                "second window": "after a TextStim in a second window"}[text_where]
        log(f"{name}: before {out['before']['median_frame_ms']} ms/frame "
            f"({out['before']['late_frames']} late), {step} "
            f"{out['after']['median_frame_ms']} ms/frame ({out['after']['late_frames']} late; "
            f"48 frames = {out['after']['patch_48_frames_ms']} ms)")
    finally:
        win.close()
    return out


def verdict(results, nominal_ms):
    """Plain-language reading. 'fast' = typical frame within 5 % of one refresh."""
    by = {r["name"]: r for r in results if "after" in r}
    fast = lambda part: part["median_frame_ms"] <= nominal_ms * 1.05  # noqa: E731
    lines = []
    if "A" in by:
        lines.append("A (useFBO=True, as the app): " + (
            "text does NOT slow the frames here." if fast(by["A"]["after"]) else
            "text slows the frames (the known problem)."))
    if "B" in by:
        lines.append("B (useFBO=False): " + (
            "text does NOT slow the frames -> the FBO is what makes text slow."
            if fast(by["B"]["after"]) else "text still slows the frames -> not the FBO."))
    if "C" in by:
        c = by["C"]
        lines.append("C (useFBO=False + full-screen picture every frame): before text "
                     + ("FAST: redrawing the whole picture every frame keeps 240 Hz"
                        if fast(c["before"]) else "SLOW: the picture alone is too slow")
                     + "; after one TextStim "
                     + ("still fast." if fast(c["after"]) else
                        "slow -> text and this path together are slow."))
    if "D" in by:
        d = by["D"]
        lines.append("D (useFBO=False + full-screen picture every frame, no text): "
                     + ("FAST all the way -> 'no FBO + flat-field redrawn each frame + no text "
                        "in the test window' works on this PC."
                        if fast(d["before"]) and fast(d["after"]) else
                        "SLOW -> that design does not keep 240 Hz here."))
    if "E" in by:
        e = by["E"]
        lines.append("E (useFBO=True, text in a second window that is closed): "
                     + ("the test window stays FAST -> text can get its own window."
                        if fast(e["before"]) and fast(e["after"]) else
                        "the test window is SLOW afterwards -> a second window does not help."))
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--grey", type=float, default=0.353,
                    help="background brightness 0..1 (lab scale: 0.353 = 10 cd/m2)")
    ap.add_argument("--screen", type=int, default=0)
    ap.add_argument("--windowed", action="store_true", help="small window (a quick try)")
    ap.add_argument("--frames", type=int, default=FRAMES)
    ap.add_argument("--only", default="ABCDE", help="which cases, e.g. DE")
    args = ap.parse_args(argv)
    size = (800, 600) if args.windowed else (1920, 1080)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    results = []
    try:
        for name in CASES:
            if name in args.only.upper():
                results.append(run_case(name, args.grey, args.screen, not args.windowed,
                                        size, args.frames, log))
    except KeyboardInterrupt:
        log("stopped with ESC")
    refresh = [r["refresh_hz_measured"] for r in results if "refresh_hz_measured" in r]
    nominal = 1000.0 / statistics.median(refresh) if refresh else float("nan")
    print()
    for v in verdict(results, nominal):
        log(v)
    out_dir = HERE / "output"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"text_timing_probe_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(dict(
        grey=args.grey, windowed=args.windowed, frames=args.frames,
        source="software self-report (flip() times), not photodiode-validated",
        results=results, verdict=verdict(results, nominal)), indent=2) + "\n",
        encoding="utf-8")
    print(f"\nsaved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
