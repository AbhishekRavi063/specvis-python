"""Measure, on the real screen, what PsychoPy text does to the frame time -- before
choosing a fix for Block 1's 200 ms patch. Plain PsychoPy; changes nothing in the app.

Why (lab PC, Intel UHD 630, BenQ 1920 x 1080 at 239.96 Hz, background grey 0.353):
* after ONE visual.TextStim in the window, every later frame took ~5.7 ms instead of 4.17
  for the rest of the session, so a 48-frame "200 ms" patch lasted ~280 ms (7 Dec);
* drawing the text as a picture instead (ImageText) made the whole screen flicker grey
  (bisected 8 Dec), so that is not the fix;
* the app opens its window with useFBO=True, and the flat-field background relies on it:
  the background is drawn once and kept. Drawing it every frame measured ~5 ms on
  24 Nov -- too slow for 240 Hz.

So three numbers decide the next step, one run per window:

  A  useFBO=True  (as the app now):  frame time before / after one TextStim
  B  useFBO=False:                   frame time before / after one TextStim
  C  useFBO=False, a full-screen background picture drawn EVERY frame (what the
     flat-field would need without the FBO), after one TextStim

Every window flashes a small grey square at the centre each frame (like a patch) and
times each flip. Nothing needs pressing; ESC stops. About 1 minute in all.

Run on the lab PC, from the repo folder, in your own PowerShell window:
    python\\.venv\\Scripts\\python.exe python\\tools\\text_timing_probe.py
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


def summary(intervals_ms, refresh_ms):
    med = statistics.median(intervals_ms)
    return dict(median_frame_ms=round(med, 3),
                late_frames=sum(1 for i in intervals_ms if i > 1.25 * refresh_ms),
                frames=len(intervals_ms) + 1,
                patch_48_frames_ms=round(med * PATCH_FRAMES, 1))


def run_window(name, use_fbo, full_redraw, grey, screen, fullscreen, size, frames, log):
    """One window: frames before any text, one TextStim, frames after. Returns a dict."""
    import numpy as np
    from psychopy import core, event, visual

    bg = grey * 2.0 - 1.0
    win = visual.Window(size=size, screen=screen, fullscr=fullscreen, allowGUI=False,
                        color=bg, colorSpace="rgb", units="pix", waitBlanking=True,
                        useFBO=use_fbo, checkTiming=False)
    win.mouseVisible = False
    out = dict(name=name, useFBO=use_fbo, full_screen_picture_every_frame=full_redraw,
               window_size=[int(v) for v in win.size])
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

        def measure(label):
            stamps = []
            for _ in range(frames):
                if picture is not None:
                    picture.draw()
                square.draw()
                win.flip()
                stamps.append(time.perf_counter())
                if event.getKeys(["escape"]):
                    raise KeyboardInterrupt
            iv = [(b - a) * 1000.0 for a, b in zip(stamps, stamps[1:])]
            return iv

        # settle, then the baseline
        measure("settle")
        before = measure("before")
        refresh_ms = statistics.median(before)
        out["refresh_hz_measured"] = round(1000.0 / refresh_ms, 3)
        out["before_text"] = summary(before, refresh_ms)
        # ONE TextStim, as one instruction screen would
        visual.TextStim(win, text="Probe: one line of PsychoPy text  ✓", height=30,
                        color="white", units="pix").draw()
        if picture is not None:
            picture.draw()
        win.flip()
        core.wait(1.0)
        after = measure("after")
        out["after_one_textstim"] = summary(after, refresh_ms)
        log(f"{name}: before text {out['before_text']['median_frame_ms']} ms/frame, "
            f"after one TextStim {out['after_one_textstim']['median_frame_ms']} ms/frame "
            f"(48 frames = {out['after_one_textstim']['patch_48_frames_ms']} ms; "
            f"late frames {out['after_one_textstim']['late_frames']})")
    finally:
        win.close()
    return out


def verdict(results, nominal_ms):
    """Plain-language reading of the three numbers."""
    by = {r["name"]: r for r in results if "after_one_textstim" in r}
    ok = lambda r: r["after_one_textstim"]["median_frame_ms"] <= nominal_ms * 1.05  # noqa: E731
    lines = []
    a, b, c = by.get("A"), by.get("B"), by.get("C")
    if a:
        lines.append("A (useFBO=True, as the app): " + (
            "NOT slowed by text here." if ok(a) else "slowed by text (the known problem)."))
    if b:
        lines.append("B (useFBO=False): " + (
            "text does NOT slow the frames -> the FBO is involved." if ok(b) else
            "text still slows the frames -> the FBO is NOT the cause."))
    if c:
        lines.append("C (useFBO=False + full-screen picture every frame): " + (
            "fast enough for 240 Hz -> the flat-field could be redrawn every frame."
            if ok(c) else "too slow for 240 Hz -> the flat-field cannot simply be redrawn "
            "every frame without the FBO."))
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--grey", type=float, default=0.353,
                    help="background brightness 0..1 (lab scale: 0.353 = 10 cd/m2)")
    ap.add_argument("--screen", type=int, default=0)
    ap.add_argument("--windowed", action="store_true", help="small window (a quick try)")
    ap.add_argument("--frames", type=int, default=FRAMES)
    ap.add_argument("--only", default="ABC", help="which runs, e.g. AB")
    args = ap.parse_args(argv)
    size = (800, 600) if args.windowed else (1920, 1080)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    plan = [("A", True, False), ("B", False, False), ("C", False, True)]
    results = []
    try:
        for name, fbo, full in plan:
            if name in args.only:
                results.append(run_window(name, fbo, full, args.grey, args.screen,
                                          not args.windowed, size, args.frames, log))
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
