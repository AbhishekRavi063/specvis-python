"""Is the lab PC's grey flicker PsychoPy/driver, or our code?

Plain PsychoPy, no ReFreM code, so it runs in any worktree. It opens one fullscreen grey
window on the lab scale's background and shows four 5 s cases, each with 1.5 s of plain
grey in between, and says in the console which case is coming. Watch the SCREEN and write
down "steady" or "flicker" for each one.

The four cases differ only in HOW the frames are shown:

  1  flipped every frame, buffer cleared  -- plain vsync, nothing drawn but the background
  2  flipped every frame, buffer kept     -- what a stimulus train does
  3  drawn once, then NOT flipped again   -- what the app's first screen (show_screen) does
  4  drawn once, then flipped every frame -- the same picture, kept alive by flips

What each outcome means:

  all four steady                  -> PsychoPy and the driver are fine; the cause is in our
                                      code (or in how the app is launched). Bisect.
  only case 3 flickers             -> a static, unflipped window is the problem: something on
                                      this PC (an overlay, DWM, HDR/VRR) is presenting the
                                      two buffers in turn, and only one of them holds the
                                      picture. The fix is in our code: keep flipping.
  case 1 flickers too (nothing     -> the cause is outside Python: DyAc (BenQ backlight
  drawn at all!)                      strobing) or Windows HDR / variable refresh / an
                                      overlay. No code change can fix it.

IMPORTANT: start it from your OWN PowerShell window, so the window has the keyboard. An
earlier "plain PsychoPy flickers too" result was wrong because it was started from a
background process.

    python\\.venv\\Scripts\\python.exe python\\tools\\flicker_probe.py
    python\\.venv\\Scripts\\python.exe python\\tools\\flicker_probe.py --no-fbo
    python\\.venv\\Scripts\\python.exe python\\tools\\flicker_probe.py --seconds 10

No file is written and no participant data is touched. ESC during a case ends the run.
"""

from __future__ import annotations

import argparse
import statistics
import sys

import numpy as np

#: The lab scale's background: grey 0.353 on our 0..1 axis (10 cd/m2).
BACKGROUND = 0.353

#: Fonts tried in order, as psychopy_backend does (Windows first).
FONTS = ("arial.ttf", "Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
         "DejaVuSans.ttf", "LiberationSans-Regular.ttf")


def text_picture(words: str, size_px: int, background: float) -> np.ndarray:
    """White words painted onto the grey background, as a grey (2-D) picture on
    PsychoPy's -1..1 axis -- the way ImageText does it. Never a TextStim: on this PC one
    TextStim makes every later frame ~5.7 ms instead of 4.17."""
    from PIL import Image, ImageDraw, ImageFont

    font = None
    for name in FONTS:
        try:
            font = ImageFont.truetype(name, size_px)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default(size=size_px)
    width = int(font.getlength(words)) + 8
    height = int(size_px * 1.6)
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).text((4, 4), words, fill=255, font=font)
    alpha = np.asarray(mask, dtype=float) / 255.0
    back = background * 2.0 - 1.0
    return np.flipud(back * (1.0 - alpha) + 1.0 * alpha)   # row 0 drawn at the bottom


def run(use_fbo: bool, seconds: float) -> int:
    from psychopy import core, event, visual

    print(f"\nopening a fullscreen window, useFBO={use_fbo}, grey {BACKGROUND}")
    win = visual.Window(
        fullscr=True, screen=0, allowGUI=False,
        color=BACKGROUND * 2.0 - 1.0, colorSpace="rgb", units="pix",
        waitBlanking=True, useFBO=use_fbo, checkTiming=False,
    )
    win.mouseVisible = False
    try:
        win.winHandle.activate()
    except Exception:                                   # noqa: BLE001 -- focus is best effort
        pass

    size = tuple(int(v) for v in win.size)
    scale = float(getattr(win, "contentScaleFactor", 1.0) or 1.0)
    picture = text_picture("FLICKER PROBE", int(round(size[1] * 0.05)), BACKGROUND)
    stim = visual.ImageStim(win, image=picture, units="pix", interpolate=False,
                            colorSpace="rgb",
                            size=(picture.shape[1] / scale, picture.shape[0] / scale))

    def hz(intervals):
        usable = [i for i in intervals if i > 0]
        return 1.0 / statistics.median(usable) if usable else float("nan")

    def flips(count, draw, clear):
        """`count` flips; draw() before each one when given."""
        intervals, last = [], None
        for _ in range(count):
            if draw is not None:
                draw()
            stamp = win.flip(clearBuffer=clear)
            if last is not None:
                intervals.append(stamp - last)
            last = stamp
            if event.getKeys(keyList=["escape"]):
                return intervals, True
        return intervals, False

    measured = hz(flips(120, None, True)[0])
    print(f"window {size[0]}x{size[1]}, measured refresh {measured:.2f} Hz")
    frames = max(1, int(round(seconds * (measured if measured == measured else 60.0))))
    gap = max(1, int(round(1.5 * (measured if measured == measured else 60.0))))

    print(f"\nFour cases, {seconds:g} s each, 1.5 s of plain grey in between.")
    print("Watch the SCREEN. Write down steady / flicker for each number.\n")
    print("  1  flipped every frame, buffer cleared   (plain vsync, no picture)")
    print("  2  flipped every frame, buffer kept      (what a stimulus train does)")
    print("  3  drawn once, then NOT flipped again    (what the app's first screen does)")
    print("  4  drawn once, then flipped every frame  (the fix's shape)\n")

    def case(n: int, what: str, body):
        print(f"  case {n} now: {what}", flush=True)
        stopped = body()
        if not stopped:
            flips(gap, None, True)
        return stopped

    def case1():
        intervals, stopped = flips(frames, None, True)
        print(f"    frames ran at {hz(intervals):.2f} Hz")
        return stopped

    def case2():
        intervals, stopped = flips(frames, stim.draw, False)
        print(f"    frames ran at {hz(intervals):.2f} Hz")
        return stopped

    def case3():
        stim.draw()
        win.flip(clearBuffer=not use_fbo)
        clock = core.Clock()
        while clock.getTime() < seconds:                # no flips at all, as show_screen
            if event.getKeys(keyList=["escape"]):
                return True
            core.wait(0.01)
        return False

    def case4():
        stim.draw()
        win.flip(clearBuffer=False)
        intervals, stopped = flips(frames, None, False)
        print(f"    frames ran at {hz(intervals):.2f} Hz")
        return stopped

    for n, what, body in ((1, "flipped every frame, buffer cleared", case1),
                          (2, "flipped every frame, buffer kept", case2),
                          (3, "drawn once, then NOT flipped again", case3),
                          (4, "drawn once, then flipped every frame", case4)):
        if case(n, what, body):
            print("  stopped (ESC)")
            break

    win.close()
    print("\ndone. Which case numbers flickered?")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Grey-flicker probe: plain PsychoPy only.")
    parser.add_argument("--no-fbo", action="store_true",
                        help="useFBO=False (the app uses True)")
    parser.add_argument("--seconds", type=float, default=5.0, help="seconds per case")
    args = parser.parse_args(argv)
    return run(use_fbo=not args.no_fbo, seconds=args.seconds)


if __name__ == "__main__":
    sys.exit(main())
