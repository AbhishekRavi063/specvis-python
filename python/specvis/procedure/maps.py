"""The two result maps, drawn from a session's saved rows (summary.csv) -- so any run,
old or new, can be redrawn the same way.

* **Grid map** (``map.png``): one box per tested point, on an even grid, left/right and
  up/down as in the field. Box colour = seen / weak / blind / not finished. Big number =
  sensitivity in contrast dB (higher = better); small line = the faintest contrast seen
  there, as a percentage, and the number of patches shown.
* **Contour map** (``contour_map.png``): Specvis's map. The per-point dB values are
  interpolated (bicubic) and cut into iso-bands ``isofactor`` dB wide; "Color" runs blue
  (low) to red (high), "Monochromatic" black to white.

Values are **contrast dB** = ``10 log10(1 / threshold Michelson contrast)``
(core.contrast_db; before 8 Dec 2026 maps used 20 log10, numbers twice as big); higher means a
fainter patch was seen, i.e. better vision. A blind point is drawn at 0 dB; "seen even at
the faintest" at the top of the range; unfinished points are left out. This is not
clinical perimetric dB.
"""

from __future__ import annotations

import colorsys
import csv
import json
import math
import pathlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.contrast_db import to_db

COLOR, MONO = "Color", "Monochromatic"

# Light fills with dark text read better than white text on strong colours.
_FILL = {"seen": "#CFEBDD", "weak": "#FBE2B8", "blind": "#F4C3B3", "not_finished": "#E6E5E0"}
_EDGE = {"seen": "#1D9E75", "weak": "#D9891A", "blind": "#C4482A", "not_finished": "#888780"}
_TEXT = {"seen": "#0B4D39", "weak": "#6B4100", "blind": "#7A2410", "not_finished": "#444441"}
_NAMES = {"seen": "seen (normal)", "weak": "weak (worse than normal)",
          "blind": "not seen at maximum contrast", "not_finished": "not finished"}


def _names(meta: Optional[dict]) -> Dict[str, str]:
    """Legend words. Lab report 16 Nov: without a table of normal values the split is a
    fixed contrast cut-off for every point, which a healthy eye's far points fail too --
    so say what it is, not "normal" / "blind"."""
    names = dict(_NAMES)
    meta = meta or {}
    s = meta.get("settings", {})
    # session.json keeps the table's source at the top ("none" / "not used (pilot mode)"
    # when there was none).
    prior = str(meta.get("prior_table") or "")
    if not prior or prior == "none" or prior.startswith("not used"):
        cut = 100 * float(s.get("weak_contrast", 0.2))
        names["seen"] = f"seen at {cut:.0f}% contrast or less"
        names["weak"] = f"needed more than {cut:.0f}% contrast"
    names.update(meta.get("legend") or {})           # a test's own words (flicker Block 2)
    return names


INK = "#202020"


def _matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.titlesize": 13, "axes.labelsize": 11})
    return plt


# --------------------------------------------------------------------------- values

def point_values(summary_rows: Sequence[dict], floor_db: float = 21.0
                 ) -> List[Tuple[float, float, float, str]]:
    """(x, y, dB, category) for every point with an answer."""
    out = []
    for r in summary_rows:
        x, y = float(r["x_deg"]), float(r["y_deg"])
        cat = r.get("category", "")
        if r.get("threshold_contrast"):
            db = to_db(float(r["threshold_contrast"]))
        elif cat == "blind":
            db = 0.0
        elif r.get("termination") == "floor_always_seen":
            db = floor_db
        else:
            continue
        out.append((x, y, db, cat))
    return out


def interpolated(points, interpolation: int = 6, extent: Optional[Tuple[float, float]] = None):
    """A fine mesh of interpolated dB inside the tested area."""
    from scipy.interpolate import griddata

    pts = np.array([(p[0], p[1]) for p in points])
    vals = np.array([p[2] for p in points])
    xmax = extent[0] if extent else float(np.abs(pts[:, 0]).max())
    ymax = extent[1] if extent else float(np.abs(pts[:, 1]).max())
    step = 1.0 / max(1, interpolation)
    gx = np.arange(-xmax, xmax + step / 2, step)
    gy = np.arange(-ymax, ymax + step / 2, step)
    mx, my = np.meshgrid(gx, gy)
    grid = griddata(pts, vals, (mx, my), method="cubic")
    nearest = griddata(pts, vals, (mx, my), method="nearest")
    grid = np.where(np.isnan(grid), nearest, grid)          # fill the hull's edges
    return gx, gy, np.clip(grid, 0.0, None)


def _colours(n: int, scheme: str):
    if scheme == MONO:
        return [(v, v, v) for v in np.linspace(0.0, 1.0, max(n, 1))]
    hues = np.linspace(250.0, 0.0, max(n, 1))          # Specvis: reversed 0..250
    return [colorsys.hsv_to_rgb(h / 360.0, 0.85, 0.95) for h in hues]


def _title(meta: Optional[dict]) -> Tuple[str, str]:
    """Heading and sub-heading from session.json."""
    if not meta:
        return "", ""
    s = meta.get("settings", {})
    eye = {"R": "Right eye", "L": "Left eye"}.get(s.get("eye", ""), s.get("eye", ""))
    if meta.get("aborted"):
        state = "STOPPED EARLY"
    else:
        state = "VALID" if meta.get("session_valid") else "NOT VALID"
    head = f"{s.get('participant_id', '')}   {eye}   {state}"
    date = str(meta.get("started", ""))[:16].replace("T", " ")
    bits = [date, f"{meta.get('counts', {}).get('trials', '?')} trials",
            f"{meta.get('duration_s', 0) / 60:.1f} min"]
    if s.get("strategy") == "full_threshold":
        bits.append("Full Threshold")            # pilot mode does nothing there (10 Dec)
    elif s.get("pilot_mode"):
        bits.append("pilot mode")
    if not meta.get("calibration", {}).get("calibrated", False):
        bits.append("contrast nominal (screen not calibrated)")
    if s.get("spatial_frequency_cpd") or meta.get("stimulus"):
        from .perimetry import stimulus_text
        bits.append(meta.get("stimulus") or stimulus_text(s))
    corr = meta.get("correction") or s.get("correction") or {}
    if corr.get("worn"):
        from .perimetry import correction_text
        bits.append(correction_text(corr))
    return head, "   |   ".join(b for b in bits if b)


def _heading(ax, head: str, sub: str, colour: str) -> None:
    """Bold heading with a grey line under it, left-aligned above the plot."""
    if head:
        ax.annotate(head, (0, 1), xycoords="axes fraction", xytext=(0, 30 if sub else 10),
                    textcoords="offset points", ha="left", va="bottom", fontsize=15,
                    fontweight="bold", color=colour)
    if sub:
        ax.annotate(sub, (0, 1), xycoords="axes fraction", xytext=(0, 10),
                    textcoords="offset points", ha="left", va="bottom", fontsize=10,
                    color="#5F5E5A")


def _blind_spot(meta: Optional[dict]) -> Tuple[Optional[Tuple[float, float]],
                                               List[Tuple[float, float]]]:
    if not meta:
        return None, []
    s = meta.get("settings", {})
    side = 1.0 if s.get("eye", "R") == "R" else -1.0
    spot = (side * float(s.get("blind_spot_temporal_deg", 15.5)),
            -float(s.get("blind_spot_below_deg", 1.5)))
    used = (meta.get("blind_spot") or {}).get("used_xy")
    if used:                              # this person's own, found by the search
        spot = (float(used[0]), float(used[1]))
    dropped = [(float(x), float(y)) for x, y in meta.get("blind_spot_grid_points_dropped", [])]
    return spot, dropped


def _blind_spot_oval(meta: Optional[dict]) -> Optional[Tuple[float, float, float, float]]:
    """This person's mapped blind spot (centre x, y, half width, half height), if any."""
    m = ((meta or {}).get("blind_spot") or {}).get("map") or {}
    if not m.get("centre_xy"):
        return None
    return (float(m["centre_xy"][0]), float(m["centre_xy"][1]),
            float(m["half_width_deg"]), float(m["half_height_deg"]))


def _blind_spot_record(meta: Optional[dict]) -> dict:
    """This person's mapped blind spot as saved (centre, half sizes, edges), or {}."""
    m = ((meta or {}).get("blind_spot") or {}).get("map") or {}
    return m if m.get("centre_xy") and m.get("half_width_deg") else {}


#: Grid spots are left out when their centre is inside the oval + this margin (perimetry
#: BLIND_SPOT_MARGIN); drawn as a dashed line around the oval.
DROP_MARGIN_DEG = 0.5
_RED = "#C4482A"


def draw_blind_spot_oval(ax, meta: Optional[dict], to_xy=lambda x, y: (x, y),
                         label: bool = True, zorder: int = 7) -> str:
    """Draw the mapped blind spot: the fitted oval (solid red), the drop margin (dashed),
    the edges measured in each direction (dots, joined to the centre), the centre (+)
    and its size. ``to_xy`` turns field degrees into the axes' coordinates (the grid map
    is in box units). Returns the size text ("" when there is no mapped oval); with
    ``label`` it is also written above the oval."""
    m = _blind_spot_record(meta)
    if not m:
        return _blind_spot_edges_only(ax, meta, to_xy, zorder)
    cx, cy = float(m["centre_xy"][0]), float(m["centre_xy"][1])
    hw, hh = float(m["half_width_deg"]), float(m["half_height_deg"])
    t = np.linspace(0.0, 2.0 * math.pi, 181)

    def ring(a, b):
        return np.array([to_xy(cx + a * math.cos(u), cy + b * math.sin(u)) for u in t])

    from matplotlib.patches import Polygon
    margin = ring(hw + DROP_MARGIN_DEG, hh + DROP_MARGIN_DEG)
    ax.add_patch(Polygon(margin, closed=True, facecolor="none", edgecolor=_RED,
                         linewidth=1.0, linestyle=(0, (3, 2)), alpha=0.8, zorder=zorder))
    ax.add_patch(Polygon(ring(hw, hh), closed=True, facecolor="white", alpha=0.9,
                         edgecolor=_RED, linewidth=2.2, zorder=zorder))
    c = to_xy(cx, cy)
    found = [e for e in (m.get("edges") or []) if e.get("xy")]
    for e in found:
        ex, ey = to_xy(float(e["xy"][0]), float(e["xy"][1]))
        ax.plot([c[0], ex], [c[1], ey], color=_RED, lw=0.7, alpha=0.6, zorder=zorder + 1)
        ax.plot(ex, ey, "o", ms=5, mfc=_RED, mec="white", mew=0.8, zorder=zorder + 2)
    missed = [e for e in (m.get("edges") or []) if not e.get("xy")]
    ax.plot(*c, marker="+", color=_RED, ms=9, mew=1.8, zorder=zorder + 2)
    text = f"blind spot {2 * hw:.1f} x {2 * hh:.1f}°"
    if found or missed:
        text += f"\n{len(found)} edges" + (f", {len(missed)} not found" if missed else "")
    if m.get("status") == "reused":
        text += "\n(saved map, re-checked)"
    ct = m.get("centre_test") or {}
    if ct.get("finished"):
        # Lab, 10 Dec (Aflah): Block 1's Full Threshold staircase at the blind spot's centre.
        res = (f"{ct['threshold_db']:.1f} dB" if ct.get("threshold_db") is not None
               else ct.get("category") or ct.get("termination", "?"))
        text += f"\ncentre: {res} ({ct.get('trials', '?')} patches)"
    elif ct.get("trials"):
        text += f"\ncentre: not finished ({ct['trials']} patches)"
    if label:
        top = to_xy(cx, cy + hh + DROP_MARGIN_DEG)
        ax.text(top[0], top[1], text, ha="center", va="bottom", fontsize=8, color=_RED,
                zorder=zorder + 3, bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                                             alpha=0.85, edgecolor="none"))
    return text


def _blind_spot_edges_only(ax, meta: Optional[dict], to_xy, zorder: int) -> str:
    """A map that did not finish (not mapped, or stopped): the edges it did find, as
    dots, no oval (1 Dec: never lose the partial map)."""
    m = ((meta or {}).get("blind_spot") or {}).get("map") or {}
    found = [e for e in (m.get("edges") or []) if e.get("xy")]
    if not found:
        return ""
    for e in found:
        ex, ey = to_xy(float(e["xy"][0]), float(e["xy"][1]))
        ax.plot(ex, ey, "o", ms=5, mfc="white", mec=_RED, mew=1.4, zorder=zorder + 2)
    state = "stopped" if m.get("status") == "aborted" else "not mapped"
    text = f"blind spot {state}: {len(found)} edge(s) found"
    if m.get("reason"):                   # say why (lab, 10 Dec: "implausible size ...")
        text += f" ({m['reason']}; average position used)"
    return text


def healthy_limit(meta: Optional[dict]) -> float:
    """settings.healthy_limit_ecc_deg (0 = off): display only."""
    try:
        return float(((meta or {}).get("settings") or {}).get("healthy_limit_ecc_deg") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def beyond_range(row: dict, meta: Optional[dict]) -> bool:
    """A point not seen at the strongest contrast, at or beyond the test's healthy
    range (healthy_limit_ecc_deg): drawn "beyond test range", not as blind."""
    limit = healthy_limit(meta)
    if not limit or (row.get("category") or "") != "blind":
        return False
    return math.hypot(float(row["x_deg"]), float(row["y_deg"])) >= limit - 1e-9


BEYOND_TEXT = "beyond test range"


def stimulus_mismatch(meta_a: Optional[dict], meta_b: Optional[dict]) -> str:
    """Why two runs must not be compared (another patch size or stripe frequency), or
    "" when they used the same stimulus."""
    out = []
    a = (meta_a or {}).get("settings") or {}
    b = (meta_b or {}).get("settings") or {}
    for key, name, unit in (("spatial_frequency_cpd", "stripes", " c/°"),
                            ("diameter_degrees", "patch size", "°")):
        va, vb = float(a.get(key, 4.0 if "freq" in key else 2.0)), \
            float(b.get(key, 4.0 if "freq" in key else 2.0))
        if abs(va - vb) > 1e-9:
            out.append(f"{name} {va:g}{unit} vs {vb:g}{unit}")
    return ("DIFFERENT STIMULI, do not compare these maps: " + ", ".join(out)) if out else ""


def framed(meta: Optional[dict]) -> bool:
    """Glasses or a trial lens worn: a frame can cut off the far field."""
    worn = ((meta or {}).get("correction") or (meta or {}).get("settings", {})
            .get("correction") or {}).get("worn", "")
    return worn in ("own glasses", "trial lens")


#: Points further out than this may be cut off by a glasses frame.
FRAME_NOTE_DEG = 20.0
FRAME_NOTE = "glasses frame may limit points beyond 20°"


def _axis_map(values: Sequence[float]):
    """Degrees -> box index along one axis of the grid map (linear, extrapolated)."""
    v = sorted(values)
    if len(v) < 2:
        return lambda d: 0.0
    step = (v[-1] - v[0]) / (len(v) - 1)
    return lambda d: (d - v[0]) / step if step else 0.0


# --------------------------------------------------------------------------- grid map

def draw_grid_map(summary_rows: Sequence[dict], path: pathlib.Path, *,
                  meta: Optional[dict] = None,
                  dropped_points: Optional[Sequence[Tuple[float, float]]] = None
                  ) -> pathlib.Path:
    """One box per point: the faintest contrast seen, its dB, and the patches used."""
    plt = _matplotlib()
    from matplotlib.patches import FancyBboxPatch, Patch

    if dropped_points is None:
        dropped_points = _blind_spot(meta)[1]
    rows = [r for r in summary_rows if r.get("x_deg") not in (None, "")]
    xs = sorted({float(r["x_deg"]) for r in rows} | {float(x) for x, _ in dropped_points})
    ys = sorted({float(r["y_deg"]) for r in rows} | {float(y) for _, y in dropped_points},
                reverse=True)
    if not xs or not ys:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "No points in this session", ha="center", va="center")
        ax.set_axis_off()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return pathlib.Path(path)

    col = {x: i for i, x in enumerate(xs)}
    row = {y: len(ys) - 1 - j for j, y in enumerate(ys)}       # top row highest
    fig, ax = plt.subplots(figsize=(1.0 * len(xs) + 1.2, 1.0 * len(ys) + 2.4))

    def box(cx, cy, fill, edge, hatch=None):
        ax.add_patch(FancyBboxPatch((cx - 0.44, cy - 0.44), 0.88, 0.88,
                                    boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor=fill, edgecolor=edge, linewidth=1.2,
                                    hatch=hatch))

    n_beyond = n_natural = 0
    for r in rows:
        cat = r.get("category", "not_finished") or "not_finished"
        cx, cy = col[float(r["x_deg"])], row[float(r["y_deg"])]
        if beyond_range(r, meta):
            n_beyond += 1
            box(cx, cy, "#F1EFE8", "#888780", hatch="\\\\")
            ax.text(cx, cy, "beyond\ntest range", ha="center", va="center", fontsize=8,
                    color="#444441", bbox=dict(facecolor="#F1EFE8", edgecolor="none", pad=1))
            continue
        box(cx, cy, _FILL.get(cat, "#FFFFFF"), _EDGE.get(cat, INK))
        ink = _TEXT.get(cat, INK)
        n = r.get("trials", "")
        if r.get("threshold_contrast"):
            c = float(r["threshold_contrast"])
            pct = f"{100 * c:.0f}%" if c >= 0.095 else f"{100 * c:.1f}%"
            big = f"{to_db(c):.0f} dB"
            small = f"{pct}  n{n}"
        elif cat == "blind":
            big, small = "not seen", f"n{n}"
        elif r.get("termination") == "floor_always_seen":
            big, small = "max", f"faintest seen  n{n}"
        else:
            big, small = "-", f"n{n}"
        ax.text(cx, cy + 0.11, big, ha="center", va="center", fontsize=12,
                fontweight="bold", color=ink)
        ax.text(cx, cy - 0.22, small, ha="center", va="center", fontsize=8, color=ink)
        if r.get("kind") == "blind spot":            # tested at the natural blind spot
            n_natural += 1
            ax.add_patch(FancyBboxPatch((cx - 0.48, cy - 0.48), 0.96, 0.96,
                                        boxstyle="round,pad=0,rounding_size=0.1",
                                        facecolor="none", edgecolor="#534AB7",
                                        linewidth=1.6, linestyle="--"))
            ax.text(cx, cy + 0.36, "blind spot", ha="center", va="center", fontsize=7,
                    color="#534AB7")
    for x, y in dropped_points:
        cx, cy = col[float(x)], row[float(y)]
        box(cx, cy, "#FFFFFF", "#B4B2A9", hatch="///")
        ax.text(cx, cy, "blind\nspot", ha="center", va="center", fontsize=8,
                color="#5F5E5A", bbox=dict(facecolor="white", edgecolor="none", pad=1))

    fx, fy = _axis_map(xs), _axis_map(ys)
    has_oval = draw_blind_spot_oval(ax, meta, lambda x, y: (fx(x), fy(y)), label=False)

    mid_x, mid_y = (len(xs) - 1) / 2.0, (len(ys) - 1) / 2.0   # no zero column or row
    ax.plot([mid_x, mid_x], [-0.5, len(ys) - 0.5], color=INK, lw=0.8, zorder=0)
    ax.plot([-0.5, len(xs) - 0.5], [mid_y, mid_y], color=INK, lw=0.8, zorder=0)
    ax.plot(mid_x, mid_y, marker="+", color=INK, ms=16, mew=2.5, zorder=5)
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.set_ylim(-0.6, len(ys) - 0.4)
    ax.set_aspect("equal")
    ax.set_xticks(range(len(xs)), [f"{x:g}" for x in xs])
    ax.set_yticks(range(len(ys)), [f"{y:g}" for y in reversed(ys)])
    ax.tick_params(length=0, labelsize=10, colors="#5F5E5A")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("degrees from fixation   (left  -  right)", color="#5F5E5A")
    ax.set_ylabel("degrees   (down  -  up)", color="#5F5E5A")

    head, sub = _title(meta)
    valid = bool(meta and meta.get("session_valid") and not meta.get("aborted"))
    _heading(ax, head, sub, "#0F6E56" if valid else "#A32D2D")
    cats = [c for c in ("seen", "weak", "blind", "not_finished")
            if any((r.get("category") or "not_finished") == c and not beyond_range(r, meta)
                   for r in rows)]
    names = _names(meta)
    handles = [Patch(facecolor=_FILL[c], edgecolor=_EDGE[c], label=names[c]) for c in cats]
    if dropped_points:
        handles.append(Patch(facecolor="white", edgecolor="#B4B2A9", hatch="///",
                             label="blind spot (not tested)"))
    if n_natural:
        handles.append(Patch(facecolor="none", edgecolor="#534AB7", linestyle="--",
                             label="natural blind spot (tested)"))
    if n_beyond:
        handles.append(Patch(facecolor="#F1EFE8", edgecolor="#888780", hatch="\\\\",
                             label=f"{BEYOND_TEXT}: not seen at max, {healthy_limit(meta):g}° "
                                   "or more out (healthy eyes miss it too)"))
    if has_oval:
        from matplotlib.lines import Line2D
        if "not mapped" in has_oval or "stopped" in has_oval:
            handles.append(Line2D([], [], lw=0, marker="o", ms=5, mfc="white", mec=_RED,
                                  label=has_oval))
        else:
            handles.append(Line2D([], [], color=_RED, lw=2, marker="o", ms=5, mfc=_RED,
                                  mec="white", label="mapped " + has_oval.split("\n")[0]
                                  + "  (dashed: grid spots inside left out)"))
    if framed(meta):
        for r in rows:
            if math.hypot(float(r["x_deg"]), float(r["y_deg"])) > FRAME_NOTE_DEG:
                cx, cy = col[float(r["x_deg"])], row[float(r["y_deg"])]
                ax.text(cx + 0.4, cy + 0.4, "*", ha="right", va="top", fontsize=12,
                        color="#5F5E5A", zorder=8)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.11),
              ncol=min(5 if not (has_oval or n_beyond) else 2, len(handles)), frameon=False,
              fontsize=10)
    fig.text(0.5, 0.01, "Big number = sensitivity in contrast dB (higher = better).   "
             "Small line = the faintest contrast seen, and n = patches shown there."
             + (f"\n* {FRAME_NOTE}" if framed(meta) else ""),
             ha="center", fontsize=9, color="#5F5E5A")
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    return pathlib.Path(path)


# --------------------------------------------------------------------------- contour map

def draw_contour_map(summary_rows: Sequence[dict], path: pathlib.Path, *,
                     title: str = "", isofactor_db: float = 1.5, interpolation: int = 6,
                     colorbar_density: int = 7, scheme: str = COLOR,
                     show_axes: bool = True, show_fixation: bool = True,
                     blind_spot_xy: Optional[Tuple[float, float]] = None,
                     dropped_points: Sequence[Tuple[float, float]] = (),
                     width_px: int = 1500, show_values: bool = True,
                     meta: Optional[dict] = None) -> pathlib.Path:
    """Specvis's interpolated iso-band map. ``meta`` (session.json) fills the title and
    the blind spot when they are not given."""
    plt = _matplotlib()
    from matplotlib.colors import BoundaryNorm, ListedColormap

    oval = None
    if meta is not None:
        spot, dropped = _blind_spot(meta)
        blind_spot_xy = blind_spot_xy if blind_spot_xy is not None else spot
        dropped_points = dropped_points or dropped
        oval = _blind_spot_oval(meta)
    dpi = 150
    points = point_values(summary_rows)
    fig, ax = plt.subplots(figsize=(width_px / dpi, width_px / dpi * 0.62))
    if len(points) < 4:
        ax.text(0.5, 0.5, "Not enough finished points for a map", ha="center",
                va="center", transform=ax.transAxes)
        ax.set_axis_off()
        fig.savefig(path, dpi=dpi, facecolor="white")
        plt.close(fig)
        return pathlib.Path(path)

    xmax = max(abs(p[0]) for p in points) + 2.0
    ymax = max(abs(p[1]) for p in points) + 2.0
    gx, gy, grid = interpolated(points, interpolation, (xmax, ymax))
    top = max(float(np.nanmax(grid)), isofactor_db)
    levels = np.arange(0.0, top + isofactor_db, isofactor_db)
    cmap = ListedColormap(_colours(len(levels) - 1, scheme))
    norm = BoundaryNorm(levels, cmap.N)
    mesh = ax.contourf(gx, gy, grid, levels=levels, cmap=cmap, norm=norm)
    # Lines between the colour bands only: the 0 dB line wandered through the
    # not-seen area as noise (lab, 10 Dec).
    if len(levels) > 2:
        ax.contour(gx, gy, grid, levels=levels[1:-1], colors="white", linewidths=0.4,
                   alpha=0.6)

    if dropped_points and oval is None:   # one hatched box around the skipped points
        dx = [float(x) for x, _ in dropped_points]
        dy = [float(y) for _, y in dropped_points]
        ax.add_patch(plt.Rectangle((min(dx) - 1.6, min(dy) - 1.6), max(dx) - min(dx) + 3.2,
                                   max(dy) - min(dy) + 3.2, facecolor="#FFFFFF",
                                   edgecolor="#5F5E5A", hatch="///", linewidth=0.8,
                                   zorder=3))
    beyond = [(x, y) for x, y, db, cat in points if cat == "blind" and healthy_limit(meta)
              and math.hypot(x, y) >= healthy_limit(meta) - 1e-9]
    for x, y in beyond:
        ax.add_patch(plt.Circle((x, y), 1.6, facecolor="#F1EFE8", edgecolor="#888780",
                                hatch="\\\\", linewidth=0.8, zorder=5))
    if beyond:
        ax.annotate(f"hatched grey = {BEYOND_TEXT}: not seen at max, "
                    f"{healthy_limit(meta):g}° or more out (healthy eyes miss it too)",
                    (0, 0), xycoords="axes fraction", xytext=(0, -52),
                    textcoords="offset points", fontsize=9, color="#5F5E5A")
    if show_values:
        for x, y, db, cat in points:
            label = ("beyond" if (x, y) in beyond else "not seen") if cat == "blind" \
                else f"{db:.0f}"
            ax.text(x, y, label, ha="center",
                    va="center", fontsize=9, color=INK, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.85,
                              edgecolor="none"))
    else:
        ax.scatter([p[0] for p in points], [p[1] for p in points], s=10, c=INK, zorder=4)
    if show_fixation:
        ax.plot(0, 0, marker="+", color=INK, markersize=16, mew=2.5, zorder=7)
        if oval is not None:                  # this person's mapped blind spot
            draw_blind_spot_oval(ax, meta)
        elif blind_spot_xy is not None:
            _blind_spot_edges_only(ax, meta, lambda x, y: (x, y), 7)
            ax.add_patch(plt.Circle(blind_spot_xy, 1.0, facecolor="white",
                                    edgecolor="#C4482A", linewidth=2, zorder=7))
    ax.set_xlim(-xmax, xmax)
    ax.set_ylim(-ymax, ymax)
    ax.set_aspect("equal")
    if show_axes:
        ax.axhline(0, color=INK, lw=0.7, zorder=2)
        ax.axvline(0, color=INK, lw=0.7, zorder=2)
        ax.set_xlabel("degrees   (left  -  right)", color="#5F5E5A")
        ax.set_ylabel("degrees   (down  -  up)", color="#5F5E5A")
        ax.tick_params(colors="#5F5E5A")
    else:
        ax.set_axis_off()
    ticks = np.linspace(levels[0], levels[-1], max(2, colorbar_density))
    bar = fig.colorbar(mesh, ax=ax, orientation="vertical", fraction=0.04, pad=0.02,
                       ticks=ticks)
    bar.set_label("contrast dB   (higher = better)", color="#5F5E5A")
    bar.ax.set_yticklabels([f"{t:.0f}" for t in ticks])
    bar.outline.set_visible(False)

    head, sub = _title(meta) if meta else (title, "")
    valid = bool(meta and meta.get("session_valid") and not meta.get("aborted"))
    _heading(ax, head, sub, INK if not meta else ("#0F6E56" if valid else "#A32D2D"))
    if framed(meta):
        ax.annotate(FRAME_NOTE, (0, 0), xycoords="axes fraction", xytext=(0, -38),
                    textcoords="offset points", fontsize=9, color="#5F5E5A")
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    return pathlib.Path(path)


def export_map_data(summary_rows: Sequence[dict], path: pathlib.Path,
                    interpolation: int = 6) -> pathlib.Path:
    """The per-point dB values and the interpolated mesh, as CSV (Specvis: Export data)."""
    points = point_values(summary_rows)
    path = pathlib.Path(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["# points: x_deg, y_deg, contrast_db, category"])
        w.writerow(["x_deg", "y_deg", "contrast_db", "category"])
        for p in points:
            w.writerow([p[0], p[1], round(p[2], 3), p[3]])
        if len(points) >= 4:
            gx, gy, grid = interpolated(points, interpolation)
            w.writerow([])
            w.writerow(["# interpolated map: rows = y (top to bottom), columns = x"])
            w.writerow(["y\\x"] + [round(x, 3) for x in gx])
            for j in range(len(gy) - 1, -1, -1):
                w.writerow([round(gy[j], 3)] + [round(v, 3) for v in grid[j]])
    return path


# --------------------------------------------------------------------------- one session

def read_session(folder: pathlib.Path) -> Tuple[List[Dict[str, str]], dict]:
    """(summary rows, session.json) of a saved session folder."""
    folder = pathlib.Path(folder)
    rows: List[Dict[str, str]] = []
    if (folder / "summary.csv").exists():
        with (folder / "summary.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    try:
        meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    return rows, meta


def save_session_maps(folder: pathlib.Path) -> List[pathlib.Path]:
    """(Re)draw map.png and contour_map.png in a session folder from its saved files."""
    folder = pathlib.Path(folder)
    rows, meta = read_session(folder)
    return [draw_grid_map(rows, folder / "map.png", meta=meta),
            draw_contour_map(rows, folder / "contour_map.png", meta=meta)]
