#!/usr/bin/env python
"""Compare finished Block 1 runs of ONE healthy person and eye made with different
patches (e.g. preset 4 at 4 c/deg and preset 6 at 2 c/deg, same day), to decide the
stimulus with data (1 Dec). Nothing is pooled: each run is shown as it is.

    python\\specvis.bat compare-stimulus <run folder> <run folder> [...]

Writes to python/output/docs/compare_<ID>_<eye>_<date>_<time>/ (never in git):
    compare_maps.png   the grid maps side by side
    summary.txt        per ring (3, 9, 15, 21 deg: the larger of |x| and |y|), per run:
                       points "not seen at maximum", the mean dB of the points with a
                       threshold, and the test time; which run left the fewest
                       "not seen" points, and the change in test time.
"""

from __future__ import annotations

import math
import pathlib
import statistics
import sys
import time
from typing import Dict, List, Optional

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from specvis.procedure import maps  # noqa: E402
from specvis.procedure.perimetry import stimulus_text  # noqa: E402

DOCS = HERE / "output" / "docs"


def ring_of(row: dict) -> float:
    return max(abs(float(row["x_deg"])), abs(float(row["y_deg"])))


def run_summary(folder: pathlib.Path) -> Dict[str, object]:
    rows, meta = maps.read_session(folder)
    s = meta.get("settings") or {}
    rings: Dict[float, Dict[str, object]] = {}
    for r in rows:
        ring = ring_of(r)
        g = rings.setdefault(ring, dict(points=0, not_seen=0, db=[]))
        g["points"] += 1
        if (r.get("category") or "") == "blind":
            g["not_seen"] += 1
        if r.get("threshold_db") not in (None, ""):
            g["db"].append(float(r["threshold_db"]))
    return dict(folder=folder, meta=meta, rows=rows, stimulus=stimulus_text(s),
                participant=str(s.get("participant_id", "?")), eye=str(s.get("eye", "?")),
                minutes=float(meta.get("duration_s", 0.0)) / 60.0,
                valid=bool(meta.get("session_valid")) and not meta.get("aborted"),
                rings={k: dict(points=v["points"], not_seen=v["not_seen"],
                               mean_db=(round(statistics.fmean(v["db"]), 1) if v["db"]
                                        else None))
                       for k, v in sorted(rings.items())},
                not_seen=sum(v["not_seen"] for v in rings.values()))


def summary_text(runs: List[Dict[str, object]]) -> str:
    lines = [f"Stimulus comparison, participant {runs[0]['participant']}, "
             f"{runs[0]['eye']} eye, made {time.strftime('%Y-%m-%d %H:%M')}", ""]
    if len({(r["participant"], r["eye"]) for r in runs}) > 1:
        lines += ["WARNING: the runs are not all the same participant and eye; this "
                  "comparison is only meaningful for one person's one eye.", ""]
    for r in runs:
        lines.append(f"{r['folder'].name}:  {r['stimulus']}   {r['minutes']:.1f} min   "
                     + ("valid" if r["valid"] else "NOT valid / stopped"))
    lines += ["", "ring (deg)   " + "   ".join(f"{r['stimulus']:>22s}" for r in runs),
              "             " + "   ".join(f"{'not seen / points, mean dB':>22s}" for _ in runs)]
    for ring in sorted({k for r in runs for k in r["rings"]}):
        cells = []
        for r in runs:
            g = r["rings"].get(ring)
            cells.append(f"{'-':>22s}" if g is None else
                         f"{g['not_seen']:>3d} / {g['points']:<3d}  "
                         f"{('-' if g['mean_db'] is None else format(g['mean_db'], '.1f')):>8s} dB")
        lines.append(f"{ring:>10g}   " + "   ".join(cells))
    best = min(runs, key=lambda r: (r["not_seen"], r["minutes"]))
    lines += ["", f"Fewest points 'not seen at maximum': {best['stimulus']} "
              f"({best['not_seen']} points; " + ", ".join(
                  f"{r['stimulus']} {r['not_seen']}" for r in runs) + ")."]
    base = runs[0]
    for r in runs[1:]:
        lines.append(f"Test time {r['stimulus']} vs {base['stimulus']}: "
                     f"{r['minutes'] - base['minutes']:+.1f} min.")
    lines += ["", "In a healthy eye, every 'not seen at maximum' point is a limit of the "
              "stimulus, not of the eye. This is data for the supervisor's decision; the "
              "app's default stays the proposal's stimulus."]
    return "\n".join(lines) + "\n"


def compare(folders, out_root: pathlib.Path = DOCS) -> pathlib.Path:
    runs = [run_summary(pathlib.Path(f)) for f in folders]
    if len(runs) < 2:
        raise SystemExit("give two or more finished Block 1 run folders")
    out = out_root / (f"compare_{runs[0]['participant']}_{runs[0]['eye']}_"
                      + time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    pngs = []
    for i, r in enumerate(runs):
        png = out / f"run{i + 1}_map.png"
        maps.draw_grid_map(r["rows"], png, meta=r["meta"])
        pngs.append(png)
    plt = maps._matplotlib()
    import matplotlib.image as mpimg
    fig, axes = plt.subplots(1, len(pngs), figsize=(8 * len(pngs), 6.5))
    for ax, png, r in zip(axes, pngs, runs):
        ax.imshow(mpimg.imread(png))
        ax.set_axis_off()
        ax.set_title(f"{r['stimulus']}   ({r['not_seen']} not seen at max, "
                     f"{r['minutes']:.1f} min)", fontsize=13)
    fig.savefig(out / "compare_maps.png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    (out / "summary.txt").write_text(summary_text(runs), encoding="utf-8")
    return out


def main(argv) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    out = compare(argv)
    print((out / "summary.txt").read_text(encoding="utf-8"))
    print(f"Written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
