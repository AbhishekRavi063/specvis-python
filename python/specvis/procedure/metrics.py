"""Basic metrics of a run: TP, TN, FP, FN (18 Dec 2026, lab; Aflah: "FP, FN, that kind of
metric, stored in the log and shown with the map").

Read back from a run folder's own files, so old runs get them too. :func:`write_metrics`
saves them as ``metrics.csv`` and a plain ``results.txt`` in the folder (Blocks 2/3 also
``frequency_log.csv``: requested and real flicker rate, trial by trial).

Block 1 (catch trials)
    TP = strong catch patch, pressed.     FN = strong catch patch, not pressed.
    TN = blank catch trial, not pressed.  FP = blank catch trial, pressed.

Blocks 2 and 3 (forced choice, no blank trials)
    TP / FN = right / wrong answer at the strongest contrast at spots Block 1 saw.
    FP / TN = right / wrong answer at the natural blind spot (nothing can be seen there,
    so about half are right by guessing).
"""
from __future__ import annotations

import csv
import json
import pathlib
from typing import Dict, List, Optional

#: Shown by default (the operator can pick others in the app).
DEFAULT_BLOCK1 = ("tp", "tn", "fp", "fn", "fixation_losses", "trials", "minutes")
DEFAULT_FLICKER = ("tp", "tn", "fp", "fn", "eye_off", "trials", "minutes")


def _read_trials(folder: pathlib.Path) -> List[dict]:
    path = folder / "trials.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader([ln for ln in f if not ln.startswith("#")]))


def _num(v) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _count(n: int, d: int) -> str:
    return f"{n} of {d} ({100.0 * n / d:.0f} %)" if d else "0 (none shown)"


def _m(key: str, label: str, value: str, note: str = "") -> Dict[str, str]:
    return dict(key=key, label=label, value=value, note=note)


def _end(meta: dict, n: int) -> List[Dict[str, str]]:
    return [_m("trials", "Trials", str(n)),
            _m("minutes", "Test time", f"{(meta.get('duration_s') or 0) / 60:.1f} min")]


def block1_metrics(meta: dict, rows: List[dict]) -> List[Dict[str, str]]:
    c = meta.get("counts") or {}
    blank, fa = c.get("blank", 0), c.get("false_alarms", 0)
    high, miss = c.get("high", 0), c.get("misses", 0)
    pres = c.get("presentations") or c.get("trials") or 0
    return [
        _m("tp", "TP (true positive)", _count(high - miss, high), "strong catch patch, pressed"),
        _m("tn", "TN (true negative)", _count(blank - fa, blank), "blank catch trial, not pressed"),
        _m("fp", "FP (false positive)", _count(fa, blank), "blank catch trial, pressed"),
        _m("fn", "FN (false negative)", _count(miss, high), "strong catch patch, not pressed"),
        _m("fixation_losses", "Fixation losses", _count(c.get("fixation_breaks", 0), pres),
           "patches with the eye off the + (repeated)"),
    ] + _end(meta, c.get("trials", len(rows)))


def flicker_metrics(meta: dict, rows: List[dict]) -> List[Dict[str, str]]:
    strongest = _num((meta.get("contrast_range") or {}).get("strongest_db"))
    counted = [r for r in rows if str(r.get("counts", "1")) in ("1", "1.0")]

    def at_top(r):
        db = _num(r.get("contrast_db"))
        return db is not None and strongest is not None and db <= strongest + 0.5

    top = [r for r in counted if r.get("kind") == "at threshold" and at_top(r)
           and r.get("outcome") in ("right", "wrong")]
    blind = [r for r in counted if r.get("kind") == "blind spot"
             and r.get("outcome") in ("right", "wrong")]
    tp = sum(r["outcome"] == "right" for r in top)
    fp = sum(r["outcome"] == "right" for r in blind)
    n = len(rows)
    off = sum(str(r.get("note") or "").startswith("FIXATION_BREAK") for r in rows)
    return [
        _m("tp", "TP (true positive)", _count(tp, len(top)),
           "right answer, strongest contrast, spot seen in Block 1"),
        _m("tn", "TN (true negative)", _count(len(blind) - fp, len(blind)),
           "wrong answer at the blind spot"),
        _m("fp", "FP (false positive)", _count(fp, len(blind)),
           "right answer at the blind spot (guessing: ~50 % expected)"),
        _m("fn", "FN (false negative)", _count(len(top) - tp, len(top)),
           "wrong answer, strongest contrast, spot seen in Block 1"),
        _m("eye_off", "Eye off the + (repeated)", _count(off, n)),
    ] + _end(meta, n)


def run_metrics(folder) -> List[Dict[str, str]]:
    """The metrics of a Block 1 or flicker run folder (empty if it cannot be read)."""
    folder = pathlib.Path(folder)
    try:
        meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = _read_trials(folder)
    if meta.get("kind") == "flicker":
        return flicker_metrics(meta, rows)
    if meta.get("kind") in (None, "perimetry") or "false_alarm_rate" in meta:
        return block1_metrics(meta, rows)
    return []


def answers_by_frequency(rows: List[dict]) -> List[Dict[str, str]]:
    """Blocks 2/3: per frequency, how many answers were right / wrong / missing (the
    counted trials) and the median real flicker rate."""
    out = []
    hzs = sorted({r.get("requested_hz") for r in rows if r.get("requested_hz")},
                 key=lambda v: _num(v) or 0)
    for hz in hzs:
        rs = [r for r in rows if r.get("requested_hz") == hz
              and str(r.get("counts", "1")) in ("1", "1.0")]
        right = sum(r.get("outcome") == "right" for r in rs)
        wrong = sum(r.get("outcome") == "wrong" for r in rs)
        real = sorted(x for x in (_num(r.get("real_hz")) for r in rs) if x is not None)
        out.append(dict(hz=f"{_num(hz):g}", trials=str(len(rs)), right=str(right),
                        wrong=str(wrong), no_answer=str(len(rs) - right - wrong),
                        real=f"{real[len(real) // 2]:.2f}" if real else "-"))
    return out


def write_frequency_log(folder: pathlib.Path, rows: List[dict]) -> Optional[pathlib.Path]:
    """19 Dec 2026 (Aflah): trial by trial, the requested and the real flicker rate."""
    if not rows or "requested_hz" not in rows[0]:
        return None
    path = folder / "frequency_log.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["trial", "requested_hz", "real_hz", "off_by_hz", "dropped_frames",
                    "late_frames", "shown_ms", "note"])
        for r in rows:
            req, real = _num(r.get("requested_hz")), _num(r.get("real_hz"))
            w.writerow([r.get("trial"), r.get("requested_hz"), r.get("real_hz"),
                        "" if req is None or real is None else f"{real - req:+.3f}",
                        r.get("dropped_frames"), r.get("late_frames"), r.get("shown_ms"),
                        r.get("note")])
    return path


def write_metrics(folder) -> Optional[pathlib.Path]:
    """Save the run's metrics as metrics.csv and a plain results.txt in its folder (and,
    for Blocks 2/3, frequency_log.csv). None if there are none."""
    folder = pathlib.Path(folder)
    ms = run_metrics(folder)
    if not ms:
        return None
    path = folder / "metrics.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["key", "label", "value", "note"])
        w.writeheader()
        w.writerows(ms)
    try:
        meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    rows = _read_trials(folder)
    lines = [f"{folder.name}", f"{meta.get('kind', 'perimetry')}, started {meta.get('started', '?')}",
             ""]
    lines += [f"{m['label']:<24} {m['value']}" + (f"   ({m['note']})" if m["note"] else "")
              for m in ms]
    if meta.get("kind") == "flicker":
        lines += ["", "Answers per frequency (counted trials):",
                  f"{'Hz':>5} {'trials':>7} {'right':>6} {'wrong':>6} {'none':>5} {'real Hz':>8}"]
        lines += [f"{a['hz']:>5} {a['trials']:>7} {a['right']:>6} {a['wrong']:>6} "
                  f"{a['no_answer']:>5} {a['real']:>8}" for a in answers_by_frequency(rows)]
        write_frequency_log(folder, rows)
    (folder / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
