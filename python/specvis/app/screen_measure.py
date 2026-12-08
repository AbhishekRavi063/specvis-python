"""The app's "Measure screen" window: photometer steps without the command line.

Lab request (Dec 2026, IIT Jodhpur's new photometer): measure the screen and make the
flat-field (screen evenness) correction from inside the app, measuring the evenness
**3 times** and averaging, because placing the meter again changes the readings.

Steps, each one runs a tested tool in its own process (the tool opens full screen on the
test monitor and shows a red ring where the meter goes):

1. Luminance scale -- tools/calibrate_photometer.py (meter at the centre).
2. Screen evenness, rounds 1-3 -- tools/screen_uniformity.py, 9 places each; between
   rounds the meter is taken off and put back, so each round is a fresh placement.
3. Flat-field map = the AVERAGE of the 3 rounds per place (flatfield.places_from_csvs
   how="mean"); the rounds' spread per place is shown, and a place whose rounds differ
   by more than SPREAD_LIMIT_PCT is flagged so that round can be measured again.
4. Check the map -- tools/flatfield.py --check (A/B at each ring).

The meter is the ColorCAL (Cambridge Research Systems), as at IIT Kanpur. Nothing here
measures by itself: the tools do, exactly as from the command line.
"""

from __future__ import annotations

import pathlib
import re
import sys
import time
from typing import Callable, List, Optional

from PyQt6.QtCore import QProcess
from PyQt6.QtWidgets import (QCheckBox, QDialog, QFormLayout, QHBoxLayout, QLabel,
                             QLineEdit, QMessageBox, QPlainTextEdit, QPushButton,
                             QTableWidget, QTableWidgetItem, QVBoxLayout)

from ..core import flatfield
from . import store

TOOLS = store.PYTHON_DIR / "tools"
ROUNDS = 3
#: A place whose rounds differ by more than this (percentage points of "% vs centre")
#: is flagged: the meter was probably placed differently (our suggestion).
SPREAD_LIMIT_PCT = 5.0
_SAVED = re.compile(r"Saved (.+?\.csv) and ")


def saved_csv(text: str) -> Optional[pathlib.Path]:
    """The uniformity CSV a screen_uniformity.py run reports, if it saved one."""
    found = _SAVED.findall(text)
    return pathlib.Path(found[-1].strip()) if found else None


def average_map(paths: List[pathlib.Path], name: str, monitor: str = "", note: str = "",
                fmaps: Optional[flatfield.FlatFieldStore] = None) -> tuple:
    """A flat-field map from the rounds' CSVs, averaged per place; saved in ``fmaps``.
    Returns (map, places, flagged place names)."""
    places, notes = flatfield.places_from_csvs(paths, how="mean")
    screen = {}
    for p in paths:
        js = p.with_name(p.stem + "_summary.json")
        if js.exists():
            import json
            screen = json.loads(js.read_text(encoding="utf-8")).get("screen", {})
            break
    m = flatfield.FlatFieldMap(
        id=flatfield.new_map_id(), name=name,
        places=[{k: p[k] for k in ("place", "x_frac", "y_frac", "pct", "n")} for p in places],
        monitor=monitor, note=(note + ("; " if note else "") +
                               f"average of {len(paths)} rounds"),
        screen=screen, sources=[p.name for p in paths])
    (fmaps or flatfield.FlatFieldStore()).put(m)
    flagged = [p["place"] for p in places if p["spread"] > SPREAD_LIMIT_PCT]
    return m, places, flagged + [f"({n})" for n in notes]


class ScreenMeasureDialog(QDialog):
    """Steps 1-4 above. ``on_scale``/``on_map`` tell the main window a new luminance scale
    or flat-field map exists (it reloads and selects it)."""

    def __init__(self, parent, screen_index: int, background_cd: float,
                 width_mm: float, height_mm: Optional[float],
                 scale_name: Callable[[], Optional[str]],
                 on_scale: Callable[[], None], on_map: Callable[[str], None],
                 fmaps: Optional[flatfield.FlatFieldStore] = None):
        super().__init__(parent)
        self.setWindowTitle("Measure screen (photometer)")
        self.screen_index, self.background_cd = screen_index, background_cd
        self.width_mm, self.height_mm = width_mm, height_mm
        self.scale_name, self.on_scale, self.on_map = scale_name, on_scale, on_map
        self.fmaps = fmaps or flatfield.FlatFieldStore()
        self.rounds: List[Optional[pathlib.Path]] = [None] * ROUNDS
        self.map_name: Optional[str] = None
        self.proc: Optional[QProcess] = None
        self._out = ""
        self._done: Optional[Callable[[int, str], None]] = None

        v = QVBoxLayout(self)
        v.addWidget(QLabel(
            "<b>Before you start:</b> room dark as in the test; monitor on for 30 min with "
            "its settings fixed (brightness, no dynamic contrast / eco); ColorCAL plugged in "
            "by USB, on its tripod.<br>Each step opens full screen on the test monitor: put "
            "the meter in the red ring, touching the screen <b>lightly</b>, press ENTER. "
            "R = measure the previous place again, ESC = stop."))
        form = QFormLayout()
        self.f_monitor = QLineEdit()
        self.f_monitor.setPlaceholderText("e.g. BenQ_XL2546K")
        self.f_note = QLineEdit()
        self.f_note.setPlaceholderText("monitor settings, e.g. Standard, Brightness 20, DyAc off")
        self.f_port = QLineEdit()
        self.f_port.setPlaceholderText("empty = find it (IIT Kanpur lab PC: COM9)")
        self.f_zero = QCheckBox("Zero the meter first (monitor goes dark, then warms up)")
        self.f_sim = QCheckBox("Practice without a meter (pretend readings)")
        form.addRow("Monitor", self.f_monitor)
        form.addRow("Settings", self.f_note)
        form.addRow("Meter port", self.f_port)
        form.addRow(self.f_zero)
        form.addRow(self.f_sim)
        v.addLayout(form)

        self.b_scale = QPushButton("1. Measure the luminance scale (meter at the centre)")
        self.b_scale.clicked.connect(self.measure_scale)
        self.s_scale = QLabel("")
        v.addWidget(self.b_scale)
        v.addWidget(self.s_scale)

        v.addWidget(QLabel(f"<b>2. Screen evenness, {ROUNDS} rounds.</b> Between rounds take "
                           "the meter off and put it back (each round is a new placement)."))
        row = QHBoxLayout()
        self.b_rounds, self.s_rounds = [], []
        for i in range(ROUNDS):
            b = QPushButton(f"Round {i + 1}")
            b.clicked.connect(lambda _=False, i=i: self.measure_round(i))
            lab = QLabel("not done")
            self.b_rounds.append(b)
            self.s_rounds.append(lab)
            col = QVBoxLayout()
            col.addWidget(b)
            col.addWidget(lab)
            row.addLayout(col)
        v.addLayout(row)

        self.b_map = QPushButton(f"3. Make the flat-field map (average of the {ROUNDS} rounds)")
        self.b_map.clicked.connect(self.make_map)
        v.addWidget(self.b_map)
        self.table = QTableWidget(0, ROUNDS + 3)
        self.table.setHorizontalHeaderLabels(
            ["Place"] + [f"Round {i + 1} (%)" for i in range(ROUNDS)] + ["Average (%)",
                                                                       "Spread (%)"])
        self.table.setMinimumHeight(200)
        v.addWidget(self.table)
        self.s_map = QLabel("")
        self.s_map.setWordWrap(True)
        v.addWidget(self.s_map)

        self.b_check = QPushButton("4. Check the map on the screen (A/B at each ring)")
        self.b_check.clicked.connect(self.check_map)
        v.addWidget(self.b_check)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(140)
        v.addWidget(self.log)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        v.addWidget(close)
        self.resize(760, 820)
        self._update()

    # -- running a tool ---------------------------------------------------------------

    def _common(self) -> List[str]:
        args = ["--screen", str(self.screen_index)]
        if self.f_port.text().strip():
            args += ["--port", self.f_port.text().strip()]
        if self.f_sim.isChecked():
            args += ["--simulate", "--windowed"]
        if self.f_zero.isChecked() and not self.f_sim.isChecked():
            args += ["--auto-zero"]
        return args

    def _run(self, tool: str, args: List[str], done: Callable[[int, str], None]) -> None:
        if self.proc is not None:
            return
        self._out, self._done = "", done
        self.log.appendPlainText(f"\n> {tool} {' '.join(args)}")
        proc = QProcess(self)
        proc.setWorkingDirectory(str(store.PYTHON_DIR))
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self._read)
        proc.finished.connect(self._finished)
        self.proc = proc
        self._update()
        proc.start(sys.executable, [str(TOOLS / tool)] + args)

    def _read(self) -> None:
        text = bytes(self.proc.readAllStandardOutput()).decode(errors="replace")
        self._out += text
        self.log.appendPlainText(text.rstrip("\n"))

    def _finished(self, code: int, _status=None) -> None:
        self._read()
        done, out = self._done, self._out
        self.proc, self._done = None, None
        if done:
            done(code, out)
        self._update()

    # -- the steps --------------------------------------------------------------------

    def _label(self) -> str:
        return self.f_monitor.text().strip() or "screen"

    def measure_scale(self) -> None:
        name = f"{self._label()} {time.strftime('%Y-%m-%d %H%M')}"
        args = ["--name", name, "--background-cd", f"{self.background_cd:g}",
                "--width-mm", f"{self.width_mm:g}", "--no-wait"] + self._common()

        def done(code, out):
            ok = code == 0
            self.s_scale.setText(f"saved '{name}'" if ok else
                                 f"<b style='color:#A32D2D'>not saved (code {code}): see "
                                 "the log</b>")
            if ok:
                self.on_scale()
        self._run("calibrate_photometer.py", args, done)

    def measure_round(self, i: int) -> None:
        args = ["--label", self._label(), "--note", self.f_note.text().strip(),
                "--width-mm", f"{self.width_mm:g}"]
        if self.height_mm:
            args += ["--height-mm", f"{self.height_mm:g}"]
        scale = self.scale_name()
        if scale:
            args += ["--cd", f"{self.background_cd:g}", "--scale", scale]
        args += self._common()
        if i > 0 and "--auto-zero" in args:
            args.remove("--auto-zero")          # zeroed once is enough

        def done(code, out):
            path = saved_csv(out)
            if code == 0 and path and path.exists():
                self.rounds[i] = path
                self.s_rounds[i].setText(f"done ({path.name[-19:-4]})")
            else:
                self.s_rounds[i].setText("<b style='color:#A32D2D'>not done</b>")
        self._run("screen_uniformity.py", args, done)

    def make_map(self) -> None:
        paths = [p for p in self.rounds if p]
        if len(paths) < ROUNDS:
            QMessageBox.information(self, "Flat-field map",
                                    f"Measure all {ROUNDS} rounds first.")
            return
        name = f"{self._label()} {time.strftime('%Y-%m-%d')} average of {ROUNDS}"
        try:
            m, places, flagged = average_map(paths, name, self.f_monitor.text().strip(),
                                             self.f_note.text().strip(), self.fmaps)
        except (OSError, ValueError, KeyError) as e:
            self.s_map.setText(f"<b style='color:#A32D2D'>No map: {e}</b>")
            return
        self.table.setRowCount(len(places))
        for r, p in enumerate(places):
            cells = ([p["place"]] + [f"{x:+.1f}" for x in p["rounds"]]
                     + [f"{p['pct']:+.1f}", f"{p['spread']:.1f}"])
            for c, text in enumerate(cells):
                self.table.setItem(r, c, QTableWidgetItem(text))
        self.map_name = m.name
        self.on_map(m.id)
        self.s_map.setText(
            f"Saved and chosen: '{m.name}' (darkest place {min(p['pct'] for p in places):+.1f} %)."
            + (f"<br><b style='color:#A32D2D'>Rounds differ by more than "
               f"{SPREAD_LIMIT_PCT:g} % at: {', '.join(flagged)}. Measure the round that "
               "stands out again, then make the map again.</b>" if flagged else
               f"<br>Rounds agree within {SPREAD_LIMIT_PCT:g} % at every place."))

    def check_map(self) -> None:
        scale = self.scale_name()
        if not self.map_name or not scale:
            QMessageBox.information(self, "Check the map",
                                    "Needs a map (step 3) and a measured luminance scale "
                                    "(step 1).")
            return
        args = ["--check", self.map_name, "--scale", scale, "--cd",
                f"{self.background_cd:g}", "--width-mm", f"{self.width_mm:g}"]
        if self.height_mm:
            args += ["--height-mm", f"{self.height_mm:g}"]
        self._run("flatfield.py", args + self._common(), lambda code, out: None)

    def _update(self) -> None:
        busy = self.proc is not None
        for b in [self.b_scale, self.b_map, self.b_check] + self.b_rounds:
            b.setEnabled(not busy)
        self.b_map.setEnabled(not busy and all(self.rounds))
        self.b_check.setEnabled(not busy and bool(self.map_name))

    def _busy(self) -> bool:
        if self.proc is not None:
            QMessageBox.information(self, "Measuring", "Finish or stop (ESC) the measuring "
                                    "on the test screen first.")
        return self.proc is not None

    def reject(self) -> None:
        if not self._busy():
            super().reject()

    def accept(self) -> None:
        if not self._busy():
            super().accept()
