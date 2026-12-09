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

**Manual meter** (9 Dec 2026, IIT Jodhpur: a handheld lux meter that does not connect to
the PC). Tick "Manual meter": step 1 opens the typed luminance scale (the unit in its
name: relative, not cd/m2); steps 2 and 4 run the same tools with --manual, and the
operator types every reading (9 places x 3 readings, lifting the meter between them, x 3
rounds); step 3 lets you choose the strength (0.8 or 1.0) and shows what each leaves at
the darkest place; step 4 types plain / corrected / plain at each place and PASSES when
every place is within +/-3 % of the centre. Then: Keep this map / Measure again (new
rounds; the old map stays until a new one is kept) / Delete this map. "Show the
corrected grey" shows the corrected background alone, to walk the meter round. Map
storage, the app's map list, the strength and the correction itself are unchanged.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
import tempfile
import time
from typing import Callable, List, Optional

from PyQt6.QtCore import QProcess
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout,
                             QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton,
                             QTableWidget, QTableWidgetItem, QVBoxLayout)

from ..core import flatfield, photometry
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


#: Strengths offered for a map (manual meter): 0.8 is the default (flatfield.DEFAULT_STRENGTH)
#: and leaves ~20 % of the unevenness; 1.0 corrects all of it.
STRENGTHS = (flatfield.DEFAULT_STRENGTH, 1.0)

MANUAL_TIPS = (
    "<b>Manual meter:</b> put the meter <b>flat</b> in the red ring, touching lightly; room "
    "dark; monitor on for 30 min; nothing (no text, no +) under the meter; <b>lift it and "
    "put it back</b> between readings; the monitor's settings exactly as in the study. A "
    "map belongs to ONE monitor and its settings. A lux meter gives ratios only: the "
    "background cannot be given in cd/m2 with it.")


def strength_preview(places: List[dict]) -> str:
    """What each strength leaves at the darkest place, e.g. for the dialog's step 3."""
    dark = min(places, key=lambda p: p["pct"])
    left = ", ".join(f"strength {s:g} leaves {flatfield.left_after(dark['pct'], s):+.1f} %"
                     for s in STRENGTHS)
    return f"Darkest place {dark['place']} {dark['pct']:+.1f} %: {left}."


def average_map(paths: List[pathlib.Path], name: str, monitor: str = "", note: str = "",
                fmaps: Optional[flatfield.FlatFieldStore] = None,
                strength: float = flatfield.DEFAULT_STRENGTH) -> tuple:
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
        screen=screen, sources=[p.name for p in paths], strength=strength)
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
                 fmaps: Optional[flatfield.FlatFieldStore] = None,
                 scales: Optional[store.ScaleStore] = None,
                 any_scale_name: Optional[Callable[[], Optional[str]]] = None,
                 on_typed_scale: Optional[Callable[[str], None]] = None,
                 on_map_deleted: Optional[Callable[[str], None]] = None):
        super().__init__(parent)
        self.setWindowTitle("Measure screen (photometer)")
        self.screen_index, self.background_cd = screen_index, background_cd
        self.width_mm, self.height_mm = width_mm, height_mm
        self.scale_name, self.on_scale, self.on_map = scale_name, on_scale, on_map
        self.fmaps = fmaps or flatfield.FlatFieldStore()
        self.scales = scales
        self.any_scale_name, self.on_typed_scale = any_scale_name, on_typed_scale
        self.on_map_deleted = on_map_deleted
        self.rounds: List[Optional[pathlib.Path]] = [None] * ROUNDS
        self.map_name: Optional[str] = None
        self.map_id: Optional[str] = None
        self.typed_scale_name: Optional[str] = None
        self.check_result: Optional[dict] = None
        self._result_json = pathlib.Path(tempfile.mkdtemp(prefix="refrem_ffcheck_")) / \
            "check.json"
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
        self.f_manual = QCheckBox("Manual meter (no ColorCAL): I type the readings")
        self.f_unit = QLineEdit("lux")
        form.addRow("Monitor", self.f_monitor)
        form.addRow("Settings", self.f_note)
        form.addRow(self.f_manual)
        form.addRow("Meter unit", self.f_unit)
        form.addRow("Meter port", self.f_port)
        form.addRow(self.f_zero)
        form.addRow(self.f_sim)
        v.addLayout(form)
        self.s_tips = QLabel(MANUAL_TIPS)
        self.s_tips.setWordWrap(True)
        v.addWidget(self.s_tips)
        self.f_manual.toggled.connect(lambda _: self._update())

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
        srow = QHBoxLayout()
        self.f_strength = QComboBox()
        for st in STRENGTHS:
            self.f_strength.addItem(f"strength {st:g}", st)
        self.s_strength = QLabel("")
        self.s_strength.setWordWrap(True)
        srow.addWidget(self.b_map)
        srow.addWidget(self.f_strength)
        v.addLayout(srow)
        v.addWidget(self.s_strength)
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
        self.b_show = QPushButton("Show the corrected grey (ESC closes)")
        self.b_show.clicked.connect(self.show_corrected)
        crow = QHBoxLayout()
        crow.addWidget(self.b_check)
        crow.addWidget(self.b_show)
        v.addLayout(crow)
        self.s_check = QLabel("")
        self.s_check.setWordWrap(True)
        v.addWidget(self.s_check)
        krow = QHBoxLayout()
        self.b_keep = QPushButton("Keep this map")
        self.b_keep.clicked.connect(self.keep_map)
        self.b_again = QPushButton("Measure again")
        self.b_again.clicked.connect(self.measure_again)
        self.b_delete = QPushButton("Delete this map")
        self.b_delete.clicked.connect(self.delete_map)
        for b in (self.b_keep, self.b_again, self.b_delete):
            krow.addWidget(b)
        v.addLayout(krow)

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

    def manual(self) -> bool:
        return self.f_manual.isChecked()

    def unit(self) -> str:
        return self.f_unit.text().strip() or "lux"

    def _scale_for_manual(self) -> Optional[str]:
        """A manual meter's scale: the one typed in step 1, else the app's current one
        (any kind), else the newest ColorCAL scale."""
        return (self.typed_scale_name or (self.any_scale_name() if self.any_scale_name
                                           else None) or self.scale_name())

    def _scale(self) -> Optional[str]:
        return self._scale_for_manual() if self.manual() else self.scale_name()

    def _common(self) -> List[str]:
        args = ["--screen", str(self.screen_index)]
        if self.manual():
            return args + ["--manual", "--unit", self.unit()]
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
        if self.manual():
            self.type_scale()
            return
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

    def type_scale(self) -> None:
        """Manual meter, step 1: the app's typed luminance scale (6 readings), its unit
        in the name and notes."""
        from .specvis_ui import ScaleDialog
        d = ScaleDialog(self)
        unit = self.unit()
        d.f_name.setText(f"{self._label()} {self.f_note.text().strip()} ({unit}, "
                         "relative)".replace("  ", " "))
        d.f_notes.setPlainText(f"Manual meter, readings in {unit} (relative, not cd/m2). "
                               f"{time.strftime('%Y-%m-%d')}")
        for box in d.f_lum:
            box.setSuffix(f" {unit}")
        if not d.exec():
            return
        scale = d.scale()
        (self.scales or store.ScaleStore()).put(scale)
        self.typed_scale_name = scale.name
        self.s_scale.setText(f"saved '{scale.name}' (typed, {unit})")
        if self.on_typed_scale:
            self.on_typed_scale(scale.id)

    def measure_round(self, i: int) -> None:
        args = ["--label", self._label(), "--note", self.f_note.text().strip(),
                "--width-mm", f"{self.width_mm:g}"]
        if self.height_mm:
            args += ["--height-mm", f"{self.height_mm:g}"]
        scale = self._scale()
        if scale:
            args += ["--cd", f"{self.background_cd:g}", "--scale", scale]
        args += self._common()
        if i > 0 and "--auto-zero" in args:
            args.remove("--auto-zero")          # zeroed once is enough

        def done(code, out):
            path = saved_csv(out)
            if code == 0 and path and path.exists():
                self.round_done(i, path)
            else:
                self.s_rounds[i].setText("<b style='color:#A32D2D'>not done</b>")
        self._run("screen_uniformity.py", args, done)

    def round_done(self, i: int, path: pathlib.Path) -> None:
        """Round i measured (its CSV). Flags places whose readings differed > 5 %, and
        once every round is there shows what each strength would leave."""
        self.rounds[i] = path
        text = f"done ({path.name[-19:-4]})"
        js = path.with_name(path.stem + "_summary.json")
        if js.exists():
            flagged = json.loads(js.read_text(encoding="utf-8")).get("spread_flagged") or []
            if flagged:
                text += (f"<br><b style='color:#A32D2D'>readings differ &gt; "
                         f"{SPREAD_LIMIT_PCT:g} % at {', '.join(flagged)}</b>")
        self.s_rounds[i].setText(text)
        if all(self.rounds):
            try:
                places, _ = flatfield.places_from_csvs([p for p in self.rounds], how="mean")
                self.s_strength.setText(strength_preview(places))
            except (OSError, ValueError, KeyError) as e:
                self.s_strength.setText(f"(cannot preview: {e})")
        self._update()

    def make_map(self) -> None:
        paths = [p for p in self.rounds if p]
        if len(paths) < ROUNDS:
            QMessageBox.information(self, "Flat-field map",
                                    f"Measure all {ROUNDS} rounds first.")
            return
        name = f"{self._label()} {time.strftime('%Y-%m-%d')} average of {ROUNDS}"
        strength = float(self.f_strength.currentData())
        note = self.f_note.text().strip()
        if self.manual():
            name += f" ({self.unit()}, manual)"
            note = (note + "; " if note else "") + f"manual meter, {self.unit()}"
        try:
            m, places, flagged = average_map(paths, name, self.f_monitor.text().strip(),
                                             note, self.fmaps, strength=strength)
        except (OSError, ValueError, KeyError) as e:
            self.s_map.setText(f"<b style='color:#A32D2D'>No map: {e}</b>")
            return
        self.table.setRowCount(len(places))
        for r, p in enumerate(places):
            cells = ([p["place"]] + [f"{x:+.1f}" for x in p["rounds"]]
                     + [f"{p['pct']:+.1f}", f"{p['spread']:.1f}"])
            for c, text in enumerate(cells):
                self.table.setItem(r, c, QTableWidgetItem(text))
        self.map_name, self.map_id, self.check_result = m.name, m.id, None
        self.s_check.setText("")
        self.s_strength.setText(strength_preview(places) + f" Map made at strength "
                                f"{strength:g}.")
        if not self.manual():
            self.on_map(m.id)                   # ColorCAL: chosen at once, as before
        self.s_map.setText(
            (f"Saved: '{m.name}'. Check it (step 4), then Keep it or Measure again "
             if self.manual() else f"Saved and chosen: '{m.name}' ") +
            f"(darkest place {min(p['pct'] for p in places):+.1f} %)."
            + (f"<br><b style='color:#A32D2D'>Rounds differ by more than "
               f"{SPREAD_LIMIT_PCT:g} % at: {', '.join(flagged)}. Measure the round that "
               "stands out again, then make the map again.</b>" if flagged else
               f"<br>Rounds agree within {SPREAD_LIMIT_PCT:g} % at every place."))

    def check_map(self) -> None:
        if self.manual():
            self.check_manual()
            return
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

    def _map_args(self, scale: str) -> List[str]:
        args = ["--scale", scale, "--cd", f"{self.background_cd:g}", "--width-mm",
                f"{self.width_mm:g}"]
        if self.height_mm:
            args += ["--height-mm", f"{self.height_mm:g}"]
        return args

    def check_manual(self) -> None:
        """Step 4 with a manual meter: plain / corrected / plain typed at each place."""
        scale = self._scale_for_manual()
        if not self.map_id or not scale:
            QMessageBox.information(self, "Check the map", "Needs a map (step 3) and a "
                                    "luminance scale (step 1, typed is fine).")
            return
        if self._result_json.exists():
            self._result_json.unlink()
        args = (["--check", self.map_id, "--places", ",".join(
            p for p in photometry.PLACES)] + self._map_args(scale)
            + ["--result-json", str(self._result_json)] + self._common())

        def done(code, out):
            result = None
            if self._result_json.exists():
                result = json.loads(self._result_json.read_text(encoding="utf-8"))
            self.show_check(result)
        self._run("flatfield.py", args, done)

    def show_check(self, result: Optional[dict]) -> None:
        """The check's result, and what to do next (Keep / Measure again / Delete)."""
        self.check_result = result
        if not result or not result.get("rows"):
            self.s_check.setText("<b style='color:#A32D2D'>Check not done (stopped, or "
                                 "nothing typed).</b>")
        elif result.get("passed"):
            self.s_check.setText(
                f"<b style='color:#1D7A3A'>PASS</b>: every place within "
                f"+/-{result.get('limit_pct', 3):g} % of the centre (worst "
                f"{result.get('worst_place')} {result.get('worst_pct', 0):+.1f} %). "
                "Keep this map?")
        else:
            failing = ", ".join(result.get("failing") or []) or "not every place measured"
            self.s_check.setText(
                f"<b style='color:#A32D2D'>FAIL</b> at {failing} (more than "
                f"+/-{result.get('limit_pct', 3):g} % from the centre). Measure again, try "
                "strength 1.0, or keep it anyway.")
        self._update()

    def keep_map(self) -> None:
        if self.map_id:
            self.on_map(self.map_id)
            self.s_check.setText(self.s_check.text() + f"<br>Kept and chosen: "
                                 f"'{self.map_name}'.")
        self._update()

    def measure_again(self) -> None:
        """Back to step 2 with new rounds. The map just made stays in the list, and the
        map in use stays in use, until a new one is kept."""
        self.rounds = [None] * ROUNDS
        for lab in self.s_rounds:
            lab.setText("not done")
        self.map_name = self.map_id = None
        self.check_result = None
        self.table.setRowCount(0)
        self.s_map.setText("Measure the rounds again (step 2).")
        self.s_check.setText("")
        self.s_strength.setText("")
        self._update()

    def delete_map(self) -> None:
        if not self.map_id:
            return
        if QMessageBox.question(self, "Delete this map",
                                f"Delete the flat-field map '{self.map_name}'? It is removed "
                                "from this PC's map list only (the measurements stay in "
                                "output/uniformity).") != QMessageBox.StandardButton.Yes:
            return
        mid = self.map_id
        self.fmaps.delete(mid)
        if self.on_map_deleted:
            self.on_map_deleted(mid)
        self.measure_again()
        self.s_map.setText("Deleted. Measure the rounds again (step 2) to make a new map.")

    def show_corrected(self) -> None:
        scale = self._scale()
        if not self.map_id and not self.map_name:
            QMessageBox.information(self, "Corrected grey", "Make a map first (step 3).")
            return
        if not scale:
            QMessageBox.information(self, "Corrected grey", "Needs a luminance scale.")
            return
        args = (["--show", self.map_id or self.map_name] + self._map_args(scale)
                + ["--screen", str(self.screen_index)])
        if self.f_sim.isChecked() and not self.manual():
            args += ["--windowed"]
        self._run("flatfield.py", args, lambda code, out: None)

    def _update(self) -> None:
        busy = self.proc is not None
        manual = self.manual()
        for w in (self.f_port, self.f_zero, self.f_sim):
            w.setEnabled(not manual)
        self.f_unit.setEnabled(manual)
        self.s_tips.setVisible(manual)
        self.b_scale.setText("1. Type the luminance scale (6 readings)" if manual else
                             "1. Measure the luminance scale (meter at the centre)")
        for b in [self.b_scale, self.b_map, self.b_check] + self.b_rounds:
            b.setEnabled(not busy)
        self.b_map.setEnabled(not busy and all(self.rounds))
        self.b_check.setEnabled(not busy and bool(self.map_name))
        self.b_show.setEnabled(not busy and bool(self.map_name))
        has = bool(self.map_id) and manual
        for b in (self.b_keep, self.b_again, self.b_delete):
            b.setVisible(manual)
            b.setEnabled(not busy and has)
        self.b_again.setEnabled(not busy and manual)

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
