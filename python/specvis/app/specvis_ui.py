"""Specvis, rebuilt in Python, running the ReFreM perimetry test.

The window follows Specvis screen for screen -- the same steps, labels, buttons and
dark bottom bar (Exit/Back, Step 1-4, START, Next):

    Step 1  Patient: New / Existing / Edit / Results, ID, Name, Tested eye, Settings
    Step 2  Screen and luminance scale: screen, bounds, size, distance, field,
            stimulus and background scales (New / Existing / Edit / Fit)
    Step 3  Stimulus and background: the Gabor, timing, background, distribution
    Step 4  Fixation and other: fixation point, fixation monitoring, keys, procedure
    START   summary, Start, then Show results / Save results / Repeat / Save settings

Underneath is our method (ZEST, catch trials, blind-spot checks, pilot mode and the
normal table), not Specvis's original bisection.

The test runs in its own process (``run_test_process.py``); see ``main_window.py``.
"""

from __future__ import annotations

import csv
import dataclasses
import datetime
import json
import math
import pathlib
import shutil
import sys
import tempfile
import time
from typing import Callable, List, Optional

import numpy as np
from PyQt6.QtCore import QDate, QProcess, Qt, QTimer, QUrl
from PyQt6.QtGui import (QColor, QDesktopServices, QDoubleValidator, QFont, QGuiApplication, QImage, QPainter,
                         QIntValidator, QPen, QPixmap)
from PyQt6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDateEdit, QDialog,
                             QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QFrame, QGridLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
                             QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
                             QProgressBar, QPushButton, QSizePolicy, QSpinBox, QStackedWidget, QTableWidget,
                             QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from . import no_wheel
from ..core.contrast_db import to_db
from ..core.flatfield import FlatFieldMap, FlatFieldStore
from ..core.gabor import GaborParameters, minimum_renderable_contrast, render_brightness
from ..core.luminance import MEASUREMENT_POINTS, LuminanceCalibration
from ..procedure.perimetry import (APP_EXTENTS, CENTRAL, EXTENT_NAMES, EXTENTS, FAILURE_REASONS, FULL,
                                   FT_STANDARD_STEPS_DB, FULL_THRESHOLD, H24_2,
                                   SITA_FAST, ft_step_problem, heal_ft_steps,
                                   strategy_label,
                                   STRATEGIES,
                                   STRATEGY_NAMES, PerimetrySettings, background_for,
                                   blind_spot_position, default_calibration,
                                   contrast_range_db, field_half_degrees, fit_problem,
                                   grid_points,
                                   settings_from_dict, settings_to_dict, correction_text)
from ..procedure.fixation import FIX_BLIND_SPOT, FIX_MOUSE, FIX_NONE, FIX_TRACKER
from ..procedure import block2 as b2
from ..procedure import flicker as fl
from ..procedure import freqcheck as fc
from ..procedure import metrics as run_metrics
from ..procedure.session import SessionError
from ..procedure.prior_table import PriorTable, build_prior_table
from . import specvis_map, store
from .main_window import GridPreview

PYTHON_DIR = store.PYTHON_DIR
STEP_NAMES = ["Step 1", "Step 2", "Step 3", "Step 4", "START"]
PROCEDURE = "ReFreM perimetry (SITA Fast with a ZEST engine)"
KEYS = ["space", "return", "p", "escape", "q", "s", "x"]
COLOURS = ["white", "black", "red", "green", "yellow"]

# Specvis's MainStylesheet.css, in Qt terms
STYLE = """
QMainWindow, QDialog { background: #FFFFFF; }
QWidget#page { background: #FFFFFF; }
QLabel { color: #202020; }
QLabel#subtitle { font-size: 16px; color: #5F5E5A; }
QLabel#small { font-size: 13px; color: #5F5E5A; }
QLabel#clock { font-size: 24px; }
QLabel#circle { font-size: 30px; color: #FFFFFF; background: #202020; border-radius: 75px; }
QLabel#display, QWidget#display { background: #F0F0F0; border: 2px solid #202020; }
QLabel#steplabel { font-size: 14px; color: #202020; }
QPushButton { font-size: 17px; padding: 6px 14px; }
QTabBar::tab { font-size: 15px; color: #202020; background: #F0F0F0; padding: 6px 18px;
    border: 1px solid #D3D1C7; }
QTabBar::tab:selected { background: #00AAFF; color: #FFFFFF; }
QCheckBox, QRadioButton { color: #202020; }
QPushButton#body { background: #202020; color: #FFFFFF; border: 0; }
QPushButton#body:hover { background: #545454; }
QPushButton#body:disabled { background: #B4B2A9; color: #F1EFE8; }
QPushButton#nav { background: #00AAFF; color: #FFFFFF; border: 0; font-size: 20px; }
QPushButton#nav:hover { background: #0088CC; }
QPushButton#red { background: #FF5555; color: #FFFFFF; border: 0; font-size: 20px; }
QPushButton#red:hover { background: #CC4444; }
QPushButton#orange { background: #FFAA00; color: #FFFFFF; border: 0; font-size: 20px; }
QPushButton#orange:hover { background: #CC8800; }
QPushButton#green { background: #33CC33; color: #FFFFFF; border: 0; font-size: 20px; }
QPushButton#green:hover { background: #29A329; }
QPushButton#green:disabled { background: #B4B2A9; color: #F1EFE8; }
QFrame#bar { background: #202020; }
QFrame#pill { background: #FFFFFF; border-radius: 25px; }
QLineEdit, QComboBox, QAbstractSpinBox, QDateEdit {
    font-size: 17px; background: #FFFFFF; color: #202020;
    border: 1px solid #B4B2A9; border-radius: 0; padding: 2px 8px; }
QLineEdit[readOnly="true"] { background: #F0F0F0; color: gray; border: 1px solid #D3D1C7; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: top right;
    width: 30px; border: 0; background: #202020; }
QComboBox::down-arrow { image: url(@DOWN@); width: 14px; height: 11px; }
QComboBox QAbstractItemView { font-size: 16px; selection-background-color: #00AAFF; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { subcontrol-origin: border;
    width: 26px; border: 0; background: #202020; }
QAbstractSpinBox::up-button { subcontrol-position: top right; }
QAbstractSpinBox::down-button { subcontrol-position: bottom right; }
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover { background: #545454; }
QAbstractSpinBox::up-arrow { image: url(@UP@); width: 10px; height: 8px; }
QAbstractSpinBox::down-arrow { image: url(@DOWN@); width: 10px; height: 8px; }
QAbstractSpinBox:disabled, QComboBox:disabled { background: #F0F0F0; color: gray; }
QPlainTextEdit#textArea { color: #5F5E5A; font-family: Menlo, Consolas, monospace;
    font-size: 12px; border: 1px solid #D3D1C7; }
QCheckBox { font-size: 16px; spacing: 8px; }
QCheckBox::indicator { width: 20px; height: 20px; border: 2px solid #202020;
    background: #FFFFFF; border-radius: 3px; }
QCheckBox::indicator:hover { border-color: #00AAFF; }
QCheckBox::indicator:checked { background: #202020; image: url(@CHECK@); }
QCheckBox::indicator:disabled { border-color: #B4B2A9; background: #F0F0F0; }
QCheckBox::indicator:checked:disabled { background: #B4B2A9; image: url(@CHECK@); }
"""

ASSETS = pathlib.Path(__file__).resolve().parent / "assets"


class StepTick(QWidget):
    """Specvis's progress tick: a dark box, with a white mark once the step is reached."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(18, 18)
        self.checked = False

    def set_checked(self, value: bool) -> None:
        self.checked = bool(value)
        self.update()

    def paintEvent(self, event) -> None:
        try:
            self._paint()
        except Exception:                          # noqa: BLE001 -- a paint error must not kill the app
            import traceback
            log_error(traceback.format_exc())

    def _paint(self) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor("#202020"))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(0, 0, 18, 18, 3, 3)
        if self.checked:
            pen = QPen(QColor("#FFFFFF"), 2.6)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawLine(4, 9, 8, 13)
            p.drawLine(8, 13, 14, 5)
        p.end()


class FitImage(QLabel):
    """A picture that always fills its box, keeping its shape (rescaled on resize)."""

    def __init__(self, path: Optional[pathlib.Path] = None, empty: str = ""):
        super().__init__()
        self._pix = QPixmap()
        self._empty = empty
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        if path is not None:
            self.set_image(path)

    def set_image(self, path: pathlib.Path) -> None:
        self._pix = QPixmap(str(path))
        self._fit()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        if self._pix.isNull():
            self.setText(self._empty)
            return
        r = self.contentsRect()
        self.setPixmap(self._pix.scaled(r.width(), r.height(),
                                        Qt.AspectRatioMode.KeepAspectRatio,
                                        Qt.TransformationMode.SmoothTransformation))


def _fixed(widget, width: int, height: int = 40):
    widget.setFixedSize(width, height)
    return widget


def _lab(text: str, width: int, height: int = 40, size: int = 20) -> QLabel:
    lab = QLabel(text)
    lab.setFixedSize(width, height)
    lab.setStyleSheet(f"font-size: {size}px;")
    return lab


def _row(widgets, spacing: int = 10) -> QHBoxLayout:
    """A centred row of fixed-size widgets, as Specvis's HBox alignment=CENTER."""
    h = QHBoxLayout()
    h.setSpacing(spacing)
    h.addStretch(1)
    for w in widgets:
        h.addWidget(w)
    h.addStretch(1)
    return h


def _separator() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setStyleSheet("color: #D3D1C7;")
    return line


def _vseparator() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.VLine)
    line.setStyleSheet("color: #D3D1C7;")
    return line


def _box(layout, width: int) -> QWidget:
    w = QWidget()
    w.setLayout(layout)
    w.setFixedWidth(width)
    return w


def _body():
    page = QWidget()
    page.setObjectName("page")
    v = QVBoxLayout(page)
    v.setContentsMargins(20, 16, 20, 16)
    v.setSpacing(10)
    return page, v


def _button(text: str, slot: Callable, kind: str = "body") -> QPushButton:
    b = QPushButton(text)
    b.setObjectName(kind)
    b.clicked.connect(slot)
    return b


def _label(text: str, kind: str = "") -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    if kind:
        lab.setObjectName(kind)
    return lab


def _readonly(text: str = "") -> QLineEdit:
    e = QLineEdit(text)
    e.setReadOnly(True)
    return e


def _spin(lo, hi, value, step=1.0, decimals=1, suffix="") -> QDoubleSpinBox:
    b = QDoubleSpinBox()
    b.setRange(lo, hi)
    b.setDecimals(decimals)
    b.setSingleStep(step)
    b.setValue(value)
    if suffix:
        b.setSuffix(" " + suffix)
    return b


def _ispin(lo, hi, value, suffix="") -> QSpinBox:
    b = QSpinBox()
    b.setRange(lo, hi)
    b.setValue(value)
    if suffix:
        b.setSuffix(" " + suffix)
    return b


def _pair(*widgets) -> QWidget:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        h.addWidget(x)
    return w


def _page(title: str):
    page = QWidget()
    page.setObjectName("page")
    outer = QVBoxLayout(page)
    outer.setContentsMargins(60, 24, 60, 12)
    outer.addWidget(_label(title, "title"))
    return page, outer


#: The study's Block 1 stimulus (proposal; dithering: Aflah, 9 Dec 2026). A preset that
#: leaves one of these out keeps the value of whatever was loaded before -- on 9 Dec a
#: run had 2 c/deg left over from preset 6 -- so Start asks when one differs.
STUDY_VALUES = (("spatial_frequency_cpd", 4.0, "stripes {:g} c/deg (study: 4)"),
                ("diameter_degrees", 2.0, "patch {:g} deg across (study: 2)"),
                ("stimulus_ms", 200.0, "patch {:g} ms (study: 200)"),
                ("dithering", True, "dithering {} (study: on)"))


def study_value_notes(settings) -> List[str]:
    """One line for each Block 1 setting that is not the study's value."""
    out = []
    for name, want, words in STUDY_VALUES:
        have = getattr(settings, name)
        if have != want:
            out.append(words.format(("on" if have else "off") if isinstance(want, bool)
                                    else have))
    return out


# ------------------------------------------------------------------------------
# Patient dialogs (Specvis: ViewNewPatient, ViewEditPatient, ViewExistingPatient)
# ------------------------------------------------------------------------------

def new_patient_id() -> str:
    """Specvis-style ID, e.g. P_20261109_kQzA -- or type your own (e.g. PILOT02)."""
    import random
    import string
    return "P_" + time.strftime("%Y%m%d") + "_" + "".join(
        random.choice(string.ascii_letters) for _ in range(4))


class PatientDialog(QDialog):
    """ID, name (optional), age and the tested eye -- nothing more (30 Nov). Fields from
    older records (group, birth date, contact ...) are kept as they were, not shown."""

    def __init__(self, parent, patient: Optional[store.Participant] = None, eye: str = "R"):
        super().__init__(parent)
        editing = patient is not None and patient.registered
        self.setWindowTitle("Edit patient" if editing else "New patient")
        self.original = patient or store.Participant(new_patient_id())
        p = self.original
        form = QFormLayout(self)
        self.f_id = QLineEdit(p.id)
        self.f_id.setEnabled(not editing)
        self.f_name = QLineEdit(p.name)
        self.f_name.setPlaceholderText("optional")
        self.f_age = QLineEdit(p.age)
        self.f_age.setPlaceholderText("years")
        self.f_eye = QComboBox()
        self.f_eye.addItems(["Right eye  (cover the LEFT)", "Left eye  (cover the RIGHT)"])
        self.f_eye.setCurrentIndex(0 if eye == "R" else 1)
        self.f_corr = QComboBox()
        self.f_corr.addItems(["(not recorded)", "none", "own glasses", "contact lenses",
                              "trial lens"])
        self.f_corr.setCurrentText(p.correction or "(not recorded)")
        self.f_lens = QLineEdit(p.lens_power)
        self.f_lens.setPlaceholderText("D, e.g. -6.00")
        self.rx = {}
        rx_rows = []
        # Lab, 11 Dec: each eye's glasses power, always shown, optional, numbers only.
        for side, label in (("r", "Right eye power (optional)"),
                            ("l", "Left eye power (optional)")):
            boxes = []
            for k, hint in (("sphere", "sph D, e.g. -1.25"), ("cyl", "cyl D, e.g. -0.50"),
                            ("axis", "axis 0-180°")):
                e = QLineEdit(getattr(p, f"{k}_{side}"))
                e.setPlaceholderText(hint)
                if k == "axis":
                    e.setValidator(QIntValidator(0, 180, e))
                else:
                    v = QDoubleValidator(-30.0, 30.0, 2, e)
                    v.setNotation(QDoubleValidator.Notation.StandardNotation)
                    e.setValidator(v)
                self.rx[f"{k}_{side}"] = e
                boxes.append(e)
            rx_rows.append((label, _pair(*boxes)))
        self.hint = _label("", "note")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#A32D2D;")
        form.addRow("ID *", self.f_id)
        form.addRow("Name", self.f_name)
        form.addRow("Age", self.f_age)
        form.addRow("Tested eye", self.f_eye)
        form.addRow("Correction worn", self.f_corr)
        self.extra_rows = [("Lens power used", self.f_lens)]
        for label, w in self.extra_rows + rx_rows:
            form.addRow(label, w)
        form.addRow(self.hint)
        self.form = form
        self.f_corr.currentIndexChanged.connect(self._corr_changed)
        self.f_age.textChanged.connect(self._corr_changed)
        form.addRow(_label("For the study, the ID is enough (e.g. PILOT02, HC01, PT01).",
                           "note"))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self._corr_changed()

    def _correction(self) -> str:
        c = self.f_corr.currentText()
        return "" if c.startswith("(") else c

    def _corr_changed(self, *_) -> None:
        """The lens row only when a correction is worn (each eye's power is always
        shown, 11 Dec); the age-40 hint."""
        worn = self._correction() not in ("", "none")
        for label, w in self.extra_rows:
            self.form.setRowVisible(w, worn)
        probe = store.Participant("x", age=self.f_age.text().strip(),
                                  correction=self._correction())
        self.hint.setText(probe.presbyopia_hint())
        self.hint.setVisible(bool(self.hint.text()))
        self.adjustSize()

    def _accept(self) -> None:
        if not store.valid_id(self.f_id.text().strip()):
            QMessageBox.warning(self, "ID", "The ID may use letters, digits, '_' and '-' only.")
            return
        age = self.f_age.text().strip()
        if age and not (age.isdigit() and 1 <= int(age) <= 120):
            QMessageBox.warning(self, "Age", "Type the age in whole years (or leave it empty).")
            return
        self.accept()

    @property
    def eye(self) -> str:
        return "R" if self.f_eye.currentIndex() == 0 else "L"

    def patient(self) -> store.Participant:
        name = self.f_name.text().strip()
        keep = dataclasses.asdict(self.original)
        keep.pop("registered")
        if name != self.original.name:              # one field now: the whole name
            keep.update(first_name=name, last_name="")
        keep.update(id=self.f_id.text().strip(), age=self.f_age.text().strip(),
                    correction=self._correction(), lens_power=self.f_lens.text().strip(),
                    **{k: e.text().strip() for k, e in self.rx.items()})
        return store.Participant(**keep)


class ExistingPatientDialog(QDialog):
    def __init__(self, parent, people: List[store.Participant], counts: dict):
        super().__init__(parent)
        self.setWindowTitle("Existing patient")
        self.resize(760, 460)
        self.people = people
        v = QVBoxLayout(self)
        self.table = QTableWidget(len(people), 6)
        self.table.setHorizontalHeaderLabels(["ID", "Name", "Age", "Group", "Sessions", "Created"])
        for i, p in enumerate(people):
            for j, val in enumerate([p.id, p.name, p.age, p.group, str(counts.get(p.id, 0)),
                                     p.created if p.registered else "(found in sessions)"]):
                self.table.setItem(i, j, QTableWidgetItem(val))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.doubleClicked.connect(lambda _: self.accept())
        v.addWidget(self.table)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)

    def selected(self) -> Optional[store.Participant]:
        rows = self.table.selectionModel().selectedRows()
        return self.people[rows[0].row()] if rows else None


# ------------------------------------------------------------------------------
# Luminance scales (Specvis: ViewNewLumScale / Existing / Edit / Fit)
# ------------------------------------------------------------------------------

class ScaleDialog(QDialog):
    """Six photometer readings, at brightness 0/20/40/60/80/100 %."""

    def __init__(self, parent, scale: Optional[store.LuminanceScale] = None):
        super().__init__(parent)
        self.setWindowTitle("Edit luminance scale" if scale else "New luminance scale")
        s = scale or store.LuminanceScale(store.new_scale_id(), "", [0.0] * 6)
        form = QFormLayout(self)
        self.f_id = _readonly(s.id)
        self.f_name = QLineEdit(s.name)
        self.f_name.setPlaceholderText("e.g. LAB_MONITOR_GRAY")
        self.f_hue = _spin(0, 360, s.hue, 1, 0)
        self.f_sat = _spin(0, 100, s.saturation, 1, 0, "%")
        form.addRow("ID", self.f_id)
        form.addRow("Name", self.f_name)
        form.addRow("Hue", self.f_hue)
        form.addRow("Saturation", self.f_sat)
        form.addRow(_label("Show each brightness full screen (Screen check shows the grey), "
                           "measure with the photometer, type the reading:", "note"))
        self.f_lum = []
        for b, value in zip(MEASUREMENT_POINTS, s.measurements):
            box = _spin(0.0, 5000.0, value, 0.1, 2, "cd/m2")
            self.f_lum.append(box)
            form.addRow(f"Brightness {b:.0f} %", box)
        self.f_notes = QPlainTextEdit(s.notes)
        self.f_notes.setPlaceholderText("photometer, room, date")
        self.f_notes.setFixedHeight(60)
        form.addRow("Additional information", self.f_notes)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.created = s.created

    def _accept(self) -> None:
        vals = [b.value() for b in self.f_lum]
        if not self.f_name.text().strip():
            QMessageBox.warning(self, "Scale", "Give the scale a name.")
            return
        if vals[-1] <= vals[0]:
            QMessageBox.warning(self, "Scale", "The 100 % reading must be brighter than 0 %.")
            return
        self.accept()

    def scale(self) -> store.LuminanceScale:
        return store.LuminanceScale(self.f_id.text(), self.f_name.text().strip(),
                                    [b.value() for b in self.f_lum], self.f_hue.value(),
                                    self.f_sat.value(), self.f_notes.toPlainText().strip(),
                                    self.created)


class ChooseScaleDialog(QDialog):
    def __init__(self, parent, scales: List[store.LuminanceScale]):
        super().__init__(parent)
        self.setWindowTitle("Existing luminance scale")
        self.resize(640, 360)
        self.scales = scales
        v = QVBoxLayout(self)
        self.table = QTableWidget(len(scales) + 1, 3)
        self.table.setHorizontalHeaderLabels(["Name", "0 ... 100 % (cd/m2)", "Created"])
        self.table.setItem(0, 0, QTableWidgetItem(store.UNCALIBRATED))
        for i, s in enumerate(scales, start=1):
            self.table.setItem(i, 0, QTableWidgetItem(s.name))
            self.table.setItem(i, 1, QTableWidgetItem(", ".join(f"{m:g}" for m in s.measurements)))
            self.table.setItem(i, 2, QTableWidgetItem(s.created))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.doubleClicked.connect(lambda _: self.accept())
        v.addWidget(self.table)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)

    def selected(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return False
        return None if rows[0].row() == 0 else self.scales[rows[0].row() - 1]


class FitDialog(QDialog):
    """Specvis's Fit window: the readings, the fitted curve, chi-squared, p, STD."""

    def __init__(self, parent, scale: store.LuminanceScale, out_png: pathlib.Path):
        super().__init__(parent)
        self.setWindowTitle(f"Fit - {scale.name}")
        q = store.fit_quality(scale.measurements)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cal = scale.calibration()
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=110)
        b = np.arange(101)
        ax.plot(b, cal.luminance_at(b), color="#0088FF", label="fit (degree 2)")
        ax.plot(MEASUREMENT_POINTS, scale.measurements, "o", color="black", label="measured")
        ax.set_xlabel("Brightness (%)")
        ax.set_ylabel("Luminance (cd/m2)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_png)
        plt.close(fig)
        v = QVBoxLayout(self)
        img = QLabel()
        img.setPixmap(QPixmap(str(out_png)))
        v.addWidget(img)
        form = QFormLayout()
        form.addRow("Chi-squared", _readonly(f"{q['chi_squared']:.4f}"))
        form.addRow("P-value", _readonly(f"{q['p_value']:.4f}"))
        form.addRow("STD", _readonly(f"{q['std']:.4f}"))
        v.addLayout(form)
        v.addWidget(_label("A bad fit (large chi-squared, small p) means a bad measurement: "
                           "measure again.", "note"))
        v.addWidget(_button("Close", self.accept))


# ------------------------------------------------------------------------------
# Results (Specvis: ViewProcedureResults / ViewPatientResultsMap / Compare)
# ------------------------------------------------------------------------------

def _summary_rows(info: store.SessionInfo) -> List[dict]:
    if not info.summary_path.exists():
        return []
    with info.summary_path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _session_meta(info: store.SessionInfo) -> dict:
    try:
        return json.loads((info.folder / "session.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


#: Which metrics the operator chose to show (18 Dec 2026), kept between sessions.
METRICS_CHOICE_FILE = store.DATA_DIR / "metrics_shown.json"


def _metrics_shown(kind: str) -> List[str]:
    try:
        got = json.loads(METRICS_CHOICE_FILE.read_text(encoding="utf-8")).get(kind)
        if isinstance(got, list):
            return [str(k) for k in got]
    except (OSError, ValueError, AttributeError):
        pass
    return list(run_metrics.DEFAULT_FLICKER if kind == "flicker" else run_metrics.DEFAULT_BLOCK1)


def _save_metrics_shown(kind: str, keys: List[str]) -> None:
    try:
        d = json.loads(METRICS_CHOICE_FILE.read_text(encoding="utf-8"))
        d = d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        d = {}
    d[kind] = list(keys)
    try:
        METRICS_CHOICE_FILE.parent.mkdir(parents=True, exist_ok=True)
        METRICS_CHOICE_FILE.write_text(json.dumps(d, indent=2), encoding="utf-8")
    except OSError:
        pass


class MetricsPanel(QFrame):
    """18 Dec 2026 (Aflah): FP, FN, fixation losses and the like next to the map, the
    ones the operator picks with "Choose metrics..." (all are in the run's metrics.csv)."""

    def __init__(self, folder: pathlib.Path):
        super().__init__()
        self.folder = pathlib.Path(folder)
        self.all = run_metrics.run_metrics(self.folder)
        try:
            meta = json.loads((self.folder / "session.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        self.kind = "flicker" if meta.get("kind") == "flicker" else "block1"
        self.setObjectName("display")
        self.setStyleSheet("#display { border:1px solid #B4B2A9; }")
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 6, 10, 6)
        head = QHBoxLayout()
        head.addWidget(QLabel("<b>Metrics</b>"))
        head.addStretch(1)
        b = _button("Choose metrics…", self.choose)
        b.setToolTip("Pick which metrics to show here. All of them are saved in the run's "
                     "metrics.csv.")
        head.addWidget(b)
        v.addLayout(head)
        self.body = QLabel("")
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(self.body)
        self.show_chosen()

    def show_chosen(self) -> None:
        if not self.all:
            self.body.setText("(no metrics: the run's files could not be read)")
            return
        keys = _metrics_shown(self.kind)
        chosen = [m for m in self.all if m["key"] in keys] or self.all[:5]
        self.body.setText(" &nbsp;|&nbsp; ".join(
            f"{m['label']}: <b>{m['value']}</b>" for m in chosen))
        self.body.setToolTip("\n".join(f"{m['label']}: {m['value']}"
                                        + (f"  ({m['note']})" if m["note"] else "")
                                        for m in self.all))

    def choose(self) -> None:
        d = QDialog(self)
        d.setWindowTitle("Choose metrics")
        lay = QVBoxLayout(d)
        keys = _metrics_shown(self.kind)
        boxes = []
        for m in self.all:
            cb = QCheckBox(f"{m['label']}: {m['value']}"
                           + (f"   ({m['note']})" if m["note"] else ""))
            cb.setChecked(m["key"] in keys)
            boxes.append((m["key"], cb))
            lay.addWidget(cb)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        lay.addWidget(bb)
        if d.exec():
            _save_metrics_shown(self.kind, [k for k, cb in boxes if cb.isChecked()])
            self.show_chosen()


class ResultsDialog(QDialog):
    """Map, checks, points and info for one session. Specvis's results window."""

    OTHER_EYE, REPEAT = 10, 11

    def __init__(self, parent, info: store.SessionInfo, offer_next: bool = False,
                 block2_folder: Optional[pathlib.Path] = None, block2_note: str = "",
                 block3_folder: Optional[pathlib.Path] = None):
        super().__init__(parent)
        self.info = info
        self.meta = _session_meta(info)
        self.rows = _summary_rows(info)
        self._tmp = pathlib.Path(tempfile.mkdtemp(prefix="refrem_map_"))
        self.setWindowTitle(f"Results - {info.participant_id} - {info.eye} eye - {info.started}")
        self.resize(1250, 880)
        v = QVBoxLayout(self)
        v.addWidget(self._checks_label())
        v.addWidget(MetricsPanel(info.folder))

        self.grid_png = self._tmp / "grid.png"
        if self.rows:
            specvis_map.draw_grid_map(self.rows, self.grid_png, meta=self.meta)
        elif info.map_path.exists():
            shutil.copy(info.map_path, self.grid_png)
        self.big_contour = FitImage()
        tabs = QTabWidget()
        tabs.addTab(self._map_tab(), "Maps")
        tabs.addTab(FitImage(self.grid_png, "(no grid map in this session)"), "Grid (large)")
        tabs.addTab(self.big_contour, "Contour (large)")
        tabs.addTab(self._points_tab(), "Points")
        info_text = QPlainTextEdit(json.dumps(self.meta, indent=2))
        info_text.setReadOnly(True)
        tabs.addTab(info_text, "Info")
        if block2_folder is not None:
            tabs.insertTab(1, block2_results_widget(pathlib.Path(block2_folder)),
                           "Block 2")
        if block3_folder is not None:
            tabs.insertTab(2 if block2_folder is not None else 1,
                           block2_results_widget(pathlib.Path(block3_folder)), "Block 3")
        v.addWidget(tabs, 1)
        if block2_note:
            note = _label(block2_note)
            note.setStyleSheet("color:#A32D2D; font-size:15px;")
            note.setWordWrap(True)
            v.addWidget(note)

        row = QHBoxLayout()
        if offer_next:
            other = "LEFT" if info.eye == "R" else "RIGHT"
            row.addWidget(_button(f"Test the {other} eye now", lambda: self.done(self.OTHER_EYE)))
            row.addWidget(_button("Repeat this eye", lambda: self.done(self.REPEAT)))
        row.addStretch(1)
        # Lab, 10 Dec: optional check of the "not seen" points: each shown steady at
        # maximum contrast on the test screen (tools/show_points.py), with a control.
        n_blind = sum(1 for r in self.rows if r.get("category") == "blind")
        b_points = _button(f"Check not-seen points ({n_blind})", self._show_points)
        b_points.setEnabled(n_blind > 0)
        b_points.setToolTip("Optional: shows each point marked 'not seen' STEADY at maximum "
                            "contrast on the test screen (first a control point), to confirm "
                            "by eye. RIGHT/LEFT next/previous, P patch on/off, M marker, "
                            "ESC closes. Nothing is saved.")
        row.addWidget(b_points)
        row.addWidget(_button("Open folder", lambda: QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(info.folder)))))
        row.addWidget(_button("Close", self.reject))
        v.addLayout(row)

    def _show_points(self) -> None:
        """Start the not-seen points viewer for this run in its own process (its own
        full-screen window, like the test itself)."""
        tool = pathlib.Path(__file__).resolve().parents[2] / "tools" / "show_points.py"
        QProcess.startDetached(sys.executable, [str(tool), str(self.info.folder)])

    def _checks_label(self) -> QLabel:
        info = self.info

        def rate(key):
            val = info.rates.get(key)
            return "no trials" if val is None or (isinstance(val, float) and math.isnan(val)) \
                else f"{100 * val:.0f}%"

        tick = {True: "ok", False: "FAILED"}
        c = info.checks
        state = "SESSION VALID" if info.valid else ("STOPPED EARLY" if info.aborted else
                                                     "SESSION NOT VALID - repeat this eye")
        lines = [f"<b style='color:{'#0F6E56' if info.valid else '#A32D2D'};font-size:18px'>"
                 f"{info.participant_id} &nbsp; {info.eye} eye &nbsp; - &nbsp; {state}</b>",
                 f"{info.trials} trials, {info.duration_min:.1f} min &nbsp;|&nbsp; "
                 + ("" if self.meta.get("settings", {}).get("strategy") == FULL_THRESHOLD
                    else f"pilot mode {'on' if info.pilot_mode else 'off'} &nbsp;|&nbsp; ")
                 + f"false presses {rate('false_alarms')} [{tick[c.get('false_alarms', False)]}]"
                 f" &nbsp; missed strong {rate('misses')} [{tick[c.get('misses', False)]}]"
                 f" &nbsp; fixation losses {rate('fixation')} [{tick[c.get('fixation', False)]}]"]
        lines += [FAILURE_REASONS[k] for k, ok in c.items() if not ok and k in FAILURE_REASONS]
        lab = QLabel("<br>".join(lines))
        lab.setWordWrap(True)
        return lab

    def _map_tab(self) -> QWidget:
        """The Specvis contour map and the coloured grid (seen / weak / blind, with the
        value in each box) side by side, map controls underneath."""
        w = QWidget()
        v = QVBoxLayout(w)
        maps = QHBoxLayout()
        self.map_image = FitImage()
        self.map_image.setStyleSheet("background:#FFFFFF; border:1px solid #B4B2A9;")
        maps.addWidget(self.map_image, 1)
        self.grid_image = FitImage(self.grid_png, "(no grid map in this session)")
        self.grid_image.setStyleSheet("background:#FFFFFF; border:1px solid #B4B2A9;")
        maps.addWidget(self.grid_image, 1)
        v.addLayout(maps, 1)

        controls = QHBoxLayout()
        self.iso = _spin(0.5, 10.0, 1.5, 0.5, 1, "dB")
        self.interp = _ispin(1, 12, 6)
        self.density = _ispin(2, 20, 7)
        self.scheme = QComboBox()
        self.scheme.addItems([specvis_map.COLOR, specvis_map.MONO])
        self.axes = QCheckBox("Show axes.")
        self.axes.setChecked(True)
        self.fix = QCheckBox("Show fixation point and blindspot positions.")
        self.fix.setChecked(True)
        self.values = QCheckBox("Show values.")
        self.values.setChecked(True)
        for label, widget in (("Isofactor", self.iso), ("Interpolation", self.interp),
                              ("Colorbar density", self.density), ("Map", self.scheme)):
            controls.addWidget(_label(label))
            controls.addWidget(widget)
        v.addLayout(controls)
        row2 = QHBoxLayout()
        for widget in (self.axes, self.fix, self.values):
            row2.addWidget(widget)
        row2.addStretch(1)
        for text, slot in (("Redraw map", self.redraw), ("Export data", self.export),
                           ("Save map image", self.save_image)):
            row2.addWidget(_button(text, slot))
        v.addLayout(row2)
        self.redraw()
        return w

    def _map_png(self) -> pathlib.Path:
        path = self._tmp / "contour.png"
        specvis_map.draw_contour_map(
            self.rows, path, meta=self.meta,
            isofactor_db=self.iso.value(), interpolation=self.interp.value(),
            colorbar_density=self.density.value(), scheme=self.scheme.currentText(),
            show_axes=self.axes.isChecked(), show_fixation=self.fix.isChecked(),
            show_values=self.values.isChecked())
        return path

    def redraw(self) -> None:
        png = self._map_png()
        self.map_image.set_image(png)
        self.big_contour.set_image(png)

    def export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export data",
                                              str(self.info.folder / "map_data.csv"), "CSV (*.csv)")
        if path:
            specvis_map.export_map_data(self.rows, pathlib.Path(path), self.interp.value())

    def save_image(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save map image",
                                              str(self.info.folder / "contour_map.png"), "PNG (*.png)")
        if path:
            shutil.copy(self._map_png(), path)

    def _points_tab(self) -> QWidget:
        cols = ["x_deg", "y_deg", "quadrant", "category", "threshold_contrast", "threshold_db",
                "trials", "termination", "starting_guess"]
        t = QTableWidget(len(self.rows), len(cols))
        t.setHorizontalHeaderLabels(cols)
        for i, r in enumerate(self.rows):
            for j, c in enumerate(cols):
                t.setItem(i, j, QTableWidgetItem(str(r.get(c, ""))))
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        return t


class CompareDialog(QDialog):
    """Specvis's compare maps and compare table, for two sessions."""

    def __init__(self, parent, a: store.SessionInfo, b: store.SessionInfo):
        super().__init__(parent)
        self.setWindowTitle("Compare results")
        self.resize(1500, 760)
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="refrem_cmp_"))
        #: 1 Dec: two runs with different patches must never be read side by side.
        self.mismatch = specvis_map.stimulus_mismatch(_session_meta(a), _session_meta(b))
        tabs = QTabWidget()
        maps = QWidget()
        h = QHBoxLayout(maps)
        ra, rb = _summary_rows(a), _summary_rows(b)
        for info, rows, name in ((a, ra, "a.png"), (b, rb, "b.png")):
            png = specvis_map.draw_contour_map(rows, tmp / name, meta=_session_meta(info))
            h.addWidget(FitImage(png), 1)
        tabs.addTab(maps, "Maps")
        da = {(r["x_deg"], r["y_deg"]): r for r in ra}
        db_ = {(r["x_deg"], r["y_deg"]): r for r in rb}
        keys = sorted(set(da) | set(db_), key=lambda k: (-float(k[1]), float(k[0])))
        t = QTableWidget(len(keys), 6)
        t.setHorizontalHeaderLabels(["x_deg", "y_deg", "A threshold dB", "B threshold dB",
                                     "B - A (dB)", "A / B category"])
        for i, k in enumerate(keys):
            ra_, rb_ = da.get(k, {}), db_.get(k, {})
            va, vb = ra_.get("threshold_db", ""), rb_.get("threshold_db", "")
            diff = ("not compared" if self.mismatch else
                    f"{float(vb) - float(va):+.2f}" if va and vb else "")
            for j, val in enumerate([k[0], k[1], va, vb, diff,
                                     f"{ra_.get('category', '-')} / {rb_.get('category', '-')}"]):
                t.setItem(i, j, QTableWidgetItem(str(val)))
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        tabs.addTab(t, "Table")
        v = QVBoxLayout(self)
        if self.mismatch:
            warn = _label(self.mismatch + ". The dB values are not comparable; no "
                          "differences are computed.")
            warn.setWordWrap(True)
            warn.setStyleSheet("color:#A32D2D; font-size:16px; font-weight:bold;")
            v.addWidget(warn)
        v.addWidget(tabs)
        v.addWidget(_button("Close", self.accept))


class PatientResultsDialog(QDialog):
    """Specvis's patient results: every session, with Info, Map, Delete and Compare."""

    def __init__(self, parent, participant_id: str, perimetry_dir: pathlib.Path):
        super().__init__(parent)
        self.setWindowTitle(f"Results - {participant_id}")
        self.resize(920, 520)
        self.participant_id, self.perimetry_dir = participant_id, perimetry_dir
        v = QVBoxLayout(self)
        self.table = QTableWidget()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.doubleClicked.connect(lambda _: self.show_map())
        v.addWidget(self.table)
        v.addWidget(_label("Select two sessions (Cmd/Ctrl-click) to compare them. Delete moves "
                           "a session to output/perimetry/_deleted/ (recoverable).", "note"))
        bar = QFrame()
        bar.setObjectName("bar")
        bar.setFixedHeight(85)
        row = QHBoxLayout(bar)
        row.setContentsMargins(25, 0, 25, 0)
        row.setSpacing(10)
        row.addWidget(_fixed(_button("Delete", self.delete, "red"), 100, 50))
        row.addStretch(1)
        row.addWidget(_fixed(_button("Cancel", self.reject, "orange"), 100, 50))
        row.addWidget(_fixed(_button("Compare", self.compare, "nav"), 120, 50))
        row.addWidget(_fixed(_button("Info", self.show_info, "nav"), 100, 50))
        row.addWidget(_fixed(_button("Map", self.show_map, "nav"), 100, 50))
        v.addWidget(bar)
        self.reload()

    def reload(self) -> None:
        self.sessions = store.list_sessions(self.perimetry_dir, self.participant_id)
        cols = ["Date", "Eye", "Result", "Trials", "Minutes", "Pilot mode", "Grid"]
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(self.sessions))
        for i, s in enumerate(self.sessions):
            state = "VALID" if s.valid else ("stopped" if s.aborted else "NOT valid")
            for j, val in enumerate([s.started, s.eye, state, str(s.trials),
                                     f"{s.duration_min:.1f}", "on" if s.pilot_mode else "off",
                                     s.extent]):
                self.table.setItem(i, j, QTableWidgetItem(val))
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)

    def selected(self) -> List[store.SessionInfo]:
        return [self.sessions[r.row()] for r in self.table.selectionModel().selectedRows()]

    def show_map(self) -> None:
        sel = self.selected()
        if sel:
            ResultsDialog(self, sel[0]).exec()

    def show_info(self) -> None:
        sel = self.selected()
        if sel:
            d = ResultsDialog(self, sel[0])
            d.findChild(QTabWidget).setCurrentIndex(3)
            d.exec()

    def compare(self) -> None:
        sel = self.selected()
        if len(sel) != 2:
            QMessageBox.information(self, "Compare results", "Select exactly two sessions.")
            return
        CompareDialog(self, sel[0], sel[1]).exec()

    def delete(self) -> None:
        sel = self.selected()
        if not sel:
            return
        names = "\n".join(s.folder.name for s in sel)
        if QMessageBox.question(self, "Delete", f"Move these sessions to _deleted?\n\n{names}") \
                != QMessageBox.StandardButton.Yes:
            return
        trash = self.perimetry_dir / "_deleted"
        trash.mkdir(exist_ok=True)
        for s in sel:
            shutil.move(str(s.folder), str(trash / s.folder.name))
        self.reload()


# ------------------------------------------------------------------------------
# Step 4 sub-dialogs (Specvis: fixation monitor settings, procedure settings)
# ------------------------------------------------------------------------------

#: Step 4's "Fix. monitor technique" choices, and the setting each one means.
FIX_CHOICES = {"Blindspot": FIX_BLIND_SPOT, "Eye tracker": FIX_TRACKER,
               "Mouse (test)": FIX_MOUSE, "None": FIX_NONE}


class FixMonitorDialog(QDialog):
    def __init__(self, parent, s: PerimetrySettings):
        super().__init__(parent)
        self.setWindowTitle("Fixation monitor settings - blind spot")
        form = QFormLayout(self)
        self.temporal = _spin(10.0, 20.0, s.blind_spot_temporal_deg, 0.5, 1, "deg")
        self.below = _spin(-5.0, 5.0, s.blind_spot_below_deg, 0.5, 1, "deg")
        self.contrast = _spin(0.1, 1.0, s.blind_spot_contrast, 0.05, 2)
        self.share = _spin(1.0, 20.0, 100 * s.p_blind_spot, 1.0, 0, "% of trials")
        self.search = QCheckBox("Find each person's blind spot at the start")
        self.search.setChecked(s.blind_spot_search)
        self.search.setToolTip("As the Humphrey does: before the test, the patch is flashed "
                               "at the average position and then at nearby ones until one is "
                               "missed twice; the checks then use that position. Off = the "
                               "average position for everyone.")
        self.map = QCheckBox("Map each person's blind spot (saved; later sessions only re-check it)")
        self.map.setChecked(s.blind_spot_map)
        self.map.setToolTip("After the search, the patch steps out from the blind spot in 8 "
                            "directions until it is seen; an oval through the edges gives "
                            "its centre and size. Grid points inside it are left out (not the "
                            "average box) and the checks use its centre. Works with the eye "
                            "tracker too. About 3-5 min the first time, ~30 s later.")
        self.limit = _spin(0.0, 100.0, 100 * s.max_fixation_loss_rate, 5.0, 0, "%")
        self.tolerance = _spin(1.0, 5.0, s.fixation_tolerance_deg, 0.5, 1, "deg")
        self.hold = _spin(0.0, 1000.0, s.fixation_hold_ms, 50.0, 0, "ms")
        self.feedback = QCheckBox("Tell the person when the eye moves (red + and "
                                  "'Keep looking at the +')")
        self.feedback.setChecked(s.fixation_feedback)
        self.cal = QCheckBox("Calibrate the eye tracker at the start (Tobii 5-point)")
        self.cal.setChecked(s.tracker_calibrate)
        self.val = QCheckBox("Then measure its accuracy with the tested eye (5 dots)")
        self.val.setChecked(s.tracker_validate)
        self.max_centre = _spin(0.2, 3.0, s.tracker_max_centre_error_deg, 0.1, 1, "deg")
        self.max_mean = _spin(0.2, 3.0, s.tracker_max_mean_error_deg, 0.1, 1, "deg")
        form.addRow(_label("Blind spot (Heijl-Krakau)", "note"))
        form.addRow(self.search)
        form.addRow(self.map)
        form.addRow("Blindspot distance from fix. point X (temporal)", self.temporal)
        form.addRow("Blindspot distance from fix. point Y (below)", self.below)
        form.addRow("Catch stimulus contrast", self.contrast)
        form.addRow("Monitor fixation on", self.share)
        form.addRow(_label("Heijl-Krakau: a strong patch at the blind spot. A press means the "
                           "eye moved. Only meaningful with the other eye covered, and NOT "
                           "when the blind spot falls in a blind half of the field.", "note"))
        form.addRow(_label("Eye tracker / mouse", "note"))
        form.addRow("Eye must stay within", self.tolerance)
        form.addRow("Eye on the + before each patch", self.hold)
        form.addRow(self.feedback)
        form.addRow(self.cal)
        form.addRow(self.val)
        form.addRow("Accuracy needed at the centre (our suggestion)", self.max_centre)
        form.addRow("Accuracy needed on average (our suggestion)", self.max_mean)
        form.addRow(_label("A patch is shown only once the eye is on the +. A trial in which "
                           "the eye left the + is thrown away and tested again later.", "note"))
        form.addRow("Fixation losses allowed, at most", self.limit)
        b = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        b.accepted.connect(self.accept)
        b.rejected.connect(self.reject)
        form.addRow(b)

    def values(self) -> dict:
        return dict(blind_spot_search=self.search.isChecked(),
                    blind_spot_map=self.map.isChecked(),
                    blind_spot_temporal_deg=self.temporal.value(),
                    blind_spot_below_deg=self.below.value(),
                    blind_spot_contrast=self.contrast.value(),
                    p_blind_spot=self.share.value() / 100.0,
                    max_fixation_loss_rate=self.limit.value() / 100.0,
                    fixation_tolerance_deg=self.tolerance.value(),
                    fixation_hold_ms=self.hold.value(),
                    fixation_feedback=self.feedback.isChecked(),
                    tracker_calibrate=self.cal.isChecked(),
                    tracker_validate=self.val.isChecked(),
                    tracker_max_centre_error_deg=self.max_centre.value(),
                    tracker_max_mean_error_deg=self.max_mean.value())


def _range_line(s: PerimetrySettings, cal) -> str:
    """The measurable dB range at this background, and where the staircase seeds start."""
    r = contrast_range_db(s, cal)
    start = (f"{to_db(s.ft_start_contrast):.1f} dB (given)" if s.ft_start_contrast
             else f"{r['middle_db']:.1f} dB (middle of the range)")
    return (f"dB range           {r['strongest_db'] + 0.0:.1f} (strongest) to "
            f"{r['faintest_db']:.1f} (faintest{', dithered' if s.dithering else ''}); "
            f"one grey step {r['grey_step_db']:.1f} dB; staircase seeds start {start}"
            + ("" if r["calibrated"] else "  [ASSUMED screen: measure with the photometer]"))


class ProcedureDialog(QDialog):
    def __init__(self, parent, s: PerimetrySettings, table_text: str, build: Callable):
        super().__init__(parent)
        self.setWindowTitle(f"Procedure settings - {PROCEDURE}")
        form = QFormLayout(self)
        self.pilot = QCheckBox("Pilot mode (the 15-20 table people: no starting guesses, "
                               "builds the normal table)")
        self.pilot.setChecked(s.pilot_mode)
        self.sd = _spin(0.05, 0.5, s.zest.sd_stop, 0.01, 2, "log10")
        self.mn = _ispin(1, 20, s.zest.min_trials)
        self.mx = _ispin(2, 60, s.zest.max_trials)
        self.blank = _spin(0.0, 20.0, 100 * s.p_blank, 1.0, 0, "%")
        self.high = _spin(0.0, 20.0, 100 * s.p_high, 1.0, 0, "%")
        self.fa = _spin(0.0, 100.0, 100 * s.max_false_alarm_rate, 1.0, 0, "%")
        self.miss = _spin(0.0, 100.0, 100 * s.max_miss_rate, 1.0, 0, "%")
        self.brk = _ispin(0, 500, s.break_every_trials, "trials")
        self.practice = _ispin(0, 10, s.practice_trials)
        form.addRow(self.pilot)
        form.addRow("Stop when the estimate's SD is below", self.sd)
        form.addRow("Trials per location, at least", self.mn)
        form.addRow("Trials per location, at most", self.mx)
        form.addRow("Blank catch trials (false presses)", self.blank)
        form.addRow("Strong catch trials (misses)", self.high)
        form.addRow("False presses allowed, at most", self.fa)
        form.addRow("Missed strong patches allowed, at most", self.miss)
        form.addRow("Break every", self.brk)
        form.addRow("Practice trials", self.practice)
        # Full Threshold (4-2). Contrast dB = 10 log10(1/C) (core.contrast_db).
        self.ft_start = _spin(0.0, 1.0, s.ft_start_contrast, 0.01, 3)
        self.ft_coarse = _spin(1.0, 20.0, s.ft_coarse_step_db, 1.0, 1, "dB")
        self.ft_fine = _spin(0.5, 10.0, s.ft_fine_step_db, 0.5, 1, "dB")
        self.ft_retest = _spin(0.0, 30.0, s.ft_retest_db, 1.0, 1, "dB")
        self.ft_blind = QCheckBox("Start at the maximum next to blind neighbours "
                                  "(our suggestion, NOT the published method)")
        self.ft_blind.setChecked(s.ft_blind_neighbour_start)
        form.addRow(_label("Full Threshold (4-2), in contrast dB = 10 log10(1/C): "
                           "4 dB = contrast x2.512, 2 dB = x1.585"))
        form.addRow("Seed points start at contrast (0 = middle of the dB range)",
                    self.ft_start)
        form.addRow("First step", self.ft_coarse)
        form.addRow("Step after the first reversal", self.ft_fine)
        form.addRow("Second staircase if further from the start than", self.ft_retest)
        form.addRow(self.ft_blind)
        form.addRow("Normal table", _label(table_text))
        form.addRow(_button("Build normal table from valid pilot sessions", build))
        b = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        b.accepted.connect(self.accept)
        b.rejected.connect(self.reject)
        form.addRow(b)

    def values(self) -> dict:
        return dict(pilot_mode=self.pilot.isChecked(), p_blank=self.blank.value() / 100.0,
                    p_high=self.high.value() / 100.0,
                    max_false_alarm_rate=self.fa.value() / 100.0,
                    max_miss_rate=self.miss.value() / 100.0,
                    break_every_trials=self.brk.value(), practice_trials=self.practice.value(),
                    ft_start_contrast=self.ft_start.value(),
                    ft_coarse_step_db=self.ft_coarse.value(),
                    ft_fine_step_db=self.ft_fine.value(),
                    ft_retest_db=self.ft_retest.value(),
                    ft_blind_neighbour_start=self.ft_blind.isChecked(),
                    zest=dict(sd_stop=self.sd.value(), min_trials=self.mn.value(),
                              max_trials=max(self.mn.value(), self.mx.value())))


#: In the order Aflah gave (6 Dec): Block 1 only, Blocks 1 + 2, all three; then single
#: flicker blocks (to redo or continue one).
TESTS = {"Block 1": "block1", "Blocks 1 + 2": "both",
         "Blocks 1 + 2 + 3": "all", "Block 2 only": "block2",
         "Block 3 only": "block3"}
#: Tests that run on an earlier Block 1 run (no perimetry now).
ONLY_TESTS = ("block2", "block3", "freqcheck")
#: 18 Dec 2026 (lab): the same tests without the eye tracker, to try things out. The +
#: is shown; no gaze check, calibration, red + or eye pauses. Not for the study.
NO_TRACKER_TESTS = {"Block 2 only, no eye tracker": "block2",
                    "Blocks 1 + 2, no eye tracker": "both"}
#: The other way round: always with the eye tracker, whatever Step 4 says. Freqcheck's
#: blind-spot answers mean nothing unless the eye is known to be on the +.
TRACKER_TESTS = {"Freqcheck, with eye tracker": "freqcheck"}


def test_label(test: str, no_tracker: bool = False) -> str:
    """The Test drop-down's text for a test (and the no-eye-tracker choice)."""
    if no_tracker:
        for k, v in NO_TRACKER_TESTS.items():
            if v == test:
                return k
    return next(k for k, v in {**TESTS, **TRACKER_TESTS}.items() if v == test)


class Block2Dialog(QDialog):
    """Block 2's own choices (block2.APP_FIELDS). Everything else -- participant, eye,
    screen, distance, background, scale, flat-field, fixation check -- comes from the app."""

    def __init__(self, parent, values: dict, refresh_hz: float, refresh_source: str,
                 n_places: int, places_source: str, block1_sf: Optional[float] = None):
        super().__init__(parent)
        self.setWindowTitle("Block 2 settings - the stripes test")
        self.refresh_hz, self.refresh_source = refresh_hz, refresh_source
        self.n_places, self.places_source, self.block1_sf = n_places, places_source, block1_sf
        v = dict(b2.app_settings(values))
        form = QFormLayout(self)
        self.mode = QComboBox()
        self.mode.addItems(["Press only if seen", "Forced choice (guess every trial)"])
        self.mode.setCurrentIndex(1 if v["forced_choice"] else 0)
        self.rating = QCheckBox("Awareness rating 1-3 after each trial")
        self.rating.setChecked(bool(v["awareness_rating"]))
        phases = list(v["phases"]) + [[]] * max(0, 2 - len(v["phases"]))
        self.phase1 = QLineEdit(b2.rates_text(phases[0]))
        self.phase2 = QLineEdit(b2.rates_text(phases[1]))
        for e in (self.phase1, self.phase2):
            e.setPlaceholderText("e.g. static   or   20, 38   (empty = no part 2)")
        self.sf = _spin(0.5, 20.0, v["spatial_frequency_cpd"], 0.5, 1, " c/°")
        self.size = _spin(0.5, 10.0, v["diameter_degrees"], 0.5, 1, " °")
        self.train = _spin(0.5, 10.0, v["train_ms"] / 1000.0, 0.5, 1, " s")
        self.answer = _spin(0.0, 5.0, v["response_ms"] / 1000.0, 0.1, 1, " s")
        self.repeats = _ispin(1, 20, int(v["repeats"]))
        self.catch = _spin(0.0, 50.0, 100.0 * v["catch_fraction"], 1.0, 0, " %")
        self.brk = _ispin(0, 500, int(v["break_every"]), " trials")
        self.blind = QCheckBox("Include the blind-spot patch")
        self.blind.setChecked(bool(v["blind_spot"]))
        self.again = QCheckBox("Repeat trials with an eye movement (at the end)")
        self.again.setChecked(bool(v["repeat_broken"]))
        form.addRow("Answer mode", self.mode)
        form.addRow(self.rating)
        form.addRow("Flicker rates, part 1 (Hz)", self.phase1)
        form.addRow("Flicker rates, part 2 (Hz)", self.phase2)
        form.addRow("Stripe frequency", self.sf)
        form.addRow("Patch size", self.size)
        form.addRow("Patch time", self.train)
        form.addRow("Answer time after the patch", self.answer)
        form.addRow("Repeats per direction, spot and rate", self.repeats)
        form.addRow("Catch trials (nothing shown)", self.catch)
        form.addRow("Break every", self.brk)
        form.addRow(self.blind)
        form.addRow(self.again)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setMinimumWidth(520)
        self.info.setMinimumHeight(110)
        self.info.setAlignment(Qt.AlignmentFlag.AlignTop)
        form.addRow(self.info)
        b = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                             QDialogButtonBox.StandardButton.Cancel)
        b.accepted.connect(self._accept)
        b.rejected.connect(self.reject)
        self.ok_button = b.button(QDialogButtonBox.StandardButton.Ok)
        form.addRow(b)
        for w in (self.phase1, self.phase2):
            w.textChanged.connect(self._update)
        for w in (self.sf, self.size, self.train, self.answer, self.catch):
            w.valueChanged.connect(self._update)
        for w in (self.repeats, self.brk):
            w.valueChanged.connect(self._update)
        self.mode.currentIndexChanged.connect(self._update)
        for w in (self.rating, self.blind):
            w.toggled.connect(self._update)
        self._update()

    def values(self) -> dict:
        """Raises ValueError when a rate cannot be read."""
        phases = [list(b2.parse_rates(t.text())) for t in (self.phase1, self.phase2)]
        if not phases[1] and not self.phase2.text().strip():
            phases = phases[:1]
        return dict(forced_choice=self.mode.currentIndex() == 1,
                    awareness_rating=self.rating.isChecked(), phases=phases,
                    spatial_frequency_cpd=self.sf.value(), diameter_degrees=self.size.value(),
                    train_ms=round(self.train.value() * 1000.0),
                    response_ms=round(self.answer.value() * 1000.0),
                    repeats=self.repeats.value(), catch_fraction=self.catch.value() / 100.0,
                    break_every=self.brk.value(), blind_spot=self.blind.isChecked(),
                    repeat_broken=self.again.isChecked())

    def problem(self) -> Optional[str]:
        try:
            b2.block2_settings(self.values()).validate(self.refresh_hz or None)
        except ValueError:
            return "A rate is not a number: write e.g.  static   or   20, 38"
        except SessionError as e:
            return str(e)
        return None

    def _update(self, *_) -> None:
        problem = self.problem()
        self.ok_button.setEnabled(problem is None)
        if problem:
            self.info.setText(f"<b style='color:#A32D2D'>{problem}</b>")
            return
        v = self.values()
        settings = b2.block2_settings(v)
        lines = []
        if self.refresh_hz:
            shown = "; ".join(
                f"{b2.rate_label(r['requested_hz'])} -> "
                + ("static" if r["requested_hz"] == b2.STATIC
                   else f"{r['shown_hz']:g} Hz ({r['frames_per_reversal']} frames)")
                for r in b2.rate_table(settings.rates, self.refresh_hz))
            lines.append(f"On this screen ({self.refresh_hz:.2f} Hz, {self.refresh_source}): "
                         f"{shown}")
        est = b2.estimate(settings, max(0, self.n_places))
        lines.append(f"About {est['trials']} trials ({est['catches']} catch) on "
                     f"{self.n_places} places ({self.places_source}): about "
                     f"{est['minutes']:.0f} min, without the setup.")
        if self.block1_sf is not None and abs(self.block1_sf - v["spatial_frequency_cpd"]) > 1e-9:
            lines.append(f"<b style='color:#A32D2D'>Stripe frequency differs from Block 1's "
                         f"({self.block1_sf:g} c/°): Block 1's thresholds were measured "
                         "with that.</b>")
        self.info.setText("<br>".join(lines))

    def _accept(self) -> None:
        if self.problem() is None:
            self.accept()


BLOCK2_KINDS = {"Flicker perimetry (new, Aflah 5 Dec)": "flicker",
                "Stripes test (old)": "classic"}


def block2_kind_of(saved: Optional[dict]) -> str:
    """A saved Block 2 entry's kind: "flicker" or "classic". Old files that hold the
    stripes test's own settings (and no kind) stay the stripes test."""
    saved = saved or {}
    kind = saved.get("kind")
    if kind in BLOCK2_KINDS.values():
        return kind
    return "classic" if any(k in saved for k in b2.APP_FIELDS) else "flicker"


class FlickerDialog(QDialog):
    """The flicker blocks' own choices (flicker.APP_FIELDS): a forced-choice ZEST (or the
    4-2 answer-or-skip) at every Block 1 spot for each frequency. Participant, eye, screen
    etc. come from the app."""

    def __init__(self, parent, values: dict, refresh_hz: float, refresh_source: str,
                 n_places: int, places_source: str, block1_sf: Optional[float] = None):
        super().__init__(parent)
        self.setWindowTitle("Block 2 settings - flicker perimetry")
        self.refresh_hz, self.refresh_source = refresh_hz, refresh_source
        self.n_places, self.places_source, self.block1_sf = n_places, places_source, block1_sf
        v = dict(fl.app_settings(values))
        form = QFormLayout(self)
        self.method = QComboBox()
        self.method.addItems(list(fl.METHODS))
        self.method.setCurrentText(v["method"])
        self.freqs = QLineEdit(", ".join(f"{f:g}" for f in v["frequencies"]))
        self.freqs.setPlaceholderText("e.g. 30, 40")
        self.freqs3 = QLineEdit(", ".join(f"{f:g}" for f in v["block3_frequencies"]))
        self.freqs3.setPlaceholderText("e.g. 6, 10, 20")
        self.flicker = QComboBox()
        self.flicker.addItems(list(fl.FLICKERS))
        self.flicker.setCurrentText(v["flicker"])
        self.sf = _spin(0.5, 20.0, v["spatial_frequency_cpd"], 0.5, 1, " c/°")
        self.size = _spin(0.5, 10.0, v["diameter_degrees"], 0.5, 1, " °")
        self.train = _spin(0.5, 10.0, v["train_ms"] / 1000.0, 0.5, 1, " s")
        self.gap_min = _spin(0.0, 5.0, v["iti_min_ms"] / 1000.0, 0.05, 2, " s")
        self.gap_max = _spin(0.0, 5.0, v["iti_max_ms"] / 1000.0, 0.05, 2, " s")
        self.answers = _ispin(4, 40, int(v["zest_max_trials"]), " answers")
        self.practice = _ispin(0, 40, int(v["practice_trials"]), " trials")
        self.answer = _spin(0.0, 5.0, v["response_ms"] / 1000.0, 0.1, 1, " s")
        self.catch = _spin(0.0, 50.0, 100.0 * v["catch_fraction"], 1.0, 0, " %")
        self.brk = _ispin(0, 2000, int(v["break_every"]), " trials")
        self.blind = QCheckBox("Test the natural blind spot too (Block 1's left-out spots)")
        self.blind.setChecked(bool(v["blind_spot"]))
        self.start_b1 = QCheckBox("Start each staircase at the spot's Block 1 threshold")
        self.start_b1.setChecked(bool(v["start_from_block1"]))
        self.again = QCheckBox("Repeat trials with an eye movement")
        self.again.setChecked(bool(v["repeat_broken"]))
        self.quick = QCheckBox("2-down-1-up QUICK (2 reversals; Aflah 17 Dec). Off = the "
                               "7 Dec rule (8 reversals)")
        self.quick.setChecked(bool(v["quick"]))
        self.task = _label("", "small")
        form.addRow(self.task)
        form.addRow("Method", self.method)
        form.addRow("Block 2 frequencies (Hz)", self.freqs)
        form.addRow("Block 3 frequencies (Hz)", self.freqs3)
        form.addRow("Flicker", self.flicker)
        form.addRow("Stripe frequency", self.sf)
        form.addRow("Patch size", self.size)
        form.addRow("Patch time", self.train)
        form.addRow("Gap before each patch, from", self.gap_min)
        form.addRow("... to", self.gap_max)
        form.addRow("ZEST: answers per spot (most)", self.answers)
        form.addRow("Practice (strong patches near the +)", self.practice)
        form.addRow("Answer time after the patch (4-2)", self.answer)
        form.addRow("Catch trials (nothing shown; 4-2)", self.catch)
        form.addRow("Break every", self.brk)
        form.addRow(self.blind)
        form.addRow(self.start_b1)
        form.addRow(self.again)
        form.addRow(self.quick)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setMinimumWidth(520)
        self.info.setMinimumHeight(110)
        self.info.setAlignment(Qt.AlignmentFlag.AlignTop)
        form.addRow(self.info)
        b = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                             QDialogButtonBox.StandardButton.Cancel)
        b.accepted.connect(self._accept)
        b.rejected.connect(self.reject)
        self.ok_button = b.button(QDialogButtonBox.StandardButton.Ok)
        form.addRow(b)
        self.blind.toggled.connect(self._update)
        self.quick.toggled.connect(self._update)
        self.freqs.textChanged.connect(self._update)
        self.freqs3.textChanged.connect(self._update)
        self.flicker.currentIndexChanged.connect(self._update)
        self.method.currentIndexChanged.connect(self._update)
        for w in (self.sf, self.size, self.train, self.answer, self.catch, self.brk,
                  self.gap_min, self.gap_max, self.answers, self.practice):
            w.valueChanged.connect(self._update)
        self._update()

    def values(self) -> dict:
        """Raises ValueError when a frequency cannot be read."""
        def read(e):
            return [float(f) for f in e.text().replace(";", ",").split(",") if f.strip()]
        return dict(method=self.method.currentText(),
                    frequencies=read(self.freqs), block3_frequencies=read(self.freqs3),
                    flicker=self.flicker.currentText(),
                    spatial_frequency_cpd=self.sf.value(), diameter_degrees=self.size.value(),
                    train_ms=round(self.train.value() * 1000.0),
                    iti_min_ms=round(self.gap_min.value() * 1000.0),
                    iti_max_ms=round(self.gap_max.value() * 1000.0),
                    zest_max_trials=self.answers.value(),
                    practice_trials=self.practice.value(),
                    response_ms=round(self.answer.value() * 1000.0),
                    catch_fraction=self.catch.value() / 100.0, break_every=self.brk.value(),
                    start_from_block1=self.start_b1.isChecked(),
                    blind_spot=self.blind.isChecked(),
                    repeat_broken=self.again.isChecked(), quick=self.quick.isChecked())

    def problem(self) -> Optional[str]:
        try:
            for block in (2, 3):
                try:
                    fl.flicker_settings(self.values(), block=block).validate(
                        self.refresh_hz or None)
                except SessionError as e:
                    return f"Block {block}: {e}"
        except ValueError:
            return "A frequency is not a number: write e.g.  30, 40"
        return None

    def _update(self, *_) -> None:
        method = self.method.currentText()
        zest = method in fl.FORCED_CHOICE           # forced choice: no answer window
        self.answer.setEnabled(not zest)
        self.catch.setEnabled(not zest)
        self.answers.setEnabled(method == fl.ZEST_FC)
        self.quick.setEnabled(method == fl.UPDOWN_FC)
        forced = ("Forced choice: after every patch LEFT arrow = horizontal stripes, UP = "
                  "vertical, guessing if nothing was seen; no time limit; no catch trials. ")
        self.task.setText(
            forced + "2-down-1-up (Aflah, 16 Dec): 2 right in a row -> 4 dB fainter, 1 wrong "
            "-> 4 dB stronger, 2 dB after the first reversal (as Block 1's 4-2; "
            "dB = 10 log10(1/C)); from the spot's Block 1 threshold; "
            + ("QUICK: 2 reversals, threshold = mean of the two; within 2 dB of "
               "the strongest = not seen." if self.quick.isChecked() else
               "8 reversals, threshold = mean of the last 6.")
            if method == fl.UPDOWN_FC else
            forced + "ZEST allows for the 50 % guessing." if zest else
            "LEFT arrow = horizontal stripes, UP = vertical, nothing if not seen. A right "
            "answer counts as seen (4-2 staircase).")
        problem = self.problem()
        self.ok_button.setEnabled(problem is None)
        if problem:
            self.info.setText(f"<b style='color:#A32D2D'>{problem}</b>")
            return
        v = self.values()
        lines = []
        if self.refresh_hz:
            lines.append(f"On this screen ({self.refresh_hz:.2f} Hz, {self.refresh_source}):")
        for block in (2, 3):
            settings = fl.flicker_settings(v, block=block)
            if self.refresh_hz:
                rows = fl.rate_table(settings, self.refresh_hz)
                shown = "; ".join(f"{r['requested_hz']:g} -> {r['shown_hz']:g} Hz "
                                  f"({r['frames_per_state']} frames)" for r in rows)
                lines.append(f"Block {block}: {shown}")
                off = [r for r in rows if not r["exact"]]
                if off:
                    lines.append("<b style='color:#A32D2D'>Not exact on this screen: "
                                 + ", ".join(f"{r['requested_hz']:g} Hz is shown as "
                                             f"{r['shown_hz']:g}" for r in off) + "</b>")
            est = fl.estimate(settings, max(0, self.n_places))
            lines.append(f"Block {block}: about {est['trials']} trials"
                         + (f" ({est['catches']} catch)" if est["catches"] else "") +
                         f" on {self.n_places} places x {len(settings.frequencies)} "
                         f"frequencies: about {est['minutes']:.0f} min.")
        lines.append(f"Places: {self.places_source}. Without the setup; our estimate: "
                     + ({fl.UPDOWN_FC: "~32 answers per spot and frequency (~10 where not "
                                       "seen), answer ~0.75 s after the patch.",
                         fl.ZEST_FC: "~12 answers per spot and frequency (fewer where not "
                                     "seen), answer ~0.75 s after the patch."}.get(
                        method, "~7 patches per staircase.")))
        if self.block1_sf is not None and abs(self.block1_sf - v["spatial_frequency_cpd"]) > 1e-9:
            lines.append(f"<b style='color:#A32D2D'>Stripe frequency differs from Block 1's "
                         f"({self.block1_sf:g} c/°): Block 1's thresholds were measured "
                         "with that.</b>")
        self.info.setText("<br>".join(lines))

    def _accept(self) -> None:
        if self.problem() is None:
            self.accept()


class FlickerResultsWidget(QWidget):
    """The flicker Block 2: per frequency, spots with a threshold and mean dB, and the
    maps (one per frequency)."""

    def __init__(self, folder: pathlib.Path):
        super().__init__()
        v = QVBoxLayout(self)
        try:
            with open(folder / "overall.csv", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError) as e:
            v.addWidget(_label(f"Block 2 results could not be read: {e}"))
            return
        allr = next((r for r in rows if r.get("condition") == "all"), {})
        head = (f"<b style='font-size:17px'>Block 2 (flicker perimetry)"
                + ("" if meta.get("session_valid", True) else " - STOPPED EARLY") + "</b>"
                f" &nbsp; wrong {allr.get('wrong', '?')} of {allr.get('answered', '?')} "
                f"answers, catch trials {allr.get('catch_trials', '?')}, false presses "
                f"{allr.get('false_presses', '?')}")
        v.addWidget(QLabel(head))
        v.addWidget(MetricsPanel(folder))
        cols = ["condition", "shown_hz", "spots", "with_threshold", "not_seen_at_max",
                "better_than_range", "not_finished", "blind_spot_seen", "mean_db"]
        names = ["Frequency", "Shown (Hz)", "Spots", "Threshold found", "Not seen at max",
                 "Seen at min", "Not finished", "Blind spot seen", "Mean dB"]
        body = [r for r in rows if r.get("condition") != "all"]
        t = QTableWidget(len(body), len(cols))
        t.setHorizontalHeaderLabels(names)
        for i, r in enumerate(body):
            for j, c in enumerate(cols):
                t.setItem(i, j, QTableWidgetItem(str(r.get(c, ""))))
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table = t
        h = QHBoxLayout()
        h.addWidget(t, 1)
        h.addWidget(FitImage(folder / "maps_all.png", "(no maps: see the log)"), 2)
        v.addLayout(h, 1)
        method = (meta.get("settings") or {}).get("method", fl.STAIRCASE_42)
        v.addWidget(_label({fl.UPDOWN_FC: "A spot's dB per frequency comes from its own "
                                          "forced-choice 2-down-1-up staircase (mean of the "
                                          "last reversals, ~71 % right; 50 % = guessing).",
                            fl.ZEST_FC: "A spot's dB per frequency comes from its own "
                                        "forced-choice ZEST (contrast answered right ~80 % of "
                                        "the time; 50 % = guessing)."}.get(
                               method, "A spot's dB per frequency comes from its own 4-2 "
                               "staircase; a right direction answer counted as seen.")
                           + " Blind spot seen = natural blind-spot spots with a threshold "
                           "(left out of the mean dB).", "small"))
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(_button("Open Block 2 folder", lambda: QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(folder)))))
        v.addLayout(row)


def block2_results_widget(folder: pathlib.Path) -> QWidget:
    """The right results view for a Block 2 folder (flicker or the old stripes test)."""
    try:
        kind = json.loads((pathlib.Path(folder) / "session.json").read_text(encoding="utf-8")).get("kind")
    except (OSError, ValueError, AttributeError):
        kind = None
    if kind == "flicker":
        return FlickerResultsWidget(pathlib.Path(folder))
    if kind == "freqcheck":
        return FreqcheckResultsWidget(pathlib.Path(folder))
    return Block2ResultsWidget(pathlib.Path(folder))


class FreqcheckDialog(QDialog):
    """Freqcheck's own choices (freqcheck.APP_FIELDS)."""

    def __init__(self, parent, values: dict):
        super().__init__(parent)
        self.setWindowTitle("Freqcheck settings")
        v = fc.app_settings(values)
        form = QFormLayout(self)
        self.trials = _ispin(1, 100, v["trials_per_spot"])
        self.control = QCheckBox("Also test the same place on the seeing side (control)")
        self.control.setChecked(bool(v["control_side"]))
        self.half = QCheckBox("Also show static at half contrast")
        self.half.setChecked(bool(v["static_half"]))
        self.db = _spin(0.0, 20.0, v["above_threshold_db"], 1.0, 1, "dB")
        self.map = QCheckBox("Find the blind spot with the moving spot first")
        self.map.setChecked(bool(v["map_blind_spot"]))
        self.breaks = _ispin(0, 1000, v["break_every"])
        self.practice = _ispin(0, 50, v["practice_trials"])
        form.addRow("Trials per foveal spot (blind spot, control: x4)", self.trials)
        form.addRow("Contrast near the + above the Block 1 threshold", self.db)
        form.addRow(self.control)
        form.addRow(self.half)
        form.addRow(self.map)
        form.addRow("Break every (trials, 0 = none)", self.breaks)
        form.addRow("Practice trials (0 = none)", self.practice)
        self.info = _label("")
        form.addRow(self.info)
        for w in (self.trials, self.breaks):
            w.valueChanged.connect(self._update)
        for w in (self.control, self.half, self.map):
            w.toggled.connect(self._update)
        form.addRow(_button("OK", self.accept))
        self._update()

    def values(self) -> dict:
        return dict(trials_per_spot=self.trials.value(), control_side=self.control.isChecked(),
                    static_half=self.half.isChecked(), above_threshold_db=self.db.value(),
                    map_blind_spot=self.map.isChecked(), break_every=self.breaks.value(),
                    practice_trials=self.practice.value())

    def _update(self, *_) -> None:
        self.info.setText(freqcheck_text(self.values()))


def freqcheck_text(values: dict) -> str:
    s = fc.freqcheck_settings(values)
    return (f"{s.trials_total()} trials, about {s.minutes():.0f} min per eye; "
            f"6, 10, 20, 30, 40 Hz, static{', static half' if s.static_half else ''}; "
            f"{s.train_ms:g} ms patch, forced choice")


class FreqcheckResultsWidget(QWidget):
    """Freqcheck: % right per frequency and area, the curve, and the blind-spot check."""

    def __init__(self, folder: pathlib.Path):
        super().__init__()
        v = QVBoxLayout(self)
        try:
            with open(folder / "summary.csv", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            v.addWidget(_label(f"Freqcheck results could not be read: {e}"))
            return
        m = (meta.get("setup") or {}).get("blind_spot_mapping") or {}
        safe = {True: "check passed", False: "CHECK NOT PASSED"}.get(m.get("safe"), "not checked")
        v.addWidget(QLabel("<b style='font-size:17px'>Freqcheck"
                           + (" - STOPPED EARLY" if meta.get("aborted") else "")
                           + f"</b> &nbsp; blind spot: {m.get('status', 'not reached')}, {safe}"))
        cols = ["area", "condition", "right", "trials", "right_pct", "ci_low", "ci_high",
                "p_vs_50"]
        t = QTableWidget(len(rows), len(cols))
        t.setHorizontalHeaderLabels(["Area", "Condition", "Right", "Trials", "% right",
                                     "95 % low", "95 % high", "p vs 50 %"])
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                t.setItem(i, j, QTableWidgetItem(str(r.get(c, ""))))
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table = t
        h = QHBoxLayout()
        h.addWidget(t, 1)
        h.addWidget(FitImage(folder / "curve.png", "(no curve: no counted trials)"), 1)
        v.addLayout(h, 1)
        v.addWidget(_label("50 % = guessing. One person's best frequency can be chance: "
                           "choose from the group average.", "small"))
        v.addWidget(_button("Open Freqcheck folder", lambda: QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(folder)))))


class Block2ResultsWidget(QWidget):
    """% direction right per condition and place group, with p vs 50 %, catch trials,
    and the grey map (from tools/block2_report.py)."""

    def __init__(self, folder: pathlib.Path):
        super().__init__()
        v = QVBoxLayout(self)
        try:
            res = b2.results_by_group(folder)
        except (OSError, ValueError, KeyError) as e:
            v.addWidget(_label(f"Block 2 results could not be read: {e}"))
            return
        head = (f"<b style='font-size:17px'>Block 2 (stripes)"
                + (" - STOPPED EARLY" if res["aborted"] else "") + "</b> &nbsp; "
                f"catch trials {res['catch_trials']}, false presses {res['false_presses']}"
                + (f" ({res['false_pct']}%)" if res["catch_trials"] else ""))
        v.addWidget(QLabel(head))
        cols = ["condition", "places", "patches", "answered", "right", "right_pct", "p_vs_50"]
        names = ["Condition", "Places (Block 1)", "Patches", "Answered", "Right",
                 "% right", "p vs 50 %"]
        t = QTableWidget(len(res["rows"]), len(cols))
        t.setHorizontalHeaderLabels(names)
        for i, r in enumerate(res["rows"]):
            for j, c in enumerate(cols):
                t.setItem(i, j, QTableWidgetItem(str(r.get(c, ""))))
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table = t
        h = QHBoxLayout()
        h.addWidget(t, 1)
        h.addWidget(FitImage(folder / "block2_greymap.png", "(no grey map: see the log)"), 1)
        v.addLayout(h, 1)
        v.addWidget(_label("p: one-sided binomial, the chance of this many right by guessing. "
                           "Only answered trials that counted (eye on the +).", "small"))
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(_button("Open Block 2 folder", lambda: QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(folder)))))
        v.addLayout(row)


class Block2ResultsDialog(QDialog):
    """After "Block 2 only": the Block 2 results, and the other eye / repeat."""

    OTHER_EYE, REPEAT = 10, 11

    def __init__(self, parent, folder: pathlib.Path, eye: str, offer_next: bool = True):
        super().__init__(parent)
        self.setWindowTitle(f"{'Freqcheck' if folder.parent.name == 'freqcheck' else 'Block 2'}"
                            f" results - {folder.name}")
        self.resize(1150, 700)
        v = QVBoxLayout(self)
        self.results = block2_results_widget(folder)
        v.addWidget(self.results, 1)
        row = QHBoxLayout()
        if offer_next:
            other = "LEFT" if eye == "R" else "RIGHT"
            row.addWidget(_button(f"Test the {other} eye now", lambda: self.done(self.OTHER_EYE)))
            row.addWidget(_button("Repeat this eye", lambda: self.done(self.REPEAT)))
        row.addStretch(1)
        row.addWidget(_button("Close", self.reject))
        v.addLayout(row)


class DistributionDialog(QDialog):
    def __init__(self, parent, s: PerimetrySettings):
        super().__init__(parent)
        self.setWindowTitle("Preview stimuli distribution")
        v = QVBoxLayout(self)
        g = GridPreview()
        g.setMinimumSize(900, 520)
        g.set_settings(s)
        v.addWidget(g)
        v.addWidget(_button("Close", self.accept))


# ------------------------------------------------------------------------------
# The main window
# ------------------------------------------------------------------------------

class SpecvisWindow(QMainWindow):
    def __init__(self, perimetry_dir: pathlib.Path = store.PERIMETRY_DIR,
                 participants_file: pathlib.Path = store.PARTICIPANTS_FILE,
                 presets_dir: pathlib.Path = store.PRESETS_DIR,
                 prior_table_file: pathlib.Path = store.PRIOR_TABLE_FILE,
                 scales_file: pathlib.Path = store.SCALES_FILE,
                 flatfield_file: Optional[pathlib.Path] = None):
        super().__init__()
        no_wheel.install()                 # the wheel never changes a dropdown (10 Dec)
        self.perimetry_dir = pathlib.Path(perimetry_dir)
        self.presets_dir = pathlib.Path(presets_dir)
        self.presets = store.list_presets(self.presets_dir)
        self.prior_table_file = pathlib.Path(prior_table_file)
        self.last_file = self.perimetry_dir.parent / "specvis_last.json"
        self.people = store.ParticipantStore(participants_file)
        self.scales = store.ScaleStore(scales_file)
        self.settings = PerimetrySettings()
        self.patient: Optional[store.Participant] = None
        self.scale_id: Optional[str] = self._newest_measured_scale()
        #: Flat-field (screen evenness) map: None = off, the default.
        self.flat_maps = FlatFieldStore(flatfield_file)
        self.flat_field_id: Optional[str] = None
        self.settings_name = "(defaults)"
        #: The values the settings name stands for (a preset's or file's settings), to
        #: tell whether the screen still holds them; None = unknown.
        self._source_values: Optional[dict] = {}
        #: What START runs: "block1" (perimetry, the default), "both" or "block2".
        self.test = "block1"
        #: The test runs without the eye tracker (NO_TRACKER_TESTS), whatever Step 4 says.
        self.no_tracker = False
        self.block2 = b2.app_defaults()
        #: Which Block 2: "flicker" (the new design, default) or "classic" (stripes test).
        self.block2_kind = "flicker"
        self.flicker = fl.app_defaults()
        self.freqcheck = fc.app_settings(None)
        #: A stopped flicker Block 2/3 folder to continue (None = a fresh run).
        self.continue_choice: Optional[str] = None
        #: "Block 2 only": a Block 1 run chosen by hand (None = the latest finished one).
        self.block1_choice: Optional[str] = None
        self.process: Optional[QProcess] = None
        self.last_session: Optional[store.SessionInfo] = None
        self._job_dir = pathlib.Path(tempfile.mkdtemp(prefix="refrem_job_"))
        self._loading = False
        self._clock_start = 0.0

        self.setWindowTitle("Specvis - ReFreM")
        self.resize(980, 720)
        self.setMinimumSize(940, 690)
        self.setStyleSheet(STYLE.replace("@DOWN@", (ASSETS / "arrow_down.png").as_posix())
                           .replace("@UP@", (ASSETS / "arrow_up.png").as_posix())
                           .replace("@CHECK@", (ASSETS / "check.png").as_posix()))
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.pages = QStackedWidget()
        for build in (self._step1, self._step2, self._step3, self._step4, self._start):
            self.pages.addWidget(build())
        root.addWidget(self.pages, 1)
        root.addWidget(self._bottom_bar())
        self._load_last()
        self._go(0)

    # -- bottom bar (Specvis: Exit/Back, white pill with Step 1-4 / START ticks, Next) ----

    def _bottom_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("bar")
        bar.setFixedHeight(85)
        h = QHBoxLayout(bar)
        h.setContentsMargins(25, 0, 25, 0)
        h.setSpacing(25)
        self.left_button = _button("Exit", self._left, "red")
        self.left_button.setFixedSize(100, 50)
        h.addWidget(self.left_button)
        pill = QFrame()
        pill.setObjectName("pill")
        pill.setFixedHeight(50)
        ph = QHBoxLayout(pill)
        ph.setContentsMargins(10, 2, 10, 2)
        ph.setSpacing(0)
        ph.addStretch(1)
        self.step_ticks = []
        for name in STEP_NAMES:
            cell = QWidget()
            cell.setFixedWidth(100)
            cv = QVBoxLayout(cell)
            cv.setContentsMargins(0, 0, 0, 0)
            cv.setSpacing(2)
            tick = StepTick()
            cv.addWidget(tick, 0, Qt.AlignmentFlag.AlignHCenter)
            lab = QLabel(name)
            lab.setObjectName("steplabel")
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cv.addWidget(lab)
            self.step_ticks.append(tick)
            ph.addWidget(cell)
        ph.addStretch(1)
        h.addWidget(pill, 1)
        self.next_button = _button("Next", lambda: self._go(self.pages.currentIndex() + 1), "nav")
        self.next_button.setFixedSize(100, 50)
        self.start_button = _button("Start", self.start_test, "green")
        self.start_button.setFixedSize(100, 50)
        right = QStackedWidget()
        right.setFixedSize(100, 50)
        right.addWidget(self.next_button)
        right.addWidget(self.start_button)
        self.right_stack = right
        h.addWidget(right)
        return bar

    def _left(self) -> None:
        if self.pages.currentIndex() == 0:
            self.close()
        else:
            self._go(self.pages.currentIndex() - 1)

    def _go(self, index: int) -> None:
        index = max(0, min(index, self.pages.count() - 1))
        if index > 0 and self.patient is None and self.pages.currentIndex() == 0:
            QMessageBox.information(self, "Patient", "Choose a patient first (New or Existing).")
            index = 0
        self.pages.setCurrentIndex(index)
        self.left_button.setText("Exit" if index == 0 else "Back")
        self.left_button.setObjectName("red" if index == 0 else "nav")
        self.left_button.setStyle(self.left_button.style())
        last = index == self.pages.count() - 1
        self.right_stack.setCurrentWidget(self.start_button if last else self.next_button)
        self.next_button.setVisible(not last)
        for i, tick in enumerate(self.step_ticks):
            tick.set_checked(i <= index)
        self._refresh()

    # -- Step 1: patient (Specvis: ViewStartWindow) -----------------------------------

    def _step1(self) -> QWidget:
        page, v = _body()
        logo = QLabel()
        pix = QPixmap(str(ASSETS / "specvis_logo.jpg"))
        if not pix.isNull():
            logo.setPixmap(pix.scaled(360, 135, Qt.AspectRatioMode.KeepAspectRatio,
                                      Qt.TransformationMode.SmoothTransformation))
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(logo)
        sub = QLabel("ReFreM perimetry")
        sub.setObjectName("subtitle")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(sub)
        v.addWidget(_separator())
        v.addStretch(1)
        buttons = [_fixed(_button(t, s), 100, 40) for t, s in (
            ("New", self.patient_new), ("Existing", self.patient_existing),
            ("Edit", self.patient_edit), ("Results", self.patient_results))]
        v.addLayout(_row([_lab("Patient", 100, 40, 20)] + buttons, spacing=25))
        v.addSpacing(20)
        self.f_patient_id, self.f_patient_name = _fixed(_readonly(), 350, 40), _fixed(_readonly(), 350, 40)
        v.addLayout(_row([_lab("", 100), _lab("ID", 100, 40, 20), self.f_patient_id], spacing=25))
        v.addSpacing(20)
        v.addLayout(_row([_lab("", 100), _lab("Name", 100, 40, 20), self.f_patient_name], spacing=25))
        v.addSpacing(20)
        self.f_eye = _fixed(QComboBox(), 350, 40)
        self.f_eye.addItems(["Right eye  (cover the LEFT)", "Left eye  (cover the RIGHT)"])
        self.f_eye.currentIndexChanged.connect(self._read)
        v.addLayout(_row([_lab("", 100), _lab("Tested eye", 100, 40, 20), self.f_eye], spacing=25))
        v.addSpacing(20)
        v.addWidget(_separator())
        v.addSpacing(10)
        self.f_settings = _fixed(_readonly(), 290, 40)
        load = _fixed(_button("...", self.load_settings), 40, 40)
        load.setToolTip("Load settings (presets are in python/presets/)")
        skip = _fixed(_button("Start", lambda: self._go(4), "green"), 100, 40)
        skip.setToolTip("Skip to START")
        v.addLayout(_row([_lab("Settings", 100, 40, 20), self.f_settings, load, skip], spacing=25))
        v.addStretch(1)
        return page

    def _show_patient(self) -> None:
        p = self.patient
        self.f_patient_id.setText(p.id if p else "")
        self.f_patient_name.setText((p.name or "(ID only)") if p else "")

    def _counts(self) -> dict:
        counts = {}
        for s in store.list_sessions(self.perimetry_dir):
            counts[s.participant_id] = counts.get(s.participant_id, 0) + 1
        return counts

    def patient_new(self) -> None:
        d = PatientDialog(self, eye=self.settings.eye)
        if d.exec():
            self.f_eye.setCurrentIndex(0 if d.eye == "R" else 1)
            try:
                self.people.add(d.patient())
            except ValueError as e:
                QMessageBox.warning(self, "Patient", str(e))
                return
            self.patient = self.people.get(d.patient().id)
            self.block1_choice = None
            self.continue_choice = None
            self._show_patient()
            self._refresh()

    def patient_existing(self) -> None:
        everyone = store.all_participants(self.people, store.list_sessions(self.perimetry_dir))
        d = ExistingPatientDialog(self, everyone, self._counts())
        if d.exec() and d.selected():
            self.patient = d.selected()
            self.block1_choice = None
            self.continue_choice = None
            self._show_patient()
            self._refresh()

    def patient_edit(self) -> None:
        if self.patient is None:
            QMessageBox.information(self, "Edit", "Choose a patient first.")
            return
        d = PatientDialog(self, self.patient, eye=self.settings.eye)
        if d.exec():
            self.f_eye.setCurrentIndex(0 if d.eye == "R" else 1)
            new = d.patient()
            if self.people.get(new.id):
                self.people.update(new)
            else:
                self.people.add(new)
            self.patient = self.people.get(new.id)
            self._show_patient()

    def patient_results(self) -> None:
        if self.patient is None:
            QMessageBox.information(self, "Results", "Choose a patient first.")
            return
        PatientResultsDialog(self, self.patient.id, self.perimetry_dir).exec()

    # -- Step 2: screen and luminance scale (Specvis: ViewScreenAndLumScale) ------------

    def _step2(self) -> QWidget:
        page, v = _body()
        v.addStretch(1)
        self.f_screen = _fixed(QComboBox(), 320, 40)
        self._fill_screens()
        self.f_screen.currentIndexChanged.connect(self._read)
        v.addLayout(_row([_lab("Screen", 250, 40, 20), self.f_screen,
                          _fixed(_button("Refresh", self._fill_screens), 100, 40)]))
        self.f_res_x, self.f_res_y = _fixed(_readonly(), 210, 40), _fixed(_readonly(), 210, 40)
        v.addLayout(_row([_lab("Screen visual bounds (px)", 250, 40, 20), self.f_res_x, self.f_res_y]))
        self.f_width = _fixed(_spin(0.0, 3000.0, 542.3, 0.1, 1), 210, 40)
        self.f_height = _fixed(_spin(0.0, 3000.0, 305.0, 0.1, 1), 210, 40)
        self.f_height.setToolTip("The screen's height (BenQ 24.5\": 305.0 mm, as the tracker has it). "
                                 "Used for the fit check when smaller than width x aspect "
                                 "ratio. 0 = from the width and the aspect ratio.")
        v.addLayout(_row([_lab("Screen size (mm)", 250, 40, 20), self.f_width, self.f_height]))
        self.f_distance = _fixed(_spin(100.0, 2000.0, 510.0, 5.0, 0), 210, 40)
        check = _fixed(_button("Screen check", self.screen_check), 210, 40)
        check.setToolTip("Shows a box that must measure exactly 10 cm with a ruler")
        v.addLayout(_row([_lab("Patient distance (mm)", 250, 40, 20), self.f_distance, check]))
        self.f_field_x, self.f_field_y = _fixed(_readonly(), 210, 40), _fixed(_readonly(), 210, 40)
        v.addLayout(_row([_lab("Tested visual field (°)", 250, 40, 20), self.f_field_x, self.f_field_y]))
        self.fit_label = _fixed(QLabel(""), 680, 22)
        self.fit_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addLayout(_row([self.fit_label]))
        self.f_fullscreen = QCheckBox()            # always full screen for data
        self.f_fullscreen.setChecked(True)
        self.f_fullscreen.setVisible(False)
        for w in (self.f_width, self.f_height, self.f_distance):
            w.valueChanged.connect(self._read)
        v.addWidget(_separator())
        scale_buttons = lambda: [_fixed(_button(t, s), 100, 40) for t, s in (  # noqa: E731
            ("New", self.scale_new), ("Existing", self.scale_existing),
            ("Edit", self.scale_edit), ("Fit", self.scale_fit))]
        v.addLayout(_row([_lab("Stimulus scale", 250, 40, 20)] + scale_buttons()))
        self.f_scale_name = _fixed(_readonly(), 430, 40)
        v.addLayout(_row([_lab("Scale name", 250, 40, 20), self.f_scale_name]))
        v.addWidget(_separator())
        v.addLayout(_row([_lab("Background scale", 250, 40, 20)] + scale_buttons()))
        self.f_bg_scale = _fixed(_readonly(), 430, 40)
        self.f_bg_scale.setToolTip("The Gabor's mean equals the background: one scale serves both")
        v.addLayout(_row([_lab("Scale name", 250, 40, 20), self.f_bg_scale]))
        v.addWidget(_separator())
        choose = _fixed(_button("Choose", self.flat_field_choose), 100, 40)
        choose.setToolTip("Screen evenness correction: the background is drawn slightly "
                          "brighter where the screen is dimmer (its own map, from python/"
                          "specvis.sh flatfield). Off unless chosen. Needs a measured scale.")
        self.f_flat_field = _fixed(_readonly(), 330, 40)
        v.addLayout(_row([_lab("Flat-field map", 250, 40, 20), choose, self.f_flat_field]))
        measure = _fixed(_button("Measure screen (photometer)...", self.screen_measure),
                         330, 40)
        measure.setToolTip("Luminance scale, screen evenness 3 times (averaged), the "
                           "flat-field map and its check, with the ColorCAL")
        v.addLayout(_row([_lab("", 250, 40, 20), measure]))
        v.addStretch(1)
        return page

    def _fill_screens(self) -> None:
        current = self.f_screen.currentIndex() if hasattr(self, "f_screen") else 0
        self.f_screen.blockSignals(True)
        self.f_screen.clear()
        for i, s in enumerate(QGuiApplication.screens()):
            g, r = s.geometry(), s.devicePixelRatio()
            self.f_screen.addItem(f"{i}: {s.name()} ({int(g.width() * r)}x{int(g.height() * r)})")
        self.f_screen.setCurrentIndex(max(0, min(current, self.f_screen.count() - 1)))
        self.f_screen.blockSignals(False)
        self._refresh()

    def monitor_pixels(self):
        screens = QGuiApplication.screens()
        i = max(0, min(self.f_screen.currentIndex(), len(screens) - 1))
        g, r = screens[i].geometry(), screens[i].devicePixelRatio()
        return int(g.width() * r), int(g.height() * r)

    def _newest_measured_scale(self) -> Optional[str]:
        """The newest ColorCAL-measured scale (python/specvis.sh calibrate), if any: used
        when no scale has been chosen, so a calibrated screen is never run as 'assumed'."""
        measured = [s for s in self.scales.all() if len(s.table) == 101]
        return max(measured, key=lambda s: s.created).id if measured else None

    def current_flat_field(self) -> Optional[FlatFieldMap]:
        return self.flat_maps.get(self.flat_field_id) if self.flat_field_id else None

    def flat_field_text(self) -> str:
        m = self.current_flat_field()
        return m.describe() + (f"  ({m.monitor})" if m.monitor else "") if m else "None (off)"

    def flat_field_choose(self) -> None:
        maps = list(reversed(self.flat_maps.all()))
        items = ["None (off)"] + [f"{m.name}  |  {m.monitor or '?'}  |  {m.created}  |  "
                                  f"strength {m.strength:g}" for m in maps]
        now = self.current_flat_field()
        current = 1 + maps.index(now) if now in maps else 0
        item, ok = QInputDialog.getItem(self, "Flat-field map",
                                        "Screen evenness correction (made for one monitor "
                                        "and its settings):", items, current, False)
        if ok:
            i = items.index(item)
            self.flat_field_id = maps[i - 1].id if i else None
            self._refresh()

    def screen_measure(self) -> None:
        """The photometer steps (app/screen_measure.py): scale, evenness x3, map, check."""
        from .screen_measure import ScreenMeasureDialog

        def scale_name() -> Optional[str]:
            s = self.current_scale()
            if s is None or len(s.table) != 101:          # not ColorCAL-measured
                newest = self._newest_measured_scale()
                s = self.scales.get(newest) if newest else None
            return s.name if s else None

        def on_scale() -> None:
            self.scales = store.ScaleStore(self.scales.path)
            self.scale_id = self._newest_measured_scale()
            self._refresh()

        def on_map(mid: str) -> None:
            self.flat_maps = FlatFieldStore(self.flat_maps.path)
            self.flat_field_id = mid
            self._refresh()

        def any_scale_name() -> Optional[str]:            # manual meter: a typed one is fine
            s = self.current_scale()
            return s.name if s else None

        def on_typed_scale(sid: str) -> None:
            self.scales = store.ScaleStore(self.scales.path)
            self.scale_id = sid
            self._refresh()

        def on_map_deleted(mid: str) -> None:
            self.flat_maps = FlatFieldStore(self.flat_maps.path)
            if self.flat_field_id == mid:
                self.flat_field_id = None
            self._refresh()

        d = ScreenMeasureDialog(self, self.f_screen.currentIndex(),
                                self.settings.background_cd_m2 or 10.0,
                                self.settings.screen_width_mm,
                                getattr(self.settings, "screen_height_mm", None) or None,
                                scale_name, on_scale, on_map, fmaps=self.flat_maps,
                                scales=self.scales, any_scale_name=any_scale_name,
                                on_typed_scale=on_typed_scale, on_map_deleted=on_map_deleted)
        d.exec()

    def current_scale(self) -> Optional[store.LuminanceScale]:
        return self.scales.get(self.scale_id) if self.scale_id else None

    def calibration(self) -> LuminanceCalibration:
        s = self.current_scale()
        return s.calibration() if s else default_calibration(self.settings)

    def scale_new(self) -> None:
        d = ScaleDialog(self)
        if d.exec():
            self.scales.put(d.scale())
            self.scale_id = d.scale().id
            self._refresh()

    def scale_existing(self) -> None:
        d = ChooseScaleDialog(self, self.scales.all())
        if d.exec():
            sel = d.selected()
            if sel is not False:
                self.scale_id = sel.id if sel else None
                self._refresh()

    def scale_edit(self) -> None:
        s = self.current_scale()
        if s is None:
            QMessageBox.information(self, "Edit", "Choose or create a measured scale first.")
            return
        d = ScaleDialog(self, s)
        if d.exec():
            self.scales.put(d.scale())
            self._refresh()

    def scale_fit(self) -> None:
        s = self.current_scale()
        if s is None:
            QMessageBox.information(self, "Fit", "No measured scale chosen.")
            return
        FitDialog(self, s, self._job_dir / "fit.png").exec()

    # -- Step 3: stimulus and background (Specvis: ViewStimulusAndBackground) ------------

    def _step3(self) -> QWidget:
        page, v = _body()
        s = self.settings
        H = 34
        left = QVBoxLayout()
        left.setSpacing(4)
        self.f_db_min, self.f_db_max = _fixed(_readonly(), 85, H), _fixed(_readonly(), 85, H)
        self.f_db_range = QLineEdit()             # kept for the summary and tests
        self.f_db_range.setVisible(False)
        left.addLayout(_row([_lab("Decibel range (dB)", 220, H, 18), self.f_db_min, self.f_db_max],
                            spacing=10))
        left.addWidget(_separator())
        self.f_maxc = _fixed(_spin(0.05, 1.0, s.zest.max_contrast, 0.05, 2), 180, H)
        self.f_maxlum = _fixed(_readonly(), 180, H)
        left.addLayout(_row([_lab("Stim. max. contrast", 220, H, 18), self.f_maxc]))
        left.addLayout(_row([_lab("Stim. max. lum. (cd/m2)", 220, H, 18), self.f_maxlum]))
        left.addWidget(_separator())
        self.f_minc = _fixed(_spin(0.0005, 0.5, s.zest.min_contrast, 0.0005, 4), 180, H)
        self.f_minlum = _fixed(_readonly(), 180, H)
        left.addLayout(_row([_lab("Stim. min. contrast", 220, H, 18), self.f_minc]))
        left.addLayout(_row([_lab("Stim. min. lum. (cd/m2)", 220, H, 18), self.f_minlum]))
        left.addWidget(_separator())
        self.f_shape = _fixed(QComboBox(), 180, H)
        self.f_shape.addItems(["Gabor"])
        left.addLayout(_row([_lab("Stimulus shape", 220, H, 18), self.f_shape]))
        self.f_size = _fixed(_spin(0.5, 10.0, s.diameter_degrees, 0.5, 1), 85, H)
        self.f_size_y = _fixed(_readonly(), 85, H)
        left.addLayout(_row([_lab("Stimulus size XY (°)", 220, H, 18), self.f_size, self.f_size_y],
                            spacing=10))
        left.addWidget(_separator())
        self.f_time = _fixed(_spin(16.0, 2000.0, s.stimulus_ms, 10.0, 0), 180, H)
        left.addLayout(_row([_lab("Stim. display time (ms)", 220, H, 18), self.f_time]))
        self.f_iti_c = _fixed(_spin(0.0, 3000.0, s.iti_ms[0], 50.0, 0), 85, H)
        self.f_iti_r = _fixed(_spin(0.0, 3000.0, s.iti_ms[1] - s.iti_ms[0], 50.0, 0), 85, H)
        left.addLayout(_row([_lab("Interval const/rand (ms)", 220, H, 18), self.f_iti_c, self.f_iti_r],
                            spacing=10))
        self.f_fix_ms = _fixed(_spin(0.0, 3000.0, s.fixation_ms, 50.0, 0), 85, H)
        self.f_window = _fixed(_spin(200.0, 5000.0, s.response_window_ms, 100.0, 0), 85, H)
        fw = _lab("Fixation / answer (ms)", 220, H, 18)
        fw.setToolTip("Fixation cross alone before the patch; then the time allowed to answer")
        left.addLayout(_row([fw, self.f_fix_ms, self.f_window], spacing=10))
        left.addWidget(_separator())
        self.f_sf = _fixed(_spin(0.25, 16.0, s.spatial_frequency_cpd, 0.25, 2), 85, H)
        self.f_ori = _fixed(_spin(0.0, 180.0, s.orientation_degrees, 15.0, 0), 85, H)
        left.addLayout(_row([_lab("Gabor c/° · orientation °", 220, H, 17), self.f_sf, self.f_ori],
                            spacing=10))
        self.f_sigma, self.f_phase = _fixed(_readonly(), 85, H), _fixed(_readonly("0"), 85, H)
        left.addLayout(_row([_lab("Gabor sigma ° · phase °", 220, H, 17), self.f_sigma, self.f_phase],
                            spacing=10))

        right = QVBoxLayout()
        right.setSpacing(4)
        self.f_bg = _fixed(_spin(1.0, 200.0, s.background_cd_m2, 1.0, 1), 180, H)
        self.f_bg.setToolTip("Background luminance asked for, cd/m2. 10 = the Humphrey "
                             "perimeter's (SITA). Exact only with a photometer scale (Step 2).")
        self.f_bg_lum = _fixed(_readonly(), 180, H)
        self.f_bg_lum.setToolTip("What the screen gives: the nearest grey level, and whether it "
                                 "is measured or assumed")
        right.addLayout(_row([_lab("Bg. lum. wanted (cd/m2)", 220, H, 17), self.f_bg]))
        right.addLayout(_row([_lab("Bg. lum. shown (cd/m2)", 220, H, 17), self.f_bg_lum]))
        self.f_dither = _fixed(QCheckBox("Dithering (faint patches on a dark background)"), 450, H)
        self.f_dither.setChecked(s.dithering)
        self.f_dither.setToolTip("Noisy-bit dithering: lets an 8-bit screen show contrasts finer "
                                 "than one grey step. Keep ON with a dark background.")
        self.f_dither.toggled.connect(self._read)
        right.addLayout(_row([self.f_dither]))
        right.addWidget(_separator())
        self.f_grid = _fixed(QComboBox(), 450, H)
        for e in APP_EXTENTS:
            self.f_grid.addItem(EXTENT_NAMES[e], e)
        self.f_grid.setToolTip("The study grid: 24-2 positions without the top/bottom rows "
                               "(42 points, 6 deg apart). Fits the BenQ from 50 to 52.8 cm; "
                               "the eye tracker works from 50 cm, so 51 cm.")
        right.addLayout(_row([self.f_grid]))
        self.f_spacing = _fixed(_readonly("6 / 6"), 85, H)
        self.f_spacing.setToolTip("Grid spacing across / up-down, in degrees; no point on a midline")
        right.addLayout(_row([_lab("Dist. between s. XY (°)", 220, H, 18), self.f_spacing],
                             spacing=10))
        right.addWidget(_separator())
        self.f_preview = QLabel()
        self.f_preview.setObjectName("display")
        self.f_preview.setFixedSize(290, 200)
        self.f_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right.addWidget(self.f_preview, 0, Qt.AlignmentFlag.AlignHCenter)
        right.addWidget(_fixed(_button("Preview stimuli distribution",
                                       lambda: DistributionDialog(self, self.settings).exec()),
                               290, H), 0, Qt.AlignmentFlag.AlignHCenter)
        right.addWidget(_separator())
        self.f_sph = QCheckBox("Correction for sphericity of the field of view.")
        self.f_sph.setChecked(True)
        self.f_sph.setEnabled(False)
        right.addWidget(self.f_sph, 0, Qt.AlignmentFlag.AlignHCenter)
        right.addStretch(1)

        for w in (self.f_size, self.f_sf, self.f_ori, self.f_maxc, self.f_minc, self.f_time,
                  self.f_fix_ms, self.f_window, self.f_iti_c, self.f_iti_r, self.f_bg):
            w.valueChanged.connect(self._read)
        self.f_grid.currentIndexChanged.connect(self._read)
        cols = QHBoxLayout()
        cols.addStretch(1)
        lw, rw = QWidget(), QWidget()
        lw.setLayout(left)
        rw.setLayout(right)
        lw.setFixedWidth(450)
        rw.setFixedWidth(450)
        cols.addWidget(lw)
        cols.addWidget(_vseparator())
        cols.addWidget(rw)
        cols.addStretch(1)
        v.addStretch(1)
        v.addLayout(cols)
        v.addStretch(1)
        return page

    # -- Step 4: fixation and other (Specvis: ViewFixationAndOther) -----------------------

    def _step4(self) -> QWidget:
        page, v = _body()
        top = QHBoxLayout()
        tl, tr = QVBoxLayout(), QVBoxLayout()
        tl.setSpacing(10)
        tr.setSpacing(10)
        self.f_fix_colour = _fixed(QComboBox(), 180, 40)
        self.f_fix_colour.addItems(COLOURS)
        self.f_fix_colour.setToolTip("Colour of the + the participant looks at (keep white)")
        tl.addLayout(_row([_lab("Fixation point color", 210, 40, 18), self.f_fix_colour], spacing=10))
        self.f_fix_lum = _fixed(_readonly("= screen white"), 180, 40)
        tl.addLayout(_row([_lab("Fix. point lum. (cd/m2)", 210, 40, 18), self.f_fix_lum], spacing=10))
        self.f_fix_size = _fixed(_readonly("0.5 / 0.5"), 180, 40)
        tl.addLayout(_row([_lab("Fix. point size XY (°)", 210, 40, 18), self.f_fix_size], spacing=10))
        self.f_fix_mon = _fixed(QComboBox(), 180, 40)
        self.f_fix_mon.addItems(list(FIX_CHOICES))
        self.f_fix_mon.setToolTip("Blindspot: Heijl-Krakau catch trials.  Eye tracker: Tobii Pro "
                                  "(gaze-contingent; trials with eye movements are repeated).  "
                                  "Mouse (test): the mouse stands in for the eye, to try the "
                                  "procedure without a tracker.")
        tr.addLayout(_row([_lab("Fix. monitor technique", 210, 40, 18), self.f_fix_mon], spacing=10))
        tr.addWidget(_fixed(_button("Fixation monitor settings", self.fix_monitor_settings), 400, 40),
                     0, Qt.AlignmentFlag.AlignHCenter)
        self.f_fix_loc = _fixed(_readonly("0 / 0"), 180, 40)
        tr.addLayout(_row([_lab("Fix. point loc. XY (°)", 210, 40, 18), self.f_fix_loc], spacing=10))
        top.addStretch(1)
        top.addWidget(_box(tl, 450))
        top.addWidget(_vseparator())
        top.addWidget(_box(tr, 450))
        top.addStretch(1)
        v.addStretch(1)
        v.addLayout(top)
        v.addWidget(_separator())
        self.grid_pane = GridPreview(legend=False)
        self.grid_pane.setObjectName("display")
        self.grid_pane.setFixedSize(290, 145)
        v.addWidget(self.grid_pane, 0, Qt.AlignmentFlag.AlignHCenter)
        v.addWidget(_fixed(_button("Preview stimuli distribution",
                                   lambda: DistributionDialog(self, self.settings).exec()), 290, 40),
                    0, Qt.AlignmentFlag.AlignHCenter)
        v.addWidget(_separator())
        bottom = QHBoxLayout()
        bl, br = QVBoxLayout(), QVBoxLayout()
        bl.setSpacing(10)
        br.setSpacing(10)
        self.f_key_answer, self.f_key_pause, self.f_key_cancel = (
            _fixed(QComboBox(), 250, 40), _fixed(QComboBox(), 250, 40), _fixed(QComboBox(), 250, 40))
        for box, name in ((self.f_key_answer, "Answer to stimulus"),
                          (self.f_key_pause, "Pause procedure"), (self.f_key_cancel, "Cancel procedure")):
            box.addItems(KEYS)
            bl.addLayout(_row([_lab(name, 170, 40, 18), box], spacing=10))
        self.f_test = _fixed(QComboBox(), 250, 40)
        self.f_test.addItems(list(TESTS) + list(NO_TRACKER_TESTS) + list(TRACKER_TESTS))
        self.f_test.setToolTip("Block 1: the perimetry only.  Blocks 1 + 2 + 3: one session, "
                               "the setup once, then flicker Block 2 (30, 40 Hz) and Block 3 "
                               "(6, 10, 20 Hz) on the map just measured.  Block 2 only / "
                               "Block 3 only: that block on this person's latest finished "
                               "Block 1 run for this eye (also to redo a block).  Freqcheck: "
                               "which flicker frequencies work best (200 ms patches near the "
                               "+ and at the blind spot), on a finished Block 1 run, always "
                               "with the eye tracker.  '..., no eye "
                               "tracker': the same with the + but no gaze check (to try "
                               "things out; not for the study).")
        self.f_test.currentIndexChanged.connect(self._read_test)
        bl.addLayout(_row([_lab("Test", 170, 40, 18), self.f_test], spacing=10))
        # 18 Dec 2026 (lab): the block buttons one under the other, lined up under the
        # Test drop-down (as Procedure's Settings button), only the ones that apply.
        self.b_block2 = _fixed(_button("Block 2 settings…", self.block2_settings), 250, 40)
        self.b_block1_run = _fixed(_button("Choose Block 1 run…", self.choose_block1), 250, 40)
        self.b_block1_run.setToolTip("Block 2 only: pick a Block 1 run folder by hand "
                                     "(default: the latest finished one)")
        self.b_continue = _fixed(_button("Continue stopped block…", self.choose_continue),
                                 250, 40)
        self.b_continue.setToolTip("Flicker Block 2 or 3 stopped early: go on where it "
                                   "stopped (its own settings). To redo a block instead, "
                                   "choose 'Block 2 only' or 'Block 3 only' and START.")
        col = QWidget()
        cv = QVBoxLayout(col)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(10)
        for b in (self.b_block2, self.b_block1_run, self.b_continue):
            cv.addWidget(b)            # a hidden button takes no room
        h = QHBoxLayout()
        h.setSpacing(10)
        h.addStretch(1)
        h.addWidget(_lab("", 170, 40), 0, Qt.AlignmentFlag.AlignTop)
        h.addWidget(col, 0, Qt.AlignmentFlag.AlignTop)
        h.addStretch(1)
        bl.addLayout(h)
        bl.addStretch(1)
        self.f_procedure = _fixed(QComboBox(), 200, 40)
        self.f_procedure.addItems(["SITA Fast", "ZEST (full)", "Full Threshold (4-2)"])
        self.f_procedure.setToolTip("SITA Fast: SITA Fast's published rules around a ZEST engine "
                                    "(about 4 min a healthy eye, 8 min with hemianopia, with a "
                                    "normal table). ZEST (full): the slower, stricter search, "
                                    "used with pilot mode to build the normal table. Full "
                                    "Threshold (4-2): the Humphrey staircase as in the Open "
                                    "Perimetry Interface; needs no normal table.")
        self.f_procedure.currentIndexChanged.connect(self._read)
        br.addLayout(_row([_lab("Procedure", 190, 40, 18), self.f_procedure], spacing=10))
        self.b_proc_settings = _fixed(_button("Settings", self.procedure_settings), 200, 40)
        br.addLayout(_row([_lab("", 190, 40), self.b_proc_settings], spacing=10))
        self.f_pilot = _fixed(QCheckBox("On"), 200, 40)
        self.l_pilot = _lab("Pilot mode", 190, 40, 18)
        self.f_pilot.setToolTip("ON for the 15-20 table people, with ZEST (full) (builds the normal table); "
                                "OFF afterwards (uses the table)")
        self.f_pilot.toggled.connect(self._read)
        br.addLayout(_row([self.l_pilot, self.f_pilot], spacing=10))
        br.addStretch(1)
        bottom.addStretch(1)
        bottom.addWidget(_box(bl, 450))
        bottom.addWidget(_vseparator())
        bottom.addWidget(_box(br, 450))
        bottom.addStretch(1)
        v.addLayout(bottom)
        self.f_proc_summary = QLabel("")
        self.f_proc_summary.setVisible(False)       # shown in the START summary instead
        v.addStretch(1)
        for box in (self.f_fix_colour, self.f_fix_mon, self.f_key_answer, self.f_key_pause,
                    self.f_key_cancel):
            box.currentIndexChanged.connect(self._read)
        return page

    def fix_monitor_settings(self) -> None:
        d = FixMonitorDialog(self, self.settings)
        if d.exec():
            self._apply(d.values())

    def procedure_settings(self) -> None:
        d = ProcedureDialog(self, self.settings, self._table_text(), self.build_table)
        if d.exec():
            self._apply(d.values())

    # -- Block 2 (the stripes test) ----------------------------------------------------

    def _read_test(self, *_) -> None:
        if self._loading:
            return
        label = self.f_test.currentText()
        self.no_tracker = label in NO_TRACKER_TESTS
        self.test = {**TESTS, **NO_TRACKER_TESTS, **TRACKER_TESTS}[label]
        self.continue_choice = None
        self._refresh()

    def fixation_check(self) -> str:
        """The fixation check this test will use: Step 4's, unless the test sets its own."""
        if self.no_tracker:
            return FIX_NONE                         # the + only, no gaze check
        if self.test in TRACKER_TESTS.values():
            return FIX_TRACKER
        return self.settings.fixation_monitoring

    def _show_test(self) -> None:
        self._loading = True
        self.f_test.setCurrentText(test_label(self.test, self.no_tracker))
        self._loading = False

    def block1_run(self) -> Optional[pathlib.Path]:
        """The Block 1 run "Block 2 only" will use: chosen by hand, else the latest
        finished one for this participant and eye."""
        if self.block1_choice:
            return pathlib.Path(self.block1_choice)
        if self.patient is None:
            return None
        return b2.latest_block1(self.patient.id, self.settings.eye, self.perimetry_dir)

    @property
    def block2_dir(self) -> pathlib.Path:
        return self.perimetry_dir.parent / "block2"

    def known_refresh(self):
        """The refresh the stimulus process last measured (newest session), else what the
        system reports for the chosen screen."""
        best = None
        for d in (self.perimetry_dir, self.block2_dir):
            for f in d.glob("*/session.json") if d.exists() else ():
                if best is None or f.stat().st_mtime > best.stat().st_mtime:
                    best = f
        if best is not None:
            try:
                hz = float(json.loads(best.read_text(encoding="utf-8")).get("measured_refresh_hz") or 0)
                if hz > 0:
                    return hz, f"measured in {best.parent.name}"
            except (OSError, ValueError):
                pass
        screens = QGuiApplication.screens()
        if screens:
            i = max(0, min(self.f_screen.currentIndex(), len(screens) - 1))
            return float(screens[i].refreshRate()), "as the system reports it"
        return 0.0, "unknown"

    def block2_places(self):
        """How many places Block 2 will show, and where they come from."""
        if self.test in ONLY_TESTS:
            run = self.block1_run()
            if run is None:
                return 0, "no Block 1 run found"
            try:
                places, meta = b2.load_block1(run)
            except SessionError:
                return 0, "the Block 1 run cannot be read"
            n = sum(1 for pl in places if self._b2_blind_spot()
                    or pl.kind != b2.BLIND_SPOT)
            return n, f"Block 1 run {run.name}"
        kept, dropped = grid_points(self.settings)
        n = len(kept) + (len(dropped) if self._b2_blind_spot() else 0)
        return n, "this grid, estimated" + (" +blind spot" if dropped else "")

    def _block1_sf(self) -> Optional[float]:
        if self.test not in ONLY_TESTS:
            return self.settings.spatial_frequency_cpd
        run = self.block1_run()
        try:
            return float(b2.load_block1(run)[1]["settings"]["spatial_frequency_cpd"])
        except (TypeError, KeyError, ValueError, SessionError):
            return None

    def _b2_blind_spot(self) -> bool:
        """Whether Block 2 shows patches at the natural blind spot (the flicker test:
        yes by default, Aflah 6 Dec)."""
        if self.block2_kind == "flicker":
            return bool(fl.app_settings(self.flicker)["blind_spot"])
        return bool(self.block2.get("blind_spot", True))

    def _b2_sf(self) -> float:
        if self.test == "freqcheck":
            return self.settings.spatial_frequency_cpd
        v = fl.app_settings(self.flicker) if self.block2_kind == "flicker" \
            else b2.app_settings(self.block2)
        return float(v["spatial_frequency_cpd"])

    def block2_settings(self) -> None:
        # 19 Dec 2026 (Aflah): the old stripes test is no longer offered here (the flicker
        # Block 2 only). Its code stays, for old runs and the tests.
        if self.test == "freqcheck":
            d = FreqcheckDialog(self, self.freqcheck)
            if d.exec():
                self.freqcheck = fc.app_settings(d.values())
                self._refresh()
            return
        kind = "flicker"
        old_kind, self.block2_kind = self.block2_kind, kind
        hz, source = self.known_refresh()
        n, where = self.block2_places()
        if kind == "flicker":
            d = FlickerDialog(self, self.flicker, hz, source, n, where, self._block1_sf())
            if d.exec():
                self.flicker = fl.app_settings(d.values())
                self._refresh()
                return
        else:
            d = Block2Dialog(self, self.block2, hz, source, n, where, self._block1_sf())
            if d.exec():
                self.block2 = b2.app_settings(d.values())
                self._refresh()
                return
        self.block2_kind = old_kind

    def choose_block1(self) -> None:
        start = self.block1_run() or self.perimetry_dir
        path = QFileDialog.getExistingDirectory(self, "Choose a Block 1 run", str(start))
        if not path:
            return
        try:
            b2.load_block1(path)
        except SessionError as e:
            QMessageBox.warning(self, "Block 1 run", str(e))
            return
        self.block1_choice = path
        self._refresh()

    def choose_continue(self) -> None:
        """Pick a stopped flicker Block 2/3 folder to continue."""
        start = self.block2_dir.parent
        path = QFileDialog.getExistingDirectory(self, "Choose a stopped Block 2 or 3 run",
                                                str(start))
        if not path:
            return
        try:
            cs, rows = fl.continue_settings(path)
        except SessionError as e:
            QMessageBox.warning(self, "Continue", str(e))
            return
        if cs.eye in ("L", "R") and cs.eye != self.settings.eye:
            self.f_eye.setCurrentIndex(0 if cs.eye == "R" else 1)
        self.test = f"block{cs.block}"
        self.no_tracker = False
        self._show_test()
        self.continue_choice = path
        self._refresh()

    def block2_text(self) -> str:
        if self.test == "freqcheck":
            return freqcheck_text(self.freqcheck)
        if self.block2_kind == "flicker":
            f = fl.app_settings(self.flicker)
            b2s = " / ".join(f"{x:g}" for x in f["frequencies"])
            b3s = " / ".join(f"{x:g}" for x in f["block3_frequencies"])
            if self.test == "block3":
                hz = f"Block 3 {b3s} Hz"
            elif self.test in ("block2", "both"):
                hz = f"Block 2 {b2s} Hz"
            else:
                hz = f"Block 2 {b2s} Hz, Block 3 {b3s} Hz"
            return (f"flicker perimetry, {hz}, {f['flicker']}, "
                    f"{f['train_ms'] / 1000:g} s patch, answer or skip")
        v = b2.app_settings(self.block2)
        return ("forced choice" if v["forced_choice"] else "press only if seen") + ", rating " \
            + ("on" if v["awareness_rating"] else "off") + ", rates " \
            + " / ".join(b2.rates_text(ph) for ph in v["phases"]) + " Hz"

    # -- START (Specvis: ViewProcedurePreview) ---------------------------------------------

    def _start(self) -> QWidget:
        page, v = _body()
        cols = QHBoxLayout()
        left = QVBoxLayout()
        left.setSpacing(10)
        self.f_summary = QPlainTextEdit()
        self.f_summary.setObjectName("textArea")
        self.f_summary.setReadOnly(True)
        self.f_summary.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        left.addWidget(self.f_summary, 1)
        self.b_show = _fixed(_button("Show results", self.show_last_results), 450, 40)
        self.b_save = _fixed(_button("Save results", self.save_results), 450, 40)
        self.b_repeat = _fixed(_button("Repeat session", self.start_test), 450, 40)
        self.b_save_settings = _fixed(_button("Save settings", self.save_settings), 450, 40)
        for b in (self.b_show, self.b_save, self.b_repeat, self.b_save_settings):
            left.addWidget(b)
        right = QVBoxLayout()
        right.setSpacing(20)
        right.addStretch(1)
        self.clock = QLabel("00:00:00")
        self.clock.setObjectName("clock")
        self.clock.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right.addWidget(self.clock)
        self.state_circle = QLabel("Start")
        self.state_circle.setObjectName("circle")
        self.state_circle.setFixedSize(150, 150)
        self.state_circle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right.addWidget(self.state_circle, 0, Qt.AlignmentFlag.AlignHCenter)
        self.busy = QProgressBar()
        self.busy.setFixedWidth(240)
        self.busy.setTextVisible(False)
        self.busy.setRange(0, 1)
        right.addWidget(self.busy, 0, Qt.AlignmentFlag.AlignHCenter)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setObjectName("small")
        self.status.setFixedWidth(430)
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right.addWidget(self.status, 0, Qt.AlignmentFlag.AlignHCenter)
        self.log = QPlainTextEdit()
        self.log.setObjectName("textArea")
        self.log.setReadOnly(True)
        self.log.setFixedSize(430, 90)
        right.addWidget(self.log, 0, Qt.AlignmentFlag.AlignHCenter)
        right.addStretch(1)
        cols.addStretch(1)
        cols.addWidget(_box(left, 450))
        cols.addWidget(_vseparator())
        cols.addWidget(_box(right, 450))
        cols.addStretch(1)
        v.addLayout(cols, 1)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        return page

    def _tick(self) -> None:
        t = int(time.monotonic() - self._clock_start)
        self.clock.setText(f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}")

    # -- settings <-> widgets ----------------------------------------------------------

    def _apply(self, values: dict) -> None:
        d = settings_to_dict(self.settings)
        for k, val in values.items():
            if k == "zest" and isinstance(val, dict):
                d["zest"].update(val)
            elif k not in ("participant_id",):
                d[k] = val
        self.settings, note = heal_ft_steps(settings_from_dict(d))
        if note:
            self.status.setText(note)
        self._write()

    def _write(self) -> None:
        self._loading = True
        s = self.settings
        self.f_eye.setCurrentIndex(0 if s.eye == "R" else 1)
        self.f_width.setValue(s.screen_width_mm)
        self.f_height.setValue(s.screen_height_mm)
        self.f_distance.setValue(s.viewing_distance_mm)
        self.f_size.setValue(s.diameter_degrees)
        self.f_sf.setValue(s.spatial_frequency_cpd)
        self.f_ori.setValue(s.orientation_degrees)
        self.f_maxc.setValue(s.zest.max_contrast)
        self.f_minc.setValue(s.zest.min_contrast)
        self.f_time.setValue(s.stimulus_ms)
        self.f_fix_ms.setValue(s.fixation_ms)
        self.f_window.setValue(s.response_window_ms)
        self.f_iti_c.setValue(s.iti_ms[0])
        self.f_iti_r.setValue(s.iti_ms[1] - s.iti_ms[0])
        self.f_bg.setValue(s.background_cd_m2 if s.background_cd_m2 > 0 else 10.0)
        self.f_dither.setChecked(s.dithering)
        self.f_procedure.setCurrentIndex(STRATEGIES.index(s.strategy))
        if self.f_grid.findData(s.extent) < 0:          # a grid from older settings
            self.f_grid.addItem(EXTENT_NAMES.get(s.extent, s.extent) + "  (older settings)",
                                s.extent)
        self.f_grid.setCurrentIndex(max(0, self.f_grid.findData(s.extent)))
        self.f_fix_colour.setCurrentText(s.fixation_colour)
        self.f_fix_mon.setCurrentText(next((k for k, v in FIX_CHOICES.items()
                                            if v == s.fixation_monitoring), "Blindspot"))
        self.f_key_answer.setCurrentText(s.answer_key)
        self.f_key_pause.setCurrentText(s.pause_key)
        self.f_key_cancel.setCurrentText(s.cancel_key)
        self.f_pilot.setChecked(s.pilot_mode)
        self._loading = False
        self._refresh()

    def _read(self, *_) -> None:
        if self._loading:
            return
        d = settings_to_dict(self.settings)
        d.update(
            eye="R" if self.f_eye.currentIndex() == 0 else "L",
            screen_width_mm=self.f_width.value(), viewing_distance_mm=self.f_distance.value(),
            screen_height_mm=self.f_height.value(),
            diameter_degrees=self.f_size.value(), spatial_frequency_cpd=self.f_sf.value(),
            orientation_degrees=self.f_ori.value(), stimulus_ms=self.f_time.value(),
            fixation_ms=self.f_fix_ms.value(), response_window_ms=self.f_window.value(),
            iti_ms=(self.f_iti_c.value(), self.f_iti_c.value() + self.f_iti_r.value()),
            background_cd_m2=self.f_bg.value(), dithering=self.f_dither.isChecked(),
            strategy=STRATEGIES[self.f_procedure.currentIndex()],
            extent=self.f_grid.currentData() or APP_EXTENTS[0],
            fixation_colour=self.f_fix_colour.currentText(),
            fixation_monitoring=FIX_CHOICES.get(self.f_fix_mon.currentText(), FIX_BLIND_SPOT),
            answer_key=self.f_key_answer.currentText(), pause_key=self.f_key_pause.currentText(),
            cancel_key=self.f_key_cancel.currentText(), pilot_mode=self.f_pilot.isChecked())
        d["zest"] = dict(d["zest"], max_contrast=self.f_maxc.value(),
                         min_contrast=min(self.f_minc.value(), self.f_maxc.value() / 2))
        try:
            self.settings = settings_from_dict(d)
        except ValueError:
            pass
        self._refresh()

    # -- derived displays ------------------------------------------------------------------

    def problems(self) -> List[str]:
        out = []
        if self.patient is None:
            out.append("Choose a patient (Step 1: New or Existing).")
        if self.settings.screen_width_mm <= 0:
            out.append("Enter the measured screen width (Step 2).")
        else:
            w, h = self.monitor_pixels()
            p = fit_problem(self.settings, w, h)
            if p:
                out.append("Step 2: " + p)
        if (FIX_TRACKER in (self.settings.fixation_monitoring, self.fixation_check())
                and not 500.0 <= self.settings.viewing_distance_mm <= 800.0):
            out.append("Step 2: the eye tracker (Tobii Pro Fusion) works only 50-80 cm from the "
                       "eye; the viewing distance is "
                       f"{self.settings.viewing_distance_mm / 10:.0f} cm. Use a grid that fits "
                       "at 50 cm or more (24-2 without top/bottom rows, or Aflah grid).")
        try:
            self.settings.validate()
        except Exception as e:                         # noqa: BLE001 -- shown to the user
            out.append(str(e))
        if self.test != "block1":
            try:
                if self.test == "freqcheck":
                    fc.freqcheck_settings(self.freqcheck, block1_folder="later").validate()
                elif self.block2_kind == "flicker":
                    fl.flicker_settings(self.flicker).validate()
                else:
                    b2.block2_settings(self.block2).validate()
            except (SessionError, TypeError, ValueError) as e:
                out.append(f"{'Freqcheck' if self.test == 'freqcheck' else 'Block 2'} "
                           f"settings: {e}")
            if ((self.block2_kind == "flicker" or self.test == "freqcheck")
                    and self.current_flat_field() is None):
                out.append(fl.FLAT_FIELD_NEEDED)
            if self.test in ("block3", "all") and self.block2_kind != "flicker":
                out.append("Block 3 exists only with the flicker test: choose it in "
                           "Block 2 settings.")
            if self.continue_choice:
                try:
                    cs, _ = fl.continue_settings(self.continue_choice)
                    if self.patient is not None and (cs.participant_id != self.patient.id
                                                     or cs.eye != self.settings.eye):
                        out.append(f"Continue: that run is {cs.participant_id}, {cs.eye} eye; "
                                   f"the app is on {self.patient.id}, {self.settings.eye} eye.")
                except SessionError as e:
                    out.append(f"Continue: {e}")
            elif (self.test in ONLY_TESTS and self.patient is not None
                    and self.block1_run() is None):
                out.append(f"{'Freqcheck' if self.test == 'freqcheck' else 'Block 2/3 only'}: "
                           f"no finished Block 1 run for {self.patient.id}, "
                           f"{self.settings.eye} eye. Run Block 1 first, or choose a Block 1 "
                           "run (Step 4).")
        return out

    def _settings_label(self) -> str:
        """The settings name, marked when the values no longer are the named ones."""
        name = self.settings_name
        src = self._source_values
        if src is None:
            return f"{name} (last used, edited)" if name not in ("(defaults)", "(last used)") else name
        d = settings_to_dict(self.settings)
        for k, val in src.items():
            if k == "zest" and isinstance(val, dict):
                d["zest"] = dict(d["zest"], **val)
            elif k != "participant_id":
                d[k] = val
        try:
            same = settings_to_dict(settings_from_dict(d)) == settings_to_dict(self.settings)
        except (TypeError, ValueError):
            same = False
        return name if same else f"{name} (edited)"

    @staticmethod
    def _ft_step_warning(s) -> str:
        """Shown in the procedure line when the Full Threshold steps are not 4/2/4."""
        steps = (s.ft_coarse_step_db, s.ft_fine_step_db, s.ft_retest_db)
        problem = ft_step_problem(*steps)
        if problem:
            return "   WARNING: " + problem + " A test will not start."
        if tuple(steps) != FT_STANDARD_STEPS_DB:
            return ("   NOTE: not the standard "
                    + "/".join(f"{v:g}" for v in FT_STANDARD_STEPS_DB) + " dB steps")
        return ""

    def _table_text(self) -> str:
        if not self.prior_table_file.exists():
            return "none yet (run pilots, then build it)"
        t = PriorTable.load(self.prior_table_file)
        return f"{t.source} - {'not used (pilot mode)' if self.settings.pilot_mode else 'used'}"

    def _refresh(self) -> None:
        if not hasattr(self, "f_summary") or not hasattr(self, "f_preview"):
            return
        self.f_settings.setText(self._settings_label())
        s = self.settings
        w, h = self.monitor_pixels()
        self.f_res_x.setText(str(w))
        self.f_res_y.setText(str(h))
        self.f_height.setToolTip(f"Measured / reported height. From the width and the aspect "
                                 f"ratio it would be {s.screen_width_mm * h / w:.1f} mm; the "
                                 "smaller is used for the fit check." if w else "")
        if s.screen_width_mm > 0 and w:
            hx, hy = field_half_degrees(s, w, h)
            self.f_field_x.setText(f"{2 * hx:.2f}")
            self.f_field_y.setText(f"{2 * hy:.2f}")
            p = fit_problem(s, w, h)
            self.fit_label.setText("The grid fits on this screen." if not p else "THE GRID DOES NOT FIT: " + p)
            self.fit_label.setStyleSheet("color: %s;" % ("#0F6E56" if not p else "#A32D2D"))
        else:
            self.fit_label.setText("Enter the measured visible width of this screen.")
            self.fit_label.setStyleSheet("color: #A32D2D;")
        scale = self.current_scale()
        self.f_scale_name.setText(scale.name if scale else store.UNCALIBRATED)
        self.f_bg_scale.setText(self.f_scale_name.text() + "  (same as stimulus)")
        self.f_flat_field.setText(self.flat_field_text())
        cal = self.calibration()
        bg_lum, bg_b = background_for(s, cal)
        self.f_bg_lum.setText(f"{bg_lum:.2f}" + ("" if cal.calibrated else " (assumed)"))
        self.f_bg_lum.setToolTip(f"Grey level RGB {round(bg_b * 255)}. "
                                 + ("Measured with the photometer scale." if cal.calibrated
                                    else "Assumed display (no photometer scale yet): "
                                    + cal.source))
        floor = 0.0 if s.dithering else minimum_renderable_contrast(cal, bg_lum)
        top = min(s.zest.max_contrast, cal.max_achievable_contrast(bg_lum))
        lo_c = max(floor, s.zest.min_contrast)
        self.f_db_min.setText(f"{to_db(top) + 0.0:.1f}")
        self.f_db_max.setText(f"{to_db(lo_c):.1f}")
        lum = bg_lum
        self.f_maxlum.setText(f"{lum * (1 + top):.2f}" + ("" if cal.calibrated else " (assumed)"))
        self.f_minlum.setText(f"{lum * (1 + lo_c):.3f}" + ("" if cal.calibrated else " (assumed)"))
        self.f_size_y.setText(f"{s.diameter_degrees:g}")
        self.grid_pane.set_settings(s)
        self.f_db_range.setText(f"{to_db(top) + 0.0:.1f} to {to_db(lo_c):.1f} dB"
                                f"   (contrast {top:.2f} to {lo_c:.4f})")
        self.f_sigma.setText(f"{s.diameter_degrees / 6:.3f}")
        self.f_spacing.setText("6 / 6" if s.extent.startswith("24-2") else "4 / 6")
        self._preview()
        self.f_proc_summary.setText(
            f"{strategy_label(s)};  pilot mode {'ON' if s.pilot_mode else 'off'};  "
            + (f"steps {s.ft_coarse_step_db:g} then {s.ft_fine_step_db:g} dB, stop after 2 "
               f"reversals, second staircase if > {s.ft_retest_db:g} dB from the start"
               + (", blind-neighbour start ON (not in the published method)"
                  if s.ft_blind_neighbour_start else "")
               + self._ft_step_warning(s)
               if s.strategy == FULL_THRESHOLD else
               (f"stop: SITA Fast (seed points SD < {s.zest.sd_stop:.2f} log10)"
                if s.strategy == SITA_FAST else f"stop at SD < {s.zest.sd_stop:.2f} log10")
               + f", {s.zest.min_trials}-{s.zest.max_trials} trials per location")
            + ";  catch: blank "
            f"{100 * s.p_blank:.0f}%, strong {100 * s.p_high:.0f}%, blind spot "
            f"{100 * s.p_blind_spot:.0f}%;  normal table: {self._table_text()}")
        kept, _ = grid_points(s)
        p = self.patient
        lines = [
            f"Patient            {p.id if p else '(none)'}{('  ' + p.name) if p and p.name else ''}"
            f"{('  [' + p.group + ']') if p and p.group else ''}",
            f"Tested eye         {s.eye}   -> cover the {'LEFT' if s.eye == 'R' else 'RIGHT'} eye",
            f"Correction         "
            + (correction_text(p.correction_for(s.eye)) or "(not recorded)" if p else "-")
            + (f"   NOTE: {p.presbyopia_hint()}" if p and p.presbyopia_hint() else ""),
            f"Settings           {self._settings_label()}",
            f"Screen             {w}x{h} px, {s.screen_width_mm:.0f} mm wide",
            f"Patient distance   {s.viewing_distance_mm:.0f} mm",
            f"Luminance scale    {self.f_scale_name.text()}",
            f"Flat-field         {self.flat_field_text()}",
            f"Stimulus           Gabor {s.diameter_degrees:g}°, {s.spatial_frequency_cpd:g} c/°, "
            f"{s.orientation_degrees:g}°, {s.stimulus_ms:.0f} ms",
            f"Contrast           {s.zest.min_contrast:g} to {s.zest.max_contrast:g}",
            _range_line(s, cal),
            f"Timing             + {s.fixation_ms:.0f} ms, answer <= {s.response_window_ms:.0f} ms"
            + (", adaptive" if s.adaptive_window else ""),
            f"Interval           {s.iti_ms[0]:.0f} + 0-{s.iti_ms[1] - s.iti_ms[0]:.0f} ms",
            f"Background         {self.f_bg_lum.text()} cd/m2"
            + (", dithered" if s.dithering else ""),
            f"Stimuli            {EXTENT_NAMES.get(s.extent, s.extent)}: {len(kept)} tested",
            f"Fixation           {s.fixation_colour} +, check: "
            + ("none (no eye tracker test)" if self.no_tracker else self.fixation_check()),
            f"Keys               {s.answer_key} / {s.pause_key} / {s.cancel_key}",
            f"Procedure          {strategy_label(s)}, pilot mode "
            f"{'ON' if s.pilot_mode else 'off'}, practice trials {s.practice_trials}",
            f"Normal table       {self._table_text()}",
        ]
        test_name = test_label(self.test, self.no_tracker)
        lines.append(f"Test               {test_name}"
                     + (f" ({self.block2_text()})" if self.test != "block1" else ""))
        b1_sf = self._block1_sf() if self.test != "block1" else None
        b2_sf = self._b2_sf()
        if b1_sf is not None and abs(b1_sf - b2_sf) > 1e-9:
            lines.append(f"NOTE               Block 2 stripes {b2_sf:g} c/° differ from Block 1's "
                         f"{b1_sf:g} c/°: Block 1's thresholds were measured with {b1_sf:g}")
        if self.continue_choice:
            lines.append(f"CONTINUE           {pathlib.Path(self.continue_choice).name} "
                         "(the stopped run's own settings and Block 1 map)")
            lines = [x for x in lines if not x.startswith(("Procedure ", "Normal table "))]
        elif self.test in ONLY_TESTS:
            run = self.block1_run()
            lines.append(f"Block 1 run        {run.name if run else '(none found)'}"
                         + (" (chosen by hand)" if self.block1_choice else " (latest finished)"))
            lines = [x for x in lines if not x.startswith(("Procedure ", "Normal table "))]
        blk2 = self.test != "block1"
        self.b_block2.setEnabled(blk2)
        self.b_block1_run.setEnabled(self.test in ONLY_TESTS and not self.continue_choice)
        for w in (self.f_procedure, self.b_proc_settings, self.f_pilot):
            w.setEnabled(self.test not in ONLY_TESTS)
        # Lab, 10 Dec: show a block button only when it applies (greyed-out buttons made
        # the section look cluttered), and pilot mode only for the ZEST procedures (Full
        # Threshold starts from its own growth pattern: pilot mode does nothing there).
        self.b_block2.setVisible(blk2)
        self.b_block1_run.setVisible(self.test in ONLY_TESTS)
        self.b_block2.setText("Freqcheck settings…" if self.test == "freqcheck"
                              else "Block 2 settings…")
        self.b_continue.setVisible(blk2 and self.test != "freqcheck")
        pilot_used = self.settings.strategy != FULL_THRESHOLD and self.test not in ONLY_TESTS
        self.f_pilot.setVisible(pilot_used)
        self.l_pilot.setVisible(pilot_used)
        problems = self.problems()
        if problems:
            lines += ["", "BEFORE YOU CAN START:"] + ["  - " + x for x in problems]
        self.f_summary.setPlainText("\n".join(lines))
        running = self.process is not None
        self.start_button.setEnabled(not problems and not running)
        self.b_repeat.setEnabled(self.last_session is not None and not running and not problems)
        for b in (self.b_show, self.b_save):
            b.setEnabled(self.last_session is not None and not running)

    def _preview(self) -> None:
        s = self.settings
        ppd = 200.0 / max(s.diameter_degrees, 0.5)
        cal = self.calibration()
        mean, _ = background_for(s, cal)
        g = GaborParameters(s.diameter_degrees, s.spatial_frequency_cpd, s.orientation_degrees,
                            0.0, s.diameter_degrees / 6.0, mean,
                            min(0.8, s.zest.max_contrast, cal.max_achievable_contrast(mean)))
        b = render_brightness(g, cal, ppd, ppd)
        img = np.ascontiguousarray((b * 255).astype(np.uint8))
        self._preview_bytes = img
        q = QImage(img.data, img.shape[1], img.shape[0], img.shape[1], QImage.Format.Format_Grayscale8)
        self.f_preview.setPixmap(QPixmap.fromImage(q).scaled(190, 190, Qt.AspectRatioMode.KeepAspectRatio))

    # -- presets and settings files ----------------------------------------------------------

    def apply_preset(self, index: int) -> None:
        if index <= 0:
            return
        p = self.presets[index - 1]
        self._apply_test(p)
        self._apply(p.settings)
        self.settings_name = p.name
        self._source_values = p.settings
        self.f_settings.setToolTip(p.description)
        if self.settings.screen_width_mm <= 0:
            QMessageBox.information(
                self, "Measure the screen",
                "This preset has no screen width yet. Measure the visible width of the monitor, "
                "enter it in Step 2, run the Screen check, then Save settings over this preset.")
        self._refresh()

    def load_settings(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load settings", str(self.presets_dir),
                                              "ReFreM settings (*.json)")
        if path:
            try:
                preset = store.load_settings_file(pathlib.Path(path))
            except (OSError, ValueError) as e:
                QMessageBox.warning(self, "Load settings", str(e))
                return
            self._apply_test(preset)
            self._apply(preset.settings)
            self.settings_name = preset.name
            self._source_values = preset.settings
            self.f_settings.setToolTip(preset.description)
            if self.settings.screen_width_mm <= 0:
                QMessageBox.information(
                    self, "Measure the screen",
                    "These settings have no screen width yet. Measure the visible width of the "
                    "monitor, enter it in Step 2, run the Screen check, then Save settings.")
            self._refresh()

    def save_settings(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save settings", str(self.presets_dir),
                                              "ReFreM settings (*.json)")
        if path:
            path = pathlib.Path(path).with_suffix(".json")
            name = path.stem.replace("_", " ")
            store.save_settings_file(path, name, "Saved from Specvis - ReFreM.",
                                     settings_to_dict(self.settings), test=self.test,
                                     block2=self._block2_saved())
            self.presets = store.list_presets(self.presets_dir)
            self.settings_name = name
            self._source_values = settings_to_dict(self.settings)
            self._refresh()

    def _apply_test(self, preset: store.Preset) -> None:
        """A preset's Test choice and Block 2 settings (old presets: Block 1 only, and
        Block 2's defaults)."""
        self.test = preset.test if preset.test in TESTS.values() else "block1"
        self.no_tracker = False
        self.block2 = b2.app_settings(preset.block2)
        self.block2_kind = block2_kind_of(preset.block2)
        self.flicker = fl.app_settings((preset.block2 or {}).get("flicker"))
        self.freqcheck = fc.app_settings((preset.block2 or {}).get("freqcheck"))
        self._show_test()

    def _block2_saved(self) -> dict:
        """Block 2 as presets and the last-used file keep it: the stripes test's settings,
        plus "kind" and the flicker test's settings."""
        return dict(b2.app_settings(self.block2), kind=self.block2_kind,
                    flicker=fl.app_settings(self.flicker),
                    freqcheck=fc.app_settings(self.freqcheck))

    def build_table(self) -> None:
        summaries = sorted(self.perimetry_dir.glob("*/summary.csv"))
        table, messages = build_prior_table(summaries) if summaries else (None, [])
        if not table or not table.entries:
            QMessageBox.information(self, "Normal table",
                                    "No valid ZEST (full) pilot-mode sessions to build "
                                    "from.\n\n" + "\n".join(messages))
            return
        table.save(self.prior_table_file)
        people = max(e.n_participants for e in table.entries.values())
        warn = ("\n\nFewer than 10 people: fine for testing the method, not yet a reliable "
                "normal table." if people < 10 else "")
        QMessageBox.information(self, "Normal table", f"{table.source}.\nUp to {people} people "
                                f"per location.{warn}\n\n" + "\n".join(messages))
        self._refresh()

    # -- running -----------------------------------------------------------------------

    def job(self) -> dict:
        d = settings_to_dict(self.settings)
        d["fixation_monitoring"] = self.fixation_check()
        d["participant_id"] = self.patient.id if self.patient else "unknown"
        d["correction"] = self.patient.correction_for(self.settings.eye) if self.patient else {}
        scale = self.current_scale()
        return {"settings": d, "screen": self.f_screen.currentIndex(),
                "fullscreen": self.f_fullscreen.isChecked(),
                "scale": dataclasses.asdict(scale) if scale else None,
                "flat_field": (dataclasses.asdict(self.current_flat_field())
                               if self.current_flat_field() else None),
                "test": self.test, "no_eye_tracker": self.no_tracker,
                "block2": b2.app_settings(self.block2),
                "block2_kind": self.block2_kind, "flicker": fl.app_settings(self.flicker),
                "freqcheck": fc.app_settings(self.freqcheck),
                "block1_folder": (self.block1_choice or "") if self.test in ONLY_TESTS else "",
                "continue_folder": (self.continue_choice or "")
                if self.test in ONLY_TESTS else ""}

    def _write_job(self) -> pathlib.Path:
        path = self._job_dir / "job.json"
        path.write_text(json.dumps(self.job(), indent=2), encoding="utf-8")
        result = path.with_suffix(".result.json")
        if result.exists():
            result.unlink()
        return path

    def screen_check(self) -> None:
        if self.settings.screen_width_mm <= 0:
            QMessageBox.information(self, "Screen check", "Enter the screen width first.")
            return
        self._launch("check", self._write_job(), lambda code: None)

    def start_test(self) -> None:
        problems = self.problems()
        if problems:
            QMessageBox.warning(self, "Cannot start", "\n".join(problems))
            return
        notes = study_value_notes(self.settings) if self.test in ("block1", "both", "all") \
            else []
        if notes and QMessageBox.question(
                self, "Not the study's stimulus",
                "Block 1 is not set to the study's values:\n\n" + "\n".join(notes) +
                "\n\nLoad the preset \"ReFreM study\" to use the study's values. Start anyway?") \
                == QMessageBox.StandardButton.No:
            return
        self._save_last()
        job_path = self._write_job()
        what = {"block1": "Block 1", "both": "Block 1 + Block 2", "block2": "Block 2",
                "block3": "Block 3", "freqcheck": "Freqcheck", "all": "Blocks 1 + 2 + 3"}[self.test]
        if self.no_tracker:
            what += " (no eye tracker)"
        if self.continue_choice:
            what = f"Continuing {what}"
        self.status.setText(f"{what} running on the stimulus screen: {self.patient.id}, "
                            f"{self.settings.eye} eye ...")
        self.log.clear()
        self._clock_start = time.monotonic()
        self._timer.start(1000)
        self.state_circle.setText("Running")
        self.state_circle.setStyleSheet("background: #00AAFF;")
        self.busy.setRange(0, 0)
        self._launch("test", job_path, lambda code: self._test_finished(job_path))

    def _launch(self, mode: str, job_path: pathlib.Path, on_done: Callable[[int], None]) -> None:
        """Run the stimulus process. Tests replace this with an in-process runner."""
        proc = QProcess(self)
        proc.setWorkingDirectory(str(PYTHON_DIR))
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(lambda: self.log.appendPlainText(
            bytes(proc.readAllStandardOutput()).decode(errors="replace").rstrip()))

        def finished(code, _status):
            self.process = None
            self._refresh()
            on_done(code)

        proc.finished.connect(finished)
        self.process = proc
        self._refresh()
        proc.start(sys.executable, [str(PYTHON_DIR / "run_test_process.py"), mode, str(job_path)])

    def _test_finished(self, job_path: pathlib.Path) -> None:
        self._timer.stop()
        self.busy.setRange(0, 1)
        self.state_circle.setText("Done")
        self.state_circle.setStyleSheet("background: #33CC33;")
        try:
            result = json.loads(job_path.with_suffix(".result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.status.setText("The test ended without a result (see the log).")
            return
        if "error" in result:
            self.status.setText("Could not run: " + result["error"])
            QMessageBox.warning(self, "Could not run", result["error"])
            return
        self.last_result = result
        self.continue_choice = None
        b2_folder = result.get("block2_folder")
        b3_folder = result.get("block3_folder")
        notes = []
        for b in (2, 3):
            if result.get(f"block{b}_skipped"):
                notes.append(result[f"block{b}_skipped"])
            if result.get(f"block{b}_error"):
                notes.append(f"Block {b} could not run: {result[f'block{b}_error']}")
            if result.get(f"block{b}_aborted"):
                notes.append(f"Block {b} was stopped early: what was done is saved and "
                             "mapped. Use 'Continue stopped block' to go on later.")
        note = "\n".join(notes)
        if "folder" not in result:                    # Block 2 or 3 only
            folder = result.get("freqcheck_folder") or b3_folder or b2_folder
            if result.get("freqcheck_aborted"):
                note = "Freqcheck was stopped early: what was done is saved."
            if not folder:
                self.status.setText("The block ended without a result (see the log).")
                return
            self.status.setText(f"Saved automatically: {folder}" + (f"\n{note}" if note else ""))
            self._refresh()
            self.show_block2_results(pathlib.Path(folder))
            return
        info = store.read_session(pathlib.Path(result["folder"]))
        if info is None:
            self.status.setText("Saved, but the session could not be read back.")
            return
        self.last_session = info
        self.status.setText(f"Saved automatically: {info.folder}"
                            + (f"\nBlock 2: {b2_folder}" if b2_folder else "")
                            + (f"\nBlock 3: {b3_folder}" if b3_folder else "")
                            + (f"\n{note}" if note else ""))
        self._refresh()
        if note:
            QMessageBox.information(self, "Blocks 2 and 3", note)
        if b2_folder or b3_folder or note:
            self.show_results(info, pathlib.Path(b2_folder) if b2_folder else None, note,
                              pathlib.Path(b3_folder) if b3_folder else None)
        else:
            self.show_results(info)

    def _other_eye(self, eye: str) -> None:
        """Same Test choice, other eye."""
        self.f_eye.setCurrentIndex(1 if eye == "R" else 0)
        self.block1_choice = None
        self.continue_choice = None
        # 19 Dec 2026 (Aflah): do not start straight away: go to Step 3 so the operator
        # loads / checks this eye's settings (Steps 3 and 4), then START.
        new = "LEFT" if eye == "R" else "RIGHT"
        QMessageBox.information(self, "Other eye",
                                f"{new} eye chosen. Check Steps 3 and 4 for this eye, then "
                                f"press START. (Cover the {'RIGHT' if eye == 'R' else 'LEFT'} "
                                "eye.)")
        self._go(2)

    def show_block2_results(self, folder: pathlib.Path) -> None:
        choice = Block2ResultsDialog(self, folder, self.settings.eye).exec()
        if choice == Block2ResultsDialog.OTHER_EYE:
            self._other_eye(self.settings.eye)
        elif choice == Block2ResultsDialog.REPEAT:
            self.start_test()

    def show_results(self, info: store.SessionInfo, block2_folder=None, note: str = "",
                     block3_folder=None) -> None:
        choice = ResultsDialog(self, info, offer_next=True, block2_folder=block2_folder,
                               block2_note=note, block3_folder=block3_folder).exec()
        if choice == ResultsDialog.OTHER_EYE:
            self._other_eye(info.eye)
        elif choice == ResultsDialog.REPEAT:
            self.start_test()

    def show_last_results(self) -> None:
        if self.last_session:
            self.show_results(self.last_session)

    def save_results(self) -> None:
        """Results are saved automatically; this copies the session somewhere else too."""
        if not self.last_session:
            return
        target = QFileDialog.getExistingDirectory(self, "Save results to (a copy)")
        if target:
            dest = pathlib.Path(target) / self.last_session.folder.name
            shutil.copytree(self.last_session.folder, dest, dirs_exist_ok=True)
            self.status.setText(f"Copied to {dest} (the original stays in python/output/).")

    # -- remembered between launches -----------------------------------------------------

    def _save_last(self) -> None:
        try:
            self.last_file.parent.mkdir(parents=True, exist_ok=True)
            self.last_file.write_text(json.dumps(dict(
                patient=self.patient.id if self.patient else None, scale=self.scale_id,
                flat_field=self.flat_field_id,
                screen=self.f_screen.currentIndex(), fullscreen=self.f_fullscreen.isChecked(),
                settings_name=self.settings_name, settings=settings_to_dict(self.settings),
                test=self.test, block2=self._block2_saved()),
                indent=2), encoding="utf-8")
        except OSError:
            pass

    def _load_last(self) -> None:
        try:
            last = json.loads(self.last_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._write()
            return
        try:
            self.settings, note = heal_ft_steps(settings_from_dict(last.get("settings", {})))
            if note:
                self.status.setText(note)
        except (TypeError, ValueError):
            pass
        self.scale_id = last.get("scale") if self.scales.get(last.get("scale") or "") else None
        if self.scale_id is None:
            self.scale_id = self._newest_measured_scale()
        ff = last.get("flat_field")
        self.flat_field_id = ff if ff and self.flat_maps.get(ff) else None
        self.settings_name = last.get("settings_name", "(last used)")
        # The name is remembered apart from the values: it counts as loaded only if the
        # preset of that name, applied now, would change nothing (_settings_label).
        named = next((q for q in self.presets if q.name == self.settings_name), None)
        self._source_values = named.settings if named else None
        self._apply_test(store.Preset("", "", {}, test=last.get("test", "block1"),
                                      block2=last.get("block2") or {}))
        if 0 <= last.get("screen", 0) < self.f_screen.count():
            self.f_screen.setCurrentIndex(last.get("screen", 0))
        self.f_fullscreen.setChecked(bool(last.get("fullscreen", True)))
        pid = last.get("patient")
        if pid:
            everyone = store.all_participants(self.people, store.list_sessions(self.perimetry_dir))
            self.patient = next((p for p in everyone if p.id == pid), None)
        self._show_patient()
        self._write()

    def closeEvent(self, event) -> None:
        if self.process is not None:
            QMessageBox.information(self, "Test running", "Finish or stop the test first.")
            event.ignore()
            return
        self._save_last()
        event.accept()


ERROR_LOG = store.DATA_DIR / "app_errors.log"


def log_error(text: str) -> None:
    try:
        ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
        with ERROR_LOG.open("a", encoding="utf-8") as f:
            f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}\n{text}")
    except OSError:
        pass


def install_error_handler(app) -> None:
    """PyQt6 ends the whole app (macOS "Python quit unexpectedly") on any Python error
    inside the window code unless sys.excepthook is replaced. This keeps the app
    running, writes the error to python/output/app_errors.log and says so."""
    import traceback

    def handler(kind, value, tb):
        text = "".join(traceback.format_exception(kind, value, tb))
        log_error(text)
        sys.__stderr__.write(text)
        try:
            QMessageBox.warning(None, "Something went wrong",
                                f"{kind.__name__}: {value}\n\nThe app is still running; any "
                                f"test data already saved is safe. Details were written to\n"
                                f"{ERROR_LOG}\n\nPlease send that file.")
        except Exception:                          # noqa: BLE001 -- never raise from here
            pass

    sys.excepthook = handler


def use_light_theme(app) -> None:
    """Specvis is white with dark text. Without this, a Mac in Dark Mode turns the
    default text white on the white pages (tab names, tick-box labels vanish)."""
    from PyQt6.QtGui import QPalette

    app.setStyle("Fusion")
    pal = QPalette()
    for role, colour in ((QPalette.ColorRole.Window, "#FFFFFF"),
                         (QPalette.ColorRole.WindowText, "#202020"),
                         (QPalette.ColorRole.Base, "#FFFFFF"),
                         (QPalette.ColorRole.AlternateBase, "#F0F0F0"),
                         (QPalette.ColorRole.Text, "#202020"),
                         (QPalette.ColorRole.Button, "#F0F0F0"),
                         (QPalette.ColorRole.ButtonText, "#202020"),
                         (QPalette.ColorRole.ToolTipBase, "#FFFFFF"),
                         (QPalette.ColorRole.ToolTipText, "#202020"),
                         (QPalette.ColorRole.Highlight, "#00AAFF"),
                         (QPalette.ColorRole.HighlightedText, "#FFFFFF"),
                         (QPalette.ColorRole.PlaceholderText, "#888780")):
        pal.setColor(role, QColor(colour))
    app.setPalette(pal)


def main() -> int:
    from PyQt6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    app.setApplicationName("Specvis - ReFreM")
    use_light_theme(app)
    install_error_handler(app)
    window = SpecvisWindow()
    window.show()
    return app.exec()
