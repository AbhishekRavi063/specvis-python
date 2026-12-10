"""Lab, 10 Dec 2026: the mouse wheel never changes a dropdown or a number box.

Scrolling over a closed dropdown (or a spin box) changed its value by accident, and some
changes (a preset, the grid, the scale) start slow work, so the app seemed to hang. With
this filter the wheel only scrolls an OPEN dropdown's list; choose by clicking or with the
keyboard.
"""
from __future__ import annotations

from PyQt6.QtCore import QEvent, QObject
from PyQt6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QDateEdit


class NoWheelOnClosedInputs(QObject):
    def eventFilter(self, obj, event) -> bool:              # noqa: N802 -- Qt's name
        if event.type() == QEvent.Type.Wheel and isinstance(
                obj, (QComboBox, QAbstractSpinBox, QDateEdit)):
            event.ignore()
            return True                                     # swallowed: nothing changes
        return False


_FILTER = None


def install() -> None:
    """Once per application: every dropdown and number box, also in later dialogs."""
    global _FILTER
    app = QApplication.instance()
    if app is None or _FILTER is not None:
        return
    _FILTER = NoWheelOnClosedInputs()           # no Qt parent: Python owns it
    app.installEventFilter(_FILTER)
    app.aboutToQuit.connect(lambda: app.removeEventFilter(_FILTER))
    import atexit

    def _remove() -> None:                      # before Python tears Qt down
        inst = QApplication.instance()
        if inst is not None:
            inst.removeEventFilter(_FILTER)
    atexit.register(_remove)
