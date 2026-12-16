"""Contrast dB: the one place the formula lives.

**dB = 10 x log10(1 / C)**, C the Michelson contrast of the patch (100 % contrast = 0 dB;
larger = fainter). Decided by Aflah, 8 Dec 2026, so Full Threshold reads like the
Humphrey's "4-2": a 4 dB step multiplies the contrast by 10^0.4 = 2.512, a 2 dB step by
10^0.2 = 1.585.

Before 8 Dec 2026 the app used 20 x log10(1 / C). The patches shown did not change, only
the numbers: an old dB value is **twice** a new one (old steps 8-4 = new 4-2; an old
24 dB threshold = 12 dB now). Old sessions, settings and normal tables are converted
where they are read (``OLD_DB_SCALE``); to compare an old results file by hand, divide
its dB values by 2.

This is still *contrast* dB, not the Humphrey's dB of light (a luminance ratio): the
step sizes and the second-staircase rule follow the Humphrey, the values themselves are
not comparable with Humphrey normal values.
"""

from __future__ import annotations

import math

#: dB per factor of 10 in contrast.
DB_SCALE = 10.0
#: What files saved before 8 Dec 2026 used.
OLD_DB_SCALE = 20.0
#: Written into results so a file always says which formula it used.
FORMULA = "contrast dB = 10*log10(1/Michelson contrast)"


def to_db(contrast: float) -> float:
    """Michelson contrast -> contrast dB (larger = fainter)."""
    return -DB_SCALE * math.log10(contrast)


def from_db(db: float) -> float:
    """Contrast dB -> Michelson contrast."""
    return 10.0 ** (-db / DB_SCALE)


def log10_to_db(log10_contrast: float) -> float:
    """log10 contrast -> dB."""
    return -DB_SCALE * log10_contrast


def db_to_log10(db: float) -> float:
    """dB -> log10 contrast."""
    return -db / DB_SCALE


#: Block 1 settings that hold dB values (perimetry.PerimetrySettings).
DB_SETTINGS = ("ft_coarse_step_db", "ft_fine_step_db", "ft_retest_db",
               # removed 16 Dec (probe block gone); still halved in old files, then ignored
               "blind_spot_probe_db_below_max")


def upgrade_settings(values: dict) -> dict:
    """Saved Block 1 settings (a full or partial dict) -> today's dB, tagged ``db_scale``.

    A dict without ``db_scale`` was saved before 8 Dec 2026, in 20 x log10: its dB values
    are halved, so the patches stay the same (old steps 8-4 -> 4-2). Returns a new dict;
    one already in today's dB comes back unchanged (apart from the tag)."""
    out = dict(values)
    old = float(values.get("db_scale", OLD_DB_SCALE))
    if old != DB_SCALE:
        for k in DB_SETTINGS:
            v = out.get(k)
            if isinstance(v, (list, tuple)):
                out[k] = [float(x) * DB_SCALE / old for x in v]
            elif v is not None:
                out[k] = float(v) * DB_SCALE / old
    out["db_scale"] = DB_SCALE
    return out
