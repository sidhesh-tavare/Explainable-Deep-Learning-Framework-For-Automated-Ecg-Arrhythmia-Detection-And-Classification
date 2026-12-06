"""Project-wide constants and paths.

Everything that the report states as a fixed design choice lives here, so the
code, the report and the viva answers stay consistent. Change a value here only
together with the report wording (see CLAUDE.md, "Sources of truth").
"""
from __future__ import annotations

import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths. Environment variables override the defaults, so the same code runs
# locally and on Kaggle (where inputs are read-only under /kaggle/input and
# outputs must go to /kaggle/working).
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("ECGXAI_DATA_DIR", ROOT / "data"))
RAW_DIR = Path(os.environ.get("ECGXAI_RAW_DIR", DATA_DIR / "raw" / "mitdb"))
PROCESSED_DIR = Path(os.environ.get("ECGXAI_PROCESSED_DIR", DATA_DIR / "processed"))
BEATS_NPZ = Path(os.environ.get("ECGXAI_BEATS_NPZ", PROCESSED_DIR / "mitdb_beats.npz"))
RESULTS_DIR = Path(os.environ.get("ECGXAI_RESULTS_DIR", ROOT / "results"))

# ----------------------------------------------------------------------------
# Signal settings (MIT-BIH Arrhythmia Database)
# ----------------------------------------------------------------------------
FS = 360                      # Hz, MIT-BIH sampling rate
LEAD = "MLII"                 # modified limb lead II
BANDPASS = (0.5, 40.0)        # Hz, removes baseline wander (<0.5) and high-frequency noise / mains (>40)
FILTER_ORDER = 2              # Butterworth order; filtfilt doubles the effective order and gives zero phase

# Beat window around the annotated R peak: 90 samples before + 162 after = 252 samples
# = -250 ms ... +450 ms. This covers the P [-250,-80] ms, QRS [-50,+50] ms and
# T [+100,+400] ms windows that the report fixes for the explanation checks (Objective 3).
WIN_BEFORE = 90
WIN_AFTER = 162
WIN_LEN = WIN_BEFORE + WIN_AFTER   # 252
LOCAL_RR_BEATS = 10                # beats averaged for the "local RR" feature

# Region windows (ms, relative to the R peak); used later by the region-share check.
REGIONS_MS = {"P": (-250, -80), "QRS": (-50, 50), "T": (100, 400)}

# ----------------------------------------------------------------------------
# Labels: AAMI EC57 grouping, four classes. Q (unclassifiable / paced fusion)
# is dropped because it is tiny once the paced records are removed.
# ----------------------------------------------------------------------------
CLASSES = ["N", "S", "V", "F"]
AAMI_MAP = {
    # N: normal, bundle-branch blocks, escape beats
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    # S: supraventricular ectopic
    "A": "S", "a": "S", "J": "S", "S": "S",
    # V: ventricular ectopic
    "V": "V", "E": "V",
    # F: fusion of ventricular and normal
    "F": "F",
}
# All symbols that mark a heartbeat (used for RR intervals, even if the beat itself is dropped).
BEAT_SYMBOLS = set(AAMI_MAP) | {"/", "f", "Q"}

PACED_RECORDS = [102, 104, 107, 217]

# de Chazal et al. (2004) inter-patient split; also in Study Guide section 1.9.
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122,
       124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210,
       212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
ALL_RECORDS = sorted(DS1 + DS2)    # 44 non-paced records

SEED = 42
