"""
The pulse columns the PID pipeline knows about, in ONE place.

Used by
  - scripts/data_prep/prepare_pid_data.py, prepare_data_burnsample*.py  which raw columns to store, and as what dtype
  - iceaggr.data.prepared_pid_dataset.PreparedPIDDataset                which stored columns to load
  - iceaggr.data.collators.make_collate_flat                            how to normalise them and where they go
  - scripts/train_pid.py                                                the model's input_dim

Every prepared pulse file has the four STANDARD columns first:
    time (= raw dom_time), charge, sensor_id (from string, dom_number), auxiliary (= 1 - hlc)
and optionally some EXTRA columns, stored under their raw names. Which extra columns a training run uses is
chosen in the config (data.extra_columns); the prepared folder must contain them.

Where an extra column ends up in the model input (one vector per DOM, see make_collate_flat):
    [x, y, z, n_pulses,  t1, q1, a1, <pulse extras of pulse 1>,  ...,  tK, qK, aK, <pulse extras of pulse K>,  <DOM extras>]
  - scope "pulse": the value changes from pulse to pulse -> one value in every one of the K pulse slots
  - scope "dom":   the value is the same for all pulses of a DOM in an event (checked on MC and on data)
                   -> stored once per DOM, at the END of the vector (cost: 1 input value instead of K)
Column 4 stays t1 (time of the first pulse), which the spacetime attention bias relies on.

Normalisation: every extra column is mapped to roughly [-1, 1] (like the standard columns: time -> (t - 1e4) / 3e4,
charge -> log10(q) / 3, aux -> aux - 0.5). The choices come from the value distributions of SplitInIcePulses in
oscNext level 3 (genie 141154, muongun 130000, noise 888003) and in the IC86 2011-2022 burn sample, measured 2026-12-22:

  width            MC: only 1, 2, 4, 5, 6, 7, 8 ns (HLC median 1, SLC median 8).
                   Data: 0.75 .. 16, ~3 % non-integer; in the EARLY burn-sample files SLC hits have width 16
                   (later files 8, like MC). -> log2, clamped to [1, 8] so the 16 of early data looks like MC:
                   (log2(clamp(w, 1, 8)) - 1.5) / 1.5  ->  1 ns = -1, 8 ns = +1.
  awtd             0/1; only ever 1 for HLC hits (MC and data alike)            -> awtd - 0.5
  rde              1.0 (standard DOM) or 1.35 (high-QE DeepCore DOM)            -> (rde - 1) / 0.35 - 0.5  (+-0.5)
  is_*_dom flags   -1 = not filled, 0 = no, 1 = yes                             -> flag / 2   (-0.5, 0, 0.5)
  constants        pmt_area 0.0444, dom_type 20, pmt_number 0                   -> mapped to 0 (they carry no information)

!! Check the warnings in the "note" of each column before you train with it (MC/data differences, flags that the
!! noise simulation never fills, and so on). The config files repeat them in short.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Sequence, Tuple

import numpy as np
import torch

# The four columns every prepared pulse file has, in this order (the collators rely on the positions 0..3).
STANDARD_COLUMNS: Tuple[str, ...] = ("time", "charge", "sensor_id", "auxiliary")

# Values per pulse slot from the standard columns (time, charge, aux) and per DOM before the pulses (x, y, z, n).
_PULSE_SLOT_STANDARD = 3
_DOM_HEAD = 4


@dataclass(frozen=True)
class ExtraColumn:
    scope: str                                         # "pulse" or "dom"
    store_dtype: type                                  # dtype in the prepared parquet files
    normalise: Callable[[torch.Tensor], torch.Tensor]  # raw value -> model input (float tensor in, float tensor out)
    note: str


EXTRA_COLUMNS: Dict[str, ExtraColumn] = {
    "width": ExtraColumn(
        "pulse", np.float32,
        lambda x: (torch.log2(x.clamp(1.0, 8.0)) - 1.5) / 1.5,
        "pulse width [ns]. MC/data DIFFER: early burn-sample data has SLC width 16 (clamped to 8) and ~3 % "
        "non-integer widths that MC never has. Check MC/data agreement of the PID output when you use it."),
    "awtd": ExtraColumn(
        "pulse", np.int8,
        lambda x: x - 0.5,
        "1 = pulse from the ATWD digitiser (only HLC hits). Consistent between MC and data."),
    "rde": ExtraColumn(
        "dom", np.float16,
        lambda x: (x - 1.0) / 0.35 - 0.5,
        "relative DOM efficiency: 1.0 or 1.35 (high-QE DeepCore DOMs). Fixed per sensor; consistent MC/data."),
    "is_saturated_dom": ExtraColumn(
        "dom", np.int8,
        lambda x: x / 2.0,
        "-1 not filled / 0 / 1. Almost always -1. Filled (0/1) for 0.4 % of genie pulses, 0 % of muongun and noise, "
        "0.01 % of data: mostly tells neutrino MC apart, NOT physics. Not recommended."),
    "is_errata_dom": ExtraColumn(
        "dom", np.int8,
        lambda x: x / 2.0,
        "-1 not filled / 0 / 1. Filled for 8.8 % of genie, 0.9 % of muongun, 0 % of noise, 2 % of data pulses. "
        "The noise simulation NEVER fills it, so 'filled' alone means 'not noise' in MC: a simulation artefact "
        "the model will learn. Not recommended."),
    "is_bright_dom": ExtraColumn(
        "dom", np.int8,
        lambda x: x / 2.0,
        "always -1 (never filled) in MC and data: carries no information."),
    "is_bad_dom": ExtraColumn(
        "dom", np.int8,
        lambda x: x / 2.0,
        "always -1 (never filled) in MC and data: carries no information."),
    "pmt_area": ExtraColumn(
        "dom", np.float16,
        lambda x: x / 0.0444 - 1.0,
        "always 0.0444 in MC and data: carries no information."),
    "dom_type": ExtraColumn(
        "dom", np.int8,
        lambda x: (x - 20.0) / 20.0,
        "always 20 (IceCube DOM) in MC and data: carries no information."),
    "pmt_number": ExtraColumn(
        "dom", np.int8,
        lambda x: x,
        "always 0 in MC and data: carries no information."),
}

# Raw columns that can NOT be chosen as extra columns, and why.
NOT_SELECTABLE: Dict[str, str] = {
    "event_no": "event identifier, not a feature",
    "dom_time": "already a standard column (time)",
    "charge": "already a standard column",
    "hlc": "already a standard column (auxiliary = 1 - hlc)",
    "string": "already in sensor_id (and in x, y, z from the geometry)",
    "dom_number": "already in sensor_id (and in x, y, z from the geometry)",
    "dom_x": "already in every DOM vector (from the geometry file)",
    "dom_y": "already in every DOM vector (from the geometry file)",
    "dom_z": "already in every DOM vector (from the geometry file)",
    "event_time": "event date (MJD): MC uses fixed dates (genie/muongun ~56784, noise ~56658), data the real ones "
                  "-> it would identify the sample, not the particle",
}

ALL_EXTRA_COLUMNS: Tuple[str, ...] = tuple(EXTRA_COLUMNS)


def check_extra_columns(extra_columns: Sequence[str]) -> Tuple[str, ...]:
    """Validate a list of extra column names (from a config or the command line); return it as a tuple."""
    cols = tuple(extra_columns or ())
    for c in cols:
        if c in NOT_SELECTABLE:
            raise ValueError(f"extra column '{c}' cannot be used: {NOT_SELECTABLE[c]}")
        if c not in EXTRA_COLUMNS:
            raise ValueError(f"unknown extra column '{c}'. Known: {', '.join(ALL_EXTRA_COLUMNS)}")
    if len(set(cols)) != len(cols):
        raise ValueError(f"extra columns listed twice: {list(cols)}")
    return cols


def split_by_scope(extra_columns: Sequence[str]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """(pulse-scope columns, dom-scope columns), each in the order of extra_columns."""
    cols = check_extra_columns(extra_columns)
    return (tuple(c for c in cols if EXTRA_COLUMNS[c].scope == "pulse"),
            tuple(c for c in cols if EXTRA_COLUMNS[c].scope == "dom"))


def flat_input_dim(max_pulses_per_dom: int, extra_columns: Sequence[str] = ()) -> int:
    """Length of one DOM vector built by make_collate_flat: 4 + K * (3 + n_pulse_extras) + n_dom_extras."""
    pulse_cols, dom_cols = split_by_scope(extra_columns)
    return _DOM_HEAD + max_pulses_per_dom * (_PULSE_SLOT_STANDARD + len(pulse_cols)) + len(dom_cols)


def to_store_dtype(name: str, values: np.ndarray) -> np.ndarray:
    """Raw column values -> the compact dtype they are stored with (NaN -> 0 first, like hlc)."""
    v = np.asarray(values)
    if v.dtype.kind == "f":
        v = np.nan_to_num(v)
    dt = EXTRA_COLUMNS[name].store_dtype
    return np.rint(v).astype(dt) if np.dtype(dt).kind == "i" else v.astype(dt)
