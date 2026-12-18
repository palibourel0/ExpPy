"""Signals: acquisition groups of interleaved .bin files, read on demand.

Nothing is loaded in memory when a recording is opened. Each data file is mapped
(``numpy.memmap``) the first time it is read, and only the requested samples are
decoded. Disposition of a .bin: [s0c0 s0c1 ... s0cN-1 s1c0 ...], little-endian, after
`HeaderOffset` bytes.

Conversion to physical units (ADC2Real.m, generalised):

    phys = ((ADC - AdcZero) * AcquisitionRangeMax / 2**bits - Offset) / Gain
    (float32 files: phys = (value - Offset) / Gain)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

BYTES = {"int16": 2, "uint16": 2, "int24": 3, "uint24": 3, "int32": 4, "uint32": 4, "float32": 4}
ALIASES = {"bit24": "int24", "ubit24": "uint24", "bit16": "int16", "ubit16": "uint16",
           "bit32": "int32", "ubit32": "uint32", "single": "float32"}


def normalize_dtype(t: str, default: str = "uint16") -> str:
    t = (t or default).strip().lower()
    t = ALIASES.get(t, t)
    if t not in BYTES:
        raise ValueError(f"unsupported acquisition type: {t}")
    return t


def adc_bits(dtype: str) -> int:
    return 0 if dtype == "float32" else 8 * BYTES[dtype]


# --------------------------------------------------------------------------- files
@dataclass
class DataFile:
    """One .bin file placed on the time line of its group."""
    path: str
    tstart: datetime                 # ORIGINAL start time (TStart), never changed by a resynchronisation
    start_sample: int                # index of its first sample in the group
    n_samples: int                   # samples on the group grid
    shift: float = 0.0               # shift of this file alone (s), on top of the group's
    time_path: str = ""              # optional time file (float64 s since TStart, one per stored sample)
    n_stored: int = 0                # samples actually stored in the .bin
    _mm: np.ndarray | None = field(default=None, repr=False)
    _times: np.ndarray | None = field(default=None, repr=False)

    @property
    def end_sample(self) -> int:
        return self.start_sample + self.n_samples


def _count_samples(path: str, header: int, frame: int) -> int:
    return max(0, (os.path.getsize(path) - header) // frame)


# --------------------------------------------------------------------------- groups
class Group:
    """Acquisition group: channels interleaved in the same files, at one sampling rate."""

    def __init__(self, name: str, fs_nominal: float, n_chan: int, dtype: str, header_offset: int = 0,
                 scale: float = 1.0):
        self.name = name
        self.fs_nominal = float(fs_nominal)        # the logger's rate, as written in the .exp
        self.scale = float(scale or 1.0)           # drift correction (TimeScale), 1 = none
        self.fs = self.fs_nominal / self.scale     # effective rate on the recording time line
        self.n_chan = int(n_chan)
        self.dtype = normalize_dtype(dtype)
        self.header_offset = int(header_offset)
        self.files: list[DataFile] = []
        self.channels: list[Channel] = []
        self.shift = 0.0
        self.anchor: datetime | None = None
        self.scale_gaps = True
        self.link = ""
        self.recording = None                      # owning Recording (time parsing)

    # --- geometry ------------------------------------------------------------
    @property
    def n_samples(self) -> int:
        return max((f.end_sample for f in self.files), default=0)

    @property
    def duration(self) -> float:
        """Seconds from the recording start to the end of the last file."""
        return self.n_samples / self.fs

    def coverage(self) -> list[tuple[float, float]]:
        """Time intervals (s from the recording start) covered by the files."""
        return [(f.start_sample / self.fs, f.end_sample / self.fs) for f in self.files if f.n_samples]

    def _add_file(self, path: str, tstart: datetime, start_sample: int, shift: float = 0.0,
                  time_path: str = "") -> DataFile:
        frame = BYTES[self.dtype] * self.n_chan
        n = _count_samples(path, self.header_offset, frame)
        f = DataFile(path, tstart, start_sample, n, shift, time_path, n)
        if time_path and n:
            t = self._file_times(f)
            if len(t) != n:
                raise ValueError(f"{os.path.basename(time_path)}: {len(t)} times for {n} samples")
            f.n_samples = int(np.floor(float(t[-1]) * self.fs_nominal + 1e-9)) + 1
        self.files.append(f)
        self.files.sort(key=lambda x: x.start_sample)
        return f

    # --- decoding ------------------------------------------------------------
    def _map(self, f: DataFile) -> np.ndarray:
        if f._mm is None:
            if self.dtype in ("int24", "uint24"):
                f._mm = np.memmap(f.path, dtype=np.uint8, mode="r", offset=self.header_offset,
                                  shape=(f.n_stored, self.n_chan, 3))
            else:
                f._mm = np.memmap(f.path, dtype=np.dtype(self.dtype).newbyteorder("<"), mode="r",
                                  offset=self.header_offset, shape=(f.n_stored, self.n_chan))
        return f._mm

    def _file_times(self, f: DataFile) -> np.ndarray:
        if f._times is None:
            f._times = np.memmap(f.time_path, dtype="<f8", mode="r")
        return f._times

    def _stored(self, f: DataFile, cols, sel) -> np.ndarray:
        """Stored values at `sel` (slice or index array) for column(s) `cols`."""
        mm = self._map(f)
        if self.dtype not in ("int24", "uint24"):
            return np.asarray(mm[sel, cols])
        raw = np.asarray(mm[sel, cols])            # (..., 3) uint8
        v = raw[..., 0].astype(np.int32) | (raw[..., 1].astype(np.int32) << 8) | (raw[..., 2].astype(np.int32) << 16)
        if self.dtype == "int24":
            v = np.where(v >= 1 << 23, v - (1 << 24), v)
        return v

    def _read_file(self, f: DataFile, cols, a: int, b: int) -> np.ndarray:
        """Samples [a, b) local to the file, on the group grid."""
        if not f.time_path:
            return self._stored(f, cols, slice(a, b))
        # time file: regular virtual grid at the nominal rate, linear interpolation of the stored samples
        g = np.arange(a, b) / self.fs_nominal
        t = self._file_times(f)
        j0 = max(0, int(np.searchsorted(t, g[0], "right")) - 1)
        j1 = min(f.n_stored, int(np.searchsorted(t, g[-1], "left")) + 1)
        tt = np.asarray(t[j0:j1])
        raw = self._stored(f, cols, slice(j0, j1)).astype(np.float64)
        if raw.ndim == 1:
            return np.interp(g, tt, raw)
        return np.column_stack([np.interp(g, tt, raw[:, k]) for k in range(raw.shape[1])])

    def read_raw(self, cols, s0: int, s1: int) -> np.ndarray:
        """Raw values of samples [s0, s1) for one column (int) or several (list).
        Gaps (before, between, after files) are NaN; the result is then float64."""
        n = max(0, s1 - s0)
        multi = not np.isscalar(cols)
        pieces = []
        for f in self.files:
            a, b = max(s0, f.start_sample), min(s1, f.end_sample)
            if a < b:
                pieces.append((a - s0, self._read_file(f, cols, a - f.start_sample, b - f.start_sample)))
        if len(pieces) == 1 and pieces[0][0] == 0 and len(pieces[0][1]) == n:
            return pieces[0][1]
        out = np.full((n, len(cols)) if multi else (n,), np.nan)
        for pos, arr in pieces:
            out[pos:pos + len(arr)] = arr
        return out

    def __repr__(self):
        return (f"<Group {self.name!r}: {self.fs:g} Hz, {self.dtype}, {len(self.channels)} channels, "
                f"{len(self.files)} file(s), {self.duration / 3600:.2f} h>")


@dataclass
class Channel:
    """One recorded channel. physical = raw * factor + offset."""
    name: str
    group: Group
    column: int                      # column in the interleaved files
    unit: str = ""
    factor: float = 1.0
    offset: float = 0.0
    enabled: bool = True
    calibration: dict = field(default_factory=dict)   # values of the .exp (range, offset, gain, adc_zero)

    @property
    def fs(self) -> float:
        return self.group.fs

    @property
    def n_samples(self) -> int:
        return self.group.n_samples

    @property
    def duration(self) -> float:
        return self.group.duration

    def samples(self, s0: int = 0, s1: int | None = None, raw: bool = False) -> np.ndarray:
        """Samples [s0, s1) (indices on the group grid, 0 = recording start)."""
        s1 = self.n_samples if s1 is None else s1
        r = self.group.read_raw(self.column, s0, s1)
        if raw:
            return r
        out = r.astype(np.float32)
        out *= np.float32(self.factor)
        out += np.float32(self.offset)
        return out

    def read(self, t0=None, t1=None, *, duration=None, times: bool = False, raw: bool = False):
        """Same as Recording.read for this channel alone."""
        return self.group.recording.read(self, t0, t1, duration=duration, times=times, raw=raw)

    def __repr__(self):
        return f"<Channel {self.name!r} ({self.unit or '-'}) {self.fs:g} Hz, group {self.group.name!r}>"
