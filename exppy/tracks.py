"""Events: scoring tracks of a recording.

Three kinds, all with times in seconds from the recording start:

* StateTrack  — a code every 1/rate s, scored by epochs (hypnogram, behaviour...);
* EventTrack  — intervals [start, end) with a code (glides, micro-arousals...);
* MarkerTrack — instants with a code.

Sources read:
* SnooPy tracks (``Events/*.tsv``: ``# PySleep epochs 1|2``, ``events 1``, ``markers 1``,
  hypnodensity ``.density.tsv`` or old float32 binary);
* SlipAnalysis hypnograms ``.H`` (binary, one value every 1/rate s);
* SlipAnalysis event files ``.mat`` (``Data.Event.Deb / End / Type``, v5 or v7.3).
"""
from __future__ import annotations

import csv
import io
import os
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from ._util import localize, tz

FORMAT_TAG = "PySleep"                       # historical name kept in SnooPy file headers
_HEADER_KEYS = {"name", "recording", "source", "linked", "tstart", "display", "allow_overlap", "epoch",
                "rate", "default", "dtype", "density", "density_codes"}


@dataclass
class State:
    code: int
    label: str
    key: str = ""
    color: str = "#808080"
    description: str = ""
    category: str = ""


# --------------------------------------------------------------------------- base
class Track:
    kind = ""

    def __init__(self, name: str, states=None):
        self.name = name
        self.states: list[State] = list(states or [])
        self.path = ""                   # file the track was read from
        self.source = ""                 # original file of an import (informative)
        self.recording_id = ""           # <Id> of the owning .exp (SnooPy tracks)
        self.link = ""                   # source it follows in SnooPy (group:<name>...)
        self.meta: dict = {}             # other header lines

    @property
    def labels(self) -> dict:
        """{code: label}"""
        return {s.code: s.label for s in self.states}

    def code_of(self, label: str) -> int:
        for s in self.states:
            if s.label == label:
                return s.code
        raise KeyError(f"track {self.name!r} has no state {label!r} (states: "
                       + ", ".join(f"{s.code}={s.label}" for s in self.states) + ")")

    def _codes(self, code=None, label=None) -> set | None:
        if code is None and label is None:
            return None
        out = set()
        for c in np.atleast_1d(code if code is not None else []):
            out.add(int(c))
        for lab in ([label] if isinstance(label, str) else (label or [])):
            out.add(self.code_of(lab))
        return out

    def _label_array(self, codes) -> np.ndarray:
        lab = self.labels
        return np.array([lab.get(int(c), str(int(c))) for c in codes], dtype=object)


def _require_pandas():
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("to_frame() needs pandas:  python -m pip install pandas") from exc
    return pd


# --------------------------------------------------------------------------- states
class StateTrack(Track):
    """Code every 1/rate s from `start` (s from the recording start). `covered` marks the
    values inside a recorded / scored span; outside, `values` holds `default`."""
    kind = "states"

    def __init__(self, name, states=None, epoch=30.0, rate=1.0, default=0):
        super().__init__(name, states)
        rate = float(rate)
        n = round(1 / rate) if rate > 0 else 0
        if n and abs(1 / rate - n) < 1e-5 * n:            # 1/30 rounded by an old version (0.0333333)
            rate = 1 / n
        self.rate = rate
        self.epoch = float(epoch)
        self.default = int(default)
        self.start = 0.0                                   # s from the recording start of values[0]
        self.start_time: datetime | None = None
        self.values = np.zeros(0, np.int32)
        self.covered = np.zeros(0, bool)
        self.density: np.ndarray | None = None             # (n, k) float32 probabilities (hypnodensity)
        self.density_codes: list[int] = []
        self.problems: list[str] = []

    def __len__(self):
        return len(self.values)

    @property
    def end(self) -> float:
        return self.start + len(self.values) / self.rate

    def times(self) -> np.ndarray:
        """Time (s from the recording start) of each value."""
        return self.start + np.arange(len(self.values)) / self.rate

    def at(self, t, no_data: int = -1) -> np.ndarray:
        """Code at time(s) t (s from the recording start); `no_data` outside the scored spans."""
        scalar = np.ndim(t) == 0
        t = np.atleast_1d(np.asarray(t, dtype=float))
        i = np.floor((t - self.start) * self.rate + 1e-9).astype(np.int64)
        ok = (i >= 0) & (i < len(self.values))
        out = np.full(t.shape, no_data, dtype=np.int32)
        ok[ok] = self.covered[i[ok]]
        out[ok] = self.values[i[ok]]
        return int(out[0]) if scalar else out

    def resample(self, step: float = 1.0, t0: float = 0.0, t1: float | None = None, no_data: int = -1) -> np.ndarray:
        """One code every `step` s from t0 to t1 (s from the recording start; value at the start of
        each step); `no_data` where nothing is scored or recorded."""
        t1 = self.end if t1 is None else t1
        n = max(0, int(np.ceil((t1 - t0) / step - 1e-9)))
        return self.at(t0 + np.arange(n) * step, no_data)

    def bouts(self):
        """Bouts (consecutive values with the same code, inside covered spans):
        (start s, end s, code) arrays."""
        n = len(self.values)
        if not n:
            return np.zeros(0), np.zeros(0), np.zeros(0, np.int32)
        v, cov = self.values.astype(np.int64), self.covered
        cut = np.flatnonzero((np.diff(v) != 0) | (np.diff(cov.astype(np.int8)) != 0)) + 1
        a = np.concatenate([[0], cut])
        b = np.concatenate([cut, [n]])
        k = cov[a]
        return self.start + a[k] / self.rate, self.start + b[k] / self.rate, v[a[k]].astype(np.int32)

    def durations(self) -> dict:
        """{label: total seconds} over the covered values."""
        out = {}
        codes, counts = np.unique(self.values[self.covered], return_counts=True)
        lab = self.labels
        for c, k in zip(codes.tolist(), counts.tolist()):
            out[lab.get(c, str(c))] = k / self.rate
        return out

    def to_frame(self):
        """Bouts as a pandas DataFrame: start, end, duration, code, label."""
        pd = _require_pandas()
        a, b, c = self.bouts()
        return pd.DataFrame({"start": a, "end": b, "duration": b - a, "code": c, "label": self._label_array(c)})

    def __repr__(self):
        return (f"<StateTrack {self.name!r}: epoch {self.epoch:g} s, {self.rate:g} value(s)/s, "
                f"{self.start:.1f}-{self.end:.1f} s, states "
                + ", ".join(f"{s.code}={s.label}" for s in self.states) + ">")

    # --- filling -------------------------------------------------------------
    def _fill(self, pieces):
        """pieces: [(index from `start`, codes)] -> values / covered."""
        pieces = [(i, np.asarray(v)) for i, v in pieces]
        if not pieces:
            return
        lo = min(0, min(i for i, _ in pieces))
        hi = max(i + len(v) for i, v in pieces)
        if lo < 0:
            self.start += lo / self.rate
            if self.start_time is not None:
                self.start_time += timedelta(seconds=lo / self.rate)
        self.values = np.full(hi - lo, self.default, np.int32)
        self.covered = np.zeros(hi - lo, bool)
        for i, v in pieces:
            self.values[i - lo:i - lo + len(v)] = v
            self.covered[i - lo:i - lo + len(v)] = True


# --------------------------------------------------------------------------- events / markers
class EventTrack(Track):
    """Intervals [start, end) (s from the recording start) with a code; `channel` = channel
    names concerned, separated by ',' ('' = all)."""
    kind = "events"

    def __init__(self, name, states=None, start=(), end=(), code=(), comment=None, channel=None):
        super().__init__(name, states)
        self.start = np.asarray(start, dtype=float)
        self.end = np.asarray(end, dtype=float)
        self.code = np.asarray(code, dtype=np.int64)
        n = len(self.start)
        self.comment = np.array(comment if comment is not None else [""] * n, dtype=object)
        self.channel = np.array(channel if channel is not None else [""] * n, dtype=object)
        self.display = "all"
        self.allow_overlap = True
        self._sort()

    def _sort(self):
        o = np.argsort(self.start, kind="stable")
        for k in ("start", "end", "code", "comment", "channel"):
            setattr(self, k, getattr(self, k)[o])

    def __len__(self):
        return len(self.start)

    @property
    def duration(self) -> np.ndarray:
        return self.end - self.start

    @property
    def label(self) -> np.ndarray:
        return self._label_array(self.code)

    def select(self, code=None, label=None, channel: str | None = None, t0: float | None = None,
               t1: float | None = None, min_duration: float | None = None) -> "EventTrack":
        """New track with the events matching every given criterion (code(s), label(s), channel
        name, overlapping [t0, t1), minimal duration)."""
        m = np.ones(len(self), bool)
        codes = self._codes(code, label)
        if codes is not None:
            m &= np.isin(self.code, list(codes))
        if channel is not None:
            m &= np.array([c == "" or channel in c.split(",") for c in self.channel], bool)
        if t0 is not None:
            m &= self.end > t0
        if t1 is not None:
            m &= self.start < t1
        if min_duration is not None:
            m &= self.duration >= min_duration
        out = EventTrack(self.name, self.states, self.start[m], self.end[m], self.code[m],
                         self.comment[m], self.channel[m])
        out.path, out.source, out.recording_id, out.link, out.meta = self.path, self.source, self.recording_id, self.link, self.meta
        out.display, out.allow_overlap = self.display, self.allow_overlap
        return out

    def to_frame(self):
        """pandas DataFrame: start, end, duration, code, label, channel, comment."""
        pd = _require_pandas()
        return pd.DataFrame({"start": self.start, "end": self.end, "duration": self.duration, "code": self.code,
                             "label": self.label, "channel": self.channel, "comment": self.comment})

    def __repr__(self):
        counts = {int(c): int(k) for c, k in zip(*np.unique(self.code, return_counts=True))}
        lab = self.labels
        return (f"<EventTrack {self.name!r}: {len(self)} event(s) "
                + ", ".join(f"{lab.get(c, c)}: {k}" for c, k in counts.items()) + ">")


class MarkerTrack(Track):
    """Instants (s from the recording start) with a code."""
    kind = "markers"

    def __init__(self, name, states=None, time=(), code=(), comment=None):
        super().__init__(name, states)
        self.time = np.asarray(time, dtype=float)
        self.code = np.asarray(code, dtype=np.int64)
        self.comment = np.array(comment if comment is not None else [""] * len(self.time), dtype=object)
        o = np.argsort(self.time, kind="stable")
        self.time, self.code, self.comment = self.time[o], self.code[o], self.comment[o]

    def __len__(self):
        return len(self.time)

    @property
    def label(self) -> np.ndarray:
        return self._label_array(self.code)

    def select(self, code=None, label=None, t0: float | None = None, t1: float | None = None) -> "MarkerTrack":
        m = np.ones(len(self), bool)
        codes = self._codes(code, label)
        if codes is not None:
            m &= np.isin(self.code, list(codes))
        if t0 is not None:
            m &= self.time >= t0
        if t1 is not None:
            m &= self.time < t1
        out = MarkerTrack(self.name, self.states, self.time[m], self.code[m], self.comment[m])
        out.path, out.source, out.recording_id, out.link, out.meta = self.path, self.source, self.recording_id, self.link, self.meta
        return out

    def to_frame(self):
        """pandas DataFrame: time, code, label, comment."""
        pd = _require_pandas()
        return pd.DataFrame({"time": self.time, "code": self.code, "label": self.label, "comment": self.comment})

    def __repr__(self):
        return f"<MarkerTrack {self.name!r}: {len(self)} marker(s)>"


# =========================================================================== readers
def _unesc(v):
    out, i, v = [], 0, str(v or "")
    while i < len(v):
        if v[i] == "\\" and i + 1 < len(v):
            out.append("\n" if v[i + 1] == "n" else v[i + 1])
            i += 2
        else:
            out.append(v[i])
            i += 1
    return "".join(out)


def _num(x) -> float:
    return float(str(x).strip().replace(",", "."))


def _parse_dt(iso, tz_hours=None):
    """ISO date of a track header; tz_hours: recording time zone imposed (same wall-clock time)."""
    try:
        dt = datetime.fromisoformat(iso.strip()) if iso and iso.strip() else None
    except ValueError:
        return None
    if dt is not None and tz_hours is not None:
        dt = dt.replace(tzinfo=tz(tz_hours))
    return localize(dt) if dt is not None else None


def file_kind(path) -> str:
    """'events' / 'markers' / 'epochs' for a SnooPy track file, else ''."""
    try:
        with open(path, encoding="utf-8") as f:
            first = f.readline().strip().split()
    except (OSError, UnicodeDecodeError):
        return ""
    if len(first) >= 3 and first[0] == "#" and first[1] == FORMAT_TAG and first[2] in ("events", "markers", "epochs"):
        return first[2]
    return ""


def read_header(path) -> dict:
    """'# key<TAB>value' lines at the top of a track file (data not read)."""
    head = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.startswith("#"):
                    break
                parts = line[1:].strip("\r\n").lstrip(" ").split("\t")
                if len(parts) >= 2 and parts[0] not in head:
                    head[parts[0]] = parts[1]
    except (OSError, UnicodeDecodeError):
        pass
    return head


def read_tsv(path):
    """-> (header {key: value}, [State], data rows [dict])."""
    meta, states, lines = {}, [], []
    with open(path, newline="", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                parts = line[1:].strip("\r\n").lstrip(" ").split("\t")
                if parts[0] == "state" and len(parts) >= 3:
                    try:
                        g = lambda k: _unesc(parts[k]) if len(parts) > k else ""   # noqa: E731
                        states.append(State(int(parts[1]), g(2), g(3), g(4) or "#808080", g(5), g(6)))
                    except ValueError:
                        pass
                elif len(parts) >= 2:
                    meta[parts[0]] = parts[1]
            elif line.strip():
                lines.append(line)
    rows = list(csv.DictReader(lines, delimiter="\t")) if lines else []
    return meta, states, rows


def _set_common(t: Track, path: str, meta: dict):
    t.path = os.path.abspath(path)
    t.source = meta.get("source", "")
    t.recording_id = meta.get("recording", "")
    t.link = meta.get("linked", "")
    t.meta = {k: v for k, v in meta.items() if k not in _HEADER_KEYS and not k.startswith(FORMAT_TAG)}


def read_event_tsv(path: str, origin: float = 0.0, name: str = "", states=None) -> EventTrack:
    """SnooPy events file; origin: s from the recording start of the times of the file."""
    meta, st, rows = read_tsv(path)
    t = EventTrack(name or meta.get("name") or os.path.basename(path).split(".")[0], states or st,
                   [_num(r["start_s"]) + origin for r in rows], [_num(r["end_s"]) + origin for r in rows],
                   [int(_num(r["code"])) for r in rows], [r.get("comment") or "" for r in rows],
                   [r.get("channel") or "" for r in rows])
    _set_common(t, path, meta)
    if meta.get("display"):
        t.display = meta["display"]
    if "allow_overlap" in meta:
        t.allow_overlap = meta["allow_overlap"].strip().lower() != "false"
    return t


def read_marker_tsv(path: str, origin: float = 0.0, name: str = "", states=None) -> MarkerTrack:
    meta, st, rows = read_tsv(path)
    t = MarkerTrack(name or meta.get("name") or os.path.basename(path).split(".")[0], states or st,
                    [_num(r["time_s"]) + origin for r in rows], [int(_num(r.get("code") or 0)) for r in rows],
                    [r.get("comment") or "" for r in rows])
    _set_common(t, path, meta)
    return t


def read_h_files(track: StateTrack, files, dtype: str = "uint16", lengths=None) -> StateTrack:
    """SlipAnalysis binary hypnograms. files: [(path, start s from the recording start, TStart)].
    lengths: {path: number of values} for a missing file (its span stays covered by `default`)."""
    files = sorted(files, key=lambda f: f[1])
    if not files:
        return track
    track.start, track.start_time = files[0][1], files[0][2]
    dt = np.dtype(dtype).newbyteorder("<")
    pieces = []
    for path, start, _dt in files:
        if os.path.isfile(path):
            v = np.fromfile(path, dtype=dt)
        else:
            track.problems.append(f"missing hypnogram file: {path}")
            v = np.full((lengths or {}).get(path, 0), track.default)
        pieces.append((int(round((start - track.start) * track.rate)), v))
    track._fill(pieces)
    return track


def read_epoch_tsv(path: str, rec_start: datetime | None, tz_hours=None) -> StateTrack:
    """SnooPy state track (.epochs.tsv): bouts ('epochs 2') or list of .H files ('epochs 1')."""
    meta, states, rows = read_tsv(path)
    t = StateTrack(meta.get("name") or os.path.basename(path), states, epoch=_num(meta.get("epoch") or 30),
                   rate=_num(meta.get("rate") or 1), default=int(_num(meta.get("default") or 0)))
    _set_common(t, path, meta)
    d = os.path.dirname(os.path.abspath(path))
    if (rows and "file" in rows[0]) or (not rows and "dtype" in meta):         # epochs 1: .H files
        files, lengths = [], {}
        for r in rows:
            f = (r.get("file") or "").replace("/", os.sep).replace("\\", os.sep)
            if not f:
                continue
            fp = os.path.normpath(f if os.path.isabs(f) else os.path.join(d, f))
            dt = _parse_dt(r.get("tstart"), tz_hours)
            start = (dt - rec_start).total_seconds() if dt is not None and rec_start is not None else 0.0
            files.append((fp, start, dt))
            lengths[fp] = int(r.get("n") or 0)
        read_h_files(t, files, meta.get("dtype") or "int16", lengths)
    else:                                                                       # epochs 2: bouts
        dt = _parse_dt(meta.get("tstart"), tz_hours)
        t.start_time = dt or rec_start
        t.start = (dt - rec_start).total_seconds() if dt is not None and rec_start is not None else 0.0
        by = {s.label: s.code for s in reversed(t.states)}
        pieces = []
        for k, r in enumerate(rows, 1):
            try:
                a, b = (int(round(_num(r[x]) * t.rate)) for x in ("start_s", "end_s"))
                code = (r.get("code") or "").strip()
                c = int(_num(code)) if code else by[(r.get("label") or "").strip()]
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"{os.path.basename(path)}: unreadable data row {k}") from None
            if b > a:
                pieces.append((a, np.full(b - a, c, np.int32)))
        t._fill(pieces)                     # rows in any order; if two overlap, the last one wins
    dens = meta.get("density", "")
    if dens:
        dp = os.path.normpath(os.path.join(d, dens.replace("/", os.sep)))
        try:
            if meta.get("density_codes"):                                       # old float32 binary
                codes = [int(c) for c in meta["density_codes"].split(",") if c.strip()]
                raw = np.fromfile(dp, dtype="<f4")
                if codes and len(raw) % len(codes) == 0:
                    _set_density(t, raw.reshape(-1, len(codes)), codes, offset=0.0)
            else:
                _read_density_tsv(t, dp, tz_hours)
        except (OSError, ValueError, KeyError) as e:
            t.problems.append(f"{os.path.basename(dp)}: {e}")
    return t


def _set_density(t: StateTrack, probs, codes, offset: float):
    out = np.zeros((len(t.values), len(codes)), np.float32)
    n = min(len(out), len(probs))
    out[:n] = probs[:n]
    t.density, t.density_codes = out, list(codes)


def _read_density_tsv(t: StateTrack, path: str, tz_hours=None):
    meta, cols = {}, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if not line.startswith("#"):
                cols = parts[1:]
                break
            meta[parts[0][1:].strip()] = parts[1:]
        text = fh.read()
    if "," in text[:2000]:
        text = text.replace(",", ".")
    if meta.get("codes"):
        codes = [int(c) for c in meta["codes"] if c.strip()]
    else:
        by = {s.label: s.code for s in t.states}
        codes = [by[c] for c in cols]
    out = np.zeros((len(t.values), len(codes)), np.float32)
    if text.strip():
        d = np.loadtxt(io.StringIO(text), delimiter="\t", ndmin=2)
        if d.shape[1] != len(codes) + 1:
            raise ValueError(f"{d.shape[1] - 1} columns for {len(codes)} states")
        dt = _parse_dt((meta.get("tstart") or [""])[0], tz_hours)
        off = (dt - t.start_time).total_seconds() if dt is not None and t.start_time is not None else 0.0
        i = np.rint((d[:, 0] + off) * t.rate).astype(np.int64)
        ok = (i >= 0) & (i < len(out))
        out[i[ok]] = d[ok, 1:]
    t.density, t.density_codes = out, codes


def read_track_file(path: str, rec_start: datetime | None, tz_hours=None):
    """Any SnooPy track file (None if it is not one)."""
    kind = file_kind(path)
    if kind == "epochs":
        return read_epoch_tsv(path, rec_start, tz_hours)
    if not kind:
        return None
    dt = _parse_dt(read_header(path).get("tstart"), tz_hours) or rec_start
    origin = (dt - rec_start).total_seconds() if dt is not None and rec_start is not None else 0.0
    return read_event_tsv(path, origin) if kind == "events" else read_marker_tsv(path, origin)


# --------------------------------------------------------------------------- SlipAnalysis .mat
def _chan_names(chan, channels):
    nums = [int(x) for x in np.atleast_1d(np.asarray(chan, dtype=float)).ravel() if np.isfinite(x)]
    out = []
    for k in nums:
        nm = channels[k - 1] if channels and 1 <= k <= len(channels) else f"Ch{k}"
        if nm not in out:
            out.append(nm)
    return ",".join(out)


def _mat_v5(path):
    import scipy.io as sio
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    if "Data" not in m or not hasattr(m["Data"], "Event"):
        raise ValueError(f"{os.path.basename(path)}: not a SlipAnalysis event file (no Data.Event)")
    d = m["Data"]
    e = d.Event
    settings = [getattr(s, "Chan", []) for s in np.atleast_1d(getattr(d, "Settings", []))]
    return (np.atleast_1d(e.Deb).astype(float), np.atleast_1d(e.End).astype(float),
            np.atleast_1d(e.Type).astype(np.int64), settings)


def _mat_v73(path):
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("this .mat is MATLAB v7.3 (HDF5): install h5py  (python -m pip install h5py)") from exc
    with h5py.File(path, "r") as f:
        if "Data" not in f or "Event" not in f["Data"]:
            raise ValueError(f"{os.path.basename(path)}: not a SlipAnalysis event file (no Data.Event)")
        d = f["Data"]
        ev = d["Event"]
        deb = np.asarray(ev["Deb"]).ravel().astype(float)
        end = np.asarray(ev["End"]).ravel().astype(float)
        typ = np.asarray(ev["Type"]).ravel().astype(np.int64)
        settings = []
        if "Settings" in d:
            st = d["Settings"]
            if isinstance(st, h5py.Group) and "Chan" in st:
                ch = st["Chan"]
                if h5py.check_dtype(ref=ch.dtype) is not None or ch.dtype.kind == "O":
                    settings = [np.asarray(f[r]).ravel() for r in np.asarray(ch).ravel()]
                else:
                    settings = [np.asarray(ch).ravel()]
    return deb, end, typ, settings


def read_mat_events(path: str, channels=None, origin: float = 0.0, name: str = "", labels=None) -> EventTrack:
    """SlipAnalysis events (.mat v5 or v7.3): Data.Event.Deb / End (s from the first sample of the
    recording) / Type; Data.Settings(k).Chan = channel number(s) (from 1) of type k-1.

    channels: channel names of the recording, in order (number n -> channels[n-1]);
    origin: s added to every time; labels: {type: label} (default 'Type <n>')."""
    with open(path, "rb") as fh:
        head = fh.read(128)
    v73 = b"MATLAB 7.3" in head or head[:8] == b"\x89HDF\r\n\x1a\n"
    deb, end, typ, settings = (_mat_v73 if v73 else _mat_v5)(path)
    n = min(len(deb), len(end), len(typ))
    deb, end, typ = deb[:n], end[:n], typ[:n]
    ok = np.isfinite(deb) & np.isfinite(end)
    a, b, typ = np.minimum(deb, end)[ok], np.maximum(deb, end)[ok], typ[ok]
    chans = {int(k): _chan_names(settings[k] if 0 <= k < len(settings) else [], channels)
             for k in np.unique(typ).tolist()}
    labels = labels or {}
    states = [State(int(k), labels.get(int(k), f"Type {int(k)}")) for k in sorted(chans)]
    t = EventTrack(name or os.path.splitext(os.path.basename(path))[0], states, a + origin, b + origin, typ,
                   None, [chans[int(k)] for k in typ])
    t.path = t.source = os.path.abspath(path)
    t.display = "channel"
    return t
