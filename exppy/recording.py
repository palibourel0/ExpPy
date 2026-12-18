"""Opening an .exp file (v1 SlipAnalysis, v2, v3 SnooPy) and reading its data and events.

    v3 : <AcquisitionGroups> (one group = one sampling rate), tracks in Events/*.tsv
         (self-describing, attached by the <Id> of the .exp), <UtcOffset>.
    v2 : as v3, with the tracks listed in <ScoringTracks> (.H, .tsv or .mat files).
    v1 : one <Acquisition> block (one sampling rate; only enabled channels are in the .bin)
         and one <Hypnogram> block (.H files, one value per second).

Times are seconds from the recording start (`Recording.start`: earliest file start of the
acquisition groups, after resynchronisation), as in SnooPy.
"""
from __future__ import annotations

import os
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

import numpy as np

from ._util import (argb_to_hex, corrected, file_nodes, files_dir, find_hypno_file, flag, localize, num,
                    parse_time, parse_utc_offset, resolve_path, txt, tz)
from .signals import Channel, Group, adc_bits, normalize_dtype
from .tracks import (EventTrack, MarkerTrack, State, StateTrack, file_kind, read_event_tsv, read_h_files,
                     read_header, read_marker_tsv, read_mat_events, read_track_file)

EVENTS_DIR = "Events"


class Recording:
    """An opened .exp. Signals are read on demand; tracks are loaded at opening (small)."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.version = 0
        self.name = ""
        self.id = ""
        self.start: datetime | None = None       # time of t = 0
        self.utc_offset: float | None = None     # hours, from <UtcOffset> (None: not written)
        self.groups: list[Group] = []
        self.tracks: list = []
        self.config_file = ""
        self.problems: list[str] = []            # missing / unreadable files met at opening

    # ------------------------------------------------------------------ channels
    @property
    def channels(self) -> list[Channel]:
        return [c for g in self.groups for c in g.channels]

    @property
    def channel_names(self) -> list[str]:
        return [c.name for c in self.channels]

    def channel(self, name) -> Channel:
        """Channel by name, 'Group/Channel', or index."""
        if isinstance(name, Channel):
            return name
        if isinstance(name, (int, np.integer)):
            return self.channels[name]
        hits = [c for c in self.channels if c.name == name or f"{c.group.name}/{c.name}" == name]
        if not hits:
            raise KeyError(f"no channel {name!r}; channels: " + ", ".join(self.channel_names))
        if len(hits) > 1:
            raise KeyError(f"{len(hits)} channels named {name!r}: use 'Group/Channel' ("
                           + ", ".join(f"{c.group.name}/{c.name}" for c in hits) + ")")
        return hits[0]

    __getitem__ = channel

    def group(self, name: str) -> Group:
        for g in self.groups:
            if g.name == name:
                return g
        raise KeyError(f"no group {name!r}; groups: " + ", ".join(g.name for g in self.groups))

    @property
    def duration(self) -> float:
        """Seconds from the start to the end of the last data file."""
        return max((g.duration for g in self.groups), default=0.0)

    @property
    def end(self) -> datetime | None:
        return None if self.start is None else self.start + timedelta(seconds=self.duration)

    # ------------------------------------------------------------------ times
    def seconds(self, t) -> float:
        """Time -> seconds from the start. Accepts seconds (number), a datetime, or a text date
        ('2019-07-12 22:00', ISO 8601; without offset: wall-clock time of the recording)."""
        if t is None:
            return None
        if isinstance(t, (int, float, np.integer, np.floating)):
            return float(t)
        if isinstance(t, str):
            try:
                return float(t.replace(",", "."))
            except ValueError:
                t = datetime.fromisoformat(t.strip())
        if isinstance(t, np.datetime64):
            t = datetime.fromisoformat(str(t.astype("datetime64[us]")))
        if isinstance(t, datetime):
            if t.tzinfo is None:
                t = t.replace(tzinfo=self.start.tzinfo)
            return (t - self.start).total_seconds()
        raise TypeError(f"unsupported time: {t!r}")

    def time(self, s) -> datetime:
        """Seconds from the start -> datetime (time zone of the recording)."""
        return self.start + timedelta(seconds=float(s))

    # ------------------------------------------------------------------ reading
    def read(self, channels, t0=None, t1=None, *, duration=None, times: bool = False, raw: bool = False):
        """Signal(s) between t0 and t1 (samples i with t0 <= i/fs < t1).

        channels : a name, a Channel, or a list of them (same acquisition group, i.e. same rate);
        t0, t1   : seconds from the start, datetime or text date (default: whole recording);
        duration : seconds, instead of t1;
        times    : also return the time (s from the start) of each sample;
        raw      : ADC values instead of physical units.

        Returns an array (n,) for one channel or (n, k) for a list, float32 in physical units,
        NaN where there is no data (gap between files, before / after the recording);
        with times=True, (data, t)."""
        single = isinstance(channels, (str, Channel, int, np.integer))
        chans = [self.channel(c) for c in ([channels] if single else channels)]
        if not chans:
            raise ValueError("no channel given")
        g = chans[0].group
        if any(c.group is not g for c in chans):
            raise ValueError("channels of different acquisition groups (different rates): read them separately ("
                             + ", ".join(f"{c.name}: {c.group.name} {c.fs:g} Hz" for c in chans) + ")")
        a = 0.0 if t0 is None else self.seconds(t0)
        if duration is not None:
            b = a + float(duration)
        else:
            b = g.duration if t1 is None else self.seconds(t1)
        s0 = int(np.ceil(a * g.fs - 1e-9))
        s1 = max(s0, int(np.ceil(b * g.fs - 1e-9)))
        cols = chans[0].column if single else [c.column for c in chans]
        r = g.read_raw(cols, s0, s1)
        if raw:
            out = r
        else:
            out = r.astype(np.float32)
            if single:
                out *= np.float32(chans[0].factor)
                out += np.float32(chans[0].offset)
            else:
                out *= np.array([c.factor for c in chans], np.float32)
                out += np.array([c.offset for c in chans], np.float32)
        if times:
            return out, np.arange(s0, s1) / g.fs
        return out

    # ------------------------------------------------------------------ events
    def track(self, name: str):
        """Track by name (case ignored)."""
        for t in self.tracks:
            if t.name == name:
                return t
        for t in self.tracks:
            if t.name.lower() == name.lower():
                return t
        raise KeyError(f"no track {name!r}; tracks: " + ", ".join(repr(t.name) for t in self.tracks))

    def _of_kind(self, kind, name):
        if name is not None:
            t = self.track(name)
            if t.kind != kind:
                raise KeyError(f"track {name!r} is a {t.kind} track, not {kind}")
            return t
        ts = [t for t in self.tracks if t.kind == kind]
        if not ts:
            raise KeyError(f"no {kind} track in this recording")
        return ts[0]

    def state_tracks(self) -> list[StateTrack]:
        return [t for t in self.tracks if t.kind == "states"]

    def event_tracks(self) -> list[EventTrack]:
        return [t for t in self.tracks if t.kind == "events"]

    def marker_tracks(self) -> list[MarkerTrack]:
        return [t for t in self.tracks if t.kind == "markers"]

    def hypnogram(self, name: str | None = None, step: float = 1.0, no_data: int = -1) -> np.ndarray:
        """Codes of a state track (default: the first one), one every `step` s from the start of
        the recording to its end; `no_data` where nothing is scored. Labels: track.labels."""
        return self._of_kind("states", name).resample(step, 0.0, self.duration, no_data)

    def states(self, name: str | None = None) -> StateTrack:
        return self._of_kind("states", name)

    def events(self, name: str | None = None) -> EventTrack:
        return self._of_kind("events", name)

    def markers(self, name: str | None = None) -> MarkerTrack:
        return self._of_kind("markers", name)

    def load_events(self, path: str, name: str = "", labels=None):
        """Reads an extra event file and adds it to `tracks` (nothing is written):
        SlipAnalysis .mat (times from the recording start) or a SnooPy track (.tsv)."""
        if path.lower().endswith(".mat"):
            t = read_mat_events(path, self.channel_names, 0.0, name, labels)
        else:
            t = read_track_file(path, self.start, self.utc_offset)
            if t is None:
                raise ValueError(f"{path}: not an event file (SlipAnalysis .mat or SnooPy .tsv)")
            if name:
                t.name = name
        self.tracks.append(t)
        return t

    # ------------------------------------------------------------------ display
    def __repr__(self):
        lines = [f"<Recording {os.path.basename(self.path)!r} (exp v{self.version})",
                 f"  start {self.start.isoformat(timespec='milliseconds') if self.start else '?'}, "
                 f"duration {self.duration / 3600:.2f} h"]
        for g in self.groups:
            lines.append(f"  group {g.name!r}: {g.fs:g} Hz, {g.dtype}, {len(g.files)} file(s), {g.duration / 3600:.2f} h")
            lines.append("    " + ", ".join(c.name for c in g.channels))
        for t in self.tracks:
            lines.append(f"  {t!r}")
        for p in self.problems:
            lines.append(f"  ! {p}")
        return "\n".join(lines) + ">"


# =========================================================================== opening
def _group_timing(node) -> dict:
    a = txt(node, "TimeAnchor")
    return {"shift": num(node, "TimeShift", 0.0), "scale": num(node, "TimeScale", 1.0) or 1.0,
            "anchor": parse_time(a) if a else None, "scale_gaps": flag(node, "ScaleGaps", True)}


def _file_start(tm: dict, dt: datetime, file_shift: float) -> datetime:
    o = dt + timedelta(seconds=file_shift)
    return corrected(o, tm["shift"], tm["scale"], tm["anchor"], tm["scale_gaps"], o)


def _all_starts(root) -> list[datetime]:
    ag = root.find("AcquisitionGroups")
    nodes = [g for g in ag.findall("Group") if flag(g, "Enable")] if ag is not None else [root.find("Acquisition")]
    out = []
    for g in nodes:
        tm = _group_timing(g)
        for f in file_nodes(g):
            try:
                out.append(_file_start(tm, parse_time(txt(f, "TStart")), num(f, "TimeShift", 0.0)))
            except ValueError:
                pass
    return out


def _states(node) -> list[State]:
    st = node.find("Statuses") if node is not None else None
    if st is None:
        return []
    out = [State(int(num(s, "Level")), txt(s, "Label"), txt(s, "Key"), argb_to_hex(txt(s, "Color", "0")),
                 txt(s, "Description"), txt(s, "Category")) for s in st.findall("Status")]
    return sorted(out, key=lambda s: s.code)


def _channels(g: Group, ch_nodes, only_enabled: bool):
    """only_enabled (v1): as loadEXP.m, only the enabled channels are in the .bin, in order."""
    bits = adc_bits(g.dtype)
    col = 0
    for i, cn in enumerate(ch_nodes):
        enabled = flag(cn, "Enable")
        if only_enabled and not enabled:
            continue
        rng, off = num(cn, "AcquisitionRangeMax", 1.0), num(cn, "Offset", 0.0)
        gain, zero = num(cn, "Gain", 1.0) or 1.0, num(cn, "AdcZero", 0.0)
        k = rng / 2 ** bits if bits else 1.0
        g.channels.append(Channel(txt(cn, "Name") or f"Ch{i + 1}", g, col if only_enabled else i, txt(cn, "Unit"),
                                  k / gain, -(zero * k + off) / gain, enabled,
                                  {"range": rng, "offset": off, "gain": gain, "adc_zero": zero}))
        col += 1


def _add_files(rec: Recording, g: Group, node, exp_dir: str, t0: datetime, tm: dict):
    fdir = files_dir(node, exp_dir)
    for f in file_nodes(node):
        path = resolve_path(exp_dir, txt(f, "FileName"), fdir)
        dt = parse_time(txt(f, "TStart"))
        fsh = num(f, "TimeShift", 0.0)
        start = round((_file_start(tm, dt, fsh) - t0).total_seconds() * g.fs)
        tf = txt(f, "TimeFile")
        tpath = resolve_path(exp_dir, tf, fdir) if tf else ""
        if tf and not os.path.isfile(tpath):
            rec.problems.append(f"group {g.name}: time file not found: {tpath}")
            continue
        if not os.path.isfile(path):
            rec.problems.append(f"group {g.name}: data file not found: {path}")
            continue
        g._add_file(path, dt, start, fsh, tpath)


def _load_listed_tracks(rec: Recording, root, exp_dir: str, t0: datetime):
    """v1 <Hypnogram> and v2 <ScoringTracks>."""
    st_node = root.find("ScoringTracks")
    if st_node is not None:
        chans = rec.channel_names
        for tn in st_node.findall("Track"):
            kind = txt(tn, "Type", "Epoch").lower()
            name = txt(tn, "Name") or f"Track {len(rec.tracks) + 1}"
            fdir = files_dir(tn, exp_dir)
            files = []
            for f in file_nodes(tn):
                p = (find_hypno_file(exp_dir, txt(f, "FileName"), fdir, rec.name) if kind == "epoch"
                     else resolve_path(exp_dir, txt(f, "FileName"), fdir))
                files.append((p, parse_time(txt(f, "TStart"))))
            if kind in ("event", "marker"):
                if not files:
                    t = (EventTrack if kind == "event" else MarkerTrack)(name, _states(tn))
                else:
                    p, dt = files[0]
                    origin = (dt - t0).total_seconds()
                    if not os.path.isfile(p):
                        rec.problems.append(f"track {name}: file not found: {p}")
                        t = (EventTrack if kind == "event" else MarkerTrack)(name, _states(tn))
                    elif kind == "event" and p.lower().endswith(".mat"):
                        t = read_mat_events(p, chans, origin, name)
                        if _states(tn):
                            t.states = _states(tn)
                    elif kind == "event":
                        t = read_event_tsv(p, origin, name, _states(tn))
                    else:
                        t = read_marker_tsv(p, origin, name, _states(tn))
                if kind == "event":
                    t.allow_overlap, t.display = flag(tn, "AllowOverlap"), txt(tn, "Display", t.display)
            else:
                t = StateTrack(name, _states(tn), epoch=num(tn, "EpochDuration", 30), rate=num(tn, "SamplingRate", 1),
                               default=int(num(tn, "DefaultCode", 0)))
                read_h_files(t, [(p, (dt - t0).total_seconds(), dt) for p, dt in files],
                             normalize_dtype(txt(tn, "DataType", "int16"), "int16"))
                rec.problems.extend(f"track {name}: {p}" for p in t.problems)
            rec.tracks.append(t)
        return
    hyp = root.find("Hypnogram")                                       # v1
    if hyp is None or not file_nodes(hyp):
        return
    sr = num(hyp, "SamplingRate", 0.2)                                 # = 1 / epoch; .H files: 1 value/s, uint16
    t = StateTrack("Hypnogram", _states(hyp), epoch=round(1 / sr) if sr > 0 else 5, rate=1.0)
    fdir = files_dir(hyp, exp_dir)
    files = []
    for f in file_nodes(hyp):
        p = find_hypno_file(exp_dir, txt(f, "FileName"), fdir, rec.name)
        dt = parse_time(txt(f, "TStart"))
        files.append((p, (dt - t0).total_seconds(), dt))
    read_h_files(t, files, "uint16")
    rec.problems.extend(f"track Hypnogram: {p}" for p in t.problems)
    rec.tracks.append(t)


def _discover_tracks(rec: Recording):
    """v3: SnooPy tracks of Events/ whose '# recording' is the <Id> of the .exp."""
    folder = os.path.join(os.path.dirname(rec.path), EVENTS_DIR)
    if not rec.id or not os.path.isdir(folder):
        return
    found = []
    for fn in sorted(os.listdir(folder)):
        p = os.path.join(folder, fn)
        if not fn.lower().endswith(".tsv") or not os.path.isfile(p) or not file_kind(p):
            continue
        if read_header(p).get("recording", "") != rec.id:
            continue                                                    # track of another .exp of the folder
        try:
            t = read_track_file(p, rec.start, rec.utc_offset)
        except Exception as e:                                          # noqa: BLE001
            rec.problems.append(f"{fn}: {e}")
            continue
        if t is not None:
            found.append(t)
            rec.problems.extend(f"{fn}: {x}" for x in getattr(t, "problems", []))
    rank = {"states": 0, "events": 1, "markers": 2}
    found.sort(key=lambda t: (rank[t.kind], t.name.lower()))
    rec.tracks.extend(found)


def open_exp(path: str, tracks: bool = True) -> Recording:
    """Opens an .exp (v1, v2 or v3). Nothing is read from the data files except their size.

    tracks: also load the scoring tracks (hypnograms, events, markers)."""
    rec = Recording(path)
    exp_dir = os.path.dirname(rec.path)
    root = ET.parse(rec.path).getroot()
    rec.version = int(num(root, "FormatVersion", 1))
    rec.name = txt(root, "Name")
    rec.id = txt(root, "Id")
    cfg = txt(root, "ConfigFile") or txt(root.find("Hypnogram"), "ConfigFile")
    if cfg:
        cfg = cfg.replace("\\", os.sep).replace("/", os.sep)
        rec.config_file = os.path.normpath(cfg if os.path.isabs(cfg) else os.path.join(exp_dir, cfg))

    starts = _all_starts(root)
    t0 = min(starts) if starts else localize(datetime(2000, 1, 1))
    rec.start = t0

    ag = root.find("AcquisitionGroups")
    if ag is not None:
        for gn in ag.findall("Group"):
            if not flag(gn, "Enable"):
                continue
            gname = txt(gn, "Name") or f"G{len(rec.groups) + 1}"
            fmt = (txt(gn, "Format", "bin") or "bin").lower()
            if fmt != "bin":
                rec.problems.append(f"group {gname}: format {fmt!r} not supported, skipped")
                continue
            chs = gn.find("Channels")
            ch_nodes = chs.findall("Channel") if chs is not None else []
            tm = _group_timing(gn)
            g = Group(gname, num(gn, "SamplingRate"), int(num(gn, "NbChan", len(ch_nodes)) or len(ch_nodes)),
                      normalize_dtype(txt(gn, "AcquisitionType", "int16"), "int16"), int(num(gn, "HeaderOffset", 0)),
                      tm["scale"])
            g.shift, g.anchor, g.scale_gaps, g.link = tm["shift"], tm["anchor"], tm["scale_gaps"], txt(gn, "SyncLink")
            g.recording = rec
            _channels(g, ch_nodes, only_enabled=False)
            _add_files(rec, g, gn, exp_dir, t0, tm)
            rec.groups.append(g)
    else:
        acq = root.find("Acquisition")
        if acq is None:
            raise ValueError(f"{path}: no <AcquisitionGroups> nor <Acquisition>: not an .exp file?")
        chs = acq.find("Channels")
        ch_nodes = chs.findall("Channel") if chs is not None else []
        g = Group("Acquisition", num(acq, "SamplingRate"), sum(flag(c, "Enable") for c in ch_nodes),
                  normalize_dtype(txt(acq, "AcquisitionType", "uint16")), int(num(acq, "HeaderOffset", 0)))
        g.recording = rec
        _channels(g, ch_nodes, only_enabled=True)
        _add_files(rec, g, acq, exp_dir, t0, _group_timing(None))
        rec.groups.append(g)

    if tracks and rec.version < 3:
        _load_listed_tracks(rec, root, exp_dir, t0)

    # <UtcOffset>: time zone of all the times; it changes the zone, not the wall-clock times.
    rec.utc_offset = parse_utc_offset(txt(root, "UtcOffset"))
    if rec.utc_offset is not None:
        z = tz(rec.utc_offset)
        rec.start = rec.start.replace(tzinfo=z)
        for g in rec.groups:
            for f in g.files:
                f.tstart = f.tstart.replace(tzinfo=z)
            if g.anchor is not None:
                g.anchor = g.anchor.replace(tzinfo=z)
        for t in rec.tracks:
            if isinstance(t, StateTrack) and t.start_time is not None:
                t.start_time = t.start_time.replace(tzinfo=z)
    if tracks and rec.version >= 3:
        _discover_tracks(rec)
    if rec.problems:
        warnings.warn(f"{os.path.basename(rec.path)}: " + "; ".join(rec.problems[:5])
                      + (f" (+{len(rec.problems) - 5} more, see .problems)" if len(rec.problems) > 5 else ""),
                      stacklevel=2)
    return rec


