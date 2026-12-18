# ExpPy

Read `.exp` recordings in Python: **signals and events**, every format.

| Format | Written by | Signals | Events |
|---|---|---|---|
| v1 | SlipAnalysis (MATLAB) | `<Acquisition>`, `.bin` | `<Hypnogram>` `.H` files; event `.mat` files (`load_events`) |
| v2 | SnooPy (old) | `<AcquisitionGroups>` | `<ScoringTracks>` (`.H`, `.tsv`, `.mat`) |
| v3 | SnooPy (current) | `<AcquisitionGroups>` (shifts, drift, time files) | `Events/*.tsv` (state tracks `epochs 1` and `epochs 2`, events, markers, hypnodensity) |

Independent of SnooPy (numpy only; scipy / h5py for `.mat` events, pandas for `to_frame()`),
**read-only**: it never writes or modifies a file. The file formats are described in SnooPy's
`docs/FORMAT.md`; the readers follow SnooPy's code and give the same values.

## Install

```powershell
python -m pip install -e D:\Python\ExpPy
```

## Use

```python
import exppy as ep

rec = ep.open("Rat7.exp")          # reads the XML and the tracks; no signal is loaded
print(rec)                          # groups, rates, channels, tracks, problems

rec.start, rec.duration             # datetime of t = 0, seconds
rec.channel_names                   # ['emg', 'eegfr', ...]
rec["eegfr"].fs, rec["eegfr"].unit
```

### Signals

Times are **seconds from the recording start**, a `datetime`, or a text date
(`"2026-01-01 22:00"`, wall-clock time of the recording). Only the requested samples are read.

```python
x = rec.read("eegfr", 3600, 3660)                        # (n,) float32, physical units
X = rec.read(["eegfr", "emg"], 3600, duration=60)        # (n, 2), same acquisition group
x, t = rec.read("eegfr", "2026-01-01 22:00", duration=10, times=True)   # t: s from the start
raw = rec.read("eegfr", 0, 10, raw=True)                 # ADC values
whole = rec.read("emg")                                  # whole recording
```

Gaps (between files, before a group starts) are `NaN`. Channels of different groups (different
rates) are read separately. `rec["emg"].samples(s0, s1)` reads by sample index.

### Events

```python
rec.tracks                         # StateTrack / EventTrack / MarkerTrack

h = rec.states()                   # first state track (or rec.states("Hypnogram"))
h.labels                           # {0: 'ND', 1: 'AW', 2: 'QW', 3: 'SWS', 4: 'PS'}
hyp = rec.hypnogram()              # one code per second over the recording, -1 = not scored
hyp = rec.hypnogram("Hypnogram", step=5)
h.at(3600.0)                       # code at a time
start, end, code = h.bouts()       # consecutive epochs of the same state
h.durations()                      # {'AW': 37740.0, ...} seconds
h.density, h.density_codes         # hypnodensity (automatic scoring), if any

ev = rec.events("Breathing")       # intervals: ev.start, ev.end, ev.code, ev.label, ev.channel
ev.select(label="breathing", t0=0, t1=3600, min_duration=1.0)
mk = rec.markers("Stims")          # instants: mk.time, mk.code

ev.to_frame()                      # pandas DataFrame (also h.to_frame(): bouts)
```

SlipAnalysis event files (`.mat`, `Data.Event.Deb / End / Type`) are not listed in a v1 `.exp`:
read them with

```python
glides = rec.load_events("AllFlap_Glid Evnt_A11911-S4.mat", "Glides", labels={1: "glide"})
glides.select(code=1)
```

### Problems

Missing data or track files do not stop the opening: they are listed in `rec.problems` and
reported once as a warning.

## Tests

```powershell
python -m pytest -q D:\Python\ExpPy
```
