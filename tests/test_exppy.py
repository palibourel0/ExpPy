"""exppy on small synthetic recordings of each format (v1, v2, v3)."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import exppy as ep

CH = """<Channel><Name>{n}</Name><Unit>V</Unit><Offset>{o}</Offset><Gain>{g}</Gain>
<AcquisitionRangeMax>{r}</AcquisitionRangeMax><AdcZero>0</AdcZero>{e}</Channel>"""


def ch(n, r=1.0, o=0.0, g=1.0, enable=None):
    return CH.format(n=n, r=r, o=o, g=g, e="" if enable is None else f"<Enable>{str(enable).lower()}</Enable>")


# ============================================================================ v1
V1 = """<?xml version="1.0" encoding="utf-8"?>
<Animal><Name>Rat12</Name>
 <Acquisition><SamplingRate>100</SamplingRate>
  <Files><File><FileName>sub\\rec.bin</FileName><TStart>2024-03-01T20:00:00.500</TStart></File></Files>
  <Channels>{chs}</Channels><AcquisitionType>int16</AcquisitionType><HeaderOffset>0</HeaderOffset>
 </Acquisition>
 <Hypnogram><SamplingRate>0.2</SamplingRate>
  <Files><File><FileName>rec.H</FileName><TStart>2024-03-01T20:00:05.500</TStart></File></Files>
  <Statuses>
   <Status><Level>0</Level><Label>ND</Label><Color>4286611584</Color></Status>
   <Status><Level>1</Level><Label>WK</Label><Color>4278190335</Color></Status>
   <Status><Level>2</Level><Label>SWS</Label><Color>4294901760</Color></Status>
  </Statuses>
 </Hypnogram>
</Animal>"""


@pytest.fixture
def v1(tmp_path):
    (tmp_path / "sub").mkdir()
    np.arange(100 * 600 * 2, dtype="<i2").tofile(tmp_path / "sub" / "rec.bin")   # 2 enabled channels, 10 min
    hyp = np.zeros(595, "<u2")
    hyp[100:200], hyp[300:400] = 1, 2
    hyp.tofile(tmp_path / "rec.H")
    chs = ch("EEG", 2 ** 16, enable=True) + ch("OFF", enable=False) + ch("EMG", 2 ** 16, o=1, g=2, enable=True)
    (tmp_path / "rat12.exp").write_text(V1.format(chs=chs), encoding="utf-8")
    return tmp_path / "rat12.exp"


def test_v1_signals(v1):
    rec = ep.open(v1)
    assert rec.version == 1 and rec.name == "Rat12"
    assert rec.channel_names == ["EEG", "EMG"]                    # disabled channel not in the .bin
    assert rec.duration == pytest.approx(600)
    assert rec["EEG"].samples(0, 3, raw=True).tolist() == [0, 2, 4]
    assert rec["EMG"].samples(0, 3, raw=True).tolist() == [1, 3, 5]
    # range 2^16 over 16 bits -> factor 1; EMG: (raw - 1) / 2
    assert rec.read("EMG", 0, 0.03).tolist() == [0, 1, 2]
    x, t = rec.read(["EEG", "EMG"], 1, duration=0.02, times=True)
    assert x.shape == (2, 2) and t.tolist() == [1.0, 1.01] and x[0, 0] == 200


def test_v1_hypnogram(v1):
    rec = ep.open(v1)
    h = rec.states()
    assert h.name == "Hypnogram" and h.epoch == 5 and h.rate == 1 and h.start == pytest.approx(5)
    assert [s.label for s in h.states] == ["ND", "WK", "SWS"] and h.states[1].color == "#0000ff"
    assert h.at(5 + 150) == 1 and h.at(5 + 350) == 2 and h.at(1) == -1
    hyp = rec.hypnogram()
    assert len(hyp) == 600 and hyp[0] == -1 and hyp[5 + 150] == 1 and hyp[599] == 0
    a, b, c = h.bouts()
    assert list(zip(a.tolist(), b.tolist(), c.tolist()))[:3] == [(5, 105, 0), (105, 205, 1), (205, 305, 0)]
    assert h.durations() == {"ND": 395.0, "WK": 100.0, "SWS": 100.0}


def test_v1_mat_events(v1, tmp_path):
    sio = pytest.importorskip("scipy.io")
    sio.savemat(tmp_path / "ev.mat", {"Data": {"Event": {"Deb": np.array([10.0, 2.0, 50.0]),
                                                          "End": np.array([12.0, 3.0, 51.5]),
                                                          "Type": np.array([1, 0, 1])},
                                               "Settings": np.array([{"Chan": 1}, {"Chan": np.array([1, 2])}],
                                                                    dtype=object)}})
    rec = ep.open(v1)
    ev = rec.load_events(str(tmp_path / "ev.mat"), "Glides", labels={1: "glide"})
    assert rec.events("Glides") is ev and len(ev) == 3
    assert ev.start.tolist() == [2.0, 10.0, 50.0] and ev.code.tolist() == [0, 1, 1]
    assert ev.channel.tolist() == ["EEG", "EEG,EMG", "EEG,EMG"]
    g = ev.select(label="glide", min_duration=1.6)
    assert g.start.tolist() == [10.0] and g.label.tolist() == ["glide"]
    assert ev.select(t0=11, t1=60).start.tolist() == [10.0, 50.0]


# ============================================================================ v2
V2 = """<?xml version="1.0" encoding="utf-8"?>
<Animal><FormatVersion>2</FormatVersion><Name>B</Name>
 <AcquisitionGroups><Group><Name>Ephy</Name><Format>bin</Format><SamplingRate>10</SamplingRate>
  <AcquisitionType>uint16</AcquisitionType><NbChan>1</NbChan>
  <Files><File><FileName>a.bin</FileName><TStart>2025-05-01T10:00:00.000+02:00</TStart></File></Files>
  <Channels>{chs}</Channels></Group></AcquisitionGroups>
 <ScoringTracks>
  <Track><Type>Epoch</Type><Name>Hypno</Name><EpochDuration>4</EpochDuration><SamplingRate>0.5</SamplingRate>
   <DataType>int16</DataType><DefaultCode>0</DefaultCode>
   <Files><File><FileName>h.H</FileName><TStart>2025-05-01T10:00:10.000+02:00</TStart></File></Files>
   <Statuses><Status><Level>3</Level><Label>SWS</Label><Color>#ff0000</Color></Status></Statuses></Track>
  <Track><Type>Event</Type><Name>Spindles</Name>
   <Files><File><FileName>s.events.tsv</FileName><TStart>2025-05-01T10:00:20.000+02:00</TStart></File></Files></Track>
  <Track><Type>Marker</Type><Name>Stims</Name>
   <Files><File><FileName>m.markers.tsv</FileName><TStart>2025-05-01T10:00:00.000+02:00</TStart></File></Files></Track>
 </ScoringTracks>
</Animal>"""


def test_v2(tmp_path):
    np.arange(10 * 100, dtype="<u2").tofile(tmp_path / "a.bin")
    np.array([0, 3, 3, 0], "<i2").tofile(tmp_path / "h.H")
    (tmp_path / "s.events.tsv").write_text(
        "# PySleep events 1\n# state\t1\tspindle\ts\t#00ff00\t\t\nstart_s\tend_s\tcode\tlabel\tcomment\tchannel\n"
        "5\t6.5\t1\tspindle\tnice\tEEG\n1\t2\t1\tspindle\t\t\n", encoding="utf-8")
    (tmp_path / "m.markers.tsv").write_text(
        "# PySleep markers 1\ntime_s\tcode\tlabel\tcomment\ttime\n42.5\t2\t\t\t\n", encoding="utf-8")
    (tmp_path / "b.exp").write_text(V2.format(chs=ch("EEG")), encoding="utf-8")
    rec = ep.open(tmp_path / "b.exp")
    assert [t.kind for t in rec.tracks] == ["states", "events", "markers"]
    h = rec.states("Hypno")
    assert h.rate == 0.5 and h.start == 10 and h.values.tolist() == [0, 3, 3, 0]
    assert h.at([10, 12, 13.9, 16]).tolist() == [0, 3, 3, 0] and h.labels == {3: "SWS"}
    assert rec.hypnogram("Hypno", step=2)[5:9].tolist() == [0, 3, 3, 0]
    ev = rec.events()
    assert ev.start.tolist() == [21, 25] and ev.end.tolist() == [22, 26.5]          # + TStart of the file
    assert ev.comment.tolist() == ["", "nice"] and ev.labels == {1: "spindle"}
    assert rec.markers().time.tolist() == [42.5]


# ============================================================================ v3
def v3_xml(groups, tid="abc", utc="+01:00"):
    return f"""<?xml version='1.0' encoding='utf-8'?>
<Animal><FormatVersion>3</FormatVersion><Id>{tid}</Id><Name>PA</Name><UtcOffset>{utc}</UtcOffset>
<AcquisitionGroups>{groups}</AcquisitionGroups></Animal>"""


def group(name, fs, dtype, nchan, files, chs, extra="", filedir="Signals"):
    fl = "".join(f"<File><FileName>{f}</FileName><TStart>{t}</TStart>{x}</File>" for f, t, x in files)
    return (f"<Group><Name>{name}</Name><Format>bin</Format>{extra}<SamplingRate>{fs}</SamplingRate>"
            f"<AcquisitionType>{dtype}</AcquisitionType><NbChan>{nchan}</NbChan><HeaderOffset>0</HeaderOffset>"
            f"<Files><FileDir>{filedir}</FileDir>{fl}</Files><Channels>{chs}</Channels></Group>")


@pytest.fixture
def v3(tmp_path):
    s = tmp_path / "Signals"
    s.mkdir()
    # Ephy: 100 Hz int16, 2 files with a 10 s gap; Acc: int24, 10 Hz, starts 5 s later
    np.arange(100 * 20 * 2, dtype="<i2").tofile(s / "e1.bin")
    np.full((100 * 20, 2), 7, "<i2").tofile(s / "e2.bin")
    v = np.array([-1, 1, -(2 ** 23), 2 ** 23 - 1] * 5, np.int64)
    b = (v & 0xFFFFFF).astype("<u4").view(np.uint8).reshape(-1, 4)[:, :3]
    b.tofile(s / "acc.bin")
    g1 = group("Ephy", 100, "int16", 2, [("e1.bin", "2026-01-24T11:50:00.000+01:00", ""),
                                         ("e2.bin", "2026-01-24T11:50:30.000+01:00", "")],
               ch("EEG", 2 ** 16) + ch("EMG", 2 ** 16))
    g2 = group("Acc", 10, "int24", 1, [("acc.bin", "2026-01-24T11:50:05.000+01:00", "")], ch("X", 2 ** 24))
    (tmp_path / "pa.exp").write_text(v3_xml(g1 + g2), encoding="utf-8")
    e = tmp_path / "Events"
    e.mkdir()
    (e / "pa_Hypnogram.epochs.tsv").write_text(
        "# PySleep epochs 2\n# name\tHypnogram\n# recording\tabc\n# tstart\t2026-01-24T11:50:00.000+01:00\n"
        "# epoch\t5\n# rate\t1\n# default\t0\n# density\tpa_Hypnogram.density.tsv\n"
        "# state\t1\tAW\t1\t#0000ff\t\t\n# state\t3\tSWS\t3\t#ff0000\t\t\n"
        "start_s\tend_s\tcode\tlabel\tstart_time\n20\t30\t\tSWS\t\n0\t20\t1\tAW\t\n", encoding="utf-8")
    (e / "pa_Hypnogram.density.tsv").write_text(
        "# PySleep density 1\n# tstart\t2026-01-24T11:50:00.000+01:00\n# rate\t1\n# codes\t1\t3\n"
        "start_s\tAW\tSWS\n0\t0.9\t0.1\n25\t0,2\t0,8\n", encoding="utf-8")
    (e / "pa_Breath.events.tsv").write_text(
        "# PySleep events 1\n# name\tBreathing\n# recording\tabc\n# tstart\t2026-01-24T11:50:10.000+01:00\n"
        "# state\t1\tbreath\tb\t#ff0000\t\t\nstart_s\tend_s\tcode\tlabel\tcomment\tstart_time\tchannel\n"
        "1\t2\t1\tbreath\t\t\t\n", encoding="utf-8")
    (e / "other.events.tsv").write_text(                       # track of another .exp of the folder
        "# PySleep events 1\n# name\tOther\n# recording\tzzz\nstart_s\tend_s\tcode\n1\t2\t1\n", encoding="utf-8")
    return tmp_path / "pa.exp"


def test_v3_signals(v3):
    rec = ep.open(v3)
    assert rec.version == 3 and rec.id == "abc" and rec.utc_offset == 1
    assert rec.start == datetime(2026, 1, 24, 11, 50, tzinfo=timezone(timedelta(hours=1)))
    assert rec.duration == pytest.approx(50)
    eeg = rec.read("EEG", 19.98, 30.02, raw=True)                 # end of file 1, gap, start of file 2
    assert eeg[:2].tolist() == [3996, 3998] and np.isnan(eeg[2:-2]).all() and eeg[-2:].tolist() == [7, 7]
    assert rec.read("EEG", "2026-01-24 11:50:31", duration=0.02).tolist() == [7, 7]
    assert rec.read("EEG", datetime(2026, 1, 24, 10, 50, 31, tzinfo=timezone.utc), duration=0.01).tolist() == [7]
    x, t = rec.read("X", times=True)                               # int24, starts 5 s later
    assert t[0] == 0 and np.isnan(x[:50]).all() and len(x) == 70
    assert rec.read("X", 5, 5.4, raw=True).tolist() == [-1, 1, -(2 ** 23), 2 ** 23 - 1]
    assert rec.read("X", 5, 5.4).tolist() == [-1, 1, -(2 ** 23), 2 ** 23 - 1]   # range 2^24 / 24 bits = 1
    with pytest.raises(ValueError, match="different acquisition groups"):
        rec.read(["EEG", "X"], 0, 1)
    with pytest.raises(KeyError, match="no channel"):
        rec["nope"]
    assert rec.time(31).isoformat() == "2026-01-24T11:50:31+01:00"


def test_v3_tracks(v3):
    rec = ep.open(v3)
    assert [t.name for t in rec.tracks] == ["Hypnogram", "Breathing"]      # "Other" belongs to another .exp
    h = rec.states()
    assert h.values.tolist() == [1] * 20 + [3] * 10 and h.code_of("SWS") == 3
    assert h.density.shape == (30, 2) and h.density_codes == [1, 3]
    assert h.density[25].tolist() == pytest.approx([0.2, 0.8]) and h.density[1].tolist() == [0, 0]
    assert rec.hypnogram()[[0, 19, 20, 29, 30, 49]].tolist() == [1, 1, 3, 3, -1, -1]
    assert rec.events("breathing").start.tolist() == [11.0]


def test_v3_time_correction(tmp_path):
    """TimeShift of the group and of a file, TimeScale (drift)."""
    (tmp_path / "Signals").mkdir()
    np.zeros(100, "<i2").tofile(tmp_path / "Signals" / "a.bin")
    np.zeros(100, "<i2").tofile(tmp_path / "Signals" / "b.bin")
    g1 = group("G1", 10, "int16", 1, [("a.bin", "2026-01-01T00:00:00.000+01:00", "")], ch("A"))
    g2 = group("G2", 10, "int16", 1, [("b.bin", "2026-01-01T00:00:00.000+01:00", "<TimeShift>-2</TimeShift>")],
               ch("B"), extra="<TimeShift>5</TimeShift><TimeScale>2</TimeScale>"
                              "<TimeAnchor>2026-01-01T00:00:00.000+01:00</TimeAnchor>")
    (tmp_path / "t.exp").write_text(v3_xml(g1 + g2), encoding="utf-8")
    rec = ep.open(tmp_path / "t.exp")
    b = rec.group("G2")
    assert b.fs == 5 and b.fs_nominal == 10
    # t = anchor + 5 + 2 * (t_orig - anchor), t_orig = start - 2 s -> 1 s
    assert b.files[0].start_sample / b.fs == pytest.approx(1)
    assert b.coverage() == [(1.0, 21.0)]


def test_time_file(tmp_path):
    (tmp_path / "Signals").mkdir()
    np.array([0, 10, 20], "<i2").tofile(tmp_path / "Signals" / "c.bin")
    np.array([0.0, 0.5, 2.0], "<f8").tofile(tmp_path / "Signals" / "c.time")
    g = group("CSV", 2, "int16", 1, [("c.bin", "2026-01-01T00:00:00.000+01:00", "<TimeFile>c.time</TimeFile>")],
              ch("V", 2 ** 16))
    (tmp_path / "c.exp").write_text(v3_xml(g), encoding="utf-8")
    rec = ep.open(tmp_path / "c.exp")
    assert rec.read("V").tolist() == pytest.approx([0, 10, 13.333333, 16.666667, 20])


def test_missing_file_warns(tmp_path):
    g = group("G", 10, "int16", 1, [("nope.bin", "2026-01-01T00:00:00.000+01:00", "")], ch("A"))
    (tmp_path / "m.exp").write_text(v3_xml(g), encoding="utf-8")
    with pytest.warns(UserWarning, match="not found"):
        rec = ep.open(tmp_path / "m.exp")
    assert rec.problems and rec.read("A").size == 0


def test_to_frame(v3):
    pytest.importorskip("pandas")
    rec = ep.open(v3)
    df = rec.states().to_frame()
    assert df.label.tolist() == ["AW", "SWS"] and df.duration.tolist() == [20, 10]
    assert rec.events().to_frame().columns.tolist()[:5] == ["start", "end", "duration", "code", "label"]
