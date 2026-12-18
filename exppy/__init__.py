"""exppy — read .exp recordings (SlipAnalysis v1, SnooPy v2 / v3): signals and events.

    import exppy as ep

    rec = ep.open("rat.exp")                    # nothing loaded in memory
    print(rec)                                  # groups, channels, tracks
    x = rec.read("EEG1", 3600, 3660)            # float32, physical units
    X, t = rec.read(["EEG1", "EMG"], "2026-01-01 22:00", duration=60, times=True)
    hyp = rec.hypnogram()                       # one code per second, -1 = not scored
    ev = rec.events("Glides").select(code=1)    # intervals; ev.start, ev.end, ev.to_frame()

Times are seconds from the recording start (rec.start). Read-only: nothing is ever written.
"""
from .recording import Recording, open_exp
from .signals import Channel, Group
from .tracks import EventTrack, MarkerTrack, State, StateTrack, read_mat_events, read_track_file

open = open_exp          # noqa: A001  (ep.open)

__version__ = "0.1.0"
__all__ = ["open", "open_exp", "Recording", "Group", "Channel", "StateTrack", "EventTrack", "MarkerTrack",
           "State", "read_mat_events", "read_track_file"]
