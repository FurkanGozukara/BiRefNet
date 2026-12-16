# Vendored from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1: mocap/foot_contacts.py (pure timing helpers only; project edit files, body tracks and timeline code dropped).
"""Sparse contact timing records. Frames are zero-based, end-exclusive."""


def normalize_track(track, frames=None, *, join_adjacent=False):
    result=[]
    for start,end in sorted(track):
        if not isinstance(start,int) or not isinstance(end,int) or not 0<=start<end or (frames is not None and end>frames):
            raise ValueError('Contact intervals must be within the motion frame range')
        if result and (start<result[-1][1] or (join_adjacent and start==result[-1][1])):
            result[-1]=(result[-1][0],max(end,result[-1][1]))
        else:
            result.append((start,end))
    return result


def normalize_ranges(ranges, frames):
    if len(ranges) not in (2,4):raise ValueError('Expected two foot or four foot/hand tracks')
    return [None if track is None else normalize_track(track,frames) for track in ranges]


def apply_timing_overrides(active, ranges):
    manual=[False]*active.shape[1]
    if ranges is not None:
        for column,track in enumerate(normalize_ranges(ranges,len(active))[:active.shape[1]]):
            if track is None:continue
            manual[column]=True
            active[:,column]=False
            for start,end in track:
                active[start:end,column]=True
    return manual


def timing_pair(ranges, first):
    """Return None when neither side has a manual override."""
    pair=ranges[first:first+2] if ranges is not None else []
    return pair if any(track is not None for track in pair) else None


def range_mask(ranges, frames):
    """[frames] booleans, True on the frames inside the [start, end) intervals of an option track."""
    import numpy as np
    inside=np.zeros(frames,bool)
    for start,end in normalize_track(ranges,frames):inside[start:end]=True
    return inside


def segment_ranges(segments):
    return [[(int(s['start']),int(s['end'])) for s in segments if s['foot']==foot] for foot in range(2)]
