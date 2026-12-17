"""SAM 3.1 video: a track that drifts onto a person another track already follows (V1.0, Object Studio on
m_matrix 5-11 s, concept "person": objects 1 / 4 and 3 / 5 filled with a dot grid from about 3 s into the range).

Two tracks scoring the same pixels nearly equally are split pixel by pixel by "one object per pixel", which leaves
a regular grid of dots in both. The smaller same-concept track lying inside the bigger one is left out, and hidden
for good after DUP_FRAMES frames."""
import pytest

torch = pytest.importorskip("torch")

from rmbg_app.engines.sam3 import sam3_engine as se  # noqa: E402
from rmbg_app.engines.sam3.tracker import LOW_RES, apply_non_overlap  # noqa: E402


def _logits(box, value, rough=0.0, seed=0):
    t = torch.full((1, 1, LOW_RES, LOW_RES), -8.0)
    y0, y1, x0, x1 = box
    t[..., y0:y1, x0:x1] = value
    if rough:
        g = torch.Generator().manual_seed(seed)
        t[..., y0:y1, x0:x1] += rough * torch.rand((y1 - y0, x1 - x0), generator=g)
    return t


AGENT = (40, 260, 150, 280)
TEXTS = {1: "person", 2: "person", 4: "person", 7: "bag"}


def _frame(dup_box=(60, 250, 160, 270)):
    return {1: _logits(AGENT, 4.0, 0.5, 1), 4: _logits(dup_box, 4.0, 0.5, 2),  # 4 drifted onto 1's man
            2: _logits((40, 200, 10, 100), 5.0),                                 # another man, apart
            7: _logits((150, 200, 160, 200), 6.0)}                               # a bag he holds: other concept


def test_same_concept_track_inside_another_is_left_out_then_hidden():
    state, logs = {}, []
    for k in range(se.DUP_FRAMES):
        out = se.suppress_duplicates(_frame(), TEXTS, state, logs.append)
        assert set(out) == {1, 2, 7}                       # left out from the first frame (no dotted frame)
        assert (4 in state["hidden"]) == (k == se.DUP_FRAMES - 1)
    assert logs == ["[SAM3] object 4 follows the same person as object 1: hidden from here on"]
    # hidden for the rest of the shot, even where it no longer overlaps
    out = se.suppress_duplicates(_frame(dup_box=(0, 30, 0, 30)), TEXTS, state, logs.append)
    assert set(out) == {1, 2, 7} and len(logs) == 1


def test_a_brief_overlap_does_not_hide_for_good():
    state = {}
    se.suppress_duplicates(_frame(), TEXTS, state)
    out = se.suppress_duplicates(_frame(dup_box=(0, 30, 0, 30)), TEXTS, state)  # apart again: the run resets
    assert set(out) == {1, 2, 4, 7} and not state["hidden"] and not state["runs"]


def test_objects_without_a_concept_are_never_touched():
    state = {}
    for _ in range(5):
        out = se.suppress_duplicates(_frame(), {}, state)
    assert set(out) == {1, 2, 4, 7}


def test_the_survivor_is_solid_where_the_pair_made_dots():
    f = _frame()
    pair = apply_non_overlap(torch.cat([f[1], f[4]], 0)) > 0
    y0, y1, x0, x1 = 60, 250, 160, 270
    inside = pair[0, 0, y0:y1, x0:x1]
    assert 0.2 < inside.float().mean() < 0.8           # before: object 1 has holes in a grid over the man
    out = se.suppress_duplicates(f, TEXTS, {})
    kept = apply_non_overlap(torch.cat([out[o] for o in sorted(out)], 0)) > 0
    ids = sorted(out)
    man = kept[ids.index(1), 0, y0:y1, x0:x1] | kept[ids.index(7), 0, y0:y1, x0:x1]  # the bag he holds stays its own
    assert man.all()
