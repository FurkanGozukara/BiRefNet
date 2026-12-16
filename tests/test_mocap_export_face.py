"""Track Face (RGB MoCap face capture) tests: exports, smoothing, neutral and save/load on synthetic FaceTracks (numpy
only), plus one capture smoke test that skips without mediapipe or the Face Landmarker model."""
import csv
import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from rmbg_app.mocap.face import (CHANNELS, LIVE_LINK_CHANNELS, LIVE_LINK_HEADER, MODEL_BYTES, POINTS, FaceTrack,
                                 character_weights, export_face, expression_values, face_path, live_link_timecode,
                                 set_neutral, smooth_face)
from rmbg_app.mocap.face import runtime
from rmbg_app.mocap.face.smoothing import expression_profile, percentile_filter_nearest, steady_eyes

FPS = 25.0
JAW = CHANNELS.index('jawOpen')


def _track(frames=40, seed=0, gaps=((0, 3), (10, 15)), **kw):
    rng = np.random.default_rng(seed)
    valid = np.ones(frames, bool)
    for a, b in gaps:
        valid[a:b] = False
    coeffs = rng.uniform(0, 1, (frames, 52)).astype(np.float32)
    coeffs[:, CHANNELS.index('tongueOut')] = 0
    coeffs[~valid] = np.nan
    landmarks = rng.uniform(0, 1000, (frames, len(POINTS), 3)).astype(np.float32)
    landmarks[~valid] = np.nan
    return FaceTrack(coeffs=coeffs, valid=valid, fps=FPS, landmarks=landmarks, size=(1920, 1080), **kw)


def _rows(path, delimiter=','):
    text = Path(path).read_text(encoding='utf8')
    return [row for row in csv.reader(io.StringIO(''.join(l + '\n' for l in text.splitlines() if not l.startswith('#'))),
                                      delimiter=delimiter)]


# ----------------------------------------------------------------------------- data

def test_package_imports_without_mediapipe():
    assert len(CHANNELS) == 52 and len(set(CHANNELS)) == 52
    assert sorted(LIVE_LINK_CHANNELS) == sorted(CHANNELS)
    assert len(POINTS) == 105


def test_state_and_held():
    t = _track(frames=20, gaps=((0, 3), (10, 15)))
    names = t.state_names()
    assert names[:3] == ['missing'] * 3 and names[3] == 'tracked'
    assert names[10:15] == ['held'] * 5 and names[15] == 'tracked'
    assert t.held[12] == 9 and t.held[0] == -1


def test_save_load_round_trip(tmp_path):
    t = set_neutral(_track(start_seconds=1.5, options=dict(steady_blinks=True), meta=dict(mediapipe='x')), 5)
    path = t.save(tmp_path / 'face.npz')
    with np.load(path, allow_pickle=False) as z:   # no pickles needed
        assert 'coeffs' in z.files
    u = FaceTrack.load(path)
    assert np.array_equal(u.coeffs, t.coeffs, equal_nan=True)
    assert np.array_equal(u.landmarks, t.landmarks, equal_nan=True)
    assert np.array_equal(u.valid, t.valid)
    assert (u.fps, u.neutral_frame, u.start_seconds, u.size, u.smoothed) == (FPS, 5, 1.5, (1920, 1080), False)
    assert u.options == dict(sensitive_detection=False, jaw_from_lips=False, steady_blinks=True)
    assert u.meta == dict(mediapipe='x')


# ----------------------------------------------------------------------------- smoothing / neutral

def test_one_euro_first_steps_match_formula():
    t = _track(frames=3, gaps=())
    smooth = smooth_face(t)
    assert smooth.smoothed and smooth_face(smooth) is smooth
    assert np.array_equal(smooth.coeffs[0], t.coeffs[0])        # first sample passes through
    x0, x1 = t.coeffs[0].astype(np.float64), t.coeffs[1].astype(np.float64)
    dt = 1 / FPS
    alpha = lambda c: 1 / (1 + 1 / (2 * np.pi * c * dt))   # noqa: E731
    deriv = alpha(1.) * (x1 - x0) / dt
    lo, beta, hi = np.array([expression_profile(n) for n in CHANNELS]).T
    cutoff = np.minimum(hi, lo + beta * np.abs(deriv))
    expect = x0 + alpha(cutoff) * (x1 - x0)
    assert np.allclose(smooth.coeffs[1], expect, atol=1e-6)


def test_smoothing_keeps_missing_frames_and_constant_signal():
    t = _track()
    t.coeffs[t.valid] = 0.25
    s = smooth_face(t)
    assert np.isnan(s.coeffs[~t.valid]).all()
    assert np.allclose(s.coeffs[t.valid], 0.25)


def test_percentile_filter_matches_bruteforce_and_scipy():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, 97).astype(np.float32)
    size = 2 * round(FPS) + 1
    got = percentile_filter_nearest(x, 20, size)
    pad = np.pad(x, size // 2, mode='edge')
    brute = np.array([np.sort(pad[i:i + size])[int(size * .2)] for i in range(len(x))])
    assert np.array_equal(got, brute)
    ndimage = pytest.importorskip('scipy.ndimage')
    assert np.array_equal(got, ndimage.percentile_filter(x, 20, size=size, mode='nearest'))


def test_steady_blinks_merges_eyes():
    t = _track(frames=100, gaps=())
    left, right = CHANNELS.index('eyeBlinkLeft'), CHANNELS.index('eyeBlinkRight')
    t.coeffs[:, [left, right]] = 0.1
    t.coeffs[20:60, left] = 0.9            # one eye "closed" for long: not a blink
    t.coeffs[80:83, [left, right]] = 0.95   # a real blink: both eyes briefly
    out = steady_eyes(t.coeffs, t.valid, FPS, list(CHANNELS))
    assert np.array_equal(out[:, left], out[:, right])
    assert out[20:60, left].max() < 0.05
    assert out[81, left] > 0.9


def test_set_neutral_and_relative_values():
    t = _track()
    with pytest.raises(ValueError):
        set_neutral(t, 12)          # held frame
    with pytest.raises(ValueError):
        set_neutral(t, 400)
    n = set_neutral(t, 20)
    raw = expression_values(n, smooth=False)
    assert np.all(raw[20] == 0)
    base = t.coeffs[20]
    expect = np.clip((t.coeffs[30] - base) / np.maximum(1 - base, .1), 0, 1)
    assert np.allclose(raw[30], expect)
    smooth = expression_values(n, smooth=True)
    assert np.all(smooth[20] == 0)          # neutral stays exactly neutral after filtering
    assert set_neutral(n, None).neutral_frame is None


# ----------------------------------------------------------------------------- exports

def test_live_link_timecode():
    assert live_link_timecode(0, 25) == '00:00:00:00.000'
    assert live_link_timecode(1, 25) == '00:00:00:01.200'
    assert live_link_timecode(30, 30) == '00:00:01:00.000'
    assert live_link_timecode(1, 60) == '00:00:00:00.500'
    assert live_link_timecode(25 * 3725, 25) == '01:02:05:00.000'


def test_live_link_csv(tmp_path):
    t = _track()
    path = export_face(t, tmp_path / 'take_face.csv', 'livelink_csv', smooth=False, leading_frames=1)
    rows = _rows(path)
    assert tuple(rows[0]) == LIVE_LINK_HEADER and len(rows[0]) == 2 + 52 + 9
    assert rows[0][2] == 'EyeBlinkLeft' and rows[0][-1] == 'RightEyeRoll'
    body = rows[1:]
    assert len(body) == 1 + t.frames
    assert [r[0] for r in body[:3]] == ['00:00:00:00.000', '00:00:00:01.200', '00:00:00:02.400']
    assert all(r[1] == '61' for r in body)
    assert all(v == '0' for v in body[0][2:])                 # leading reference frame
    assert all(v == '0' for v in body[1][2:54])               # missing before the first detection
    col = 2 + LIVE_LINK_CHANNELS.index('jawOpen')
    assert body[1 + 3][col] == f'{t.coeffs[3, JAW]:.7f}'
    assert body[1 + 12][col] == f'{t.coeffs[9, JAW]:.7f}'     # held through the gap
    assert all(v == '0' for v in body[5][54:])                # head/eye rotations are zero
    assert path.read_bytes().count(b'\r') == 0


def test_txt_export(tmp_path):
    t = _track(start_seconds=2.0)
    path = export_face(t, tmp_path / 'take_face.txt', 'txt', smooth=True, leading_frames=1, name='Actor "A"')
    text = path.read_text(encoding='utf8')
    lines = text.splitlines()
    assert lines[0] == '# rgbmocap_face_v1' and lines[4] == '# person="Actor \\"A\\""'
    assert lines[5] == '# fps=25.000000000; capture_fps=25.0; capture_start=2.000000000'
    rows = _rows(path, '\t')
    assert rows[0][:6] == ['export_frame', 'export_seconds', 'source_frame', 'source_seconds', 'state',
                           'last_detected_source_frame'] and tuple(rows[0][6:]) == CHANNELS
    assert rows[1][:6] == ['0', '0.000000000', '', '', 'reference', ''] and rows[1][6] == '0.0'
    assert rows[2][:6] == ['1', '0.040000000', '0', '2.000000000', 'missing', ''] and rows[2][6:] == [''] * 52
    assert rows[5][4:6] == ['tracked', '3']
    assert rows[13][4:6] == ['held', '9'] and rows[13][6:] == rows[11][6:]
    smoothed = expression_values(t, smooth=True)
    assert rows[5][6 + JAW] == f'{smoothed[3, JAW]:.7f}'


def test_start_frame_and_resampled_timeline(tmp_path):
    t = _track(gaps=())
    rows = _rows(export_face(t, tmp_path / 'a.csv', smooth=False, start_frame=5, leading_frames=2))[1:]
    assert len(rows) == 2 + t.frames
    assert rows[0][0] == live_link_timecode(5, FPS) and rows[2][0] == live_link_timecode(7, FPS)
    rows = _rows(export_face(t, tmp_path / 'b.txt', 'txt', smooth=False, fps=50), '\t')[1:]
    assert len(rows) == 2 * t.frames
    assert [r[2] for r in rows] == [str(round(i / 50 * FPS)) for i in range(2 * t.frames)]   # RGB MoCap resolve()
    with pytest.raises(ValueError):
        export_face(t, tmp_path / 'c.csv', 'fbx')


def test_character_weights_and_face_path():
    t = _track()
    names, w = character_weights(t, smooth=False)
    assert names == CHANNELS and w.shape == (t.frames, 52) and np.isfinite(w).all()
    assert np.array_equal(w[0], t.coeffs[3]) and np.array_equal(w[12], t.coeffs[9])
    assert face_path('out/take.fbx').name == 'take_face.csv'
    assert face_path('out/take.fbx', 'txt').name == 'take_face.txt'


# ----------------------------------------------------------------------------- capture

def test_missing_mediapipe_message(tmp_path, monkeypatch):
    from rmbg_app.mocap.face import capture_face
    model = tmp_path / 'face_landmarker.task'
    with open(model, 'wb') as f:
        f.truncate(MODEL_BYTES)
    monkeypatch.delitem(sys.modules, 'mediapipe', raising=False)
    monkeypatch.setattr(runtime, 'available', lambda: False)
    with pytest.raises(ImportError, match='mediapipe'):
        capture_face([np.zeros((64, 64, 3), np.uint8)], FPS, model_path=model)
    with pytest.raises(FileNotFoundError):
        capture_face([np.zeros((64, 64, 3), np.uint8)], FPS, model_path=tmp_path / 'none.task')


def _model():
    path = os.environ.get('RMBG_FACE_MODEL')
    if path:
        return Path(path)
    try:
        return runtime.default_model_path()
    except Exception:
        return None


def test_capture_smoke():
    """Real Face Landmarker on CPU: blank frames give no face; a face clip (RMBG_FACE_TEST_CLIP) gives coefficients."""
    if not runtime.available():
        pytest.skip('mediapipe is not installed')
    model = _model()
    if model is None or not model.is_file():
        pytest.skip('Face Landmarker model is not downloaded')
    from rmbg_app.mocap.face import capture_face
    frames = [np.zeros((360, 640, 3), np.uint8) for _ in range(4)]
    box = np.array([[100, 20, 300, 340], [np.nan] * 4, [100, 20, 300, 340], [100, 20, 300, 340]])
    track = capture_face(frames, FPS, box, model_path=model, sensitive=True)
    assert track.coeffs.shape == (4, 52) and not track.valid.any() and np.isnan(track.coeffs).all()
    assert 'matplotlib' not in sys.modules or hasattr(sys.modules['matplotlib'], '__file__')
    track = capture_face(iter(frames), FPS, model_path=model)
    assert track.frames == 4 and track.meta['boxed'] is False
    clip = os.environ.get('RMBG_FACE_TEST_CLIP')
    if clip:
        import cv2
        reader = cv2.VideoCapture(clip)
        rgb = []
        while len(rgb) < 25:
            ok, bgr = reader.read()
            if not ok:
                break
            rgb.append(np.ascontiguousarray(bgr[..., ::-1]))
        track = capture_face(rgb, FPS, model_path=model, jaw_from_lips=True)
        assert track.valid.mean() > .8
        assert np.all((track.coeffs[track.valid] >= 0) & (track.coeffs[track.valid] <= 1))
