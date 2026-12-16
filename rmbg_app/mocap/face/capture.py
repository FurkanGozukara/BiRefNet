# Adapted from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1, mocap/face_capture.py; one person per call, RGB frames in, project/archive/surface-binding plumbing removed.
"""Track Face: MediaPipe Face Landmarker (CPU) ARKit 52 blendshapes for one person, in the person's body box."""
from __future__ import annotations

from contextlib import ExitStack
from time import perf_counter

import numpy as np

from .data import CHANNELS, POINT_INDEX, POINTS, FaceTrack, face_options
from .runtime import check_model, default_model_path, import_mediapipe

# Sensitive Detection: small or turned faces often score under MediaPipe's 0.5
# default. Identity is still checked against the person's track.
SENSITIVE = dict(min_face_detection_confidence=.1, min_face_presence_confidence=.1, min_tracking_confidence=.1)


def crop(image, box, cv2, np):
    if box is None:
        return image, (0,0,image.shape[1],image.shape[0])
    x1,y1,x2,y2 = box
    height = y2-y1
    side = round(max(64, .44*height, min(.9*(x2-x1), .59*height)))
    left,top = np.rint(np.array(((x1+x2)/2,y1+.132*height))-side/2).astype(int)
    h,w = image.shape[:2]
    a,b,c,d = max(0,left),max(0,top),min(w,left+side),min(h,top+side)
    if c<=a or d<=b:
        return None, None
    patch = cv2.copyMakeBorder(image[b:d,a:c],b-top,top+side-d,a-left,left+side-c,cv2.BORDER_REPLICATE)
    return patch, (left,top,side,side)


def read_face(patch, placement, detect, mp, cv2, np):
    # RGB frames in (RGB MoCap decodes BGR with OpenCV and converts here; resize is per channel, so identical).
    if patch is None:
        return None
    ratio=384/max(patch.shape[:2])
    size=(max(1,round(patch.shape[1]*ratio)),max(1,round(patch.shape[0]*ratio)))
    rgb=np.ascontiguousarray(cv2.resize(patch,size))
    result=detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
    if not result.face_landmarks or not result.face_blendshapes:
        return None
    raw=np.asarray([(p.x,p.y,p.z) for p in result.face_landmarks[0]],dtype=np.float32)
    if raw.shape!=(478,3) or not np.isfinite(raw).all():
        return None
    x,y,w,h=placement
    return raw*[w,h,w]+[x,y,0], result.face_blendshapes[0]


def square_at(image, center, side, np):
    h,w=image.shape[:2]
    side=min(int(side),h,w)
    x,y=np.clip(np.rint(np.asarray(center)-side/2).astype(int),[0,0],[w-side,h-side])
    return image[y:y+side,x:x+side],(x,y,side,side)


def find_unboxed(image, previous, stream, scout, timestamp, mp, cv2, np):
    h,w=image.shape[:2]
    length=.49*min(h,w)
    if previous is not None:
        center, size=previous
        patch,place=square_at(image,center,max(115,3.4*size),np)
        result=read_face(patch,place,lambda image:stream.detect_for_video(image,timestamp),mp,cv2,np)
        if result is not None and np.linalg.norm(result[0][1,:2]-center)<max(55,1.3*size):
            return result
    # Without a body box: search overlapping source crops to recover small faces
    # after a cut, then follow the face crop.
    tiles=[(fx*w,fy*h) for fy in (.18,.36,.55,.74,.9) for fx in (.22,.50,.78)]
    focus=previous[0] if previous is not None else np.array([w*.5,h*.4])
    tiles.sort(key=lambda xy:np.linalg.norm(focus-xy))
    found=[]
    for center in tiles:
        patch,place=square_at(image,center,length,np)
        result=read_face(patch,place,scout.detect,mp,cv2,np)
        if result is None:
            continue
        nose=result[0][1,:2]
        width=np.ptp(result[0][:468,0])
        distance=np.linalg.norm(focus-nose)
        if previous is None or distance<max(length*.8,previous[1]*2.5):
            found.append((width/(1+distance/max(length,1)),result))
        if previous is not None and found:
            break
    return max(found,key=lambda pair:pair[0])[1] if found else None


def belongs(nose, own, others, np):
    if own is None:
        return True
    x,y = nose[:2]
    x1,y1,x2,y2 = own
    width,height = x2-x1,y2-y1
    if not (x1-.08*width<=x<=x2+.08*width and y1-.1*height<=y<=y1+.38*height):
        return False

    def distance(box):
        a,b,c,d=box
        return np.hypot(x-(a+c)/2,y-(b+.11*(d-b)))
    return all(distance(own)<=distance(other)+.07*height for other in others)


def lips_open(geometry, values, valid, channels, np):
    """Jaw from Lips: raise jawOpen to the inner-lip gap, which MediaPipe's jawOpen misses on small faces."""
    p = [POINT_INDEX[n] for n in (13, 14, 33, 263)]
    jaw = list(channels).index('jawOpen')
    for i, mask in enumerate(valid):
        if not mask.any():
            continue
        g = geometry[i, mask]
        gap = np.linalg.norm(g[:, p[0]]-g[:, p[1]], axis=-1)/np.maximum(np.linalg.norm(g[:, p[2]]-g[:, p[3]], axis=-1), 1e-6)
        # Resting lips differ per person; 0.35 eye widths over the resting gap reads as fully open.
        lips = np.clip((gap-np.percentile(gap, 20))/.35, 0, 1)
        values[i, mask, jaw] = np.maximum(values[i, mask, jaw], lips)


def _boxes(box, name):
    if box is None:
        return None
    box = np.asarray(box, dtype=np.float64)
    if box.ndim != 2 or box.shape[1] != 4:
        raise ValueError(f'{name} must be a (T, 4) xyxy array.')
    return box


def capture_face(frames, fps, box=None, *, sensitive=False, jaw_from_lips=False, steady_blinks=False,
                 model_path=None, progress=None, cancel=None, other_boxes=None, start_seconds=0.0) -> FaceTrack:
    """Track one person's face in `frames` (iterable or re-openable callable of uint8 RGB (H, W, 3)) at `fps`.

    box: optional (T, 4) xyxy body boxes of the person (NaN rows = not visible: no face that frame). The face
    crop is taken from the top of the box like RGB MoCap. Without boxes the whole frame is searched in tiles and the
    face is followed. other_boxes: optional list of (T, 4) boxes of the other people, so a neighbour's face is not
    taken (RGB MoCap's identity check). progress(msg, frac); cancel: threading.Event checked every frame.
    Runs on CPU; RAM grows by ~1.6 KB per frame.
    """
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid frame rate.')
    boxes = _boxes(box, 'box')
    others = [_boxes(b, 'other_boxes') for b in (other_boxes or [])]
    path = check_model(model_path or default_model_path())
    mp = import_mediapipe()
    import cv2

    if callable(frames):
        frames = frames()
    total = len(boxes) if boxes is not None else (len(frames) if hasattr(frames, '__len__') else 0)
    chosen = face_options(dict(sensitive_detection=sensitive, jaw_from_lips=jaw_from_lips,
                               steady_blinks=steady_blinks))
    task = mp.tasks.vision
    options = task.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(path),
                                         delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=task.RunningMode.VIDEO,num_faces=1,output_face_blendshapes=True,
        **(SENSITIVE if sensitive else {}))
    channels = CHANNELS
    geometry, values, valid = [], [], []
    size = None
    began = perf_counter()
    threads = cv2.getNumThreads()
    cv2.setNumThreads(2)
    try:
        with ExitStack() as stack:
            predict = stack.enter_context(task.FaceLandmarker.create_from_options(options))
            scout = None
            latest = None
            if boxes is None:
                still = task.FaceLandmarkerOptions(base_options=options.base_options,
                           running_mode=task.RunningMode.IMAGE,num_faces=1,output_face_blendshapes=True,
                           **(SENSITIVE if sensitive else {}))
                scout = stack.enter_context(task.FaceLandmarker.create_from_options(still))
            for frame, image in enumerate(frames):
                if cancel is not None and cancel.is_set():
                    raise InterruptedError('Face capture cancelled.')
                image = np.asarray(image)
                if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                    raise ValueError('Frames must be uint8 RGB (H, W, 3).')
                size = size or (int(image.shape[1]), int(image.shape[0]))
                if boxes is not None and frame >= len(boxes):
                    raise ValueError('There are more frames than person boxes.')
                geometry.append(np.full((len(POINTS), 3), np.nan, np.float32))
                values.append(np.full(len(channels), np.nan, np.float32))
                valid.append(False)
                if progress is not None and (frame % 15 == 0 or frame == total - 1):
                    progress('Tracking face', (frame + 1) / total if total else 0.)
                own = None
                if boxes is not None:
                    if not np.isfinite(boxes[frame]).all():
                        continue
                    own = boxes[frame]
                timestamp = round(frame*1000/fps)
                if own is None:
                    result = find_unboxed(image,latest,predict,scout,timestamp,mp,cv2,np)
                else:
                    patch, placement = crop(image,own,cv2,np)
                    result = read_face(patch,placement,lambda rgb:predict.detect_for_video(rgb,timestamp),
                                       mp,cv2,np)
                if result is None:
                    continue
                raw, blendshapes = result
                if own is None:
                    latest = (raw[1,:2],np.ptp(raw[:468,0]))
                visible = [b[frame] for b in others if frame < len(b) and np.isfinite(b[frame]).all()]
                if not belongs(raw[1],own,visible,np):
                    continue
                scores = {item.category_name:item.score for item in blendshapes}
                neutral = scores.pop('_neutral',None)
                scores['tongueOut'] = 0.
                if neutral is None or set(scores) != set(channels):
                    raise ValueError('Face Landmarker returned a different blendshape schema.')
                geometry[frame] = raw[POINTS].astype(np.float32)
                values[frame] = np.clip([scores[name] for name in channels],0,1).astype(np.float32)
                valid[frame] = True
    finally:
        cv2.setNumThreads(threads)
    if boxes is not None and len(valid) != len(boxes):
        raise ValueError(f'Got {len(valid)} frames for {len(boxes)} person boxes.')
    if not valid:
        raise ValueError('No frames to track.')
    geometry = np.stack(geometry)
    values = np.stack(values)
    valid = np.asarray(valid, bool)
    if jaw_from_lips:
        lips_open(geometry[None], values[None], valid[None], channels, np)
    elapsed = perf_counter() - began
    meta = dict(mediapipe=getattr(mp, '__version__', ''), seconds=round(elapsed, 3),
                ms_per_frame=round(1000 * elapsed / len(valid), 2), detected=int(valid.sum()), boxed=boxes is not None)
    if progress is not None:
        progress(f'Face tracking: {int(valid.sum())}/{len(valid)} frames detected', 1.)
    return FaceTrack(coeffs=values, valid=valid, fps=fps, landmarks=geometry, options=chosen,
                     start_seconds=float(start_seconds), size=size, meta=meta)
