"""Pictures tab result slider: what each view puts in its two layers.

The slider sizes its box from the before layer and draws the after layer over it. "Side by side" is about twice
as wide as the photo, so with the original as the before layer it filled only the top band of the box and the
original showed through below it (6000x4000 handbag take). That view now puts the side-by-side picture in both
layers; Cutout, Mask and Overlay keep the original as the before layer."""
import cv2
import numpy as np
import pytest
from PIL import Image

from rmbg_app.processing.postprocess import PostSettings
from rmbg_app.ui import app


@pytest.fixture
def pic(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "PREVIEW_DIR", tmp_path)
    rgb = np.zeros((200, 300, 3), np.uint8)
    rgb[:] = (200, 30, 30)
    alpha = np.zeros((200, 300), np.float32)
    cv2.circle(alpha, (150, 100), 60, 1.0, -1)
    return rgb, alpha


def size(p):
    with Image.open(p) as im:
        return im.size


@pytest.mark.parametrize("bg", ["transparent", "color", "blur"])
def test_side_by_side_fills_both_layers(pic, bg):
    rgb, alpha = pic
    post = PostSettings(background=bg, bg_color="#00B140")
    before, after = app.view_layers("Side by side", rgb, alpha, post, before="original.webp")
    assert before == after  # nothing of the original layer can show around the wide picture
    w, h = size(after)
    assert h == 200 and w > 2 * 300  # original | gap | cutout


@pytest.mark.parametrize("view", ["Cutout", "Mask", "Overlay"])
def test_other_views_keep_the_original_before_layer(pic, view):
    rgb, alpha = pic
    post = PostSettings(background="transparent")
    before, after = app.view_layers(view, rgb, alpha, post, before="original.webp")
    assert before == "original.webp" and after != before
    assert size(after) == (300, 200)


def test_before_layer_is_made_when_missing(pic):
    rgb, alpha = pic
    before, after = app.view_layers("Cutout", rgb, alpha, PostSettings(background="color", bg_color="#FFFFFF"))
    assert before != after
    assert size(before) == (300, 200)
    assert np.asarray(Image.open(before).convert("RGB"))[0, 0, 0] > 150  # the original's red, not the cutout
