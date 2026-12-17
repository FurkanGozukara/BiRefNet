import http.server
import io
import threading
import warnings

import cv2
import numpy as np
import pytest
from PIL import Image

from rmbg_app.processing import postprocess as pp
from rmbg_app.processing.postprocess import PostSettings

torch = pp.torch
HAS_CUDA = pp.cuda_available()
needs_cuda = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
DEVICES = ["numpy", "cpu"] + (["cuda"] if HAS_CUDA else [])


# ------------------------------------------------------------------ fixtures
def disk_alpha(h=200, w=300, c=(150, 100), r=60, soft=2.0):
    a = np.zeros((h, w), np.float32)
    cv2.circle(a, c, r, 1.0, -1)
    if soft:
        a = cv2.GaussianBlur(a, (0, 0), soft)
    return a


@pytest.fixture
def rgb():
    rng = np.random.default_rng(1)
    return (rng.random((200, 300, 3)) * 255).astype(np.uint8)


def upstream_cpu_refine(image, alpha, r=90):
    """ZhengPeng7/BiRefNet image_proc.py CPU estimator, verbatim maths (reference)."""
    def est(image, fg, b, alpha, r):
        ba = cv2.blur(alpha, (r, r))[:, :, None]
        bfg = cv2.blur(fg * alpha, (r, r)) / (ba + 1e-5)
        bb = cv2.blur(b * (1 - alpha), (r, r)) / ((1 - ba) + 1e-5)
        fg = bfg + alpha * (image - alpha * bfg - (1 - alpha) * bb)
        return np.clip(fg, 0, 1), bb
    a = alpha[:, :, None]
    fg, bb = est(image, image, image, a, r)
    return est(image, fg, bb, a, 6)[0]


# ------------------------------------------------------------------ settings / colours
def test_settings_roundtrip():
    s = PostSettings(threshold=0.4, shadow_offset=(3, 4), background="color")
    d = s.to_dict()
    assert d["shadow_offset"] == [3, 4]
    s2 = PostSettings.from_dict({**d, "unknown_key": 1})
    assert s2 == s
    assert PostSettings.from_dict(None) == PostSettings()


@pytest.mark.parametrize("value,expected", [
    ("#FFFFFF", (255, 255, 255)), ("#0f0", (0, 255, 0)), ("00FF00", (0, 255, 0)), ("#11223344", (17, 34, 51)),
    ("rgb(1, 2, 3)", (1, 2, 3)), ("rgba(10.4, 20.6, 30, 1)", (10, 21, 30)), ("4,5,6", (4, 5, 6)),
    ("red", (255, 0, 0)), ((7, 8, 9, 255), (7, 8, 9)), ("not-a-colour", (255, 255, 255)),
])
def test_parse_color(value, expected):
    assert pp.parse_color(value) == expected


# ------------------------------------------------------------------ load_image
def test_load_rgba_png_keeps_alpha(out_dir):
    arr = np.zeros((20, 30, 4), np.uint8)
    arr[..., 0] = 200
    arr[:, :15, 3] = 255
    arr[:, 15:, 3] = 100
    p = out_dir / "rgba.png"
    Image.fromarray(arr, "RGBA").save(p)
    rgb, sa, info = pp.load_image(str(p))
    assert rgb.shape == (20, 30, 3) and rgb.dtype == np.uint8
    assert sa is not None and sa.dtype == np.float32
    assert np.allclose(sa[:, :15], 1.0) and np.allclose(sa[:, 15:], 100 / 255, atol=1e-6)
    assert info["has_alpha"] and info["name"] == "rgba" and info["format"] == "PNG"


def test_load_opaque_alpha_is_none(out_dir):
    p = out_dir / "opaque.png"
    Image.new("RGBA", (8, 8), (1, 2, 3, 255)).save(p)
    _, sa, info = pp.load_image(p)
    assert sa is None and info["has_alpha"] is True  # the file has a channel, but it is fully opaque


@pytest.mark.parametrize("mode", ["P_transparent", "CMYK", "LA", "L", "1", "I;16", "RGB16", "RGBA16_TIFF"])
def test_load_modes(out_dir, mode):
    p = out_dir / f"m_{mode.replace(';', '')}"
    if mode == "P_transparent":
        im = Image.new("P", (10, 10), 0)
        im.putpalette([0, 0, 0, 255, 0, 0] + [0] * 762)
        im.paste(1, (0, 0, 5, 10))
        im.info["transparency"] = 0
        p = p.with_suffix(".png")
        im.save(p, transparency=0)
    elif mode == "CMYK":
        p = p.with_suffix(".jpg")
        Image.new("CMYK", (10, 10), (0, 255, 255, 0)).save(p)
    elif mode == "LA":
        p = p.with_suffix(".png")
        Image.new("LA", (10, 10), (128, 64)).save(p)
    elif mode in ("L", "1"):
        p = p.with_suffix(".png")
        Image.new(mode, (10, 10), 1 if mode == "1" else 77).save(p)
    elif mode == "I;16":
        p = p.with_suffix(".png")
        cv2.imwrite(str(p), np.full((10, 10), 65535 // 2, np.uint16))
    elif mode == "RGB16":
        p = p.with_suffix(".png")
        cv2.imwrite(str(p), np.full((10, 10, 3), 40000, np.uint16))
    else:
        p = p.with_suffix(".tif")
        a = np.full((10, 10, 4), 30000, np.uint16)
        a[..., 3] = 65535 // 4
        cv2.imwrite(str(p), a)
    rgb, sa, info = pp.load_image(p)
    assert rgb.shape == (10, 10, 3) and rgb.dtype == np.uint8
    if mode == "P_transparent":
        assert sa is not None and sa[:, :5].max() == pytest.approx(1.0) and sa[:, 5:].max() == 0.0
        assert tuple(rgb[0, 0]) == (255, 0, 0)
    elif mode == "CMYK":
        assert rgb[..., 0].mean() > 200 and rgb[..., 1].mean() < 60
    elif mode == "LA":
        assert sa is not None and np.allclose(sa, 64 / 255) and rgb[0, 0, 0] == 128
    elif mode == "L":
        assert rgb[0, 0].tolist() == [77, 77, 77]
    elif mode == "1":
        assert rgb[0, 0].tolist() == [255, 255, 255]
    elif mode == "I;16":
        assert abs(int(rgb[0, 0, 0]) - 127) <= 1 and info["bit_depth"] == 16
    elif mode == "RGB16":
        assert abs(int(rgb[0, 0, 0]) - 40000 // 257) <= 1 and info["bit_depth"] == 16
    else:
        assert abs(int(rgb[0, 0, 0]) - 30000 // 257) <= 1
        assert sa is not None and abs(float(sa.mean()) - 0.25) < 0.01


def test_load_exif_transpose(out_dir):
    im = Image.new("RGB", (40, 20), (10, 200, 10))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW on display
    p = out_dir / "exif.jpg"
    im.save(p, exif=exif)
    rgb, _, info = pp.load_image(p)
    assert rgb.shape == (40, 20, 3) and info["exif_transposed"]


def test_load_bytes_and_errors(out_dir):
    buf = io.BytesIO()
    Image.new("RGB", (5, 6), (1, 2, 3)).save(buf, format="PNG")
    rgb, _, _ = pp.load_image(buf.getvalue())
    assert rgb.shape == (6, 5, 3)
    bad = out_dir / "fake.heic"
    bad.write_bytes(b"this is not an image at all")
    with pytest.raises(ValueError, match="Unsupported or corrupt"):
        pp.load_image(bad)
    with pytest.raises(FileNotFoundError):
        pp.load_image(out_dir / "missing.png")


def test_load_url_and_size_cap(out_dir):
    buf = io.BytesIO()
    Image.new("RGBA", (12, 9), (9, 8, 7, 100)).save(buf, format="PNG")
    payload = buf.getvalue()

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/pics/cat.png?x=1"
        rgb, sa, info = pp.load_image(url)
        assert rgb.shape == (9, 12, 3) and sa is not None and info["name"] == "cat"
        with pytest.raises(ValueError, match="limit"):
            pp.load_image(url, max_bytes=10)
    finally:
        srv.shutdown()
        srv.server_close()


# ------------------------------------------------------------------ matte ops
def test_matte_defaults_identity():
    a = disk_alpha()
    out = pp.apply_matte_ops(a, PostSettings(), "cpu")
    assert out.dtype == np.float32 and out.shape == a.shape
    assert np.allclose(out, a)


def test_threshold_binary():
    out = pp.apply_matte_ops(disk_alpha(), PostSettings(threshold=0.5), "cpu")
    assert set(np.unique(out).tolist()) <= {0.0, 1.0}


def test_sensitivity_monotonic():
    a = disk_alpha(soft=6)
    lo = pp.apply_matte_ops(a, PostSettings(sensitivity=0.2), "cpu")
    hi = pp.apply_matte_ops(a, PostSettings(sensitivity=0.8), "cpu")
    assert (hi >= a - 1e-6).all() and (lo <= a + 1e-6).all()
    assert hi.sum() > a.sum() > lo.sum()
    assert hi.max() <= 1.0 and lo.min() >= 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_offset_expands_and_shrinks(device):
    a = disk_alpha(soft=0)
    r0 = np.sqrt((a > 0.5).sum() / np.pi)
    big = pp.apply_matte_ops(a, PostSettings(offset_px=10), device)
    small = pp.apply_matte_ops(a, PostSettings(offset_px=-10), device)
    assert np.sqrt((big > 0.5).sum() / np.pi) == pytest.approx(r0 + 10, abs=1.5)
    assert np.sqrt((small > 0.5).sum() / np.pi) == pytest.approx(r0 - 10, abs=1.5)


def test_feather_softens():
    a = disk_alpha(soft=0)
    f = pp.apply_matte_ops(a, PostSettings(feather_px=4), "cpu")
    soft = ((f > 0.02) & (f < 0.98)).sum()
    assert soft > ((a > 0.02) & (a < 0.98)).sum() * 3
    assert 0.0 <= f.min() and f.max() <= 1.0


def test_fill_holes_and_specks():
    a = disk_alpha(soft=0)
    cv2.circle(a, (150, 100), 15, 0.0, -1)  # hole
    cv2.rectangle(a, (5, 5), (8, 8), 1.0, -1)  # speck (16 px)
    filled = pp.apply_matte_ops(a, PostSettings(fill_holes=True), "cpu")
    assert filled[100, 150] == 1.0 and filled[6, 6] == 1.0
    clean = pp.apply_matte_ops(a, PostSettings(remove_specks=2), "cpu")
    assert clean[6, 6] == 0.0 and clean[100, 100] == 1.0 and clean[100, 150] == 0.0


def test_invert_and_source_alpha():
    a = disk_alpha()
    inv = pp.apply_matte_ops(a, PostSettings(invert=True), "cpu")
    assert np.allclose(inv, 1 - a, atol=1e-6)
    src = np.ones_like(a)
    src[:, :150] = 0.25
    out = pp.apply_matte_ops(a, PostSettings(), "cpu", source_alpha=src)
    assert np.allclose(out, np.minimum(a, src))
    out2 = pp.apply_matte_ops(a, PostSettings(keep_source_alpha=False), "cpu", source_alpha=src)
    assert np.allclose(out2, a)


@needs_cuda
def test_matte_gpu_matches_cpu():
    a = disk_alpha(soft=3)
    cv2.rectangle(a, (5, 5), (9, 9), 1.0, -1)
    s = PostSettings(sensitivity=0.7, offset_px=7, feather_px=2.5, remove_specks=3, fill_holes=True)
    c = pp.apply_matte_ops(a, s, "cpu")
    g = pp.apply_matte_ops(a, s, "cuda")
    assert np.abs(c - g).max() < 2e-3
    s2 = PostSettings(offset_px=-5, feather_px=12)  # large sigma path
    assert np.abs(pp.apply_matte_ops(a, s2, "cpu") - pp.apply_matte_ops(a, s2, "cuda")).max() < 2e-2


@needs_cuda
def test_matte_tensor_in_tensor_out():
    a = torch.from_numpy(disk_alpha()).cuda()
    out = pp.apply_matte_ops(a, PostSettings(offset_px=3))
    assert isinstance(out, torch.Tensor) and out.is_cuda and out.shape == a.shape


# ------------------------------------------------------------------ foreground refinement
@pytest.mark.parametrize("device", DEVICES)
def test_refine_matches_upstream_and_decontaminates(device):
    h, w = 160, 240
    a = disk_alpha(h, w, (120, 80), 50, soft=5)
    fg = np.zeros((h, w, 3), np.float32)
    fg[..., 0] = 0.9
    bg = np.zeros((h, w, 3), np.float32)
    bg[..., 1] = 0.9
    img = fg * a[..., None] + bg * (1 - a[..., None])
    rgb = (img * 255 + 0.5).astype(np.uint8)
    out = pp.refine_foreground(rgb, a, 90, device)
    assert out.shape == rgb.shape and out.dtype == np.uint8
    ref = upstream_cpu_refine(rgb.astype(np.float32) / 255, a)
    vis = a > 0.05
    assert np.abs(out.astype(np.float32) / 255 - ref)[vis].max() < 0.02
    edge = (a > 0.3) & (a < 0.7)
    assert out[..., 1][edge].mean() < rgb[..., 1][edge].mean() * 0.5  # green spill removed
    assert out[..., 0][edge].mean() > rgb[..., 0][edge].mean()


@needs_cuda
def test_refine_gpu_matches_cpu(rgb):
    a = disk_alpha()
    c = pp.refine_foreground(rgb, a, 90, "cpu").astype(int)
    g = pp.refine_foreground(rgb, a, 90, "cuda").astype(int)
    assert np.abs(c - g).max() <= 1
    t = pp.refine_foreground(torch.from_numpy(rgb).cuda(), torch.from_numpy(a).cuda(), 90)
    assert isinstance(t, torch.Tensor) and t.shape == (200, 300, 3)


# ------------------------------------------------------------------ geometry
def test_subject_bbox_and_canvas_box():
    a = np.zeros((100, 200), np.float32)
    a[20:40, 50:90] = 1.0
    assert pp.subject_bbox(a) == (50, 20, 90, 40)
    assert pp.subject_bbox(np.zeros((4, 4), np.float32)) is None
    # 10 % of the longer side (40) = 4 px
    assert pp.canvas_box((50, 20, 90, 40), 200, 100, True, 10.0) == (46, 16, 94, 44)
    # clamped to the image
    assert pp.canvas_box((0, 0, 10, 10), 200, 100, True, 50.0) == (0, 0, 15, 15)
    # square around the subject: side = max(48, 28) = 48, centred on the box centre (70, 30)
    x0, y0, x1, y1 = pp.canvas_box((50, 20, 90, 40), 200, 100, True, 10.0, square=True)
    assert x1 - x0 == y1 - y0 == 48 and (x0 + x1) / 2 == 70 and (y0 + y1) / 2 == 30
    # square without crop pads the full frame
    assert pp.canvas_box(None, 200, 100, False, 0, square=True) == (0, -50, 200, 150)


# ------------------------------------------------------------------ compose
@pytest.mark.parametrize("device", DEVICES)
def test_compose_backgrounds(rgb, device, out_dir):
    a = disk_alpha()
    t = pp.compose(rgb, a, PostSettings(refine_foreground=False), device)
    assert t.mode == "RGBA" and t.size == (300, 200)
    assert np.abs(np.asarray(t)[..., 3].astype(int) - (a * 255 + 0.5).astype(int)).max() <= 1
    c = pp.compose(rgb, a, PostSettings(background="color", bg_color="#102030"), device)
    assert c.mode == "RGB" and tuple(np.asarray(c)[0, 0]) == (16, 32, 48)
    assert np.abs(np.asarray(c)[100, 150].astype(int) - rgb[100, 150].astype(int)).max() <= 3
    bgp = out_dir / "bg.png"
    Image.new("RGB", (50, 80), (0, 0, 255)).save(bgp)
    im = pp.compose(rgb, a, PostSettings(background="image", bg_image=str(bgp)), device)
    assert im.size == (300, 200) and tuple(np.asarray(im)[0, 0]) == (0, 0, 255)
    b = pp.compose(rgb, a, PostSettings(background="blur", bg_blur=20), device)
    assert b.mode == "RGB" and np.asarray(b)[:40].std() < rgb[:40].std() / 3
    o = pp.compose(rgb, a, PostSettings(background="original"), device)
    assert np.array_equal(np.asarray(o), rgb)
    w = pp.compose(rgb, a, PostSettings(background="white"), device)  # old app value
    assert tuple(np.asarray(w)[0, 0]) == (255, 255, 255)
    with pytest.raises(ValueError):
        pp.compose(rgb, a, PostSettings(background="image"), device)


@pytest.mark.parametrize("device", DEVICES)
def test_compose_shadow_crop_square(rgb, device):
    a = disk_alpha(soft=0)
    s = PostSettings(shadow=True, shadow_offset=(0, 40), shadow_blur=10, shadow_opacity=0.5,
                     refine_foreground=False)
    out = np.asarray(pp.compose(rgb, a, s, device))
    assert out.shape == (200, 300, 4)
    below = out[166, 150, 3]  # under the disk (bottom y=160), inside the shadow shifted by 40*300/1024 px
    assert 20 < below < 200 and out[100, 150, 3] == 255 and out[5, 5, 3] == 0
    cs = PostSettings(crop_to_subject=True, crop_padding_pct=10, refine_foreground=False)
    cr = pp.compose(rgb, a, cs, device)
    bb = pp.subject_bbox(a, pp.GEOMETRY_ALPHA)
    exp = pp.canvas_box(bb, 300, 200, True, 10)
    assert cr.size == (exp[2] - exp[0], exp[3] - exp[1])
    # faint haze far to the left (alpha 0.05, e.g. a soft floor shadow kept by the matting model) does not move
    # the crop or the square's centre off the subject
    hz = a.copy()
    hz[90:110, 5:60] = np.maximum(hz[90:110, 5:60], 0.05)
    sqh = np.asarray(pp.compose(rgb, hz, PostSettings(crop_to_subject=True, square_canvas=True,
                                                     refine_foreground=False), device))[..., 3]
    ys, xs = np.nonzero(sqh > 128)
    side = sqh.shape[0]
    assert abs((xs.min() + xs.max() + 1) / 2 - side / 2) <= 2 and abs((ys.min() + ys.max() + 1) / 2 - side / 2) <= 2
    sq = pp.compose(rgb, a, PostSettings(square_canvas=True, refine_foreground=False), device)
    assert sq.size == (300, 300)
    sa = np.asarray(sq)[..., 3]
    assert sa[:50].max() == 0 and sa[-50:].max() == 0  # added bands are transparent
    sqc = pp.compose(rgb, a, PostSettings(square_canvas=True, background="color", bg_color="#00FF00",
                                          refine_foreground=False), device)
    assert tuple(np.asarray(sqc)[0, 0]) == (0, 255, 0)


@needs_cuda
def test_compose_gpu_matches_cpu(rgb):
    a = disk_alpha(soft=3)
    for bg in ("transparent", "color", "blur"):
        s = PostSettings(background=bg, shadow=True, crop_to_subject=True, square_canvas=True)
        c = np.asarray(pp.compose(rgb, a, s, "cpu")).astype(int)
        g = np.asarray(pp.compose(rgb, a, s, "cuda")).astype(int)
        assert c.shape == g.shape
        assert np.abs(c - g).mean() < 0.5 and np.abs(c - g).max() <= 24, bg


def test_process_image(rgb):
    a = disk_alpha()
    final, img = pp.process_image(rgb, a, PostSettings(offset_px=2), "cpu")
    assert final.shape == a.shape and img.mode == "RGBA"


# ------------------------------------------------------------------ previews
@pytest.mark.parametrize("mode", ["checker", "mask", "overlay", "side_by_side"])
def test_previews(rgb, mode):
    p = pp.make_preview(rgb, disk_alpha(), mode)
    assert p.mode == "RGB"
    assert p.size == ((300 * 2 + 2, 200) if mode == "side_by_side" else (300, 200))


def test_preview_downscales():
    big = np.zeros((1500, 4000, 3), np.uint8)
    a = np.zeros((1500, 4000), np.float32)
    p = pp.make_preview(big, a, "checker")
    assert max(p.size) == 2048


# ------------------------------------------------------------------ saving
def test_save_collision_safe_names(rgb, out_dir):
    a = disk_alpha()
    img = pp.compose(rgb, a, PostSettings(refine_foreground=False))
    s = PostSettings(save_mask=True, save_overlay=True)
    paths = [pp.save_outputs({"cutout": img, "alpha": a, "rgb": rgb}, "photo.jpg", out_dir, s) for _ in range(3)]
    names = [sorted(p.name for p in map(__import__("pathlib").Path, d.values())) for d in paths]
    assert names[0] == ["photo.png", "photo_mask.png", "photo_overlay.png"]
    assert names[1] == ["photo_0001.png", "photo_0001_mask.png", "photo_0001_overlay.png"]
    assert names[2][0] == "photo_0002.png"
    m = Image.open(paths[0]["mask"])
    assert m.mode == "L" and m.size == (300, 200)
    again = pp.save_outputs(img, "photo.jpg", out_dir, PostSettings(), overwrite=True)
    assert again["cutout"].endswith("photo.png")


def test_save_organize_and_naming(rgb, out_dir):
    img = pp.compose(rgb, disk_alpha(), PostSettings(refine_foreground=False))
    d = pp.save_outputs(img, "x/y/pic.png", out_dir, PostSettings(), model_tag="BiRefNet_HR",
                        resolution_tag="2048x2048", organize=True, naming="{name}_{model}")
    p = __import__("pathlib").Path(d["cutout"])
    assert p.parent.name == "BiRefNet_HR-reso_2048x2048" and p.name == "pic_BiRefNet_HR.png"


@pytest.mark.parametrize("fmt,ext", [("png", ".png"), ("webp", ".webp"), ("tiff", ".tif")])
def test_alpha_roundtrip_lossless(rgb, out_dir, fmt, ext):
    a = disk_alpha()
    img = pp.compose(rgb, a, PostSettings(refine_foreground=False))
    d = pp.save_outputs(img, "rt", out_dir, PostSettings(output_format=fmt))
    assert d["cutout"].endswith(ext)
    back = np.asarray(Image.open(d["cutout"]).convert("RGBA"))
    src = np.asarray(img)
    assert np.array_equal(back[..., 3], src[..., 3])
    vis = src[..., 3] > 0
    assert np.array_equal(back[..., :3][vis], src[..., :3][vis])


def test_jpg_refuses_transparency(rgb, out_dir):
    a = disk_alpha()
    img = pp.compose(rgb, a, PostSettings(refine_foreground=False))
    collected = []
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        d = pp.save_outputs(img, "j", out_dir, PostSettings(output_format="jpg", bg_color="#FF0000"),
                            warnings_out=collected)
    assert any("JPG cannot store transparency" in str(x.message) for x in w) and collected
    j = Image.open(d["cutout"])
    assert j.mode == "RGB" and d["cutout"].endswith(".jpg")
    px = np.asarray(j)[2, 2].astype(int)
    assert px[0] > 230 and px[1] < 25 and px[2] < 25
    with pytest.warns(UserWarning, match="flattened onto #FFFFFF"):  # default white
        d2 = pp.save_outputs(img, "j2", out_dir, PostSettings(output_format="jpg"))
    assert np.asarray(Image.open(d2["cutout"]))[2, 2].min() > 240
    opaque = pp.compose(rgb, a, PostSettings(background="color"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pp.save_outputs(opaque, "j3", out_dir, PostSettings(output_format="jpg"))


def test_save_pair_input(rgb, out_dir):
    d = pp.save_outputs((rgb, disk_alpha()), "pair", out_dir, PostSettings(save_mask=True))
    assert set(d) == {"cutout", "mask"}


def test_numpy_and_hybrid_cpu_backends_agree(rgb):
    a = disk_alpha(soft=3)
    s = PostSettings(sensitivity=0.6, offset_px=-4, feather_px=2, remove_specks=1, fill_holes=True)
    assert np.abs(pp.apply_matte_ops(a, s, "numpy") - pp.apply_matte_ops(a, s, "cpu")).max() < 1e-5
    for bg in ("transparent", "blur"):
        cs = PostSettings(background=bg, shadow=True, square_canvas=True)
        n = np.asarray(pp.compose(rgb, a, cs, "numpy")).astype(int)
        c = np.asarray(pp.compose(rgb, a, cs, "cpu")).astype(int)
        assert np.abs(n - c).max() <= 1, bg


def test_side_by_side_shows_an_opaque_background():
    """Side by side with a white (or any opaque) background shows that background, not the checkerboard."""
    rgb = np.zeros((40, 60, 3), np.uint8)
    rgb[:] = (200, 30, 30)
    alpha = np.zeros((40, 60), np.float32)
    alpha[10:30, 20:40] = 1.0
    white = Image.new("RGB", (60, 40), (255, 255, 255))
    out = np.asarray(pp.make_preview(rgb, alpha, "side_by_side", max_side=None, cutout=white))
    right = out[:, -60:]
    assert (right == 255).all()  # the composed white picture, no checker squares
    checker = np.asarray(pp.make_preview(rgb, alpha, "side_by_side", max_side=None))
    assert len({tuple(px) for px in checker[0, -60:]}) > 1  # transparent still shows the checkerboard


# ------------------------------------------------------------------ GPU memory of the picture finishing step
# V1.0: a batch of 6000 px product photos (E-commerce preset: edge refine 90, shadow, crop, square) stopped with
# CUDA out of memory in the edge refine while another job shared the GPU. The refine alone peaked at 4.1 GB for
# 6000 x 4000 (6.8 GB for 6300 x 6300). It now goes one channel and one strip at a time (same result) and the
# picture is finished on the CPU when the GPU has no room.
def _photo(h, w, seed=0):
    g = np.random.default_rng(seed)
    img = (g.random((h, w, 3)) * 0.6 + 0.2).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.clip(1.5 - np.hypot((xx - w / 2) / (0.3 * w), (yy - h / 2) / (0.35 * h)), 0, 1).astype(np.float32)
    return img, a


def test_refine_in_strips_matches_the_whole_picture():
    torch = pytest.importorskip("torch")
    ops = pp._TorchOps("cpu")
    img, a = _photo(300, 180)
    ti, ta = torch.from_numpy(img), torch.from_numpy(a)
    whole = pp._refine_whole(ops, ti, ta, 20)
    strips = pp._refine(ops, ti, ta, 20, rows=40)
    assert strips.shape == whole.shape and torch.allclose(strips, whole, atol=2e-5)
    # one channel at a time gives OpenCV's box filter
    ref = pp._NP_OPS.box(np.ascontiguousarray(img), 21)
    assert np.allclose(ops.box(ti, 21).numpy(), ref, atol=2e-5)


def test_compose_finishes_on_the_cpu_when_the_gpu_runs_out(monkeypatch):
    torch = pytest.importorskip("torch")
    img, a = _photo(60, 80)
    rgb = (img * 255).astype(np.uint8)
    real, used = pp._compose_arrays, []

    def fake(rgb_, alpha_, s_, dev, fg_=None):
        used.append(dev)
        if dev != "cpu":
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.02 GiB")
        return real(rgb_, alpha_, s_, dev, fg_)

    monkeypatch.setattr(pp, "_compose_arrays", fake)
    monkeypatch.setattr(pp, "resolve_device", lambda d=None, n=0: "cuda")
    monkeypatch.setattr(pp, "gpu_has_room", lambda d, n: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    s = PostSettings(refine_foreground=True, refine_radius=10, background="color", bg_color="#FFFFFF")
    out = pp.compose(rgb, a, s, device="auto")
    assert used == ["cuda", "cpu"] and out.size == (80, 60)
    # no room on the GPU: straight to the CPU, no failed attempt
    used.clear()
    monkeypatch.setattr(pp, "gpu_has_room", lambda d, n: False)
    pp.compose(rgb, a, s, device="auto")
    assert used == ["cpu"]
    monkeypatch.setattr(pp, "_compose_arrays", lambda *a_, **k: (_ for _ in ()).throw(ValueError("other")))
    monkeypatch.setattr(pp, "gpu_has_room", lambda d, n: True)
    with pytest.raises(ValueError):  # other errors are not hidden
        pp.compose(rgb, a, s, device="auto")


def test_gpu_has_room_counts_free_and_cached_memory(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (2 * 2 ** 30, 8 * 2 ** 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=None: 1 * 2 ** 30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d=None: 0)
    assert pp.gpu_has_room("cuda", 6000 * 4000)          # 2.5 GB needed, 3 GB there
    assert not pp.gpu_has_room("cuda", 6300 * 6300)      # 4.4 GB needed


def test_edge_refine_peak_vram_on_a_6000_px_photo():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    img, a = _photo(4000, 6000)
    rgb = (img * 255).astype(np.uint8)
    s = PostSettings(refine_foreground=True, refine_radius=90, background="color", bg_color="#FFFFFF",
                     shadow=True, shadow_opacity=0.25, crop_to_subject=True, crop_padding_pct=8.0, square_canvas=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    pp.compose(rgb, a, s, device="cuda")
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 30
    assert peak < 2.6, f"{peak:.2f} GB"  # V1.0: 4.1 GB
