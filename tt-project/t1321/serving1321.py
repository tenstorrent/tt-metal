"""serving1321.py: task 1321's own copy of serving's start corrections for LightX2V (served model h3-fast).

Copied from smartonTT/ltx-server at its main aca13af825f1, read only: ltx_server/h3.py (fit_luma, _measure_luma,
_luma_invert, pin_first_frame for a yuv420p run, cover_crop, _yuv420p_frame, the x264 arguments) and
ltx_server/ref_fl_colour.py (rgb_to_yuv601). Nothing here is serving's code path: it is a copy for measuring.
LightX2V runs no tone hold and no sharpen filter, so neither is copied. The order is StartFix's: the level match on
the first run, then the pin.
"""
import math

import numpy as np

_M = np.array([[65.481, 128.553, 24.966], [-37.797, -74.203, 112.0], [112.0, -93.786, -18.214]]) / 255.0
_O = np.array([16.0, 128.0, 128.0])

X264_PRESET = "veryfast"
X264_CRF = "17"
X264_COLOUR_PARAMS = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
X264_PARAMS = f"{X264_COLOUR_PARAMS}:bframes=0:mbtree=0"
X264_ARGS = ("-c:v", "libx264", "-preset", X264_PRESET, "-crf", X264_CRF, "-pix_fmt", "yuv420p", "-x264-params",
             X264_PARAMS)

PIN_HANDOFF_FRAMES = 8
LUMA_SLOPE_MIN, LUMA_SLOPE_MAX = 0.80, 1.0
LUMA_OFFSET_MAX = 0.25
LEVEL_MAX = 255
LUMA_FIT_STRIDE = 4


def rgb_to_yuv601(rgb) -> np.ndarray:
    return np.asarray(rgb, dtype=np.float64) @ _M.T + _O


def cover_crop(img, width: int, height: int):
    from PIL import Image
    if img.size == (width, height):
        return img
    scale = max(width / img.width, height / img.height)
    new_w, new_h = max(width, math.ceil(img.width * scale)), max(height, math.ceil(img.height * scale))
    x, y = (new_w - width) // 2, (new_h - height) // 2
    return img.resize((new_w, new_h), Image.LANCZOS).crop((x, y, x + width, y + height))


def _yuv420p_frame(rgb):
    """(H, W, 3) uint8 RGB -> yuv420p planar (H*3//2, W) uint8, BT.601 limited range, chroma the 2x2 mean."""
    yuv = rgb_to_yuv601(rgb)
    y, cb, cr = yuv[..., 0], yuv[..., 1], yuv[..., 2]
    h, w = y.shape

    def sub(c):
        return c.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))

    planes = [np.clip(np.rint(c), 0, 255).astype(np.uint8).ravel() for c in (y, sub(cb), sub(cr))]
    return np.concatenate(planes).reshape(h * 3 // 2, w)


def fit_luma(x, y, scale=1.0):
    x, y = np.asarray(x, np.float64).ravel(), np.asarray(y, np.float64).ravel()
    xm = x.mean()
    sxx = float(((x - xm) ** 2).sum())
    lim = LUMA_OFFSET_MAX * scale
    if sxx <= 0.0:
        return 1.0, min(max(float(y.mean() - xm), -lim), lim)
    a = float(((x - xm) * (y - y.mean())).sum() / sxx)
    a = min(max(a, LUMA_SLOPE_MIN), LUMA_SLOPE_MAX)
    b = min(max(float(y.mean() - a * xm), -lim), lim)  # the offset is fitted again for the clamped slope
    return a, b


def _np_rgb(img, w, h):
    return np.asarray(cover_crop(img, w, h).convert("RGB"), dtype=np.uint8)


def _luma_rows(planar_rows: int) -> int:
    return planar_rows * 2 // 3


def _luma_invert(run, h, a, b) -> None:
    lut = np.clip(np.rint((np.arange(LEVEL_MAX + 1, dtype=np.float64) - b) / a), 0, LEVEL_MAX).astype(np.uint8)
    run[:, :h] = lut[run[:, :h]]


def _measure_luma(img, video):
    """video: yuv420p planar uint8 (T, H*3//2, W). The fit of decoded frame 0's luma against the picture's."""
    h, w, s = _luma_rows(video.shape[1]), video.shape[2], LUMA_FIT_STRIDE
    pic = np.clip(np.rint(rgb_to_yuv601(_np_rgb(img, w, h)[::s, ::s])[..., 0]), 0, LEVEL_MAX)
    return fit_luma(pic, video[0, :h:s, ::s], LEVEL_MAX)


def pin_first_frame(video, img):
    """The yuv420p uint8 branch of serving's pin_first_frame with no sharpen to undo (LightX2V): frame 0 becomes
    the picture, frames 1-7 take the difference with a cosine fade."""
    v = video
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    frame = _yuv420p_frame(rgb)
    if v[0].shape != frame.shape:
        raise ValueError(f"picture {frame.shape} against frame {v[0].shape}")
    res = frame.astype(np.float32) - v[0].astype(np.float32)
    v[0] = frame
    for i in range(1, min(PIN_HANDOFF_FRAMES, v.shape[0])):
        x = v[i].astype(np.float32) + 0.5 * (1.0 + math.cos(math.pi * i / PIN_HANDOFF_FRAMES)) * res
        v[i] = np.clip(np.rint(x), 0, 255)
    return v


def start_fix(video, img, pin: bool, luma: bool = True):
    """StartFix on the whole clip as one run: returns (the corrected copy, (a, b) or None)."""
    v = np.array(video, dtype=np.uint8, copy=True)
    h, w = _luma_rows(v.shape[1]), v.shape[2]
    ab = None
    if luma:
        ab = _measure_luma(img, v)
        _luma_invert(v, h, *ab)
    if pin:
        v = pin_first_frame(v, cover_crop(img, w, h))
    return v, ab
