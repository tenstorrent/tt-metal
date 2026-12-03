"""Task 1252, step 1: which clip lengths and picture sizes the two-pass recipe's learned upscaler takes.

CPU only, no device and no ttnn: the shape functions are cut out of the served commit's source (git show) and called
as they are: policy.align_num_frames, packing.resolve_canvas_size, packing.video_latent_num_frames and
latent_upscaler_minimax_h3.chip_shapes. The pipeline's own test in _lowres_stage (pipeline_minimax_h3.py:4059-4064)
is a method of the loaded pipeline, so its condition is re-evaluated here from the code, with the same Fraction.
usage: lengths1252.py [commit]
"""
import ast
import subprocess
import sys
from fractions import Fraction

COMMIT = sys.argv[1] if len(sys.argv) > 1 else "3159993419c8"
ROOT = "/home/smarton/fasth3/tt-metal"
PIPE = "models/tt_dit/pipelines/minimax_h3/"
UPS = "models/tt_dit/models/vae/minimax_h3/latent_upscaler_minimax_h3.py"
MESH = (4, 8)  # the Blackhole Galaxy mesh serving loads
RATIO = 16  # vae_spatial_compression_ratio
PATCH = (1, 2, 2)  # transformer patch_size
SCALE = Fraction("2/3")  # MINIMAX_H3_LOWRES_SCALE


def cut(path, names, seed=None):
    src = subprocess.run(["git", "-C", ROOT, "show", f"{COMMIT}:{path}"], check=True, capture_output=True, text=True).stdout
    tree = ast.parse(src)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id.startswith("MINIMAX_H3_") for t in node.targets):
            keep.append(node)
    ns = dict(seed or {})
    for node in keep:
        try:
            exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), ns)
        except NameError:  # a constant built from a function this cut leaves out
            if isinstance(node, ast.FunctionDef):
                raise
    return ns


pack = cut(PIPE + "packing.py", {"resolve_canvas_size", "video_latent_num_frames"})
pol = cut(PIPE + "policy.py", {"align_num_frames"}, {k: v for k, v in pack.items() if k.startswith("MINIMAX_H3_")})
ups = cut(UPS, {"chip_shapes"})
FPS = pack["MINIMAX_H3_FPS"]


def cell(seconds, aspect):
    aw, ah = aspect
    height, width = pack["resolve_canvas_size"](aw, ah)
    frames = pol["align_num_frames"](round(seconds * FPS))
    lat_t = pack["video_latent_num_frames"](frames)
    lat_h, lat_w = height // RATIO, width // RATIO
    low_h, low_w = lat_h * SCALE, lat_w * SCALE
    if low_h % PATCH[1] or low_w % PATCH[2]:
        return frames, lat_t, (height, width), (lat_h, lat_w), (float(low_h), float(low_w)), "FULL-SIZE", "no low-res stage: every forward at full size, a log line only"
    try:
        ups["chip_shapes"](lat_t, int(low_h), int(low_w), (lat_h, lat_w), MESH)
    except ValueError as e:
        return frames, lat_t, (height, width), (lat_h, lat_w), (int(low_h), int(low_w)), "ValueError", str(e)
    return frames, lat_t, (height, width), (lat_h, lat_w), (int(low_h), int(low_w)), "PASS", ""


aspects = pol["MINIMAX_H3_ASPECT_RATIOS"] if "MINIMAX_H3_ASPECT_RATIOS" in pol else ((21, 9), (16, 9), (4, 3), (1, 1), (3, 4), (9, 16))
print(f"commit {COMMIT}, mesh {MESH[0]}x{MESH[1]}, scale {SCALE}, patch {PATCH}")
print("length  frames  latent frames  " + "  ".join(f"{a}:{b}" for a, b in aspects))
for s in range(4, 16):
    row = [cell(s, a) for a in aspects]
    print(f"{s:>4} s  {row[0][0]:>6}  {row[0][1]:>13}  " + "  ".join(r[5] for r in row))
print()
print("size (aspect: canvas WxH, latent HxW, first-pass latent HxW, at 4 s and 10 s)")
for a in aspects:
    f4, f10 = cell(4, a), cell(10, a)
    print(f"{a[0]}:{a[1]}: {f10[2][1]}x{f10[2][0]}, latent {f10[3][0]}x{f10[3][1]}, first pass {f10[4][0]}x{f10[4][1]}: 4 s {f4[5]}, 10 s {f10[5]}{' (' + (f10[6] or f4[6]) + ')' if (f10[6] or f4[6]) else ''}")
print()
print("the ValueError texts")
seen = set()
for s in range(4, 16):
    for a in aspects:
        c = cell(s, a)
        if c[5] == "ValueError" and c[6] not in seen:
            seen.add(c[6])
            print(f"  {s} s {a[0]}:{a[1]}: {c[6]}")
