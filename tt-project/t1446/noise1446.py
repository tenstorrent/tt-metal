#!/usr/bin/env python3
"""Task 1420: the start noise of one H3 request, made on the host with the ltx-rt tree's own noise call.

The tree's `draw_request_latents` (models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py) lives in a module that
imports ttnn, so it cannot be imported on a host without a device build. This script reads that function's source
out of the file as it is at the named commit (`git show origin/ltx-rt:...`, saved by the caller under --tree) and
runs it with the tree's own packing.py and conditioning.py, which need only numpy, torch and PIL. Nothing is
re-typed: the draw order, shapes and dtypes are the tree's.

Written to --out:
  rows-condition.pt, rows-video.pt, rows-audio.pt   what the tree's call returns (transformer rows)
  condition.pt, video.pt, audio.pt                  the same numbers in the authors' layout (B, C, T, H, W) and
                                                    (audio rows, channels), for the authors' pipeline to take in
                                                    place of its own draw (ref1420.py --noise-dir)
  noise.json                                        shapes and sha256 of each

Run: fasth3-cpu <venv-ref>/bin/python -I noise1420.py --tree DIR --seed 44 --num-frames 107 --out DIR
"""
import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--tree", required=True, help="holds h3tree/{__init__,packing,conditioning}.py and pipeline_minimax_h3.py")
ap.add_argument("--commit", required=True, help="the ltx-rt commit the files under --tree were read from")
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--num-frames", type=int, default=107)
ap.add_argument("--height", type=int, default=768)
ap.add_argument("--width", type=int, default=1344)
ap.add_argument("--keyframes", type=int, default=1, help="1: a start picture (the hedgehog request)")
ap.add_argument("--latent-channels", type=int, default=24)
ap.add_argument("--audio-latent-channels", type=int, default=32)
ap.add_argument("--vae-ratio", type=int, default=16)
ap.add_argument("--out", required=True)
a = ap.parse_args()

sys.path.insert(0, a.tree)
import torch  # noqa: E402
from h3tree import conditioning, packing  # noqa: E402

source = (Path(a.tree) / "pipeline_minimax_h3.py").read_text()
node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "draw_request_latents")
scope = dict(
    torch=torch,
    keyframe_condition_noise=conditioning.keyframe_condition_noise,
    patchify_video_latents=packing.patchify_video_latents,
    MINIMAX_H3_AUDIO_CHANNELS=packing.MINIMAX_H3_AUDIO_CHANNELS,
)
exec(compile("from __future__ import annotations\n" + ast.get_source_segment(source, node), "draw_request_latents", "exec"), scope)
draw_request_latents = scope["draw_request_latents"]

patch = (1, 2, 2)
lat_h, lat_w = a.height // a.vae_ratio, a.width // a.vae_ratio
lat_t = packing.video_latent_num_frames(a.num_frames)
audio_n = packing.audio_latent_num_frames(a.num_frames)

# as the pipeline's call site: torch.Generator().manual_seed(seed), one (1, H, W) condition shape per keyframe
generator = torch.Generator().manual_seed(a.seed)
condition_rows, video_rows, audio_rows = draw_request_latents(
    generator,
    condition_latent_shapes=((1, lat_h, lat_w),) * a.keyframes,
    latent_channels=a.latent_channels,
    num_latent_frames=lat_t,
    latent_height=lat_h,
    latent_width=lat_w,
    num_audio_latents=audio_n,
    audio_latent_channels=a.audio_latent_channels,
    patch_size=patch,
)


def unpatchify(rows, frames):
    """The inverse of the tree's patchify_video_latents for patch (1, 2, 2); checked by packing it again."""
    c = a.latent_channels
    x = rows.reshape(1, frames, lat_h // 2, lat_w // 2, c, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7)
    x = x.reshape(1, c, frames, lat_h, lat_w).contiguous()
    if not torch.equal(packing.patchify_video_latents(x, patch), rows):
        raise SystemExit("unpatchify does not invert the tree's patchify")
    return x


def sha(tensor):
    return hashlib.sha256(tensor.detach().contiguous().float().numpy().tobytes()).hexdigest()


out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
record = dict(seed=a.seed, num_frames=a.num_frames, height=a.height, width=a.width, keyframes=a.keyframes,
              tree_commit=a.commit, torch=torch.__version__, latent=(lat_t, lat_h, lat_w), audio_latents=audio_n, tensors={})
items = {"rows-video": video_rows, "rows-audio": audio_rows, "video": unpatchify(video_rows, lat_t), "audio": audio_rows}
if condition_rows is not None:
    if a.keyframes not in (1, 2):
        raise SystemExit("the authors' layout here is written for one or two keyframes")
    items["rows-condition"] = condition_rows
    per = (lat_h // 2) * (lat_w // 2)  # rows of one keyframe's one latent frame
    if condition_rows.shape[-2] != per * a.keyframes:
        raise SystemExit(f"condition rows {tuple(condition_rows.shape)}: not {a.keyframes} x {per} rows")
    # task 1446: with two keyframes (first+last) the tree draws once per keyframe in order and joins the rows; the
    # first half is the start picture's draw, the second the last picture's, as the authors' one draw per condition
    for i, name in enumerate(("condition", "condition2")[: a.keyframes]):
        items[name] = unpatchify(condition_rows[..., i * per : (i + 1) * per, :].contiguous(), 1)
    # the draw order checked on the numbers: the same generator drawn per keyframe at (1, C, 1, H, W)
    check = torch.Generator().manual_seed(a.seed)
    for name in ("condition", "condition2")[: a.keyframes]:
        own = torch.randn((1, a.latent_channels, 1, lat_h, lat_w), generator=check, dtype=torch.float32)
        if not torch.equal(own, items[name]):
            raise SystemExit(f"{name}: not the generator's draw at (1, C, 1, H, W) in keyframe order")
for name, tensor in items.items():
    torch.save(tensor, out / f"{name}.pt")
    record["tensors"][name] = dict(shape=list(tensor.shape), dtype=str(tensor.dtype), sha256=sha(tensor))
    print(f"{name}: shape {tuple(tensor.shape)} sha256 {record['tensors'][name]['sha256']}")
whole = hashlib.sha256()
for name in ("rows-condition", "rows-video", "rows-audio"):
    if name in items:
        whole.update(items[name].contiguous().numpy().tobytes())
record["sha256_rows_condition_video_audio"] = whole.hexdigest()
print(f"start noise seed {a.seed} ({a.num_frames} frames, {a.width}x{a.height}): sha256 over the tree's rows "
      f"(condition, video, audio) {record['sha256_rows_condition_video_audio']}")
(out / "noise.json").write_text(json.dumps(record, indent=1) + "\n")
