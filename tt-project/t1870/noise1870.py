"""Task 1870: the start noise of the Flash first + last + voice job (ref2va with two anchored pictures and a
voice), made with the ltx-rt tree's own noise call, in the layout the official ref2va code draws it. From
tt-project/t1841/noise1841.py.

The port's rule (pipeline_minimax_h3.py, _call_ref2va step 4): one generator of seed S; `draw_request_latents` with
one (1, H, W) shape per visual reference in packed order (first picture, last picture), then video, then sound.
The official ref2va draws one noise per picture reference in request order, then video, then sound
(diffusers before_denoise.py), so with the request order [voice, first, last]: condition.pt (first picture),
condition2.pt (last picture), video.pt and audio.pt take the place of those draws (ref1870.py --noise-dir).
This is the stream task 1841 used for video and sound; there the two picture draws were made and thrown away,
here they are written. --expect-video / --expect-audio / --expect-anchor (first 20 hex digits of the sha256 of
the block's bytes, as task 1808's device job recorded them for seed 42, 243 frames, 1344x768): when given, they
must match, else nothing is written.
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
ap.add_argument("--latent-channels", type=int, default=24)
ap.add_argument("--audio-latent-channels", type=int, default=32)
ap.add_argument("--vae-ratio", type=int, default=16)
ap.add_argument("--out", required=True)
for name in ("video", "audio", "anchor"):
    ap.add_argument(f"--expect-{name}", default=None, help="first 20 hex of sha256 of the block, from task 1808's row")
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

# the stream of seed S with two anchored pictures: their two draws first, then video, then sound
frame = (1, lat_h, lat_w)
generator = torch.Generator().manual_seed(a.seed)
base_rows, video_rows, audio_rows = draw_request_latents(
    generator,
    condition_latent_shapes=(frame,) * 2,
    latent_channels=a.latent_channels,
    num_latent_frames=lat_t,
    latent_height=lat_h,
    latent_width=lat_w,
    num_audio_latents=audio_n,
    audio_latent_channels=a.audio_latent_channels,
    patch_size=patch,
)
frame_rows = (lat_h // patch[1]) * (lat_w // patch[2])
if tuple(base_rows.shape) != (2 * frame_rows, video_rows.shape[-1]):
    raise SystemExit(f"the two picture draws have shape {tuple(base_rows.shape)}, not {(2 * frame_rows, video_rows.shape[-1])}")
first_rows, last_rows = base_rows[:frame_rows], base_rows[frame_rows:]


def sha20(tensor):
    """drive1808.py's _sha: the row task 1808's job wrote"""
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()[:20]


got = dict(video=sha20(video_rows), audio=sha20(audio_rows), anchor=sha20(base_rows))
want = dict(video=a.expect_video, audio=a.expect_audio, anchor=a.expect_anchor)
print(f"noise blocks {got}; shapes video {tuple(video_rows.shape)} audio {tuple(audio_rows.shape)} "
      f"the two pictures {tuple(base_rows.shape)}")
bad = {k: (got[k], v) for k, v in want.items() if v is not None and got[k] != v}
if bad:
    raise SystemExit(f"not the noise task 1808's job recorded for this stream (got, expected): {bad}")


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
record = dict(seed=a.seed, num_frames=a.num_frames, height=a.height, width=a.width,
              rule="task 1870: one generator, two anchored picture draws (first, last), video, sound",
              sha20=got, sha20_expected={k: v for k, v in want.items() if v is not None}, tree_commit=a.commit, torch=torch.__version__,
              latent=(lat_t, lat_h, lat_w), audio_latents=audio_n, tensors={})
items = {"rows-video": video_rows, "rows-audio": audio_rows, "rows-condition": base_rows,
         "video": unpatchify(video_rows, lat_t), "audio": audio_rows,
         "condition": unpatchify(first_rows, 1), "condition2": unpatchify(last_rows, 1)}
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
