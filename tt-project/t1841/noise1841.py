"""Task 1841: the start noise of task 1808's arm a2 (Flash ref2va: one plain picture reference + a voice), made with the
ltx-rt tree's own noise calls, in the layout the authors' code draws it.

The rule (tt-project/t1808/drive1808.py, arm a2): video and sound noise are those of the first+last stream of seed S
(generator S, two anchor draws first, then video, then sound: `draw_request_latents` with two (1, H, W) condition
shapes); the picture reference's noise is `keyframe_condition_noise` from a second generator, seed S + 3000003.
The authors' ref2va draws one noise per picture reference, then video, then sound (diffusers before_denoise.py):
condition.pt, video.pt and audio.pt take the place of those draws. The first 20 hex digits of the sha256 of each
block's bytes must equal the row task 1808's job recorded (--expect-video / --expect-audio / --expect-sheet /
--expect-anchor), else nothing is written.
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
for name in ("video", "audio", "sheet", "anchor"):
    ap.add_argument(f"--expect-{name}", required=True, help="first 20 hex of sha256 of the block, from task 1808's row")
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

# arm a2 of drive1808.py: the stream of seed S with two anchors gives video and sound; the anchors' own noise is not used
SHEET_SEED_ADD = 3000003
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
condition_rows = conditioning.keyframe_condition_noise(
    (frame,), a.latent_channels, patch, generator=torch.Generator().manual_seed(a.seed + SHEET_SEED_ADD))


def sha20(tensor):
    """drive1808.py's _sha: the row task 1808's job wrote"""
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()[:20]


got = dict(video=sha20(video_rows), audio=sha20(audio_rows), sheet=sha20(condition_rows), anchor=sha20(base_rows))
want = dict(video=a.expect_video, audio=a.expect_audio, sheet=a.expect_sheet, anchor=a.expect_anchor)
print(f"noise blocks {got}; shapes video {tuple(video_rows.shape)} audio {tuple(audio_rows.shape)} "
      f"picture reference {tuple(condition_rows.shape)}")
if got != want:
    raise SystemExit(f"not the noise of task 1808's job: {got} against {want}")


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
record = dict(seed=a.seed, num_frames=a.num_frames, height=a.height, width=a.width, rule="task 1808 arm a2",
              sheet_seed=a.seed + SHEET_SEED_ADD, sha20=got, tree_commit=a.commit, torch=torch.__version__,
              latent=(lat_t, lat_h, lat_w), audio_latents=audio_n, tensors={})
items = {"rows-video": video_rows, "rows-audio": audio_rows, "rows-condition": condition_rows,
         "video": unpatchify(video_rows, lat_t), "audio": audio_rows, "condition": unpatchify(condition_rows, 1)}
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
