#!/usr/bin/env python3
"""xdec1740.py: task 1740's cross-decode, on host CPUs only (no chip). The kept token rows of a device clip
(<name>.rows.npy of task 1419's job: start-picture rows, then the video rows) are unpacked and decoded with the authors'
VAE (AutoencoderKLMiniMaxH3 of the official Diffusers MiniMax-H3 pipeline, fp32, its own tiling and chunks), word for
word as the pipeline's unpack and decode steps do (diffusers/modular_pipelines/minimax_h3/decoders.py). Before the
decode it checks that unpack on the reference of the same folder: forward03.pt's x + (1 - t) * v, unpacked and
de-normalized, must equal the reference's own final-latents.pt. Output: lossless PNG frames, a tar of the first --keep
of them, mean luma per frame. Reads only safetensors, json, npy and our own .pt files (weights_only). Run with -I -B."""
import argparse, hashlib, json, sys, tarfile, time
from pathlib import Path
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--vae", required=True); p.add_argument("--ref", required=True); p.add_argument("--rows", required=True)
p.add_argument("--out", required=True); p.add_argument("--threads", type=int, default=24)
p.add_argument("--keep", type=int, default=107); p.add_argument("--check-only", action="store_true")
a = p.parse_args()
torch.set_num_threads(a.threads)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
T0 = time.time()
def say(m):
    print("[xdec1740 %s +%.1f min] %s" % (time.strftime("%FT%TZ", time.gmtime()), (time.time() - T0) / 60, m), flush=True)

from diffusers import AutoencoderKLMiniMaxH3  # noqa: E402
from diffusers.video_processor import VideoProcessor  # noqa: E402

C, PATCH, LH, LW = 24, (1, 2, 2), 48, 84          # 1344x768: 48x84 latent, tokens of 24 channels x (1, 2, 2)
PER = (LH // PATCH[1]) * (LW // PATCH[2])         # 1008 rows a latent frame
PIXEL_MEAN, PIXEL_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # modular_pipeline.py pixel_mean, pixel_std

def unpack(rows):
    """decoders.py, the unpack step: rows are frame-major then row-major."""
    n = rows.shape[0] // PER
    assert rows.shape == (n * PER, C * PATCH[0] * PATCH[1] * PATCH[2]), rows.shape
    r = rows.reshape(-1, n // PATCH[0], LH // PATCH[1], LW // PATCH[2], C, PATCH[0], PATCH[1], PATCH[2])
    r = r.permute(0, 4, 1, 5, 2, 6, 3, 7)
    return r.reshape(-1, C, n, LH, LW).contiguous()

vae = AutoencoderKLMiniMaxH3.from_pretrained(a.vae, torch_dtype=torch.float32, local_files_only=True).eval()
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
say("VAE loaded: %s, tokens_chunk_size %s, token_overlap %s, frame_overlap %s, tiling %s" % (
    type(vae).__name__, getattr(vae, "tokens_chunk_size", "?"), getattr(vae, "token_overlap", "?"),
    getattr(vae, "frame_overlap", "?"), getattr(vae, "use_tiling", "?")))

# ---- check of the unpack on the reference of the authors' code ----
fl = torch.load(Path(a.ref) / "forward03.pt", map_location="cpu", weights_only=True)
keep = torch.load(Path(a.ref) / "final-latents.pt", map_location="cpu", weights_only=True).float()
rows = (fl["x"][0].float() + (1.0 - float(fl["timestep"][0])) * fl["v"][0].float())[PER:]
mine = unpack(rows) * std + mean
d = (mine - keep).abs().max().item()
pcc = float(np.corrcoef(mine.numpy().ravel(), keep.numpy().ravel())[0, 1])
say("check on the reference: my unpack of forward03's last state against its final-latents.pt %s: max abs difference %.3g, "
    "PCC %.6f, std %.4f against %.4f" % (tuple(keep.shape), d, pcc, mine.std().item(), keep.std().item()))
check = dict(max_abs_difference=d, pcc=pcc, shape=list(keep.shape))
if not (tuple(mine.shape) == tuple(keep.shape) and pcc > 0.9999 and d < 0.02):
    (out / "CHECK-FAILED").write_text(json.dumps(check)); say("STOP: the unpack does not give the reference's latents"); sys.exit(4)

# ---- the device rows ----
dev = torch.from_numpy(np.load(a.rows, allow_pickle=False).astype(np.float32))
assert dev.ndim == 2 and dev.shape[1] == 96 and dev.shape[0] % PER == 0, dev.shape
lat = unpack(dev[PER:]) * std + mean
n_ref = keep.shape[2]
say("device rows %s -> latents %s, std %.4f (the reference's %.4f); first %d latent frames against the reference's: "
    "std ratio %.4f" % (tuple(dev.shape), tuple(lat.shape), lat.std().item(), keep.std().item(), n_ref,
                        (lat[:, :, :n_ref].std() / keep.std()).item()))
per_frame = [round((lat[:, :, k].std() / keep[:, :, k].std()).item(), 4) for k in range(min(n_ref, lat.shape[2]))]
say("std ratio per latent frame, device against the reference (not the same noise past 107 frames' worth: sizes only): %s" % per_frame)
if a.check_only:
    sys.exit(0)
torch.save(lat.clone(), out / "decode-input.pt")
t = time.time()
with torch.no_grad():
    video = vae.decode(lat, return_dict=False)[0]
say("decoded %s in %.2f min" % (tuple(video.shape), (time.time() - t) / 60))
video = (video.float() * torch.tensor(PIXEL_STD).view(1, -1, 1, 1, 1) + torch.tensor(PIXEL_MEAN).view(1, -1, 1, 1, 1)).clamp(0, 1)
frames = VideoProcessor(vae_scale_factor=16, do_normalize=False).postprocess_video(video, output_type="pil")[0]
fd = out / "frames"; fd.mkdir(exist_ok=True)
luma = []
for i, f in enumerate(frames):
    f.save(fd / ("%04d.png" % i))
    r = np.asarray(f, dtype=np.float32)
    luma.append(round(float((0.299 * r[..., 0] + 0.587 * r[..., 1] + 0.114 * r[..., 2]).mean()), 3))
say("%d lossless frames (%dx%d) in %s" % (len(frames), frames[0].width, frames[0].height, fd))
with tarfile.open(out / "frames-keep.tar", "w") as tar:
    for i in range(min(a.keep, len(frames))):
        tar.add(fd / ("%04d.png" % i), arcname="frames/%04d.png" % i)
h = hashlib.sha256((out / "frames-keep.tar").read_bytes()).hexdigest()
rec = dict(rows=a.rows, rows_sha256=hashlib.sha256(Path(a.rows).read_bytes()).hexdigest(), latents=list(lat.shape),
           frames=len(frames), kept=min(a.keep, len(frames)), check=check, std_ratio_per_latent_frame=per_frame,
           mean_luma_601_full=luma, decode_min=round((time.time() - t) / 60, 2), threads=a.threads,
           vae=type(vae).__name__, dtype="float32", frames_keep_tar_sha256=h)
(out / "record.json").write_text(json.dumps(rec))
(out / "FILES.sha256").write_text("%s  frames-keep.tar\n%s  record.json\n" % (h, hashlib.sha256((out / "record.json").read_bytes()).hexdigest()))
(out / "DONE").write_text("done\n")
say("done: mean luma (601 full range) at frames 0, 8, 24, 96: %s" % [luma[i] for i in (0, 8, 24, 96) if i < len(luma)])
