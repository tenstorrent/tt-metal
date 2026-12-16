# Task 1936 hand-over for the comparison with the authors' code on CPU (written 16:25 PST 12-15)

Everything here is read from this task's files and logs. What I did not try is marked "not tried".
From about 16:16 PST on (last check 16:24:47 PST) the routes from blx04 to yyz2-c21u08 and om-f3-gbh02 both read
as down (`route (bridge or tunnel) down: the loopback forward refused the connection`), so the box-side paths below
are from my scripts and logs, not re-read at the end. Check with
`timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-c21u08 true` before a job; no tunnel of your own.

## 1. The Momo case (inputs)
- Start picture (also the last picture: the driver passes `image=picture, last_image=picture`):
  `/home/smarton/fasth3/data/t1912/in/home.png`, 1344x768, 854,097 B, sha256
  a2bb84aee42272cba2a29f1aecc447dfe996700a36f65e476740ccd614988c9f.
- Prompt: `/home/smarton/fasth3/data/t1912/in/prompt.txt` (1233 B), sha256
  ec9cec8320ee02dbcfd0c962251bf1142a1e82a15b1ac3abb59687a8a6a5bdf4.
- Clip: 243 frames, 768x1344 (10 s), seeds 42, 43, 44, pipeline task `t2va` with `vae_output_type="yuv420"`,
  `num_inference_steps=4` (3 small + 1 full).
- Copies on yyz2-c21u08: `/mnt/raid/smarton/fasth3-c21u08/t1936/in/` (home.png, prompt.txt, the driver, post1936.py,
  the three export modules).
- Start noise: there is no noise file. The pipeline draws it from the seed, tree ba296b215de6,
  `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py`:
  - request noise: `draw_request_latents(torch.Generator().manual_seed(seed), ...)` (about line 690-724): first the
    keyframe condition noise (two keyframes here), then `torch.randn((1, C, latent frames, latent H, latent W))`
    float32 for the video, then the audio rows. Order matters (its docstring).
  - small pass: `lowres_noise_rows(video_rows[num_cond:], ...)` makes the 32x56 noise from the full-size rows
    (`_denoise_lowres`, about line 4446).
  - full-size pass: fresh noise of `_refine_noise(seed, ...)` = the same draw at seed + 1000 (`_REFINE_SEED_OFFSET`),
    no condition shapes; rows go back to the pass's first sigma by `scheduler.scale_noise` (log line of base seed 42:
    `refine pass: 1 forwards from sigma 0.719`).
  For the authors' code: save these tensors once on CPU with the functions above (they are host torch, no device),
  or save them from the device job with the wraps of section 4.

## 2. The served recipe (arm base), keys
Key file `tt-project/t1936/box/t1936.env` (on yyz2-c21u08 `env/c21.env`, only the two file paths differ):
```
H3_TRANSFORMER_LAYOUT=comfy_pruned        MINIMAX_H3_QKV_MM_FIDELITY=hifi2     MINIMAX_H3_AGMM_MODE=balanced
MINIMAX_H3_FF_UP_MM_FIDELITY=lofi         MINIMAX_H3_SDPA_MM_FIDELITY=lofi     H3_VAE_TILE_OVERLAP=32
TT_DIT_HOST_WEIGHT_CACHE=1                TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0
MINIMAX_H3_SAMPLER=euler  MINIMAX_H3_LOWRES_STEPS=3  MINIMAX_H3_REFINE_STEPS=1  MINIMAX_H3_LOWRES_SCALE=2/3
MINIMAX_H3_LOWRES_UPSCALE=learned         MINIMAX_H3_PROMPT_KEYFRAMES=1
```
The job body adds (job1936c.sh): `MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
H3_SOL_ATTN=0 HF_HUB_OFFLINE=1`. Stage lines of base seed 42 (rows.jsonl, field `lines`): small pass 3 forwards at
latent 32x56, learned latent upscale to 84x48 (1.15 s), refine 1 forward from sigma 0.719, then
`refine pass: the later frames' colour put back by one amount per channel` (keep_color), VAE decode.
Arms and parts are in the driver's `ARMS` table and in `box/t1936so*.env` (sov: H3_VAE_TILE_OVERLAP=64; soh: the
three *_MM_FIDELITY keys at hifi4; soa: MINIMAX_H3_AGMM_MODE=accurate).

## 3. Driver and job on yyz2-c21u08 (tt-buddy's broker only)
- Driver: `tt-project/t1936/box/drive_flash1936.py` (plan tokens `build`, `warm`, arm names; `ARMS`; `_clip`;
  `_wrap` shows how a pipeline method is wrapped). Per clip it keeps the raw frames on the box
  (`out/<label>/frames-<arm>-s<seed>.npy`, 376 MB) and `post1936.py` writes `<arm>-s<seed>-u00.mp4`, `-k25.mp4`,
  `-rawwin.mp4`.
- Job script (box side): `tt-project/t1936/job1936c.sh <label> <plan> <env file>`; staged with
  `tt-project/t1936/stage1936c.sh` into `/mnt/raid/smarton/fasth3-c21u08/t1936` (bin/, in/, env/, job.env, out/,
  cache/jit-f1d42f712847 = this task's own kernel cache, warm for the base recipe). Re-stage after a driver edit.
- Send (from the project root, one job at a time, body 570 s):
  `tt-project/harness/templates/broker-box/send.sh run yyz2-c21u08 <task> <tag> 570 "<what>" -- bash /mnt/raid/smarton/fasth3-c21u08/t1936/bin/job1936c.sh <label> <plan> <env file>`
  (the kit runs device-lint, submits with -t 600 preemptable, probes and collects; examples: `chain1936c.sh`,
  `chain1936d.sh`; records in `tt-project/t1936/broker/`). Base seeds 42-44 = job 207 (label c21a), 6.40 s a clip steady.
  For one seed: `T1936_SEEDS=42` in the env file. A new task should stage a folder of its own beside mine
  (copy job1936c.sh and stage1936c.sh, change the names) and not write into `t1936/out`.
- Tree and build on the box: `/mnt/raid/smarton/fasth3-c21u08/tree-ba296b215de6`, `build-f1d42f712847`, `venv`,
  `models/minimax-h3`, `models/upscaler/upscaler.safetensors` (the lane's shared files: read only).
- **The raw low-step file is gone from the box** (removed 15:59 PST for the 200 G order). The loader needs it at
  every load (`_transformer_file_from_env`: `is_file()` and a header read; the leaf's name holds stem and size) and
  job1936c.sh checks it. Fetch it again on the box before a job, about 11 min, no token:
  `ssh yyz2-c21u08 /mnt/raid/smarton/fasth3-t1936/get1936.sh` (script: `tt-project/t1936/get1936.sh`; it checks
  free space and the sha256), and remove it after the job (37.5 G; /mnt/raid had 229 G free at 15:59 PST).

## 4. How to make it save latents (no tree change for four of the five points)
Wrap pipeline methods in a copy of the driver, as `_wrap` does (all host torch tensors; save with `torch.save` or
`np.save` under `T1205_ROOT`, then copy home with `ttp copy -- rsync`):
- before and after the learned upscale: `pipeline._learned_upscale(latents, size)` (line 4330): the argument is the
  small pass's clean latents (5D, the VAE's scale; the function normalises by latents_mean/std inside), the return is
  the upscaled latents.
- after the small pass / entry of the full-size pass: `pipeline._denoise_lowres(...)` returns
  `(video_rows, audio_rows, scheduler, audio_scheduler)` after the hand-off (`lowres_handoff_rows`).
- noise of the full-size pass: `pipeline._refine_noise(...)` returns `(video_noise, audio_noise)`.
- after the full-size forward: `pipeline._denoise_refine(...)` returns the final video rows (after keep_color).
- final latents before the VAE decode: `pipeline._decode_video(vae, rows, num_latent_frames, latent_height,
  latent_width, num_condition_video_rows, on_frames)` (line 5199): `rows` are what is decoded; its first lines turn
  them into 5D latents with `unpatchify_video_tokens` (drop the condition rows first).
- after each forward: under Euler the rows stay on the device (`_denoise`, lines 5117-5121:
  `ttnn.add_(self._tt_video.value, video_velocity)`), so a wrap of `pipeline._denoise` gives only the rows at the end
  of each pass (after small forward 3; after the full-size forward). Forwards 1 and 2 of the small pass need a local
  patch there (a host readback of `self._tt_video.value` after the add; `local_device_to_torch` is used a few lines
  below for LCM), in a copy of the file on PYTHONPATH ahead of the tree, never an edit of the lane's tree.
  **Not tried**: the denoise is traced (`LTX_TRACED=1`); check that the readback neither breaks the trace nor
  changes the clip (frames sha of base seed 42, job 207: `3ee162098ec44705`; a job with saves must give the same sha).
A job with saves is not a timing job.

## 5. Export, measure, tables
- Export as served (hqdn3d + the rounding 5x5 kernel at 0.25, libx264 veryfast crf 17 with the serving tags):
  `tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1936/export1936.py <out dir> <name>=<frames.npy>`
  -> `<name>-u00.mp4` (no sharpen) and `<name>-k25.mp4` (as served). On the box `post1936.py <name> <frames.npy>
  <outdir>` does the same and adds `<name>-rawwin.mp4` (raw pixels inside the measure windows, lossless).
- The owner's agent's measure (read only): `fasth3-cpu bash tt-project/t1936/shim1936.sh <folder>` runs
  `/home/smarton/relayer-momo/tools/shim.py` on every `*-k25.mp4` and `*-rawwin.mp4` -> `<folder>/shim.txt`
  (sweater, mouth, wall, hair at the end pose, frames 215-242, and over the whole clip).
- Tables: `table1936.py` (arms beside the base of their folder, both scales, rule items), `parts1936.py` (the
  speed-off parts and `--lane` seconds), `note1936.py` (ROWS text). Results: `<folder>/table.txt`, `seconds.txt`.
- Clips and rows on blx04: `/home/smarton/fasth3/data/t1936/c21/out/{c21a,c21sov,c21soh,c21soa}` (yyz2-c21u08),
  `/home/smarton/fasth3/data/t1936/f302/out/t1936` (om-f3-gbh02), `/home/smarton/fasth3/data/t1936/clips` (blx04).
  Base seed 42 on yyz2-c21u08: `c21/out/c21a/base-s42-{k25,u00,rawwin}.mp4`, shim.py end pose sweater 0.978,
  mouth 0.398.
- em4: `/home/smarton/relayer-momo/em4` (names `em4_<arm>_s<seed>_<box>.mp4`, README.txt written by
  `em4_1936.py`); a new clip there needs its README lines. Sheet: `/home/smarton/fasth3/private/t1936-erosmax-aliasing/`
  (`sheet1936.sh`, `page1936.py`). Rule: `RULE.txt`.

## 6. Weights
- Low-step file (ErosMax fast, `v1t.safetensors`): 40,222,982,712 B, sha256
  204b9a5de0284e15f9c539a67bb82cf8cd39a8050041d0c859aae7cfbbdb476b, public:
  https://huggingface.co/TenStrip/10Eros-Max/resolve/main/10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors
  (anonymous https). On blx04 the serving project's copy, read only: `/home/sulphur/models/v1/v1t.safetensors`,
  with `/home/sulphur/models/v1/upscaler.safetensors` (the learned latent upscaler, sha256 starts e45171c8).
- Converted leaf on yyz2-c21u08 (38.6 G, built by broker jobs 203 and 206):
  `/mnt/raid/smarton/fasth3-c21u08/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln`
  (`TT_DIT_CACHE_DIR=/mnt/raid/smarton/fasth3-c21u08/cache/dit`). Change ledger: #10859 (job folder and leaf),
  #10854 (`/mnt/raid/smarton/fasth3-t1936`: get1936.sh, KEEP.txt, SHA256SUMS). Task 1936 leaves all of this in
  place for the new task; whoever uses it last removes it and closes the entries.
