# t697: 10Eros H3 as sulphur serves it: profiler baseline and candidates (user #796, phase 1)

Times are PST. Measurements and notes only; no code lands (`no_push`).

## State and next step

- Worktree `tt-project/worktrees/t697` at e0812fb0b0d5977975f8fc0edac05c6532b36551 (sulphur's serving commit on blx04).
- Build: `ttp detach build697 --cores 32 -- bash tt-project/t697/build697.sh` (log and rc in run 2715's folder;
  `t697/build697.done` holds the exit code; `t697/COMMIT` the built commit).
- Device box: blx06 through its broker (blx04 serves users: occupancy exit 75 at 19:46 PST 11-19; coordinator noted).
- Note to sulphur 12db5212a043d0d7 (blx06 mesh usable for H3? anything else speed-relevant in the served env?).
- Next: see "Device plan" at the end.

## serving-config (sulphur's records, read only; cites are in /home/smarton/sulphur/ltx-server)

| What | Value | Where |
|---|---|---|
| tt-metal branch | `ltx-rt`, detached, in blue/green trees `/home/smarton/tt-metal-ltx-rt`, `-b`, `-x` | `deploy/runbooks/deploy-tt-metal.sh:33-48,88-89` |
| tt-metal commit | e0812fb0b0d on blx04 (`-b` tree, live worker row) and f202; f101 last recorded 6796f8d2b3e; blx06 trees 6796f8d2b3e and c34ea102ff9 | live broker row job 004; tree heads |
| Boxes | blx04, blx06, f101, f102, f201, f202; always-warm 10Eros floor on f101 and f202 | `ltx_server/fleet.py:43-44,51-69`; `config.py:850-863` |
| Mesh | `bh_4x8sp1tp0_ring`: 32 Blackhole chips, 4x8, ring fabric (`ring_params`: FABRIC_1D_RING, default router config), `l1_small_size` 32768, trace region 640 MiB per slot | `fleet.py:22-23`; `worker.py:598,644-665` |
| DiT checkpoint | `/home/sulphur/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors` (40,265,608,072 bytes), layout `comfy_pruned` | `h3.py:90-92`; `config.py:1431-1433` |
| ref2v twin | `10Eros_Max_h3_TURBO_ref2va_beta2_nogrid.safetensors` | `h3.py:102-104` |
| Text encoder, VAE, audio VAE, tokenizer | `/home/sulphur/models/minimax-h3/{text_encoder (model-000NN-of-00014.safetensors), vae (diffusion_pytorch_model-0000N-of-00003.safetensors), audio_vae (diffusion_pytorch_model.safetensors), tokenizer, processor}` | `config.py:375-381,1380-1381`; `docs/MODEL_BRINGUP.md:460`; directory listing |
| VAE | the H3 video VAE on device, output `yuv420`; no upsampler, no LoRA | `worker.py:727-729` |
| Pipeline build | `MiniMaxH3Pipeline.create_pipeline(mesh_device=submesh, weights_dir=MINIMAX_H3_MODEL_PATH, task=H3_TASK, vae_output_type="yuv420", warmup=False)`, then the audio trace guard, a dense denoise ladder (a rung every 2048 rows), length and shape warm-ups | `worker.py:705-766,785-812` |
| Call | `pipeline(prompt, num_frames, height, width, seed, num_inference_steps=H3_STEPS, **conditioning)`; one clip per call; no guidance argument exists | `h3.py:747-761`; tree `pipeline_minimax_h3.py:2130-2145` |
| Steps | `H3_STEPS=5` (a 5-point grid: 4 transformer forwards) | `h3.py:106-109` |
| Output | 24 fps video, 32 kHz stereo audio, yuv420 mp4 (host x264) | `docs/MODEL_BRINGUP.md:484-499` |
| Sizes | short edge 768, up to 1344x768; 4 to 15 s | same |
| Worker env (live blx04 row, job 004) | `LTX_PIPELINE=h3 H3_TASK=t2va H3_STEPS=5 MINIMAX_H3_DYNAMIC_LENGTH=0 H3_TRANSFORMER_LAYOUT=comfy_pruned LTX_TRACED=1 LTX_QUALITY=high LTX_T2V_PER_TOKEN=0 TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_KERNEL_PREWARM=1 TT_DIT_CACHE_VERIFY=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=180 HF_HUB_OFFLINE=1 LTX_MESH=bh_4x8sp1tp0_ring LTX_LORAS='[]'` | `config.py:1876-1967`; broker row |
| Worker command | `python -m ltx_server.worker --root /home/sulphur --data-dir /home/sulphur/ltx-server/data --mesh bh_4x8sp1tp0_ring --length 10s --seed 10 --weights h3-10eros --resolution 1344x768` | broker row |

The 4x8 denoise is bucketed and not traced (every op is dispatched from the host each step), `LTX_TRACED=1` or not:
the tree's 4x8 preset has `bucket_denoise` on and `trace_denoise` only on the quad (`pipeline_minimax_h3.py:437-464`).

Not readable by me: the ltx-host env file. Asked sulphur (note 12db5212a043d0d7) whether it holds anything
speed-relevant.

## What users ask for (blx04 worker log, broker job 004, 13:43-19:42 PST 11-19, commit e0812fb0b0d)

431 clips: h3-10eros 213, h3-10eros-r2v 18, h3-hyperflow 108, h3-hyperflow-r2v 93. All 1344x768.
10Eros: t2v 10 s (243 frames) 158, fl2v 10 s 53, ref2v 6.6 s 18.

## Served baseline (same log; `python3 -I tt-project/t697/parse_served.py <log> h3-`; median / p90, seconds)

| Request | n | render wall | denoise preamble | first step | steady steps | ms/step | VAE decode | rest | mp4 export (after) |
|---|---|---|---|---|---|---|---|---|---|
| 10Eros t2v 10 s, 5-point | 158 | 12.11 / 12.81 | 0.40 | 2.20 | 6.60 (3) | 2202 | 2.35 / 2.85 | 0.54 | 3.33 / 4.38 |
| 10Eros fl2v 10 s, 5-point | 53 | 14.08 / 16.57 | 0.30 | 2.50 | 7.70 (3) | 2552 | 1.37 / 3.02 | 2.05 | 3.45 / 7.00 |
| 10Eros ref2v 6.6 s, 5-point | 18 | 9.54 / 11.68 | 1.20 | 1.40 | 4.10 (3) | 1359 | 1.19 / 1.55 | 1.67 | 3.67 / 5.56 |

- t2v 10 s: denoise 9.2 s of 12.1 s (76%), VAE decode 2.35 s (19%), rest 0.5 s (text encode, audio decode, host).
- The mp4 export (x264 on the host, sulphur's code, 2.9 s median) runs after the render, beside the next clip's render.
- VAE decode profile lines: device (dispatch) 0.71 s, readback_join 0.42 s of the 2.35 s; the remainder is waiting
  for the device inside the 13 waves.
- Rows: t2v 73659 -> bucket 73728 (9216 per device); fl2v -> 77824.
