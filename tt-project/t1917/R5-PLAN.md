# R5 plan (task 1917): ErosMax stream recipe (v1t), forward 1 of the small pass

Written 12-15 about 02:35 UTC by a helper from records and code only. No model code was run. The four box listings
are one read-only `ls -la` each at 02:31-02:32 UTC. "Tree" = commit c1386094baad (the tree job1917.sh runs,
`tt-project/t1917/job1917.sh:12`); the local branch fasth3-opt has an older pipeline file with none of these keys, so
tree lines below are from `git show c1386094baad:<file>`.

## Answer in short

- Recommended route: A, a new `ref1917e.py` (copy of ref1917.py) that loads v1t into the authors' Diffusers
  transformer through the tree's own key map, plus a small patch for the pruned time path. It is NOT "only a
  state-dict load": v1t has no time embedder (see 2).
- Fallback and cross-check: B, the ComfyUI rig (ref1495.py) with a second guide for the last picture. It is the only
  code that reads v1t natively, but its rig folder is gone from yyz2-d26u08 and it needs about 100 GB staged again.
- Forward 1 of the small pass is sigma 1.0 at latent 72 x 32 x 56 (32,256 target rows + 896 picture rows). No LCM
  noise, no upscaler run, no second pass is needed for it (the upscaler file must still be loaded on the device).

## 1. The ComfyUI rig, its capture, and where things are

What it does (`tt-project/t1495/ref1495.py:1-43`): runs the 10Eros-Max v1.0 card's two-pass START-PICTURE workflow with
ComfyUI's own node code on CPU in fp32: text-only conditioning (arm N: node 11 with no reference, :4-5), start picture
by `MiniMaxH3AddGuide` at frame 0 for each pass (:315), sigma shift 12 / 3 (:385), lcm sampler, BasicScheduler simple
8 steps at 896x512, learned upscaler, 3 refine steps at denoise 0.3 at 1344x768 (:12-13). Dense attention (the card's
block-sparse attention is CUDA only, :14). ComfyUI is started as `--cpu --fp32-unet --fp32-vae --fp32-text-enc
--disable-dynamic-vram` (:98-99). `ref1342.py` is the 22-frame parent (er_sde, sgm_uniform; ref1495.py:27-38).

Capture (it does capture every forward):
- `set_model_unet_function_wrapper(forward_or_replay)` (ref1495.py:483-512): each forward's OUTPUT is saved as
  `p1-fwd-<n>.npy` / `p2-fwd-<n>.npy` with a json (input sha256, input shape, timestep, seconds). The INPUT tensor is
  not saved, only its hash (:487, :506-508). A rerun replays kept forwards.
- `--max-forwards N` ends with exit 7 before forward N+1 (:495-498): forward 1 alone is `--max-forwards 1`.
- Per-block checkpoints inside a forward (:416-440), sigmas `p1-sigmas.npy` (:479), keyframe latents
  `p1-keyframe0-latent.npy` (:319), noise by `stage_noise` (:190).
- Not there: a last-picture guide (one guide only, `assert len(kfs) == 1`, :317), a bf16 switch (the flag list is
  fixed at fp32, :98; `loadercmp1125.py:38` shows ComfyUI takes `--bf16-unet` on CPU), a dump in our row format.

Where v1t and the rig are:

| host | v1t | ComfyUI rig | source |
| --- | --- | --- | --- |
| project host (blx04) | `/home/sulphur/models/v1/v1t.safetensors` (by records, not listed now) | `/home/smarton/fasth3/data/t1125/comfyui` (code); tiny runs only (10 minutes of compute allowed, `t1495/NOTES.md:46`) | `t1342/ref1342.sh:18`, `t1342/drive_t1342.py:44`, `t1495/smoke1495.sh:24`, `t1495/NOTES.md:73`, `t1917/NOTES.md:144-145` |
| yyz2-d30u08 | `/mnt/raid/smarton/fasth3-d30u08/models/v1/v1t.safetensors`, 40,222,982,712 bytes, dated 12-13 (listed now); upscaler `models/upscaler/upscaler.safetensors` 364,309,088 bytes | none on record | `t1893/box/r1893.sh:11,15`, `t1886/orig/job1856.sh:36,109` |
| yyz2-d26u08 | none found: `/home/smarton/fasth3-d26u08/cpu1495`, `/home/smarton/fasth3-d26u08/models/v1`, `/mnt/raid/smarton/fasth3-t1495/models` do not exist now | the 243-frame render ran there in `/home/smarton/fasth3-d26u08/cpu1495` (`t1495/NOTES.md:514-515`); folder is gone (its machine-change undo was `rm -rf` of it, `t1495/NOTES.md:416`). Task 1917's Diffusers rig is at `/home/smarton/fasth3-t1917` (lane, model, text, noise-fl-s42, ref-fl107-s42-fp32) | listing |
| yyz2-c21u08 | none: `/mnt/raid/smarton/fasth3-c21u08/models` holds flash, lightx2v-h3-turbo, minimax-h3, upscaler; no `v1` | none on record | listing |
| yyz2-c31u02 | none on record; `/mnt/raid/smarton/fasth3-t1792/lane/models` holds flash and minimax-h3 only; `/mnt/raid/smarton/fasth3-t1917/cpu1917` exists | none on record | listing, `t1917/NOTES.md:264` |

The file: v1t = `TenStrip/10Eros-Max@e2411fbe...` `10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors`, 40,222,982,712
bytes, sha256 `204b9a5de0284e15f9c539a67bb82cf8cd39a8050041d0c859aae7cfbbdb476b` (`t1495/NOTES.md:50-52`); the d30u08
copy has the same byte count (its sha256 was not read here). ComfyUI's single files for a full rig: about 100 GB (text
encoder 51.5, v1t 35-40, vae 5.2, audio vae 0.6, upscaler 0.4, venv; `t1495/NOTES.md:496-497`); fetched on a box by
`tt-project/t1437/bffetch1437.sh` (`t1495/NOTES.md:63-64,99`).

Draft beside this file: `tt-project/t1917/v1t1917e.py` (the v1t load and the time-path swap for ref1917e.py; NOT run,
not complete: the timestep scale is left open on purpose, see 5.1).

## 2. Can v1t go into the authors' Diffusers transformer?

Yes for every weight, no for the time path.

- Key map: `models/tt_dit/models/transformers/minimax_h3/convert_comfy_minimax_h3.py` (tree). It "inverts that layout
  onto our diffusers names, the same mapping as diffusers' `convert_minimax_h3_transformer_checkpoint_to_diffusers`"
  (:6-8). Renames :25-42 (`blocks.` -> `transformer_blocks.`, `video_patch_proj.` -> `proj_in.`, `condition_proj.` ->
  `context_embedder.`, `final_layer.*` -> `norm_out.*` / `proj_out.` / `audio_proj_out.`, `.mlp.fc1.` ->
  `.ff.net.0.proj.`, ...); stacked `qkv_proj` split into `to_q/to_k/to_v` (:106-108); fc1 halves swapped from
  [gate; value] to [value; gate] (:109-111); `rope.inv_freq`, `adaln_basis`, `adaln_mean` dropped (:45).
  The module imports only torch (:18-20), so it can be copied beside the script and used on a CPU host.
- The tree loads v1t with it into a model built from the Diffusers partition's `config.json`
  (`pipeline_minimax_h3.py:1182-1188`, `:1591-1603`), i.e. the same module names as the authors' class.
- Checked on record: task 1125's loader compare, v1t: "531 of 531 tensors bit-equal on both loaders, curve lookup
  equal"; one difference, `rope.inv_freq` (ComfyUI takes the file's bf16-rounded values, ours exact fp32, at most
  0.37 %) (`tt-project/t1125/STATE.md:140-142`, script `t1125/loadercmp1125.py:1-17`).
- The catch, "pruned" (`convert_comfy_minimax_h3.py:10-15`): no `time_embedder` tensors; `adaln_t_table` [G, 8] holds
  the time embedding on a grid of timesteps; every AdaLN linear (`transformer_blocks.N.adaln_proj.linear`,
  `norm_out.linear`) has 8 input columns, not 2688; ComfyUI interpolates the table at t and feeds it straight into
  those linears in fp32 with no SiLU. The tree does the same: `adaln_curve_embedding` (:117-124), config
  `time_embed_dim = 32`, `adaln_curve = True` (`pipeline_minimax_h3.py:2216-2218`, `:4321-4324`), AdaLN weights kept
  fp32 and zero-padded 8 -> 32 (`:1598-1603`).
- So ref1917e.py needs, after `load_components` (ref1917.py:447): (a) the converted state dict, (b) each AdaLN linear
  replaced by `nn.Linear(8, out)` before the load, (c) the time embedder call replaced by the table lookup, with the
  SiLU of the authors' AdaLN skipped. The tree's comment gives the authors' line as
  `self.linear(silu(temb).to(self.linear.weight.dtype))` and its pruned branch calls the linear on the raw curve in
  fp32 (`transformer_block_minimax_h3.py:297-308`, `transformer_minimax_h3.py:191-197`, tree). (c) touches the
  authors' forward; the exact place is in the venv's `diffusers/models/transformers/transformer_minimax_h3.py` (cited
  at `t1917/NOTES.md:138-139`), which is not in the repo and was not read.
- A form of (c) that edits no line of the authors' forward: swap `time_embedder` for a module that returns the curve
  (8 wide) and stashes it, and make each swapped-in AdaLN linear ignore its (SiLU'd) input and apply itself to the
  stashed curve. It holds only if the embedder's output goes nowhere but the AdaLN linears: check in the venv file.
- ComfyUI is therefore not the only route, but it is the only one with no code of ours in the model.
- Common blind spot of route A: device and CPU would both go through our converter and our table lookup. The 531/531
  record covers the tensors and the lookup; a tiny-size forward against ComfyUI (192x128, 22 frames: 99 s a forward,
  `t1495/NOTES.md:40-42`) would cover the patched forward (project host, within its compute rule).

## 3. How the tree builds forward 1 of the small pass (first + last, the recipe's keys)

- Frames: 243 = 17 x 14 + 5 -> 72 latent frames (`packing.py:145-150`).
- Size: 1344x768 is latent 48 x 84 (the cell `(…, 47, 48, 84, 4)`, `pipeline_minimax_h3.py:813-814`);
  `MINIMAX_H3_LOWRES_SCALE=2/3` gives latent 32 x 56 = 896x512 (`:4698-4702`). Patch 2x2 in space: 16 x 28 = 448 rows a
  frame, 72 x 448 = 32,256 target rows (same count as `t1495/NOTES.md:84`). Two pictures: 2 x 448 = 896 condition rows,
  one block of `rows_per_frame` per anchor between text and audio (`:3086-3087`, `packing.py:314`).
- Which forwards: `num_inference_steps` 5 = 5 grid points = 4 forwards (`scheduler.py:13-15`). With
  `MINIMAX_H3_REFINE_STEPS=2` the stage may take all 4 (`last = total`, `pipeline_minimax_h3.py:4704`), so
  `LOWRES_STEPS=4` runs all four at 896x512 on `scheduler.window(0, 4, to_clean=True)` (`:4834-4840`,
  `scheduler.py:206-218`). Without the refine key the stage is refused ("leave none ... for full size", `:4706-4707`)
  and the request runs one pass at full size (`:4753-4756`). With `LOWRES_UPSCALE=learned` the stage also needs the
  upscaler to fit the mesh (`:4710-4713`) and its weights loaded at start (`MINIMAX_H3_LOWRES_UPSCALER`, `:798-799`).
- Sigma: grid `linspace(1, 0, 5)` through `s*x / (1 + (s-1)*x)` (`scheduler.py:27-34`, `:104-107`), video shift 12.0,
  audio 3.0 (`pipeline_minimax_h3.py:236-237`, `:3353-3354`; no key of the recipe changes them). Video sigmas:
  1.0, 0.972973, 0.923077, 0.8, 0 (the same values as ComfyUI's 8-step list at every second point,
  `t1495/NOTES.md:41-42`). Forward 1: sigma 1.0, t = 1 - sigma = 0 (`scheduler.py:10`). Audio grid with shift 3:
  1.0, 0.9, 0.75, 0.5, 0.
- Sampler: `MINIMAX_H3_SAMPLER=lcm` (`policy.py:435-436`, `:445-453`). LCM draws fresh noise only AFTER a forward
  (`scheduler.py:185-197`, generator seed + 1, `:199-204`, `pipeline_minimax_h3.py:3347`), so forward 1's input and
  output are the same under LCM and Euler.
- Start noise of the small pass: not a fresh draw. It is the lowest spatial frequencies of the request's full-size
  video noise (FFT crop 48 x 84 -> 32 x 56, `pipeline_minimax_h3.py:833-854`, used at `:4821`). The CPU rig does not
  have this; with the device FED the CPU's x it is not needed.
- Pictures: `image=` / `last_image=` select anchors ("first", "last") (`:1379`). Each is shrunk to the small size and
  VAE-encoded with the canvas copies in one encode (`:3069-3076`); the small rows are noise-augmented at level
  `MINIMAX_H3_KEYFRAME_NOISE_AUG = 0.999` (`packing.py:75`) under the low frequencies of the same conditioning noise
  (`:3080-3084`, `:4718-4731`) and put in front of the noise rows (`:4822-4827`). Anchoring is by position id: "first"
  at rotary time = number of text tokens, "last" at that + the clip's temporal span - one frame step
  (`packing.py:304-311`); the small pass has its own layout built with the same anchors (`:4807-4816`).
- `MINIMAX_H3_PROMPT_KEYFRAMES=0`: the prompt is encoded as text alone; the pictures reach the clip only through
  their VAE rows (`policy.py:222-227`, `:304-320`; `pipeline_minimax_h3.py:3029-3032`). Unset, this job (first + last,
  4 small + 2 refine, lcm) is not in `PROMPT_TEXT_ONLY` (`policy.py:260-265` lists only 3 + 1 and one pass of 4, Euler),
  so the pictures would go into the prompt. This is the card's ComfyUI request (text-only node 11).
- Load keys (`t1886/orig/job1856.sh:190-199`): `H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=<v1t>
  H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced
  MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi MINIMAX_H3_LOWRES_UPSCALER=<file>
  MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1`. `H3_SOL_ATTN=0`: v1t runs dense (`pipeline_minimax_h3.py:965-968`).

## 4. The smallest rig for forward 1

### CPU side: new `tt-project/t1917/ref1917e.py` (copy of ref1917.py; do not edit ref1917.py)

1. New args `--v1t FILE` and `--converter FILE` (a copy of the tree's `convert_comfy_minimax_h3.py`, taken with
   `git show c1386094baad:models/tt_dit/models/transformers/minimax_h3/convert_comfy_minimax_h3.py`, staged in `bin/`).
   `--weights` (the adapter) is dropped.
2. Replace the adapter block (ref1917.py:455-500) with the v1t load:
   - `sd = conv.convert_comfy_state_dict(safetensors.torch.load_file(a.v1t))`; `table = sd.pop("adaln_t_table").float()`.
   - for every module named `*.adaln_proj.linear` and `norm_out.linear`: swap in `torch.nn.Linear(8, out_features)`.
   - `transformer.load_state_dict(sd, strict=False)`; stop unless unexpected is empty and missing is only
     `time_embedder.*`; log both lists and the dtypes of the file's tensors.
   - time path: replace the embedder's output by `conv.adaln_curve_embedding(table, t)` with t in [0, 1] and no SiLU
     after it (read the venv's transformer file first; the scale of `timestep` there, 0-1 or 0-1000, must be checked).
   - keep `pipe.scheduler.set_shift(12)`, `pipe.audio_scheduler.set_shift(3)`, `num_inference_steps = 5`
     (ref1917.py:496-498): same grid as the tree.
3. Call it with `--workflow fl --height 512 --width 896 --num-frames 243 --our-noise 0 --stop-after-forward 1`
   (`--stop-after-forward` exists, ref1917.py:88, :771). Pictures: the tree's own small copies
   (`prepare_keyframe_image(k, 512, 896, True)` of the canvas picture, `pipeline_minimax_h3.py:3074`), saved as PNG
   and passed as `--first` / `--last`, so the authors' resize has nothing to do.
4. Text-only prompt: run the text stage with the authors' `t2va` conditioner blocks (no picture in the prompt), then
   the `fl2va` rest. ref1917.py splits the conditioner off already (:252-259, :302-321). Whether the fl2va denoise
   blocks take a text-only state is not known (see 5). If they do not: keep the pictures in the prompt on the CPU and
   feed the CPU's embeddings to the device (pass `fede`); the forward compare stays exact, only "as served" is lost.
5. bf16 twin: `--transformer-dtype bfloat16` casts after the load (ref1917.py:437-445). Keep the AdaLN linears (one a
   block and `norm_out`) and the table in fp32, as ComfyUI and the tree do (`convert_comfy_minimax_h3.py:12-13`,
   `pipeline_minimax_h3.py:1598-1603`, `transformer_block_minimax_h3.py:240`); say so in the record.
6. Outputs unchanged: `text-state.pt`, `embeds.pt`, `forward00.pt` (x, v, xa, va, timestep), `record.json`.

`cpu1917e.sh` = copy of cpu1917.sh with: a `REQ=eros` case (WF=fl, no LX file, `V1T` path required, sha256 checked
against `204b9a5d...`), `--height 512 --width 896` in place of `--height 768 --width 1344` (cpu1917.sh:162), the KEY of
the text state on `896x512` (:63), the adapter download block (:132-150) removed, `$T/bin/ref1917e.py` (:161).

Launch (the same call as cpu1917.sh:161, 24 pinned cores, nice 19; fill in the host's free CPU list):

```
ttp detach --remote <box> --dir $T/detach r5-fp32 -- env T=$T LANE=$T/lane VENV=<venv> OUT=ref-eros-fl-s<seed>-fp32 \
  CPUS=<24 cpus, e.g. 40-63> THREADS=24 DTYPE=float32 REQ=eros FRAMES=243 SEED=<seed> V1T=$T/v1/v1t.safetensors \
  PROMPT=$T/in/eros/prompt.txt FIRST=$T/in/eros/first-896x512.png LAST=$T/in/eros/last-896x512.png bash $T/bin/cpu1917e.sh
# inside: nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=24 \
#   MKL_NUM_THREADS=24 GLIBC_TUNABLES=glibc.malloc.hugetlb=1 $V/bin/python -I $T/bin/ref1917e.py --stage run ...
```

Then the twin with `DTYPE=bfloat16 OUT=ref-eros-fl-s<seed>-bf16 TEXT_STATE=<the fp32 run's text-state.pt>`.

To stage on the CPU host: v1t (40.2 GB; copy from yyz2-d30u08 or the project host, check the sha256), the converter
file, the two small pictures, the prompt. The Diffusers lane (text encoder, VAEs, transformer config) and the venv
are already there for task 1917 on yyz2-d26u08 (`/home/smarton/fasth3-t1917`) and yyz2-c31u02
(`/mnt/raid/smarton/fasth3-t1917/cpu1917`); the base transformer shards are still read by `load_components` and then
overwritten.

Expected time and memory: about 1.3-1.4 h a forward in fp32 at 24 threads (4,503-5,060 s measured for ComfyUI at the
same 32,256 tokens, `t1495/NOTES.md:518`); memory there 75.8 GB held, 140.1 GB peak (`:519`). The Diffusers rig is not
measured at this size; ref1917.py caps the process at 220 GB (`--cap-gb`, :85) and slices attention by heads
(`--head-chunk`, :84). Ask for 220 GB available. The bf16 run's time is not known (see 5).

### Device side (yyz2-d30u08, through the broker, <= 600 s)

- Tree `/mnt/raid/smarton/fasth3-d30u08/t1908/tree-c1386094baad` is there (listed); v1t and the upscaler are there.
- New `drive1917e.py` (copy of drive1917.py): no `T1917_LORA` (:45); the pipeline built the way
  `t1886/orig/drive1856.py` builds it for v1t (call at :840); request `image=first, last_image=last` as its `fl`
  request does (:284); the six request keys set in the process environment; stop after forward 1 of the first
  `_denoise` call. The existing hook wraps `_denoise` (:144), and the small pass is a `_denoise` call on the low-res
  layout (`pipeline_minimax_h3.py:4834-4840`), so the same hook sees it. A two-pass request calls `_denoise` again
  for the refine, and the hook resets its row counts and `cond` on every call (:148-149, :161) while x / v keep
  appending (:131-132, :121-122): the new drive must end the pass after forward 1 of the FIRST call (a private
  exception from `before_step` at i == 1, caught around the pipeline call, then the record is saved).
- Feed format (unchanged): the CPU file's `x[0]` is condition rows first, then target rows; the feed puts
  `x[0][nc:]` and `xa[0]` on the device before forward i (:133-142) and, for `fedc` / `fede`, `x[0][:nc]` over the
  device's condition rows (:186-192). So the CPU run must give 896 + 32,256 video rows at 896x512.
- Capture arm: `fede` (CPU's x, xa, condition rows and prompt embeddings; drive1917.py:9-13), after one `free` pass if
  time allows (it shows the device's own input, and whether the condition rows agree: `fedc` feeds them only at
  PCC > 0.9, :11). Not `first` (capture-first costs about 140 s, job1917.sh:8).
- New `job1917e.sh` (copy of job1917.sh): need-list v1t + upscaler instead of the LightX2V files (:19-21); load keys of
  `job1856.sh:190-199` (above); request keys `MINIMAX_H3_PROMPT_KEYFRAMES=0 MINIMAX_H3_SAMPLER=lcm
  MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=2 MINIMAX_H3_LOWRES_STEPS=4`,
  `num_inference_steps=5`, 243 frames, 1344x768; `CPU=$Q/in/cpu-eros243`.
- Stage under `/mnt/raid/smarton/fasth3-d30u08/t1917`: `bin/drive1917e.py`, `bin/job1917e.sh`,
  `in/cpu-eros243/{forward00.pt, embeds.pt}` (and the bf16 run's forward00.pt in `in/cpu-eros243-bf16/` for the
  compare), `in/eros/{prompt.txt, first.png, last.png}` (the canvas pictures, 1344x768; task 1893's own are in
  `/mnt/raid/smarton/fasth3-d30u08/in/t1856/frames/`, e.g. `ex4-first.png`, `ex4-last.png`, `plan-j4.json` set f1).
- Compare with `cmpfw1917.py` as for R3/R4: device v against fp32 v, bf16 v against fp32 v, the ratio.

### Route B (ComfyUI) if route A's time patch cannot be trusted

`ref1917c.py` = ref1495.py + a second `MiniMaxH3AddGuide` call for the last picture (frame index for "last" to be
read from `comfy_extras/nodes_minimax_h3.py`), `--steps 4 --max-forwards 1`, a `--bf16-unet` switch (ref1495.py:98),
and a dump of forward 1's input, condition and embeddings turned into our rows (a bridge that does not exist yet;
`t1342/latcmp1342.py` and `p1cmp1342.py` compare ComfyUI latents with ours). Needs about 100 GB staged and the
ComfyUI tarball + venv built again on a CPU host.

## 5. What cannot be known without a run (or without reading the venv)

1. Where the Diffusers class calls the time embedder, whether a SiLU sits between it and the AdaLN linears, and the
   scale of its `timestep` argument: decides the size of the patch in 2(c). Readable in the venv without a run.
2. Whether the authors' fl2va blocks accept a text-only prompt state (PROMPT_KEYFRAMES=0), and whether their picture
   rows are laid out and anchored like the tree's at 896x512 (the `fedc` gate, PCC > 0.9, answers it on the device).
3. Whether the authors' pipeline accepts 896x512 at 243 frames without a size refusal.
4. Whether drive1917.py's feed code holds for the low-res layout (row counts 32,256 + 896) and whether v1t's load,
   warm-up and one small forward fit one 600 s broker job on tree c1386094baad (is the v1t cache warm for that tree?
   job1856.sh ran tree bd5ff4ccf50e, `job1856.sh:36`).
5. CPU memory and time of the Diffusers rig at this size, and of the bf16 twin (CPU bf16 kernels are slow; R3/R4's
   bf16 times in NOTES.md are the guide).
6. Whether "bf16" for v1t should leave the AdaLN linears in fp32 (ComfyUI's own behaviour under `--bf16-unet` was
   not read), and what dtypes the "hybrid" file stores.
7. Which recipe is served: 4 + 2 (plan-j4), 3 + 1 (`t1906/NOTES.md:185`) or one pass of 4 (`t1917/NOTES.md:143-144`).
   Forward 1 is the same model call for 4 + 2 and 3 + 1 (3 small forwards, `policy.py:264`): the first sigma is 1.0
   on any grid and the small size is the same at scale 2/3; only later forwards differ. One pass of 4 has no small
   pass (its forward 1 is at 1344x768).
8. The sha256 of the v1t copy on yyz2-d30u08 (only its size was listed), and whether the project host's copy is still
   at `/home/sulphur/models/v1/`.
9. A free CPU host with 24 whole cores and 220 GB (`t1917/NOTES.md:126-128`: none had 24 free whole cores).
