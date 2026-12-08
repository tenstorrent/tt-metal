# ComfyUI LCM noise against ours: source read (task 1485)

Read only. Nothing was run from the downloaded folders; the workflow JSON was parsed with `python3 -I` from /tmp.

Short names for paths:

- `C/` = /home/smarton/fasth3/data/t1125/comfyui/
- `K/` = /home/smarton/fasth3/data/t1125/card/
- `O/` = /home/smarton/fasth3/data/t1480/tree-1159a1ab1349/models/tt_dit/pipelines/minimax_h3/
- `T/` = /home/smarton/fasth3/tt-metal/tt-project/
- WF = `K/workflow/H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json` (UI format; cited by node id and field, the file has no useful line numbers). `K/api.json` and `K/workflow/api.json` are Hugging Face model metadata, not workflows.

## Bottom line

- The loop is the same on both sides: which rows get step noise, the formula, picture-then-sound order, no noise on
  the last step, the hand-off of the clean latent, the refine sigma (0.813) and its re-noise formula, the timestep of
  the start-picture rows. Task 1466's row map already checked most of this on numbers (`T/t1466/rowmap1466.txt:12-19`).
- The random values differ (seeds, layout of the draws). That is a difference in values only, not in distribution.
- Two differences are not random values, and neither is in the LCM step:
  1. The start picture's latent: ComfyUI's video VAE gives the posterior mean; ours samples the posterior (seed 42)
     and rounds through fp16.
  2. The card's workflow, with the start picture switched on, also feeds it as a reference image (reference rows and
     the picture in the prompt). Ours sends keyframe rows only. Whether the CPU run of task 1466 did this is not
     visible in the files I was allowed to read.

## A. ComfyUI

### 1. `sample_lcm` (`C/comfy/k_diffusion/sampling.py:1083-1113`)

Signature (1083): `sample_lcm(model, x, sigmas, extra_args=None, callback=None, disable=None, noise_sampler=None,
s_noise=1.0, s_noise_end=None, noise_clip_std=0.0)`. The workflow picks it by name with no options
(`C/comfy/samplers.py:1033,1035`, `1389-1398`), so `s_noise` is 1.0 and no clipping.

```python
1088  extra_args = {} if extra_args is None else extra_args
1089  seed = extra_args.get("seed", None)
1090  noise_sampler = default_noise_sampler(x, seed=seed) if noise_sampler is None else noise_sampler
1093  model_sampling = model.inner_model.model_patcher.get_model_object('model_sampling')
1097  for i in trange(n_steps, disable=disable):
1098      denoised = model(x, sigmas[i] * s_in, **extra_args)
1102      x = denoised
1103      if sigmas[i + 1] > 0:
1104          noise = noise_sampler(sigmas[i], sigmas[i + 1])
1108          t = (i / (n_steps - 1)) if n_steps > 1 else 0.0
1109          s_noise_i = s_start + (s_end - s_start) * t
1110          if s_noise_i != 1.0:
1111              noise = noise * s_noise_i
1112          x = model_sampling.noise_scaling(sigmas[i + 1], noise, x)
```

One draw per step, none on the last step (1103). 8 forwards draw 7 times, 3 forwards draw 2 times.

### 2. `default_noise_sampler` (`C/comfy/k_diffusion/sampling.py:78-88`)

```python
78  def default_noise_sampler(x, seed=None):
80      if x.device == torch.device("cpu"):
81          seed += 1
82      generator = torch.Generator(device=x.device)
83      generator.manual_seed(seed)
87  return lambda sigma, sigma_next: torch.randn(x.size(), dtype=x.dtype, layout=x.layout, device=x.device, generator=generator)
```

- Generator device: the latent's device. The latent is moved to the model's load device
  (`C/comfy/samplers.py:1243`, `1255-1256`), so a GPU run uses a GPU generator and the CPU run a CPU one.
- Seed: the sampler seed; plus 1 only when the latent is on CPU (80-81).
- Shape: `x.size()`, the packed latent `[B, 1, N]` (see 6), float32 (`samplers.py:1255-1256`).
- One draw per step over the whole packed latent: every picture frame and the sound, no rows left out.

### 3. Seed path and the initial noise

- `RandomNoise` node -> `Noise_RandomNoise.seed` (`C/comfy_extras/nodes_custom_sampler.py:724-731`, `1003-1016`).
- `SamplerCustomAdvanced.execute`: `guider.sample(noise.generate_noise(latent), latent_image, sampler, sigmas,
  denoise_mask=noise_mask, callback=callback, disable_pbar=disable_pbar, seed=noise.seed)` (same file, 1053).
- `CFGGuider.inner_sample`: `extra_args = {"model_options": extra_model_options, "seed": seed}`
  (`C/comfy/samplers.py:1230`); `sample_lcm` reads it at `sampling.py:1089`.
- The same seed goes to the model's conditioning: `payload["seed"] = kwargs.get("seed", 0)`
  (`C/comfy/model_base.py:2286`, through `samplers.py:1226`, `949-953`). It seeds the start-picture noise (see 4).
- Initial noise: `generator = torch.manual_seed(seed)` (`C/comfy/sample.py:27`), then for each tensor of the nested
  latent, picture first, sound second (29-34): `torch.randn(latent_image.size(), dtype=torch.float32,
  layout=latent_image.layout, generator=generator, device="cpu")` (`sample.py:11`). Always CPU, seed without +1,
  picture in `[B,24,T,H/16,W/16]`, sound in `[B,32,2,T]` (`C/comfy_extras/nodes_minimax_h3.py:98-103`).
- It is applied in `KSAMPLER.sample`: `noise = model_wrap.inner_model.model_sampling.noise_scaling(sigmas[0], noise,
  latent_image, self.max_denoise(model_wrap, sigmas))` (`samplers.py:993`).

### 4. Denoise mask and the start picture

- `KSamplerX0Inpaint.__call__` (`C/comfy/samplers.py:634-643`) only acts `if denoise_mask is not None:` (635):
  `x = x * denoise_mask + ...scale_latent_inpaint(x=x, sigma=sigma, noise=self.noise, latent_image=self.latent_image,
  denoise_mask=denoise_mask) * latent_mask` (639) and `out = out * denoise_mask + self.latent_image * latent_mask`
  (642). `self.noise` is the initial noise (`samplers.py:991`).
- This workflow has no mask. The mask comes only from `latent["noise_mask"]`
  (`C/comfy_extras/nodes_custom_sampler.py:1045-1047`); `MiniMaxH3AddGuide` returns only `positive` and does not touch
  the latent (`C/comfy_extras/nodes_minimax_h3.py:204`, `238-257`); `LTXVConcatAVLatent` adds a mask only if a stream
  has one (`C/comfy_extras/nodes_lt.py:964-969`). So the wrapper is a pass-through.
- What the model sees for the start picture: separate condition rows, not the target's frame 0. The keyframe latent
  sits in the conditioning (`nodes_minimax_h3.py:238-240`, `254-256`) and is rebuilt as rows on every forward
  (`C/comfy/ldm/minimax/model.py:567-580`):
  ```python
  569  aug = payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP)      # 0.999, model.py:34
  570  seed = int(payload.get("seed", 0))
  571  # every condition intentionally restarts the same RNG stream
  575  gen = torch.Generator("cpu").manual_seed(seed)
  576  noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
  577  r = aug * r + (1.0 - aug) * noise.to(r.device)
  ```
  Same noise on every forward (same seed, fresh generator), drawn in row layout, CPU, seed without +1. The rows run at
  timestep `max(t_v, vis_aug)` (`model.py:746-750`), so 0.999 or cleaner.
- The keyframe latent itself is the posterior mean: `mean = torch.chunk(moments.float(), 2, dim=1)[0]` then
  normalised (`C/comfy/ldm/minimax/vae.py:978-982`, class `MiniMaxH3VideoVAE`, picked at `C/comfy/sd.py:1083`). Only
  the image VAE classes sample at seed 42 (`vae.py:22-23`, `1022-1028`). Uncertain: I did not open the card's VAE
  file, I take it for the video class from its name (`minimax_h3_mt_video_vae_int8_convrot.safetensors`, WF node 3).
- The target's own first latent frame stays in the sampler's latent. It gets fresh step noise like every other frame
  and is never restored.

### 5. The noise formula

- Model class: `ModelType.FLOW_AV` -> `CONST` + `ModelSamplingAV` (`C/comfy/model_base.py:119`, `156-158`).
- `CONST.calculate_denoised`: `return model_input - model_output * sigma` (`C/comfy/model_sampling.py:90-92`).
- `CONST.noise_scaling`: `return sigma * (s * noise) + (1.0 - sigma) * latent_image` (94-97), `s = noise_scale`,
  1.0 here (`model_sampling.py:302`; `C/comfy/supported_models.py:992-995` sets only shift 12 and audio_shift 3).
- So `x_next = sigma_next * noise + (1 - sigma_next) * x0`, with `x0 = x - sigma * model_output`.
- Sound: the sampler carries it scaled by `audio_scale = shift / audio_shift` = 4 (`model_sampling.py:353-357`,
  `model_base.py:2238-2254`). The model undoes it: `carry = sigma_a / sigma_v` (`model.py:682-684`), velocity
  converted back at 710-713. Worked through, the model sees `sigma_a * noise + (1 - sigma_a) * x0_sound` with the
  same unit noise, `sigma_a = sigma_v / (4 - 3 sigma_v)` (`model.py:38-41`). Task 1466 checked this on numbers
  (`T/t1466/rowmap1466.txt:13-17`).

### 6. Sound: one packed tensor

- `CFGGuider.sample`: `latent_image, latent_shapes = comfy.utils.pack_latents(latent_image.unbind())` and
  `noise, _ = comfy.utils.pack_latents(noise.unbind())` (`C/comfy/samplers.py:1281-1284`).
- `pack_latents`: `tensor.reshape(tensor.shape[0], 1, -1)` then `torch.cat(tensors, dim=-1)`
  (`C/comfy/utils.py:1445-1453`).
- So the sampler holds one `[B, 1, N]` tensor: picture values first (flattened C,T,H,W), then sound (flattened
  32,2,T). Step noise is one `torch.randn` call over it per step (`sampling.py:87`): picture numbers come off the
  generator first, sound after.

### 7. The card's workflow (WF)

Top level:

| What | Node id, field | Value |
| --- | --- | --- |
| Sampler | 18 `KSamplerSelect` | `lcm` |
| Pass 1 sigmas | 24 `BasicScheduler` "Scheduler First Pass" | `simple`, steps 8, denoise 1 |
| Pass 2 sigmas | 102 `BasicScheduler` "Scheduler Second Pass" | `linear_quadratic`, steps 3, denoise 0.3 |
| Seed | 59 "Seed (rgthree)" -> 151 input `noise_seed` | -1 (new seed each run) |
| Model | 30 `UNETLoader` | `10Eros_Max_8stepTurbo_v1.0_hybrid_activation_learned_HQ.safetensors` |
| Shift | 38 `MiniMaxH3SigmaShift` | 12 (picture), 3 (sound) |
| Sparse attention | 100 `BlockSparseAttention` | `vsa`, keep_percent 10, start_percent 0, end_percent 1, dense_blocks `0,1`, min_tokens 12288, extra_tokens 256 |
| Attention backend | 37 `ModelAttentionBackend` | `comfy kitchen attention` |
| Pass 1 size | 20 `ResolutionSelector` "Selector First LowRes Pass" | `4:3 (Standard)`, 0.3 megapixel, multiple of 32 |
| Final size | 23 `PrimitiveFloat` "Final Target Megapixels (2nd Pass)" | 1 |
| Length | 17 `PrimitiveFloat` (seconds) -> subgraph node 19 | 15 s, 24 fps (save node title "Save 24 FPS video") |
| Start picture | 9 `LoadImage` -> 190 `ImageResizeKJv2` (crop to final size, lanczos, multiple of 32) | off by default (mode 4) |
| Start frame, pass 1 | 181 `MiniMaxH3AddGuide`, `frame_idx` 0 | latent <- 151 `starting_latent_1`, image <- 190 |
| Start frame, pass 2 | 182 `MiniMaxH3AddGuide`, `frame_idx` 0 | latent <- 151 `starting_latent_2`, image <- 190 |
| Reference image | 151 input `ref_images.ref_image_0` <- 190 | the same picture |

Inside the subgraph "Starting-image two-pass generation" (node 151):

- 11 `MiniMaxH3ReferenceToVideo`: empty latent at the pass-1 size, `ref_images.ref_image_0` <- the start picture,
  `ref_image_size` "match". Its `positive` goes out as `starting_conditioning` to 181 and 182.
- 31 `RandomNoise` (`noise_seed` <- 59): its one output feeds both samplers. Same seed in both passes.
- 29 and 32 `BasicGuider`: positive only, no cfg.
- 21 `SamplerCustomAdvanced` (pass 1): noise 31, sampler `lcm`, sigmas 24, latent from 11. Its `denoised_output`
  (the clean x0 of the last forward, `nodes_custom_sampler.py:1060-1066`) goes on.
- 35 `LTXVSeparateAVLatent`: picture -> 26; sound -> 10 and -> 14 `VAEDecodeAudio` (the exported sound is pass 1's).
- 26 `MinimaxH3LatentUpscalerNode2D` "LBH H3 2D learned latent upscale": file
  `minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`, mode "target dimensions" (size from the megapixel math
  nodes 187/188), sharpness 1, align 32, "chunked" 32, cuda, fp16. Its source is not in the staged ComfyUI (not in
  `comfy/`, `comfy_extras/`, `custom_nodes/`); the staged tree has `MiniMaxH3LatentUpscaleWithModel` instead
  (`nodes_minimax_h3.py:669-698`).
- 10 `LTXVConcatAVLatent` (upscaled picture + pass-1 sound) -> 16 `SamplerCustomAdvanced` (pass 2): noise 31,
  sampler `lcm`, sigmas 102.

Sigmas:

- Pass 1: `simple_scheduler` (`C/comfy/samplers.py:645-652`) over the shift-12 table
  (`C/comfy/model_sampling.py:309-313`, `328-329`): `12t/(1+11t)` at t = 1, 0.875, ... 0.125, then 0. That is
  1.0, 0.988, 0.973, 0.952, 0.923, 0.878, 0.800, 0.632, 0.
- Pass 2: `BasicScheduler` (`C/comfy_extras/nodes_custom_sampler.py:33-42`): `total_steps = int(steps/denoise)` = 10,
  then `sigmas[-(steps + 1):]` of `linear_quadratic_schedule` (`C/comfy/samplers.py:711-729`): 0.813, 0.618, 0.347, 0.
  Not passed through the shift.

How pass 2 adds noise: there is no add-noise field. `KSAMPLER.sample` line 993 does it:
`x = sigma0 * noise + (1 - sigma0) * upscaled latent`, sigma0 = 0.813, with `noise` drawn fresh by `prepare_noise` at
the same seed and the larger shape (picture then sound). The sound is re-noised too and refined, then dropped.
The step-noise generator starts again from the same seed.

How the start picture is applied:

- `MiniMaxH3AddGuide.execute` (`nodes_minimax_h3.py:205-257`): resizes the picture to the pass's own latent size
  (`frames = _resize(image[:guide_frames], width, height, "center")`, lanczos, 238), encodes it
  (`keyframe["latent"] = vae.encode(frames)`, 240) and appends `{"resolved_frame_index": 0, "latent": ...}` to
  `minimax_keyframes` (254-256). No strength, noise or crf field.
- `MiniMaxH3ReferenceToVideo.execute` (`nodes_minimax_h3.py:313-329`, `377-380`): the reference picture is scaled
  to the pass-1 pixel area, put in the prompt (`clip.tokenize(prompt, minimax_ref_items=ref_items)`) and encoded as a
  reference block (`minimax_refs`). Reference rows are noised like keyframe rows (`model.py:567-580`) and run at
  `max(t_v, 0.999)` (`model.py:749`).
- So with the start picture on, the card feeds it three ways: picture in the prompt, reference rows, and a frame-0
  keyframe in each pass. Note: `T/t1466/drive_t1466.py:388` describes the card as "text-only conditioning, the picture
  as a VAE keyframe". The JSON does not agree with that. The script of the CPU run (ref1342.py) is outside the paths I
  was given, so what that run fed is not known to me. The older `T/t1188/ref1188.py:187` used `MiniMaxH3ImageToVideo`
  (picture in the prompt plus a frame-0 keyframe, `nodes_minimax_h3.py:156-179`) and left the sparse attention out
  (`ref1188.py:13`).

### 8. README (`K/README.md`)

- Line 20: points to the LokkenJP two-pass workflow.
- Line 25: "Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at
  0.2. Using an upscale pass like in the workflows is still optimal ... First pass MP resolution around 0.4-0.6 will
  produce better quality."
- Line 36: "12/3 shift, 8 step Euler/Simple or Er/SGM to start with on "8stepTurbo" versions".
- Line 61: "LCM/simple 6-8 steps (best turbo audio)"; lines 55-65 list other sampler and step choices.
- The README says VSA "start at 0.2"; the workflow's node 100 has start_percent 0.

### 9. What task 1466 already found (`T/t1466/`)

- `NOTES.md:52-55`: fed the authors' input, each of our 11 forwards returns their result (head window, PCC 0.9976 to
  0.9997); free-running it falls to 0.9469 after the small pass and 0.8136 final.
- `NOTES.md:26-27`: head dip of the clips: the authors' 0, full-free 10, full-fed 0, full-sfed 2, full-vfed 0.
- `NOTES.md:72-76`: free-running, the sound latent leaves before the picture.
- The free run already used ComfyUI's noise: start noise, pass-2 noise and every step noise were swapped in
  (`drive_t1466.py:262-286`, `366-372`; docstring lines 4-6). Only the keyframe noise and keyframe rows stayed ours
  (`drive_t1466.py:11`, `283`).
- `rowmap1466.txt:12-19`: on the dumps, our refine sigmas, our sound sigmas, the LCM step with their noise, and both
  pass-2 starts reproduce the authors' numbers to about 5e-6.
- `rowmap1466.txt:20`: our full-size keyframe rows against the authors' keyframe latent: PCC 0.9996 head, 0.9993
  whole, "never fed".
- NOTES.md has no statement on step-noise seeds or masks.

## B. Ours

### 10. `lcm_step` and `lcm_noise_generator` (`O/scheduler.py`)

```python
191  sigma, sigma_next = float(self.sigmas[i]), float(self.sigmas[i + 1])
192  clean = sample + sigma * model_output
193  if sigma_next <= 0.0:
194      return clean
195  noise = torch.randn(clean.shape, generator=generator, dtype=clean.dtype)
196  return (1.0 - sigma_next) * clean + sigma_next * noise
203  return torch.Generator().manual_seed((seed + 1) % 2**64)
```

- Draw: shape of the rows it is given, fp32 (the rows are `.float()`, `O/pipeline_minimax_h3.py:4931`), CPU generator.
- Seed: request seed + 1 (203).
- Sign: ours adds `sigma * model_output`, ComfyUI subtracts; ComfyUI's model returns the negated output
  (`C/comfy/ldm/minimax/model.py:826`), so the clean latent is the same.

### 11. The pipeline (`O/pipeline_minimax_h3.py`)

Recipe as task 1466 ran it (`T/t1466/drive_t1466.py:53-55`, `446`): `MINIMAX_H3_LOWRES_STEPS=8`, scale 2/3, upscale
learned, `MINIMAX_H3_REFINE_STEPS=3`, denoise 0.3, sampler lcm, `num_inference_steps = forwards + 1`.

- Rows that take the LCM step: target rows only. `lcm_rows = (video_rows[num_cond:].float().clone(),
  audio_rows[num_cond_audio:].float().clone())` (4931). All target rows, the first latent frame included. Condition
  rows are left out and checked unchanged at the end (5061-5072).
- Order of draws: per step, picture rows first, then sound rows, off one generator, two `randn` calls (4997-5004):
  `rows.copy_(schedule.lcm_step(i, rows, output[: rows.shape[0]], sampler_noise))` (5004).
- Layout of the draw: token rows by channels (picture `[rows, 96]`, sound `[2T, 32]`), not B,C,T,H,W.
- Start noise (2799-2810, `draw_request_latents` 680-720): `torch.Generator().manual_seed(seed)`, three draws in
  this order: keyframe noise `[1,C,1,H,W]` (704-708; `O/conditioning.py:137-143`), picture `[1,C,T,H,W]` at full size
  (709-713), sound rows `[2T, 32]` (715-719).
- Small-pass picture noise: not a draw. `lowres_rows = lowres_noise_rows(video_rows[num_cond:], *video_shape)`
  (about 4363): the low spatial frequencies of the full-size noise (770-791; white unit noise per its docstring, not
  checked here).
- Small-pass sigmas: `torch.linspace(1.0, 0.0, N)` through the shift (`O/scheduler.py:103-106`), N = 9: the same grid
  as ComfyUI's `simple`. Sound: shift 3 on the same base (3075-3076).
- Small-pass generator: `sampler_noise=MiniMaxH3Scheduler.lcm_noise_generator(seed)` (2892), seed + 1.
- Last small step: `scheduler.window(start, stop, to_clean=stop == steps)` (about 4401): lands on the clean latent,
  no draw. Hand-off: `(1.0 - sigma) * patchify(upscaled) + sigma * noise_rows` (822) with
  `float(scheduler.sigmas[steps])` = 0 (about 4414), so the upscaled clean latent as is.
- Refine sigmas: `refine_sigmas(steps, denoise)` (`O/scheduler.py:37-52`) = 0.813, 0.618, 0.347, 0; used as given
  (3106); sound `shift_sigmas(sigmas, self.audio_shift / self.video_shift)` (3107) = `sigma/(4 - 3 sigma)`.
- Refine re-noise: `rows[first:] = schedule.scale_noise(rows[first:], schedule.timesteps[0], noise)` (4202), with
  `scale_noise` = `timestep * sample + (1.0 - timestep) * noise` (`O/scheduler.py:143`) and timestep = 1 - sigma0. So
  `(1 - 0.813) * upscaled + 0.813 * noise`. Target rows only, picture and sound (4198-4202). The sound is stepped on
  a copy and dropped (4197, 4221; docstring 4191-4194).
- Refine fresh-noise seed: `torch.Generator().manual_seed(_refine_seed(seed))` (4228), `_refine_seed` = seed + 1000
  (251-256). Picture `[1,C,T,H,W]` then sound rows, no keyframe draw (4227-4237).
- Refine step-noise generator: `lcm_noise_generator(_refine_seed(seed))` (4218): seed + 1001.
- Start-picture rows: `condition_rows = scheduler.scale_noise(condition_rows, MINIMAX_H3_KEYFRAME_NOISE_AUG,
  condition_noise)` (2836), value 0.999 (`O/packing.py:75`): `0.999 * rows + 0.001 * noise`. Done once per request,
  before the loop; the rows are then fixed. The small pass has its own rows: the picture shrunk and encoded at the
  small size, noised with the low frequencies of the same keyframe noise (2826-2850).
- The keyframe latent is a posterior sample: `generator = torch.Generator().manual_seed(int(seed))`, seed 42,
  `return mean + (0.5 * logvar).exp() * noise` (`O/conditioning.py:55-66`, `O/packing.py:76`), then
  `latents.to(torch.float16).float()` (`O/conditioning.py:83`); called at `conditioning.py:114` from
  `_encode_keyframes` (2479-2494).
- Timestep of the start-picture rows: `max(t, MINIMAX_H3_KEYFRAME_NOISE_AUG)` (4847), t = 1 - sigma.
- Prompt: text only, or the picture in the prompt too (2779-2792). Layout: keyframe rows only, no reference rows
  (2853-2869).

## C. Comparison

### 12. Table

| Aspect | ComfyUI | Ours | Same? |
| --- | --- | --- | --- |
| Step-noise generator device | the latent's device: GPU on a GPU run, CPU on the CPU run (`sampling.py:82`; `samplers.py:1243,1255-1256`) | CPU (`scheduler.py:203`) | same as the CPU run; different from a GPU run (values only) |
| Step-noise seed, small pass | seed; seed + 1 on CPU (`sampling.py:80-83`) | seed + 1 (`scheduler.py:203`; `pipeline:2892`) | same as the CPU run; different from a GPU run (values only) |
| Step-noise seed, refine pass | same as pass 1, generator started again (WF node 31 feeds 21 and 16; `nodes_custom_sampler.py:1053`; `sampling.py:1089-1090`) | seed + 1001 (`pipeline:251-256`, `4218`) | different (values only) |
| Draw shape and layout | one draw over the packed `[B,1,N]`, picture in C,T,H,W order, then sound in 32,2,T order, fp32 (`sampling.py:87`; `samplers.py:1281-1284`; `utils.py:1445-1453`) | two draws in token-row layout, picture `[rows,96]` then sound `[2T,32]`, fp32 (`scheduler.py:195`; `pipeline:4997-5004`) | different (values only) |
| Draw order picture / sound | picture first, then sound, one generator | picture first, then sound, one generator (`pipeline:4997-5004`) | same |
| Step noise over the target's first frame | drawn like every frame, no mask (`nodes_custom_sampler.py:1045-1047`; `samplers.py:635`) | drawn like every frame (`pipeline:4931`, `5004`) | same |
| Conditioned frame re-noised or restored | target frame 0 never restored; start-picture rows rebuilt each forward from the clean latent with the same noise (`model.py:567-580`) | target frame 0 never restored; start-picture rows noised once and held (`pipeline:2836`, `5061-5072`) | same in effect |
| Noise formula | `sigma_next*noise + (1-sigma_next)*x0`, `x0 = x - sigma*out` (`model_sampling.py:90-97`; `sampling.py:1102-1112`) | `(1-sigma_next)*clean + sigma_next*noise`, `clean = sample + sigma*out` (`scheduler.py:192-196`) | same |
| Last step | no noise (`sampling.py:1103`); pass 1 hands off x0 (`nodes_custom_sampler.py:1060-1066`) | no noise (`scheduler.py:193-194`); clean latent handed off (`pipeline` about 4401, 4414) | same |
| Sigma grids | simple 8 at shift 12; linear_quadratic 3 at 0.3; sound `sigma/(4-3 sigma)` (`samplers.py:645-652,711-729`; `model.py:38-41`) | same grids (`scheduler.py:37-52,103-106`; `pipeline:3075-3076,3106-3107`) | same |
| Small-pass start noise | CPU, seed, drawn at the small shape, picture then sound (`sample.py:11,27-34`) | CPU, seed, order keyframe / full-size picture / sound; small picture noise is the low frequencies of the full-size one (`pipeline:704-719,770-791`, about 4363) | different (values only) |
| Refine re-noise sigma | 0.813, `sigma0*noise + (1-sigma0)*upscaled` (`samplers.py:993`; `model_sampling.py:94-97`) | 0.813, same formula (`pipeline:4202`; `scheduler.py:143`) | same |
| Refine re-noise seed | seed, the same as pass 1, CPU (`sample.py:27`; WF node 31) | seed + 1000 (`pipeline:4228`, `251-256`) | different (values only) |
| Start-picture noise (0.001) | `Generator("cpu").manual_seed(seed)`, drawn in row shape at each pass's size (`model.py:575-577`) | first draw of the request generator in `[1,C,1,H,W]`; small pass takes its low frequencies (`conditioning.py:137-143`; `pipeline:2836-2850`) | different (values only, weight 0.001) |
| Start-picture latent | posterior mean (`vae.py:978-982`) | posterior sample at seed 42, rounded through fp16 (`conditioning.py:55-66,83`) | different (not a random-value difference) |
| Start-picture rows' timestep | `max(t_v, 0.999)` (`model.py:746-750`) | `max(t, 0.999)` (`pipeline:4847`) | same |
| Start picture also as a reference image | yes in the card's workflow (WF 190 -> 151 `ref_images.ref_image_0` -> node 11; `nodes_minimax_h3.py:313-329,377-380`) | no, keyframe rows only (`pipeline:2853-2869`) | different against the card; against the CPU run: not known |

### 13. Differences that could move the first frames after the start picture, ranked

In the loop itself there is no difference other than the random values. The two items below that are not random
values sit outside the LCM step.

1. Start-picture latent: sample against mean. Ours samples the VAE posterior (seed 42) and rounds through fp16;
   ComfyUI's video VAE returns the mean. It enters every forward of both passes through the condition rows. Where
   on our side: `O/conditioning.py`, `sample_posterior` (55-66) and its call in `encode_keyframes` (114); the fp16
   round at line 83. Known from task 1466: our keyframe rows against the authors' are at PCC 0.9993
   (`rowmap1466.txt:20`) and were never fed; with the authors' x-in fed and our keyframe rows kept the dip was 0
   (`NOTES.md:26-27`), so by itself it does not make the dip on a fed forward. Its effect on a free run is not known.
   Uncertain: how much of the 0.9993 is the sampling and how much our device encoder; whether the card's VAE file
   loads as the video class (taken from its name).
2. The start picture as a reference image too (card's workflow). Ours has no reference rows on a start-frame
   request. Where on our side: `O/pipeline_minimax_h3.py`, `__call__`, prompt step 2779-2792 and layout step
   2853-2869. Uncertain: the CPU run that showed 0 px may not have used it (`drive_t1466.py:388` calls the card
   text-only plus keyframe; its script is outside my paths). If it did not, this is a difference against the card
   only and cannot explain 0 px against 2-10 px.
3. Random values only (same statistics, different numbers). Task 1466's free run had the authors' start noise,
   pass-2 noise and step noise swapped in and still drifted to dip 10 (`drive_t1466.py:262-286,366-372`;
   `NOTES.md:26-27,52-55`), so the code gives no reason to expect these to move the frames in a fixed direction.
   - Step noise drawn on rows, not on the packed latent: `O/scheduler.py`, `lcm_step`, line 195; loop at
     `O/pipeline_minimax_h3.py:4997-5004`.
   - Refine seeds 1000 and 1001 away from the request's; ComfyUI reuses the one seed, so its pass-2 noise and pass-2
     step noise start on the same number streams as pass 1's: `O/pipeline_minimax_h3.py`, `_REFINE_SEED_OFFSET`
     (251-256), used at 4218 and 4228.
   - Small-pass start noise taken from the full-size draw, after the keyframe draw: `O/pipeline_minimax_h3.py`,
     `_denoise_lowres` (about 4363) and `draw_request_latents` (704-719).
   - Start-picture noise values (weight 0.001): `O/pipeline_minimax_h3.py:2836-2850`.

Not compared (not noise, not in the loop): the card's sparse attention (WF node 100) against ours; the upscaler node
(its source is not staged).
