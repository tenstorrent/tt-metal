# Task 2069: C2S on HyperFlow-Flash (first + last with a voice)

State at 12:02 PST 12-17 (end of run 8431, 9 compactions): step 1 (coarse) is coded and tested, the device job is in the queue.
- Code `2e7c94ca15d4` (module `c2s_minimax_h3.py`, four base hooks, Flash overrides), CPU tests `54e9f3946c12`
  (`tests/models/minimax_h3/test_c2s_minimax_h3.py`: 28 pass; low-res 205 and Flash 109 still pass). Both commits made with
  `SKIP=check-models-do-not-import-tests` (hook fails on `models/tt_dit/tools/diffvae_bench.py:756`, not ours).
- Kit `1333b7bc218a` in `tt-project/t2069/` (drive2069.py, job2069.sh, chain2069.sh, blx04-submit.sh, stage-tree.sh).
  Staged tree `/home/smarton/fasth3/data/t2069/tree-2e7c94ca15d4`, build `/home/smarton/fasth3/data/builds/91b739f8f40b`.
- Chain launched 12:00 PST with `ttp detach chain2069` (pid 972526): blx04 broker job 432 submitted 12:00:58 PST
  (control + coarse arm, hedgehog first + last + voice, seed 42, 243 frames, 1344x768; 570 s; resends itself on exit 7).
  Wait check: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/8431/chain2069.rc`.
- Results land in `/home/smarton/fasth3/data/t2069/out/coarse1/`: `control-s42.{json,mp4,wav}`, `coarse-s42.{json,mp4,wav}`,
  run log `run-coarse1-*.log` (lines `T2069 ROW`, `T2069 PAIR`); chain log `/home/smarton/fasth3/data/t2069/chain2069.log`.
- Sent: acceptance note 5246e85dea245065 (thread 342856cd46f8b8bb). Obligation o1132 progress 11:38 PST (next by 13:38 PST).

Next run, in order:
1. Read both row files and the run log. Check: three noise hashes equal across arms and against v6 meta.json
   (`noise_matches_v6`), `coarse_stage_ran` true with the `C2S coarse stage` and `returns to the full grid` lines,
   `mp4_has_sound`. A failed job: quote its last 20 log lines and first error line.
2. `bin/fasth3-box-hours add blx04 2069 <seconds> "C2S coarse-only pair"`.
3. Pair video (control left, arm right, labelled) + stills into `/home/smarton/fasth3/private/t2069/` via `fasth3-cpu`
   (adapt `tt-project/t2058/pair2058.py`), with each arm's own MP4.
4. `ttp note "FIRST: ..."` labelled 'coarse-only, not full C2S' (both MP4 paths, sha256, settings, seconds per arm, code
   commit, tree and build the job loaded, prompt hashes: file 98462429..., text as sent f5588a0c..., same text; noise hashes;
   scene = task 1870 packet with a fresh control; 'unverified against Console'; box blx04; thread note id).
   Thread note (b): `ttp note --reply d78e3f3d5f85a3c6 "<text> [Authored by AI]"` (< 4,000 chars).
   Then `ttp obligation receipt o1132 "<evidence>" --milestone coarse-pair` (due 14:00 PST).
5. Step 2 (late local attention, dispatch log, mode `full`, full pair without a second control, `ROWS` note, thread note c),
   step 3 (10 at once), step 4 (`ttp checks --tests`, `ttp checks --target origin/ltx-rt`, line count + ponytail lane,
   default-path proof clip, `ttp push --detach` of the code commits from a `-land` branch, `landed:` note).
Open points: pipeline L3051 and L3596 build their recipe tuples from `MINIMAX_H3_LOWRES_STEPS` (0 in the job) while C2S
runs 2 coarse forwards: prompt policy and LCM step read 0 low-res steps, unverified; the warm-up runs with C2S off, so the
first C2S request compiles the coarse layout cold; sound mux tested on synthetic data only.

## Scene (coordinator update 10:58 PST)
Hedgehog first + last + voice packet of task 1870: `/home/smarton/fasth3/data/flash-fl-voice-packet/`
(`fixture/anchor-first.png`, `anchor-last.png`, `voice.wav`, `prompt-served.txt`; arm `v6/`, kit `kit/drive1870.py`).
Seed 42, 243 frames, 1344x768, 6 forwards. Noise hashes to match (meta.json): cond_anchor d53b5df415da332cd106,
video 86f4a49fd5b0211e64e8, audio 0373310fab9b8f55dd36. Prompt: file sha 98462429..., text as sent f5588a0c... (same text).
Control is rendered fresh in the same job (old v6-s42.mp4 predates the voice packing fix).

## Design, step 1 (coarse)
- Key `MINIMAX_H3_FLASH_C2S` = off | coarse | full (unset = off = path untouched; other values raise).
- `pipelines/minimax_h3/c2s_minimax_h3.py`: `c2s_mode`, `coarse_sigmas(s, r) = s / (r - (r - 1) s)`,
  `fourier_resize` (torch port of the packet's separable real Fourier `resize_basis`; differs from the tree's
  `lowres_noise_rows` at one corner Nyquist bin, so C2S uses its own for start noise and restore),
  `c2s_noise_rows`, `c2s_restore_rows` = `s*noise + gain*R_up(low - t*R_down(noise))`, `t = s/(r-(r-1)s)`,
  `gain = r/(1+(r-1)t)`.
- Base hooks (defaults unchanged): `_lowres_keyed()` (ref2va gate L3268), `_lowres_noise(video_rows, video_shape)`,
  `_lowres_window(scheduler, steps)`, `_lowres_handoff(...)` in `_denoise_lowres` (L4951, L4955, handoff call).
- Flash overrides: `_lowres_stage` -> (2, h*2/3, w*2/3) on a 6-forward request with references; window with
  coarse sigmas (t, r and Euler interval mapped; packet: 1 -> .9742075862 -> .8772046080; restore at .9146425724);
  audio window unchanged; full anchor blocks come back untouched.
- Job env of task 2064 exports MINIMAX_H3_LOWRES_STEPS=0: C2S must not read that key.

## Coordinator update 11:11 PST (acked)
- ltx-rt-mac's packet `/home/smarton/work/ltx-rt-mac/t543/run2917/c2s-inputs` (read only) is the reference for the
  transition and schedule; four hashes checked, match. Copy: `/home/smarton/fasth3/data/t2069/packet-copy` (read-only).
- CPU check before the first device job: DONE 11:13 PST, passed. Record `/home/smarton/fasth3/data/t2069/packet-check/result.txt`
  (interpreter python_env 3.10.19, numpy 1.26.4, scipy 1.15.3; package list sha256 caebe903ed18...; command and cwd inside).
- Thread notes to ltx-rt-mac: `ttp note --reply d78e3f3d5f85a3c6 "..."` (fallback `--reply 342856cd46f8b8bb`), first line
  names thread 342856cd46f8b8bb: (a) acceptance now [SENT? see below], (b) with FIRST, (c) with ROWS, (d) on a blocker.
- 'No duplicate render': the control of the coarse job is reused for the full pair if inputs, noise, settings are equal.
- Obligation o1132: `ttp obligation progress o1132 "<evidence>"` every 2 h; milestone coarse-pair due 14:00 PST:
  `ttp obligation receipt o1132 "<evidence>" --milestone coarse-pair` after the FIRST note and thread note.
- Message 7176 vs packet: 'both video endpoints' = both sigma endpoints (t, r) AND both picture anchors: do both.

## Step 2 (late local attention)
Authors' Flash file (`hyperflow_h3_flash_transformer.py`) has no C2S/local attention: follow the method text.
Ride `sparse_ring_sdpa` with an own geometric mask (VSA path passes its own uint32 mask; Sol's `base` band in
`sol_prepass.py` is 1-D raster). Keep >= 1 block per ring iteration per Q row. Add a per-forward dispatch log.

## Job form
`tt-project/t2058/drive2058.py` cannot be reused unchanged (no sound in the MP4, arms hard-coded, 16-hex noise hash).
Write an own short driver in `tt-project/t2069/`:
- build: `MiniMaxH3FlashPipeline.create_pipeline(mesh_device=, vae_output_type="yuv420", warmup=False, dit_fsdp=False,
  weights_dir=..., task="ref2va", flash_path=$MINIMAX_H3_FLASH_PATH)` then the serve ladder (drive2058.py:234, :298-308).
- request: `pipeline(prompt.strip(), on_event=, references=[Reference(image=first, anchor="first"), Reference(image=last,
  anchor="last"), Reference(audio=wave, sample_rate=rate)], num_frames=243, height=768, width=1344,
  num_inference_steps=7, seed=42)` (drive2058.py:199-210, :385-394; drive1842.py:239-248).
- noise hashes: wrap `pm.draw_request_latents`; `sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()[:20]`
  of out[0] (cond_anchor), out[1] (video), out[2] (audio) (drive1842.py:70-102).
- arms as blocks: per arm one untimed seed-41 warm clip, then the seed-42 clip; arm env `MINIMAX_H3_FLASH_C2S=coarse`.
- job env as `job2058.sh` (build `/home/smarton/fasth3/data/builds/91b739f8f40b`, as-served keys, LOWRES_STEPS=0, SOL_ATTN=0).
- submit: own `blx04-submit.sh` (copy of the template), spec with TIMEOUT=600, `chain_job`; FASTH3_BLX04_REASON, DUE=12:45.

## Code plan details (decided)
- One noise hook `_lowres_noise_rows(*args)` at the three call sites (pipeline L3186, L4856, L4951).
- Flash `__call__`: `_c2s = off` while warming; key on and request not covered (no audio reference, an un-anchored
  visual reference, forwards != 6) -> one log line with the reason, runs as with the key off.
- Step-1 commit accepts off | coarse only; `full` is added with step 2 so it never runs as coarse.

## Next step
Write the module, hooks, overrides and `tests/models/minimax_h3/test_c2s_minimax_h3.py`; commit;
`ttp obligation progress o1132`; driver + job; submit; FIRST note + thread note (b).
