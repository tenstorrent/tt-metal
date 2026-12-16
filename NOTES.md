# Task 1952 notes (voice bug: prompt's speaker words beat the reference voice, ErosMax fast; order o954)

Luma lines are read on raw clips; the serving host corrects them for users.

## Pass line (written first, never rewritten; spec step 5)
Streamer scene at 0.30 or more on 3 of 3 seeds with the wrong voice under 0.20; the woman scene's mean not more than
0.05 under as served; the spoken line's word errors not worse; sound by its own quality (loudness, peak, clipping,
noise) not worse; picture rows against the as-served twin from the same noise not worse (first-frames luma and detail,
still-pixel flicker, background kept). A miss is reported with numbers, never as a drop.

## State 02:05 PST 12-16 (run 7833)
Coordinator updates acted on: 01:52 PST (start now; c21u08 broker first, 600 s, blx04 only while that broker is busy),
01:57 PST (task 1947's review passed; order: (1) sources cite, (2) first arm = voice sample repeated to twice its
length against as served, split as served, seeds 42-44, three scenes: task 1942's streamer scene, woman pictures with
the streamer's person and room, plain woman scene as guard, about 18 clips in one job within 600 s on yyz2-c21u08;
(3) authors' CPU run for the streamer scene only if a small shape fits in about an hour, else say its cost in the
FIRST note and go on; guidance on the voice is NOT started: proposal to the owner; if the repeat passes: say whether
serving can send the longer sample itself or the tree should repeat it (about 15 lines in encode_references behind an
off-by-default switch, one CPU test), rows to sulphur by note).

### Cell: sources (done 02:05 PST; read from code, nothing run)
Theirs A = ComfyUI 89f6f3d5 (the ErosMax card's code; tree on yyz2-c21u08 /mnt/raid/smarton/fasth3-t1940/comfyui;
URL form https://github.com/comfyanonymous/ComfyUI/blob/89f6f3d5/<file>#L<n>).
Theirs B = diffusers 0.40.0 modular pipeline minimax_h3 (huggingface/diffusers pull request 14355; read in the venv
on yyz2-d26u08 /home/smarton/fasth3-t1841/venv/lib/python3.10/site-packages/diffusers/modular_pipelines/minimax_h3/;
URL form https://github.com/huggingface/diffusers/blob/main/src/diffusers/modular_pipelines/minimax_h3/<file>#L<n>).
Ours = models/tt_dit/pipelines/minimax_h3/ at c43101b15110.

| point | theirs A (ComfyUI) | theirs B (diffusers) | ours | verdict |
|---|---|---|---|---|
| voice rows' noise level | comfy/ldm/minimax/model.py:34-35, 567-593, 746-750: label max(t_a, 1.0) = 1.0, clean, every step; override key minimax_audio_cond_noise_aug that no node sets (comfy/model_base.py:2282-2285) | before_denoise.py:1239-1240: literal 1.0, clean; no strength setting | pipeline_minimax_h3.py:228 (MINIMAX_H3_AUDIO_CONDITION_TIMESTEP = 1.0), :5385-5387 | same |
| picture rows' noise level | model.py same lines: 0.999 z + 0.001 noise, label max(t_v, 0.999) | before_denoise.py:949-953 | pipeline_minimax_h3.py:3287-3297 (scale_noise to MINIMAX_H3_KEYFRAME_NOISE_AUG) | same |
| guidance | nodes output only `positive`; BasicGuider in the card's recipe: one forward a step; no reference scale (model_base.py:2275-2281; comfy_extras/nodes_minimax_h3.py:380) | modular_pipeline.py:166-167, denoise.py:55-56: none | pipeline_minimax_h3.py:10: none | same |
| positions, masks | model.py:383-504, 239, 207: [text, keyframes, reference blocks, target audio, target video]; voice at t = cursor.., cursor advances by its length; no attention mask | before_denoise.py:112-134, 635-657; no mask (transformer_minimax_h3.py:193-194, 388) | packing_ref2va.py:251-271, 313-336; no mask | same (ours adds anchored first + last pictures: packing_ref2va.py:319-323, 371-377) |
| voice waveform | nodes_minimax_h3.py:88-95, comfy/sd.py:1132-1143, 1250-1272, audio_vae.py:427-443: 32 kHz, mono to stereo, centre-cropped to a multiple of 800 samples, no pad, no loudness step, posterior mean, (z-mean)/std | before_encoder.py:370-383, 458; encoders.py:749-754; autoencoder_kl_minimax_h3_audio.py:607-609 (pad only to a multiple of 800) | packing_ref2va.py:570-593, references.py:332-344 same; BUT the base class zero-pads the voice to 604 hops before the encode (pipeline_minimax_h3.py:1008, :3267; references.py:213-223); only Flash turns that off (pipeline_minimax_h3_flash.py:286) | DIFFERENT: padding before the encode (ErosMax v1t runs on the base class) |
| prompt | comfy/text_encoders/minimax.py:208-230: `<Audio j>: ` label added, audio never enters Qwen; with reference items the tokenizer ignores `images` | encoders.py:589-605: `<Audio j>: `, `<Picture i>: ` put in front; prompt verbatim | packing_ref2va.py:639-655 | same |
| first + last pictures with a voice | MiniMaxH3ReferenceToVideo + MiniMaxH3AddGuide (keyframes) can be combined | ref2va takes no start frame (tt-project/t1841/ref1841.py:245-246) | anchored references | ours-only shape against B; A has it through guides |
| weights for a voice job | the card (https://huggingface.co/TenStrip/10Eros-Max) publishes for v1.0 BOTH `10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors` ("a fl2va hybrid with 5% of the actual reference timestep by projection", "mainly for multi-image reference or single image first-last frame inputs with an option to reference audio for vocal timbres") AND `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors` (+ `10Eros_Max_raw_v1.0_ref2va.safetensors`) | base H3: separate `transformer_ref` weights for ref2va | the single v1t = the hybrid file in the reference place (pipeline_minimax_h3.py:1177-1180; tt-project/t1936/get1936.sh fetches ..._hybrid.safetensors) | DIFFERENT from the base model's way; the card's own ref2va file is not what we serve |

Card's recommended settings beside ours: v1.0 "LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all
blocks with start at 0.2"; the 8-step turbo "covers 6-12 steps"; "LCM/simple 6-8 steps (best turbo audio)"; "Using an
upscale pass like in the workflows is still optimal"; "No cache or spectrum if doing reference, they cause accuracy
loss"; "Non-turbo full step audio will always be better than audio on turbo versions". No CFG, no reference strength,
no prompt wording for a reference voice. No workflow .json in the repo; the card links
https://huggingface.co/LokkenJP/TenEros_Max_optimized_learned/tree/main/SampleWorkFlowTwoPassOptimized (read in the fix round: 'Fix round', d, at the end).
Ours as served: split = 3 small (lcm) + learned upscale + 2 full; one pass = 8 forwards Euler. So we run fewer
forwards (5) than the card's 6-12 on a voice job.

Differences that become arms or reasons:
 1. voice padded to 604 hops before the encode (ours) vs own length (theirs): arm `np` if a switch exists
    (`_reference_audio_pad_to_max_duration`), cheap.
 2. weights: the card's ref2va file (`..._ref2va_orthfix`) instead of the hybrid for voice jobs: needs a 40 GB fetch
    and a leaf build; /mnt/raid on yyz2-c21u08 has 170 G free with a floor of 150 G, so not on that box as is. Reason
    + follow-up unless room is found.
 3. forwards: card 6-12, served split 5 (3 + 2), one pass 8: task 1947 rows already show one pass 8 loses the voice
    on the streamer scene too (0.008), so not an arm.

Earlier CPU runs of the authors' code with a voice (cost basis): task 1841 (diffusers, Flash ref2va weights, 243 frames
1344x768, 88,300 tokens: 212-250 s a block, 3.0-4.8 h a forward, about 26 h); task 1870 (16 threads: 3.6-4.7 h a
forward); task 1940 (ComfyUI, ErosMax v1t, small pass 896x512 243 frames: 89 s a block, about 4,500 s a forward; full
size about 5.4 h a forward). ErosMax v1t loads only in ComfyUI (pruned time table); ComfyUI has the voice path
(MiniMaxH3ReferenceToVideo ref_audios). models/ on c21u08's rig now holds only the upscaler: text encoder, video VAE
and audio VAE need restaging.

## State 02:10 PST (after the 4th compaction)
Done: sources cell; FIRST note sent (sources + CPU cost: authors' CPU run not run, 8+ h for one 5-forward clip);
obligation o954 progress recorded 02:07 PST; update of 01:57 PST acked.
Findings for the arm job:
- Scene 2 ("the woman pictures with the streamer's person and room") = task 1947's xd-af form: woman pictures
  (first + last), prompt "She says clearly, in a calm voice: " + the streamer's prompt from its spoken line on. Its
  rows in task 1947 (one pass): 0.051 / 0.165 / 0.143.
- The woman set (/home/smarton/fasth3/private/voice-ref/set-woman: first.jpg, last.jpg, prompt.txt) is NOT on
  yyz2-c21u08 ($T/t1946/in/scene is scenes/home): stage it to $T/t1952/in/scene-woman.
- Voice B is 6.755 s (about 169 rows). The tree cuts a reference voice to the clip's length (references.py:188,
  243 / 24 = 10.125 s; both authors' codes cut the same way), so "repeated to twice its length" (13.51 s) is in
  effect 10.125 s = 1.5x the rows (about 253). Say this with the rows. A true 2x needs the cut lifted: proposal.
- c21u08 route: chain on blx04 -> templates/broker-box/send.sh run yyz2-c21u08 1952 <tag> 570 "<what>" -- <cmd>;
  rc 0 done, 7 stopped on time (send again, new tag), 75 nothing opened. Templates: tt-project/t1946/c21/
  {job1946c.sh, chain1946c.sh, start1946c.sh, stage.sh, stage-c21-files.sh} (project root),
  /home/smarton/fasth3/data/t1947/job/{drive1947.py, run1947.sh, measure1947.sh}.
Kit plan (tt-project/t1952/ in this worktree): drive1952.py (six arms, all split as served, seeds 42-44:
 st / st-r2 = streamer scene, refs [first=home.png, last=home.png, voice]; xd / xd-r2 = scene 2, voice first;
 wo / wo-r2 = plain woman scene, voice first; -r2 = torch.cat([wave, wave], -1)), job1952c.sh (Q=$T/t1952; inputs
 read in place from $T/t1946/in; kernel cache $T/t1946/cache/jit-91b739f8f40b), chain1952c.sh, stage1952.sh.

## State 02:25 PST (after the 6th compaction; run 7833)
Updates acted on: 02:17 PST (turn 7835.2: own-length encode arm (a) and the card's ref2va_orthfix file arm (b) on
blx04; one ROWS note per job; if an arm passes say at once what serving or the tree must change; overlap with
sulphur's task 11397 key MINIMAX_H3_PROMPT_KEYFRAMES=0: rebase on it if I land), 02:17 PST order o983 (for task 1949;
nothing changed for it here), 02:23 PST (turn 7837.1: (1) say from code whether our prompt path adds a template or
words, file and line, no device job; (2) each arm's prompt as a user sends it, ROWS notes name its speaker words;
(3) do not wait for sulphur's weights-file answer).

Kit (tt-project/t1952/): drive1952.py (arms, all split as served, seeds 42-44: st = streamer scene as served,
sd-af = woman pictures with the streamer's line, person and room, wo-af = plain woman scene; `2` = voice repeated
(cut to 10.125 s = 1.5x rows); `n` = own-length encode, pipeline._reference_audio_pad_to_max_duration False; an
own-length arm that raises becomes an arm-failed row), job1952c.sh, chain1952c.sh, stage1952.sh (ran rc 0 at
02:16 PST; do NOT rerun while a job runs: update the driver only by scp .new + mv to
/mnt/raid/smarton/fasth3-c21u08/t1952/job/drive1952c.py), get1952.sh (fetch of the card's ref2va file).
Staged on yyz2-c21u08: /mnt/raid/smarton/fasth3-c21u08/t1952 (ledger #10943); inputs' sha256 equal ours; 170 G free.
Detached (rc files in tt-project/state/runs/7833/):
- t1952-c21: chain 1, label r2, arms st+st2+sd-af+sd2-af+wo-af+wo2-af+sn, tags t1952c-run<n>; send logs
  /home/smarton/fasth3/data/t1952/c21/log/<tag>.send; outputs on the box $Q/out/r2/voice (clip-<arm>-s<seed>.mp4,
  audio-*.npy, done-*.json, rows.jsonl). Queued 02:18 PST behind task 1949's job 242 (broker job 243).
- t1952-c21b: waits for chain 1's rc 0, then chain t1952d: sdn-af+won-af.
- t1952-get: fetch of 10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors (40,222,934,056 bytes, sha256
  de05ba91...9c3b, public on HF) to /home/smarton/fasth3/data/t1952/ref2va/v1r.safetensors on blx04 (ledger #10947);
  GET_START 02:19 PST at 29 MiB/s; done line `GET_DONE sha256 equal` in .../ref2va/get.log.

blx04 kit plan for arm (b) (not written yet): run1952b.sh from /home/smarton/fasth3/data/t1947/job/run1947.sh
(Q=/home/smarton/fasth3/data/t1952; T1952_* env; as-served process with /home/sulphur/models/v1/v1t.safetensors and
a ref2va process with v1r.safetensors, arms st+sd-af+wo-af each, under one label; own TT_DIT_CACHE_DIR
/home/smarton/fasth3/data/t1952/dit_cache = symlinks to /home/smarton/fasth3/data/t1942/dit_cache/minimax-h3/* plus
my own leaf comfy_pruned_v1r_40222934056_resident_adaln, built by a device job with the resumable writer
(tt-project/t1946/c21/drive1946b.py, T1588_BUILD=1; job1946c.sh:86-127 shows the call)); blx04-submit.sh, spec and
chain as /home/smarton/fasth3/data/t1947/job/{blx04-submit.sh, job-x-1.spec, chain1947.sh}; FASTH3_BLX04_REASON and
the spec's `blx04 reason:` line = "the ref2va file's weights and device cache live only on blx04". Before any device
job: header check of v1r against v1t (keys, shapes). Send only while the c21u08 broker has a job running or waiting,
or once blx04 has serving's reload fix (about 03:30-03:40 PST); one FastH3 job at a time; at most 600 s.
Measure route: task 1947's measure1947.sh runs on yyz2-c31u02 (closed to me before 04:30 PST); no ECAPA environment
found on yyz2-c21u08 or yyz2-d26u08: measure at a wake after 04:30 PST with a copy of measure1947.sh unless an allowed
route is found sooner.
Obligation o954: progress recorded 02:07 PST; milestone served-tree-rows (task 1946's ROWS note in chat c3897f6, due
03:00 PST) not yet checked.

## Next
- Read rc files and send logs; once GET_DONE: header check, blx04 kit, device-lint, launch by the rule of message
  id 6516. Per finished job: measure, one ROWS note (arm, scene, seeds, sB with wrong-voice control, speaker words in
  the prompt, pass or miss). Note on the card's words for the hybrid and the ref2va file; note on the prompt path.
- Hand off `waiting` on the rc files by about 03:18 PST if jobs still run.

## State 02:45 PST 12-16 (run 7833, 8th compaction: hand-off)
Done since 02:25 PST:
- yyz2-c21u08 broker job 243 (chain t1952-c21, label r2): rc 0 in 462 s, 21 clips = arms st, st2, sd-af, sd2-af, wo-af,
  wo2-af, sn x seeds 42 / 43 / 44. Sound: `yyz2-c21u08:/mnt/raid/smarton/fasth3-c21u08/t1952/out/r2/voice/audio-<arm>-s<seed>.npy`,
  rows.jsonl beside it (23 lines). Its clip rows say frames [243, 1152, 1344]: not yet set beside task 1947's rows
  (the spec says 1344x768): look at it when measuring.
- yyz2-c21u08 broker job 246 (chain t1952-c21d, label r3, step prefix `own`): rc 0 in 138 s, arms sdn-af + won-af
  (own-length encode on the two lost scenes), sound in `.../t1952/out/r3/voice/`.
  Chain t1952-c21b ran nothing (same step prefix `run` as chain 1: every chain needs its own step prefix; a chain's
  rc 0 is no proof its job ran, read its log). Fixed in the fix round: the marker is named by chain and step.
- ref2va file: the single-connection fetch stalled at about 1 MiB/s; `tt-project/t1952/get1952b.sh` (6 ranges at once)
  finished it: `/home/smarton/fasth3/data/t1952/ref2va/v1r.safetensors`, 40,222,934,056 B, sha256 equal to the card's
  (GET_DONE 02:32:58 PST; SHA256SUMS beside it; ledger #10947).
- Header check (`fasth3-cpu python3 -I tt-project/t1952/hdr1952.py <v1t> <v1r>`): 532 keys against the hybrid's 534;
  the hybrid only has `adaln_basis [8, 2688]` and `adaln_mean [2688]` more (our converter drops both,
  convert_comfy_minimax_h3.py:43-45); no shape or dtype differs on the shared keys. Metadata: hybrid
  `H3 LoRA merge (orthogonal=False, global_normalize=True)`; ref2va file `H3 LoRA merge (orthogonal=False,
  global_normalize=False)` and `ref2va_orth_patch: B25-49 mlp.fc1/fc2 orthogonalized vs Sulphur-3 (strength=1.0,
  source=minimax_h3_ref2va - minimax_h3_fl2va_pruned rank-256)`.
- Notes sent: PROMPT PATH + CARD (no template or words added to a voice job's prompt; labels only); the ack of the
  02:37 PST update.
Not done: NO similarity number yet for any arm (no ROWS note for jobs 243 and 246), no blx04 job, no tree change.

Update 02:37 PST (coordinator, card rule) still open: (1) one arm: the lost scenes (sdn-af, won-af... as served form
sd-af, wo-af) at 8 forwards against 4, same noise and prompt, unless tasks 1942 / 1946 / 1947 / 1949 already have it
with voice rows; (2) list from code the speed defaults on in a served voice job (Sol attention, low-res first steps,
block-table or other caches, the voice encoder's time split) against the card's 'No cache or spectrum if doing
reference'; each gets an arm or a written reason; (3) our sampler beside the card's 'LCM/simple' (our jobs:
MINIMAX_H3_SAMPLER=lcm); (4) done above. The update also says the served voice form with first + last pictures is one
pass of 4 forwards (message id 6525): my arms ran the split (3 small + 2 full) by the 01:57 PST update: say so in rows.

Measure routes:
- First read now, on blx04: `/home/smarton/fasth3/data/ecapa/` (READ ONLY; dl-ecapa = hyperparams.yaml + ckpts;
  `venv/bin/python` has speechbrain, torchaudio, soundfile; no whisper) through `tt-project/harness/bin/fasth3-cpu`,
  with a savedir of my own under /home/smarton/fasth3/data/t1952/. Copy the .npy files from yyz2-c21u08 (small).
  drive1952.py:237-244 saves the waveform; read its rate there. Calibrate on arm `st` against task 1947's woman-scene
  rows (0.543 / 0.555 / 0.509) and label it a first read (whole clip, not 1947's spoken span, no word errors).
- Full measure: copy of `/home/smarton/fasth3/data/t1947/job/measure1947.sh` on yyz2-c31u02, open to me from 04:30 PST.

blx04 kit for the ref2va arm (NOT written): model on `/home/smarton/fasth3/data/t1947/job/{run1947.sh, chain1947.sh,
blx04-submit.sh, env1947.yaml}`; tree `/home/smarton/fasth3/data/t1942/tree` (c43101b15110), build
`/home/smarton/fasth3/data/builds/91b739f8f40b`; own cache folder `/home/smarton/fasth3/data/t1952/dit_cache/minimax-h3/`
with symlinks to every `/home/smarton/fasth3/data/t1936/dit_cache/minimax-h3/<name>` but the v1t transformer folder;
leaf build of the ref2va file first (about 41 GB, several 570 s jobs) with a sed copy of the project root's
`tt-project/t1946/c21/drive1946b.py` (T1588_BUILD=1, test_t1946b; call pattern in t1946's job1946c.sh:86-127), then
one run job: process a (v1t, served cache) and process r (ref2va file), arms st, sd-af, wo-af, seeds 42-44.
chainlib books box hours itself when CHAIN_BOX and CHAIN_TASK are set. Guard before each submit: the yyz2-c21u08
broker shows a job under RUNNING or QUEUED (`tt-device-mcp status` there), or the clock is past 03:40 PST.
Spec line `# blx04 reason: the ref2va file's weights and device cache live only on blx04`.

Facts for the measure (read 02:42 PST): the .npy is the bare waveform, its rate is `result.sampling_rate`
(drive1952.py:243; not in the .npy: read it from the pipeline or the clip's mp4); the clip rows of job 243 say frames
[243, 1152, 1344] and env MINIMAX_H3_PROMPT_KEYFRAMES=1, 4 steps, wall 9.9 s (arm st, seed 42); r3 holds 6 .npy files;
/mnt/raid on yyz2-c21u08 had 164 G free. Voice B: `/home/smarton/fasth3/data/t1942/in/voiceB-ref.wav` (blx04). Wrong
voice A: not in that folder; measure1947.sh names no voice path (the voices sit in yyz2-c31u02's fasth3-t1735 folder);
look in `/home/smarton/fasth3/private/voice-ref/` (cardfile, erosmax, erosmax-woman, lightx2v, lightx2v-woman, set,
set-pier, set-woman, t1773). speechbrain in the ecapa venv is 1.1.2 (`speechbrain.inference`).

Exact next step: measure jobs 243 and 246 (first read on blx04), post one ROWS note per job; then the blx04 kit and
the 8-forwards arm; then the lists of update 02:37 PST items (2) and (3).

## State 02:50 PST 12-16 (run 7842): first read of jobs 243 and 246 done, ROWS notes posted

First read = ECAPA cosine on the whole clip (no whisper on blx04), `tt-project/t1952/first1952.py`, rows in
`/home/smarton/fasth3/data/t1952/out/first-r2r3.jsonl` (27 rows; the sound copied to `out/{r2,r3}/voice/`).
Calibrated: wo-af equals task 1947's vs-af whole-clip rows exactly (0.543 / 0.556 / 0.520). Loud-span values are
within 0.03 of whole-clip. All arms ran the split (3 small + 2 full, LCM), not the served one pass of 4.

| job | arm | scene and form | sB 42 / 43 / 44 | sA (wrong voice) | by the line |
|---|---|---|---|---|---|
| 243 | st | streamer, as served split | 0.100 / 0.016 / 0.047 | 0.103 / 0.130 / 0.080 | lost (baseline) |
| 243 | st2 | streamer, voice repeated (1.5x rows) | 0.077 / 0.070 / 0.076 | 0.081 / 0.117 / 0.075 | miss |
| 243 | sn | streamer, own-length encode | 0.102 / 0.026 / 0.066 | 0.106 / 0.104 / 0.056 | miss |
| 243 | sd-af | woman pictures + streamer line, person, room | 0.023 / 0.142 / 0.087 | 0.119 / 0.114 / 0.116 | lost (baseline) |
| 243 | sd2-af | same, voice repeated | 0.047 / 0.081 / 0.152 | 0.117 / 0.139 / 0.160 | miss |
| 246 | sdn-af | same, own-length encode | 0.046 / 0.064 / 0.136 | 0.103 / 0.135 / 0.141 | miss |
| 243 | wo-af | plain woman, as served split | 0.543 / 0.556 / 0.520 (mean 0.540) | 0.086 / -0.011 / 0.099 | guard baseline |
| 243 | wo2-af | plain woman, voice repeated | 0.466 / 0.462 / 0.557 (mean 0.495) | 0.051 / 0.021 / 0.042 | guard kept (-0.045) |
| 246 | won-af | plain woman, own-length encode | 0.536 / 0.529 / 0.495 (mean 0.520) | 0.097 / -0.032 / 0.079 | guard kept (-0.020) |

Sound: clip share 0.0 everywhere; loudness -19.7 to -24.0 dBFS. Seconds a clip (timed seeds 43, 44): 8.6-9.7 in
every arm. Word errors and picture rows not read (whisper only on yyz2-c31u02 from 04:30 PST).

Left: (1) 8 forwards against 4 on the lost scenes unless a record answers it; (2) speed defaults list against the
card's 'No cache or spectrum if doing reference' and 'LCM/simple, 8-12 steps'; (3) the ref2va file's job on blx04
(kit not written; rule of message id 6516); (4) full measure on yyz2-c31u02 from 04:30 PST.

## State 03:00 PST 12-16 (run 7842, after the ROWS notes)

- Step 2a posted 02:58 PST (ROWS note): the speed defaults of a served v1t voice job, from code. Off: Sol attention
  (policy.py:170-172, 322-329; pipeline_minimax_h3.py:4456-4464), step cache (MINIMAX_H3_STEP_CACHE), no forecast
  exists, no LoFi rows on v1t. On and exact: AdaLN tables, dynamic length, prompt / keyframe / reference-row reuse.
  The low-res split only with the request keys. So the card's 'No cache or spectrum if doing reference' is kept by
  a served one-pass voice job; no arm needed. Sampler default Euler (card: 'LCM/simple, 8-12 steps').
- Records (task 1947) answer 8 forwards with Euler: lost (streamer seed 42 0.008; xp-af 0.091 / 0.028 / 0.064;
  xd-af 0.051 / 0.165 / 0.143).
- Step 2b sent: chain t1952-c21e (run 7842), tag t1952e-lcm1, yyz2-c21u08 broker job 253, label r4, arms
  s8l, sd8l-af (9 steps = 8 forwards, one pass, LCM) and s4l, sd4l-af (5 steps = 4 forwards, the served one pass
  with LCM), seeds 42-44. When it ends: copy `out/r4/voice/{audio-*.npy,rows.jsonl,done-*.json}` to
  `/home/smarton/fasth3/data/t1952/out/r4/voice/`, run first1952.py (out `first-r4.jsonl`), ROWS note.
- Serving's answer (note 95ad91e94f7c505d, 02:45 PST): served voice jobs with first + last run on twin
  h3-10eros-max-r2v with v1t.safetensors (the hybrid); H3_VOICE_CARD is False; the card's ref2va file would be staged
  as `models/v1/v1tva.safetensors` (V1_TURBO_VOICE_FILE), read by the hidden twin h3-10eros-max-va-r2v on a test job
  asking 'vacard'. So the ref2va arm is the one serving can turn on with no tree change: report its sha256, the load
  keys, what must be warmed and the seconds beside the hybrid from the same job.
- Milestone served-tree-rows of o954 receipted 03:00 PST (task 1946's ROWS note of 01:06 PST).
- Next: the blx04 kit for the ref2va arm (`tt-project/t1952/run1952b.sh`, own blx04-submit.sh), sent only while the
  yyz2-c21u08 broker is busy or once blx04 has serving's reload fix (message id 6516).

## State 03:08 PST 12-16 (run 7842, 3rd compaction): blx04 kit for the card's ref2va file, being written

- Job 253 (yyz2-c21u08, label r4, arms s8l + sd8l-af + s4l + sd4l-af) was at 9 of 12 clips at 03:05 PST. When chain
  t1952-c21e ends: copy `out/r4/voice/{audio-*.npy,rows.jsonl,done-*.json}` to `/home/smarton/fasth3/data/t1952/out/r4/voice/`,
  run first1952.py (`first-r4.jsonl`), ROWS note. Seconds a clip there: 8 forwards 18.7-19.4, 4 forwards 10.1.
- Finding for the ref2va arm: the tree's ErosMax fast tables are keyed by the file stem (`EROS_MAX_TURBO_STEMS`,
  `policy.SOL_DEFAULT_ON_WEIGHTS`, `policy.PRUNED_SPEED_DEFAULTS_OFF` hold `v1t`; neither c43101b15110 nor the ltx-rt
  tip 408bea6357c3 holds `v1tva`). So the card's file is loaded through a link named `v1t.safetensors`
  (`/home/smarton/fasth3/data/t1952/ref2va/as-v1t/v1t.safetensors -> ../v1r.safetensors`): same defaults as the hybrid,
  cache name `comfy_pruned_v1t_40222934056_resident_adaln` (the size differs from the hybrid's 40222982712). Serving's
  planned name `v1tva.safetensors` would run with the pruned speed defaults on and no ErosMax preset unless the tree's
  tables get that stem: say so in the report.
- Kit (tt-project/t1952/, staged to /home/smarton/fasth3/data/t1952/job/): run1952b.sh (modes build | run; process r =
  the card's file with TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t1952/dit_cache, whose module folders are links to
  task 1942's; process a = the served hybrid from the same job for the seconds), drive1952b.py (sed copy of
  tt-project/t1946/c21/drive1946b.py), blx04-submit.sh (template copy, names only, reason set), env1952.yaml,
  chain1952b.sh (chain_job, CHAIN_BOX=blx04, CHAIN_TASK=1952; gate: sends only while the yyz2-c21u08 broker has a job
  running or queued, or the file /home/smarton/fasth3/data/t1952/blx04-ok exists).
- Steps: build (up to 6 tries of 570 s); b1 = r: s8l, sd8l-af, wo8l-af, s4l, sd4l-af (one pass LCM) + a: s4l;
  b2 = r: st, sd-af, wo-af (the split) + a: st, wo-af. Outputs out/<label>-r/voice and out/<label>-a/voice.

## State 03:10 PST 12-16 (run 7842, 4th compaction): job 253 rows posted, blx04 kit checked, chain being launched

- Job 253 (label r4, yyz2-c21u08, one pass LCM on the hybrid v1t), ECAPA whole clip sB (sA), seeds 42 / 43 / 44. ROWS step 2b posted 03:08 PST.
  - s8l (streamer, 8 forwards): -0.045 / -0.017 / -0.039 (0.053 / 0.066 / 0.130): miss
  - s4l (streamer, 4 forwards): 0.006 / 0.040 / -0.006 (0.038 / 0.093 / 0.062): miss
  - sd8l-af (woman pictures + streamer line, 8 forwards): 0.088 / 0.074 / 0.046 (0.101 / 0.112 / 0.139): miss
  - sd4l-af (same, 4 forwards): 0.012 / 0.027 / 0.055 (0.155 / 0.115 / 0.142): miss
  - no clipping, -18.8 to -21.3 dBFS; seconds a clip 8 forwards 18.7-20.1, 4 forwards 10.1-10.5.
  - rows: /home/smarton/fasth3/data/t1952/out/first-r4.jsonl
- So on the hybrid nothing brings a lost scene to 0.30 (voice repeated, own-length encode, 8 forwards Euler or LCM, 4 forwards LCM).
- blx04 kit for the card's ref2va file: tt-project/t1952/{run1952b.sh, chain1952b.sh, blx04-submit.sh, env1952.yaml, drive1952b.py}, arm wo8l-af added to drive1952.py; staged in /home/smarton/fasth3/data/t1952/job. Collect-only check passed for both drivers (out/check.log, out/check-b.log).
- Chain (detached as t1952-blx): steps build (leaf of the card's file), b1 (card file: s8l, sd8l-af, wo8l-af, s4l, sd4l-af; hybrid: s4l), b2 (card file: st, sd-af, wo-af; hybrid: st, wo-af). The gate sends only while yyz2-c21u08's broker runs a job or /home/smarton/fasth3/data/t1952/blx04-ok exists (message id 6516).
- Next: when a step ends (chain-blx-steps.log, t1952b.done in the data folder), run first1952.py on out/b1-r/voice out/b1-a/voice (then b2) and post a ROWS note at once: sha256 of the card's file (ref2va/SHA256SUMS), how to load it (H3_TRANSFORMER_FILE + H3_TRANSFORMER_LAYOUT=comfy_pruned under the stem v1t, or v1tva added to the tree's stem tables), what must be built and warmed (leaf comfy_pruned_<stem>_40222934056_resident_adaln, build time in out/build/setup.jsonl), clip seconds beside the hybrid's from the same job, pass or miss by the line.
- If the card's file misses too: stop, hand off the numbers with the authors' CPU run (8+ h a clip) as a proposal, not started.

## State 03:20 PST 12-16: chain t1952-blx started, at its gate

- Started 03:10 PST: `ttp detach t1952-blx ... chain1952b.sh t1952b build:build:-:-:6 b1:run:s8l,sd8l-af,wo8l-af,s4l,sd4l-af:s4l:3 b2:run:st,sd-af,wo-af:st,wo-af:3` (run 7842: t1952-blx.log, t1952-blx.rc). Steps log: /home/smarton/fasth3/data/t1952/chain-blx-steps.log.
- The gate is closed: the route to yyz2-c21u08 is down (loopback forward refused, 03:09 and 03:15 PST), so its broker cannot be read. It opens when the route is back and that broker runs a job, or with `touch /home/smarton/fasth3/data/t1952/blx04-ok` (the coordinator's word that blx04 has serving's reload fix). After 3 h closed the step ends with 75.
- One command for a step's rows: `bash /home/smarton/fasth3/data/t1952/job/rows1952b.sh b1-r b1-a` (first read + table with seconds a clip; tried on r4).

## State 03:16 PST 12-16 (run 7842: hand-off, waiting on the blx04 chain)

- Times in the two sections above run about 5 min ahead: the chain was first started 03:10 PST; the route to yyz2-c21u08 was refused at 03:09 and 03:11 PST.
- The chain was restarted 03:13 PST as **t1952-blx2** (same steps, with `--results 'out/b*/voice/done-*.json'` so each clip counts for order o954; the first one had sent nothing). Files: run 7842's t1952-blx2.log / .rc; steps log /home/smarton/fasth3/data/t1952/chain-blx-steps.log; chain state /home/smarton/fasth3/data/t1952/t1952b.state.
- Gate still closed at 03:14 PST (route to yyz2-c21u08 down). Opens with `touch /home/smarton/fasth3/data/t1952/blx04-ok` on the coordinator's word, or by itself when that broker answers and runs a job.
- The card's file: sha256 de05ba910c5c360f0d5a0f51c6130dcde3c48ba76a64ccf04e2f61446a8b9c3b, 40,222,934,056 bytes.
- Exact next step at the wake: `tail /home/smarton/fasth3/data/t1952/chain-blx-steps.log`; if a b1 job ended: `bash /home/smarton/fasth3/data/t1952/job/rows1952b.sh b1-r b1-a`, build seconds from `out/build/setup.jsonl`, then the ROWS note (list in the 03:10 section). If the chain ended at its gate (75): start it again once the coordinator gives the word. Then b2 the same way. Full measure (whisper word errors) on yyz2-c31u02 from 04:30 PST.
- Next obligation o954 progress is due by 05:08 PST (last 03:08 PST).

## State 03:42 PST 12-16 (run 7850): job 011 rows (the card's ref2va file, one pass LCM), header read

- blx04 jobs: 009 build (leaf built in 80.4 s, 41.46 GB, first create 227.2 s), 011 b1 (exit 0), 013 b2 (the split) running at 03:41 PST.
- Job 011, ECAPA whole clip sB (sA), seeds 42 / 43 / 44, line 0.30 on 3 of 3 with sA under 0.20. ROWS step 3a posted 03:38 PST.
  - card file s8l (streamer, 8 forwards): 0.097 / 0.068 / 0.044 (0.075 / 0.080 / 0.058): miss
  - card file s4l (streamer, 4 forwards): 0.093 / 0.016 / 0.045 (0.036 / 0.042 / 0.061): miss
  - card file sd8l-af (woman pictures + calm-voice sentence + streamer's line, person, room; 8 forwards): 0.351 / 0.176 / 0.436 (0.149 / 0.138 / 0.117): miss, 2 of 3 (hybrid job 253: 0.088 / 0.074 / 0.046)
  - card file sd4l-af (same, 4 forwards): 0.173 / 0.082 / 0.362 (0.108 / 0.067 / 0.126): miss, 1 of 3 (hybrid 0.012 / 0.027 / 0.055)
  - card file wo8l-af (plain woman, 8 forwards): 0.707 / 0.720 / 0.777 (0.032 / -0.023 / 0.099); the hybrid reads 0.45-0.56 on this scene in every form on record
  - hybrid s4l from the same job: 0.006 / 0.040 / -0.006, equal to yyz2-c21u08 job 253
  - no clipping; card file -20.4 to -25.5 dBFS, hybrid -19.1 to -21.3; seconds a clip 4 forwards 10.0-10.4 (hybrid 10.1-10.6), 8 forwards 18.2-18.9
  - rows: /home/smarton/fasth3/data/t1952/out/first-b1-r.jsonl, first-b1-a.jsonl
- Header read (tt-project/t1952/hdr1952.py, meta1952.py; headers only): the hybrid v1t has 534 tensors, the card's file 532; the
  2 extra are `adaln_mean` and `adaln_basis`; every shared key has the same shape and dtype (BF16).
  Metadata: served v1t = merge (alpha 0.43, spectral stages) of `10Eros_Max_8stepTurbo2d_v1.0_hybrid_test3` and
  `OLD_10Eros_Max_h3_8stepTURBO_beta7`; the card's file = `minimax_h3_ref2va_pruned_bf16` (the authors' reference-trained
  base) merged linearly (alpha 1.0) with `10Eros_Max_8stepTurbo_v1.0_hybrid`, plus `ref2va_orth_patch` (blocks 25-49
  mlp.fc1/fc2, source minimax_h3_ref2va - minimax_h3_fl2va_pruned rank-256). So 'full reference weights' is no longer an
  assumption: the served hybrid holds no reference-trained base, the card's file does.
- Coordinator update 03:40 PST: say whether the card's file lifts a plain-prompt control; no job added (wo8l-af and b2's wo-af cover it).
- Next: `bash /home/smarton/fasth3/data/t1952/job/rows1952b.sh b2-r b2-a` when job 013 ends, ROWS step 3b, note to sulphur
  (rows, sha256, load route, stem caveat; no change asked), hand-off as a proposal (the line is missed on the streamer scene).

## State 03:50 PST 12-16 (run 7850): job 013 rows, picture rows, hand-off

- Chain t1952-blx2 ended rc 0 (run 7842's `t1952-blx2.rc`): blx04 jobs 009 (build, 272 s), 011 (513 s), 013 (392 s), all
  exit 0; box-hours lines written by the chain. Nothing of this task runs on blx04 or yyz2-c21u08 now.
- Job 013 (the split as served, card's ref2va file against the hybrid in the same job; ECAPA whole clip sB [sA], seeds
  42 / 43 / 44), rows `out/first-b2-r.jsonl`, `out/first-b2-a.jsonl`:
  - streamer: card 0.134 / 0.071 / 0.064 [0.051 / 0.037 / 0.091] miss; hybrid 0.100 / 0.016 / 0.047 [0.103 / 0.130 / 0.080] miss
  - woman pictures + streamer line, person and room (sd-af): card 0.087 / 0.245 / 0.226 [0.075 / 0.090 / 0.096] miss
    (hybrid job 243: 0.023 / 0.142 / 0.087)
  - plain woman (wo-af): card 0.691 / 0.696 / 0.670 [0.041 / 0.009 / 0.018] mean 0.686; hybrid 0.543 / 0.556 / 0.520
    [0.086 / -0.011 / 0.099] mean 0.540 (equal to job 243)
  - no clipping; card -24.0 to -25.3 dBFS, hybrid -20.8 to -24.0; seconds a clip card 8.8-10.3, hybrid 8.9-10.1;
    load 46.7 s card, 34.5 s hybrid (not a cost of the card's file: job 011 read 33.5 s card, 46.4 s hybrid; 'Fix round', a).
- Picture rows (`tt-project/t1952/pic1952.sh`, h3_clip_measures.py first_frames / still_flicker / cadence through
  fasth3-cpu; rows `out/pic-rows.jsonl`). Luma lines are read on raw clips; the serving host corrects them for users.
  Card's file against the hybrid twin from the same noise:
  - streamer, split: sharpness at frame 24 as a share of the start picture 0.63 / 0.65 / 0.69 against 0.88 / 0.88 / 0.94;
    at frame 8 equal (1.04-1.07 against 1.02-1.05); still flicker 0.56 / 0.57 / 0.75 against 0.97 / 0.97 / 0.99;
    luma change at frame 24 -1.7 / -2.1 / -2.0 against 0.6 / 0.7 / 0.4, at frame 120 -2.6 / -2.7 / -0.9 against -1.4 / -1.0 / 1.7
  - streamer, one pass 4 forwards (job 011): sharpness at frame 24 0.59 / 0.55 / 0.64 against 0.77 / 0.72 / 0.71; still
    flicker 0.45 / 0.63 / 0.87 against 1.00 / 0.97 / 1.00
  - plain woman, split: sharpness at frame 24 1.57 / 1.62 / 1.59 against 1.53 / 1.57 / 1.55; still flicker 0.18 / 0.18 / 0.20
    against 0.20 / 0.25 / 0.24; luma within 0.5 grey levels on both.
  Read (corrected 04:21 PST, order of message id 6556; 'softer' is withdrawn, the rows above stay as measured): on the
  streamer scene the card's file has the lower whole-frame sharpness at frame 24 because its arms already move there
  (motion blur on the sleeves and hands), where the hybrid still holds the start pose; face, hair, eyes and teeth are
  equally sharp on both at frames 24 and 120, frame 230 is equal. Seen on 3 of 3 seeds, split and one pass 4 forwards
  (section "Motion or blur" below). The owner's agent's read of seed 42, split: 'The face, hair, eyes and teeth are
  about equally sharp on both at frame 24 and 120. What the card's file has at frame 24 is a hand already raised and
  moving across the frame with motion blur, where the hybrid still holds the start pose.' The lower still-pixel flicker
  and the 2 grey levels at frame 24 were not split from the pose change. The plain scene is equal.
- Verdict against the line written first: no arm passes. The streamer scene is lost (0.13 or less) on both files at
  one pass 4 and 8 forwards and in the split. The card's file lifts the plain control (+0.15 in the split) and the
  described-speaker scene (split mean 0.08 to 0.19; one pass 8 forwards 0.07 to 0.32, 2 of 3 seeds over 0.30).
- Sent: ROWS step 3b (about 03:47 PST); note to sulphur 38011330d069574f (rows, sha256, load route, stem caveat; no change
  asked; text in `tt-project/t1952/note-sulphur-b.txt`).
- Not read: word errors (whisper only on yyz2-c31u02, open from 04:30 PST; the name-to-line map of extra1946.py and
  measure1735.py there must be checked for the arm names st, sd-af, wo-af, s8l, s4l, sd8l-af, sd4l-af, wo8l-af).
- Not started: the authors' code CPU run of the streamer scene (8+ h a clip): a proposal for the owner. The owner's agent
  (message id 6580) skips option D unless A and C both fail.
- Kept: /home/smarton/fasth3/data/t1952 (ledger entry 10947; the card's file 40.2 GB and its cache leaf 41.5 GB) until
  the owner decides on the card's file. (Out of date: this task's kit on yyz2-c21u08 was removed by review run 7876;
  'Fix round', g.)
- Nothing landed; no model code changed. Branch holds notes and drivers only (`no_push`).

## State 04:01 PST 12-16 (run 7850): word errors detached, ROWS step 3c posted

Coordinator update 03:53 PST: no arm passes the line (the coordinator's reading too); no recommendation to sulphur;
rows for the proposal to the owner from clips on record, then hand off.
- ROWS step 3c posted 04:00 PST (`tt-project/t1952/rows-3c.txt`): the split rows card's file against hybrid, seconds,
  loudness, the luma-fit / sharpness / flicker table (`pictab1952.py` -> `/home/smarton/fasth3/data/t1952/out/pic-table.txt`)
  and the options table with costs.
- Word errors: detached job `t1952-wer` (pid 170673, started 03:59 PST), sleeps to 04:30 PST (yyz2-c31u02 is closed
  before), then `measure1952.sh 1797424200 b2-r b2-a r2:sd-af b1-r r4` (45 clips, task 1947's route: extra1946.py and
  measure1735.py on the host's CPUs at nice 19 under `ttp lock --cpu`). Log and rc:
  `/home/smarton/fasth3/tt-metal/tt-project/state/runs/7850/t1952-wer.{log,rc}`. Rows come back to
  `/home/smarton/fasth3/data/t1952/out/<dir>/measures-e1952-*.jsonl`; the table `out/wer-rows.txt` (wer1952.py: each
  arm against its own line, wo* = the woman's line, the rest = the streamer's line).
- Ledger: entry 10983 on yyz2-c31u02 (the e1952 folders; the script removes them itself); entry 10947 the data folder.

Exact next step (wake): `ttp detach --check .../runs/7850/t1952-wer.rc`; read `out/wer-rows.txt`; post one line
"ROWS step 3d" with the word errors card's file against hybrid (split first, then one pass 8 against 4); check
`ssh yyz2-c31u02 'ls /mnt/raid/smarton/fasth3-t1735/clips | grep e1952'` is empty and close ledger entry 10983; hand off
`done` (outcome shelved, `no_push`): no arm passes, nothing landed, the proposal rows and options. If the job failed:
quote its last 20 log lines, rerun the same command (it skips finished specs), or hand off the rows without word errors
with a follow-up.

## Motion or blur (run 7862, 04:22 PST 12-16; order of message id 6556)

- Order (the owner's agent): withdraw 'softer' for the card's file on the streamer scene, check seeds 43 and 44 and the
  one-pass 4-forward pair as it checked seed 42 of the split, one sheet, a face-window sharpness number per seed and
  frame, the result in the options table. Clips on record only, no device job.
- Script: `tt-project/t1952/face1952.py` (Haar face box per frame, square of 1.5 x the box, `lap` of
  h3_clip_measures.py on the raw export; moved share = |luma change| > 16 against frame 0). Run with fasth3-cpu.
- Sheet: `/home/smarton/fasth3/private/voice-ref2va-motion-or-blur/` (index.html, read.txt, table.txt, rows.jsonl,
  face-*.png, frames-*.png; hybrid left, card's file right, seeds 42-44, split and one pass 4 forwards).
- Result: MOTION, not a softer picture, 3 of 3 seeds in both forms. At frame 24 the card's file already has its arms up
  or moving with motion blur (42 forearms raised; 43 hands beside the shoulders in the split, fists at the chest in one
  pass; 44 forearms at the chest), the hybrid has them down as in the start picture. Face, hair, eyes, teeth equally
  sharp at frames 24 and 120; frame 230 equal. Agrees with the owner's agent's seed 42 read.
- Face window, share of the clip's own frame 0, hybrid / card, seeds 42 / 43 / 44:
  split frame 24 0.92/1.01, 0.98/1.02, 0.93/0.94; frame 120 0.93/0.96, 0.81/0.98, 0.86/0.83; frame 230 1.19/1.17,
  1.20/1.19, 1.26/1.23. One pass frame 24 0.93/1.01, 0.90/0.98, 0.97/1.01; frame 120 0.85/0.93, 0.87/0.90, 0.83/0.86;
  frame 230 1.16/1.26, 1.15/1.19, 1.24/1.20.
  Whole frame at 24: split 0.94/0.64, 0.92/0.64, 0.98/0.68; one pass 0.90/0.67, 0.86/0.63, 0.82/0.73. At frame 120
  (both move their arms) the card's file is the higher one on every seed. Moved by frame 24: split 0.084/0.134,
  0.088/0.149, 0.093/0.121; one pass 0.063/0.150, 0.094/0.133, 0.096/0.112.
- Not covered: one scene, one voice; the lower still-pixel flicker and the 2 grey levels at frame 24 were not split
  from the pose change.
- Sent: `ttp note` "ROWS motion or blur" (posted 04:21 PST; its text says 04:27 PST, a slip of mine); correction to sulphur 7ddd74e3241c26a2 (04:22 PST, text in
  `tt-project/t1952/note-sulphur-c.txt`: drop 'softer', no change asked). 'Softer' withdrawn in the 03:50 PST read
  above and in `tt-project/t1952/rows-3c.txt` (read line and option 1).
- Still open in this run: word errors (job `t1952-wer` of run 7850, starts 04:30 PST), ROWS step 3d, ledger entry
  10983, the hand-off (done, shelved, no_push) with the proposal and the options table.

## State 04:24 PST 12-16 (run 7862): waiting on the word errors only

- Done in this run: the motion-or-blur order (section above), the note, the correction to sulphur, obligation progress.
- Draft of the final chat message: `tt-project/t1952/handoff-draft.md` (all rows and the options table with the
  corrected option A; only `<TIME>` and `<WORD ERRORS>` are open).
- Exact next step (wake): `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7850/t1952-wer.rc`;
  read `/home/smarton/fasth3/data/t1952/out/wer-rows.txt`; post "ROWS step 3d" (split first, then one pass 8 against
  4); `ssh yyz2-c31u02 'ls /mnt/raid/smarton/fasth3-t1735/clips | grep e1952'` must be empty, then
  `ttp machines change close 10983`; fill the draft, write result.json: done, outcome shelved, `no_push`, `message`
  from the draft; `ttp obligation receipt o954`. If the rc is not 0: quote the last 20 log lines and the first error
  line, rerun the same `measure1952.sh` command detached (it skips finished specs).

## State 04:58 PST 12-16 (run 7869): word errors read, hand-off

- Word errors: `tt-project/t1952/rows-3d.txt` (from `/home/smarton/fasth3/data/t1952/out/wer-rows.txt`). The line is
  said in full on every clip of both files. New cost of the card's file: on the plain scene extra words come before the
  line and echo the reference sample's text (split 2 of 3 seeds against 1 of 3 on the hybrid; mean 0.545 against 0.212).
  No verdict changes: no arm passes.
- Seed-spread row (coordinator's update of 04:30 PST) added to the options table in `tt-project/t1952/handoff-draft.md`
  and `rows-3d.txt`: plain prompt, one pass, 4 forwards, hybrid: 4 of 6 seeds pass with the voice shifted (task 1949),
  the two weak seeds miss with the voice as recorded too (task 1956). A prompt-side fix alone does not bring every job
  over 0.30. The short job that would settle seed 43's contradiction is named in the hand-off, not run.
  (Corrected in the fix round, f: a long-prompt row; the sentence on the prompt-side fix and the job are withdrawn.)
- Sent: `ttp note` "ROWS step 3d" (04:55 PST). Ledger entry 10983 closed (yyz2-c31u02: no `*e1952*` name left under
  /mnt/raid/smarton/fasth3-t1735, no process of this task). Entry 10947 (blx04 data folder, 82 GB) stays for the owner.
- No device job, no model code change, nothing landed in this run. Hand-off: done, outcome shelved, `no_push`.
- Exact next step: none in this task. The owner decides on options A-D and on the short job; the data folder
  /home/smarton/fasth3/data/t1952 is removed (and entry 10947 closed) once the owner says the card's file is not served.

## Fix round after review run 7876 (run 7888, 05:33 PST 12-16)

No device job, no model code change, nothing landed (`no_push`). Head before: 8cb8bdedf4a5.

- Blocking finding fixed (commit f25d219d2b2c): `tt-project/t1952/chain1952c.sh` named its step-done marker
  `step-<prefix>.done` in a folder all chains of the task share; it is now `step-<chain>-<prefix>.done` (lines 19, 34),
  the same key as the job tag `<chain>-<prefix><n>`. Proof with no device, `bash tt-project/t1952/chain1952c-proof.sh`
  (a stub sender and a stub ttp, a temp folder as D; it refuses a copy that still names a real folder, box or sender):
      head:  PASS 1 chain ca, step prefix run: sends so far: ca-run1
             PASS 2 chain cb, the same step prefix: sends so far: ca-run1 cb-run1
             PASS 3 chain ca again: skipped: sends so far: ca-run1 cb-run1
             PASS 4 chain cb, a new step prefix: sends so far: ca-run1 cb-run1 cb-own1
             markers: step-ca-run.done step-cb-own.done step-cb-run.done      rc 0
      base (`git show 8cb8bdedf4a5:tt-project/t1952/chain1952c.sh` as the argument): PASS 1;
             FAIL 2 chain cb, the same step prefix: sends so far 'ca-run1 ', output 'STEP run done earlier; CHAIN done',
             rc 0 (the fault of chain t1952-c21b); FAIL 3 and 4 follow from it; markers: step-own.done step-run.done; rc 1
      guard: a copy with `S=/home/smarton/x/send.sh` left in it: REFUSED, rc 2
  `ttp killscan` on both scripts: no kills by name or pattern found. The three old markers in
  /home/smarton/fasth3/data/t1952/c21 (step-run.done, step-own.done, step-lcm.done) keep their old names: no chain of
  this task runs again (its kit on yyz2-c21u08 is removed, and no ErosMax staging goes there again).
- a. Load seconds (`ttp note` 'CORRECTION load:' sent): 'load 46.7 s against 34.5 s' is not a cost of the card's file. Both
  blx04 jobs loaded the card's file first and the hybrid second, each in a process of its own: job 011 33.5 s card,
  46.4 s hybrid; job 013 46.7 s card, 34.5 s hybrid (`load_s` in out/{b1-r,b1-a,b2-r,b2-a}/voice/rows.jsonl). Means 40.1
  and 40.5 s: the files load in the same time; the 13 s swing is between loads on a shared host. Why a load swings
  was not looked for (no speed work here).
- b. Table 2 of the hand-off: the card's rows and the hybrid's streamer and plain rows are blx04 job 013; the hybrid's
  described-speaker row (0.023 / 0.142 / 0.087) is yyz2-c21u08 job 243, so that pair is across two boxes.
- c. Section 1 of the hand-off now names the zero-pad difference (table above, row 'voice waveform') and its test: the
  own-length arms of jobs 243 and 246: sn (streamer) 0.11 or less and sdn-af (described speaker) 0.14 or less, so the two
  lost scenes stay lost; won-af, the plain control scene, keeps the voice (0.536 / 0.529 / 0.495).
- d. The card's linked workflows, read (public, no token; the .json files only parsed, with
  `python3 -I tt-project/t1952/wf1952.py <file> [<regex>]`; copies in /home/smarton/fasth3/data/t1952/tmp/wf-dl). Folder
  https://huggingface.co/LokkenJP/TenEros_Max_optimized_learned/tree/main/SampleWorkFlowTwoPassOptimized :
  `Newer Ref2va ErosMax/H3_Turbo_2Pass_ErosMax_v1_Ref_simple_v1g.json` (sha256 5531c6be824c...),
  `Newer Ref2va ErosMax/H3_Turbo_2Pass_ErosMax_v1_Ref_advanced_v1g.json` (8980b2d3c7de...),
  `Previous Hybrid ErosMax/H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json` (d55df626adda...). Not read: the `long` and
  `micro` ref2va workflows, the hybrid `advanced_refmods_v5b`, the two old folders, the prompt-enhancer workflow.

  | point | the linked workflows | ours | verdict |
  |---|---|---|---|
  | voice input | standalone audio goes to MiniMaxH3ReferenceToVideo `ref_audios.ref_audio_N` (three LoadAudio nodes, bypassed by default); prompt tags `<Audio N>`; a reference video's soundtrack takes the first audio numbers | packing_ref2va.py (table above) | same |
  | reference noise level, guidance, strength | none on any node: BasicGuider in both passes (no CFG, no reference scale); MiniMaxH3ReferenceToVideo has no noise or strength input | none | same |
  | a strength control outside the authors' code | optional third-party pack ComfyUI-MiniMaxH3Mod ('RefMods': saved reference bundles appended to the conditioning; a strength and a copy count per slot; Visual / Audio / All); every slot '(none)' by default | none; the nearest arms here are the voice sample repeated (st2, sd2-af, wo2-af, job 243) | not an authors' setting; not run |
  | sampler and steps | pass 1: BasicScheduler `simple`, 8 steps, denoise 1; learned 2D latent upscale; pass 2: `linear_quadratic`, 3 steps, denoise 0.3; KSamplerSelect `lcm` | served split: 3 small (lcm) + learned upscale + 2 full; one pass: 4 forwards (served voice form) or 8 | ours runs fewer forwards; the 8-forward one-pass arms (job 011) keep the lost scenes lost; the workflow's own 8 + 3 with a voice was not rendered here |
  | sigma shift | MiniMaxH3SigmaShift video 12, audio 3 | pipeline_minimax_h3.py:236-237 (12.0, 3.0) | same |
  | which pass gives the sound | 'Use first pass audio?' true by default | the refine pass's for a job with a reference soundtrack after a low-res stage (`MINIMAX_H3_REFINE_SOUND` on by default, policy.py:616-621; pipeline_minimax_h3.py:3580, 4636-4643); drive1952.py has an arm `vsr-af` with it off, not run in this task | differs in the split only; one pass takes all its sound from one pass and loses the lost scenes too |
  | sparse attention | ref2va workflows: `sla` 13 %, start 0.2; hybrid workflow: `vsa` 10 %, start 0, dense blocks 0,1 | the tree's defaults for v1t | not compared in this task |
  | weights | `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_activation_learned_HQ.safetensors` (ref2va workflows), `..._hybrid_activation_learned_HQ` (hybrid workflow): LokkenJP's repacks | the card's `..._ref2va_orthfix` (arm) and the hybrid v1t (served) | the repacks were not fetched or compared |

  The advanced workflow's own notes: 'Audio references work; reliable voice cloning is not established.', 'Voice cloning
  is not established.', 'LCM tends to give the best audio at the expense of motion and image fidelity.', 'extra
  first-pass steps can add detail and improve audio, but gains diminish above 10–12 and more can backfire.'
  FIRST (workflows): no voice strength, noise or guidance setting differs from ours. What differs: the forwards (8 + 3
  against our 3 + 2 or one pass of 4), which pass gives the sound in the split, and the workflow authors' own statement
  that voice cloning is not established.
- e. Option D (the authors' code on CPU for the streamer scene, 8+ h a clip, not started): the owner's agent (message
  id 6580) skips option D unless A and C both fail. Written into the options table of the hand-off and above.
- f. The 'plain prompt, seed spread' row is a long-prompt row (the coordinator's correction of 05:09 PST: the driver of
  tasks 1949 and 1956 sends the 500-word prompt). The sentence 'a prompt-side fix alone would not bring every job over
  the 0.30 line' is withdrawn: task 1959 found that the prompt text moves seed 43 (same noise, 8 forwards: 0.46 short,
  0.16 long). The seed-spread job proposed in the first version is withdrawn from this task (update of 05:12 PST): none
  was built or sent, no s4x-f4 / f8 cells exist; the prompt question runs as task 1964. Corrected in
  `tt-project/t1952/handoff-draft.md` and `tt-project/t1952/rows-3d.txt`.
- g. yyz2-c21u08: this task's kit there (/mnt/raid/smarton/fasth3-c21u08/t1952) was removed by review run 7876 and
  ledger entry 10943 is closed. A copy of everything but the weights link (163 files, sha256 equal, the 39 clips of
  broker jobs 243 / 246 / 253) is on blx04 at /home/smarton/fasth3/data/t1952/c21-kit (blx04 ledger entry 11010, 7 days).
  The hand-off draft's stamp: the first version was posted at 04:52 PST with '04:55 PST' in its text (written ahead of the
  post); the corrected draft names both and carries the time of its correction (05:33 PST).
- Ponytail lane on this fix round (opus, fresh context, head 46ba3b19caac): two blocks, both in the notes, both fixed:
  the draft called won-af a lost scene (it is the plain control and keeps 0.52), and the draft's stamp for the first
  version said 'about 04:58 PST' (the post was at 04:52 PST). It reran the proof on head (rc 0) and on base (rc 1), read
  the load_s rows (33.5 / 46.4 / 46.7 / 34.5) and the cited tree lines: all as written.
- Kept on blx04, not to be removed by this task: /home/smarton/fasth3/data/t1952/ref2va (the card's file and its cache;
  task 1964 reads them, read only; a later clean-up removes them; ledger entry 10947).
- Exact next step: none in this task. Task 1964's rows decide A against C; the owner decides on options A to C.
