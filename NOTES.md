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
https://huggingface.co/LokkenJP/TenEros_Max_optimized_learned/tree/main/SampleWorkFlowTwoPassOptimized (not read).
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

## Next
- Write the kit, stage (ledger entry), check mode, broker status, launch detached chain t1952-c21; then measure
  (ECAPA sB / sA, word errors, sound, picture rows vs twin), ROWS note, judge by the pass line.
