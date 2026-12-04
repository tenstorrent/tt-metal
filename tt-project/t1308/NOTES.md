# t1308: do the residency changes keep modules on the device at a video-reference encode and at the denoise's start?

Code and git read, 2026-12-04 PST. No device job, no code change, nothing pushed. Sulphur owns the fix.
Trees read: 3159993419c8, 68ead95632ea, d929be7e91de, 915bba64fe7a, f08d45a1ebf1 (the ltx-rt tip).
Files: `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py` (P), `models/tt_dit/pipelines/residency.py` (R),
`models/tt_dit/models/vae/minimax_h3/vae_minimax_h3.py` (V), `conv_minimax_h3.py`, `encoder_minimax_h3.py`,
sulphur's `ltx_server/hotswap.py` (archive `/home/smarton/fasth3/data/t1290/ltx-server-9c22d25fa`, read only).
Line numbers are the tip's unless a tree is named.

## RV-V verdict

A, but not a residency commit. The residency changes (main's manager c947577e109c through merge 47da4f5379dd, and our
d929be7e91de, 915bba64fe7a, f08d45a1ebf1) change nothing in which modules stay loaded: on the Blackhole 4x8 mesh
nothing is released between job start and the first forward in any of the five trees. What changed is the size of
the VAE encoders: our commit 07d96d4d2f21 (2026-12-02 04:09 PST, in 68ead95632ea and later, not in 3159993419c8)
builds both VAE encoders in float32 instead of bfloat16 (P 1235-1237, in `MiniMaxH3Pipeline.__init__`). That doubles
the reference encode's activations and the encoder weights that stay loaded at the denoise's start. Sulphur's failing
buffer is exactly one float32 activation of that encoder (below).

## The size match

- Encoder config (V 69-72, 53, 83): channels (128, 256, 256, 512, 512, 1024), tile 256x256, clip of 17 frames.
- The first level's conv input, padded (conv_minimax_h3.py 155: 2 causal frames in front; 164-172: 1 pixel each
  side): 128 channels x 19 x 258 x 258.
- float32: 128 x 19 x 258 x 258 x 4 = 647,534,592 B = sulphur's failing buffer (80,942,080 B a bank x 8).
- bfloat16 (3159993419c8): 323,767,296 B = 40.5 MB a bank.
- Level 1 (256 channels) runs at 128x128, so no 256-channel activation at 258x258 exists: sulphur's "256 channels"
  reading is 128 channels at 4 bytes.
- The dtype reaches both encoders (`_make_encoder`, V 399-414, `dtype=self.dtype`) and the encoder runs weights and
  activations in it (encoder_minimax_h3.py 548-553; conv_minimax_h3.py 208-209).
- Serving never sets `H3_VAE_ENCODER_BF16` (no hit in sulphur's repo history or the archive).

Sulphur's data that agrees (broker log `/var/log/tt-device-broker/2026-12-04_193231_661.log`, read capped):
- Worker 661 was built with `H3_TASK=ref2va` (a fresh reference worker, not a switched one), so the entry refill of
  915bba64fe7a was not in play there.
- First failure, 11:38:25 PST: 647,534,592 B asked; a bank had 261 MB free, largest block 79.6 MB, against 80.9 MB
  needed. After the failed encode let go of its activations a bank had 626 MB free, largest block 581 MB. So the
  encode held about 365 MB a bank of live float32 activations and missed by 1.3 MB. In bfloat16 all of it halves.
- The audio encoder is 78 MB a bank (626 -> 704 when serving dropped it).
- Second failure, 11:38:52 PST, at the denoise set-up for packed bucket 124928: 880,803,840 B asked (110.1 MB a
  bank); a bank had 76 MB free, largest block 34.7 MB. Before that retry a bank had 702 MB free with the video
  encoder, audio encoder and every other module loaded.
- Cache folders under `/home/sulphur/tt_dit_cache/minimax-h3/minimax-h3/`: the float32 17-frame video encoder
  (`vae_encoder_t17_h256_w256_taps3_pxnorm_cin...`, no `_bfloat16`) was first written 2026-12-04 11:29 and
  11:38 PST, at the failures; the bfloat16 one (`..._pxnorm_bfloat16_cin40278e44`) dates from 2026-12-01 14:08 PST.
  So no video reference had run with float32 encoders on blx04 before the failures.

Encoder weights (computed from channel counts, not measured): the 17-frame video encoder is about 180 M parameters,
0.72 GB a device in float32 (90 MB a bank) against 0.36 GB in bfloat16; the picture encoder about 60 M parameters,
0.24 GB against 0.12 GB (sulphur's log: 202 MiB a chip in its 13 largest tensors). float32 adds about 60 MB a bank
of weights that stay loaded.

## RV-T tree table (Blackhole 4x8: coresident, VAE mode "keep", in every tree)

Preset: `_PRESETS_BH[(4, 8)]` has no "residency" key, so `MiniMaxH3Residency()` applies: coresident tasks t2va and
ref2va, `vae_residency_mode="keep"` (P 520-522, 972-973, 1005-1007; 3159993419c8: 961-962, 990). Serving passes
neither `coresident` nor `vae_residency_mode`.

Case (i), worker built for the reference task. Same in all five trees unless said.

| step | on the device | released |
|---|---|---|
| build | transformer, text encoder, audio decoder, VAE decoder (P 1261-1267); latent upscaler if `MINIMAX_H3_LOWRES_UPSCALER` is set (P 1252-1254; never in the table) | nothing |
| job: prompt encode | text encoder (loaded), vision tower (first use; no evicts) | nothing |
| job: reference encode | audio encoder (P 2920, no evicts), video VAE encoder at `vae.encode` (V 783-785, no evicts), picture encoder at `encode_clip` (V 734) | nothing |
| denoise start | transformer, already loaded, `evicts=[]` (P 3094-3097, 2292-2294) | nothing |

Rows that differ between trees:
- Vision tower: at 3159993419c8 built lazily at first use; from 68ead95632ea built at the pipeline build without
  weights and loaded at first use (P 1255, 2317-2332). Same module on the device at the encode either way.
- 3159993419c8 had no manager. Its exclusions were registered only for a pipeline that is not coresident
  (1237-1246), `_register_audio_module_residency` returned at once for a coresident one (2308-2318), and the
  denoise-start loop that freed VAE modules ran only for a mode other than "keep" (2950-2960). So nothing released
  the video VAE encoder or the audio encoder before the denoise there either.
- 68ead95632ea and later: both VAE encoders are float32 (07d96d4d2f21), twice the bytes.

Case (ii), worker built for start pictures (t2va) and switched in place. Serving's `h3_task_swap` (hotswap.py
684-700) refuses a pipeline that is not coresident; `_h3_task_device` (593-641) sets `vae.task`, builds
`vae.video_encoder` with `vae._make_encoder(num_frames=clip_length, temporal_taps=3)` and sets `vae.modules`. It
registers nothing and does not build the audio encoder.

| tree | video VAE encoder and audio encoder after the switch |
|---|---|
| 3159993419c8 | loaded by `cache.load_model`; audio encoder built lazily (2256-2305); nothing released |
| 68ead95632ea, d929be7e91de | no table entry: `Residency.load` raises KeyError (R 80-94); the fault task #1297 fixed |
| 915bba64fe7a, f08d45a1ebf1 | `_load_resident` (P 2337-2345) refills the table, then loads; nothing released |

So the loaded set at the encode and at the denoise's start is the same for (i) and (ii), and the same as
3159993419c8, in every tree that runs.

## RV-E entry read

- `Residency.register` (R 62-78) stores `_Entry(spec, evicts, mode or Offload(), on_evict or (release_traces,))`.
  `load` (R 80-94) evicts each loaded module in the entry's `evicts`, on every call, then loads the module if it is
  not loaded. A module no entry lists is never evicted.
- 915bba64fe7a: `_load_resident` (P 2337-2345) calls `_register_residency` when the module has no entry.
  `_register_residency` (P 2277-2335) drops the table (`self.__dict__.pop("residency", None)`) and fills it again
  from the pipeline's current modules with the same code and spec builders as at the build (`_transformer_spec`
  2347, `_text_encoder_spec` 2360, `_vae_spec` 2368, `_audio_encoder_spec` 2432). So a replacement gets the same
  spec, evicts, mode and on_evict as the build-time entry of the module it replaces; the spec's cache leaf follows
  the new module's own file.
- A new module, the reference video encoder put in by the task switch: coresident branch with "keep" (P 2291-2308):
  `register(module, self._vae_spec(module))`, so no evicts, mode Offload, default on_evict. No other entry lists
  it: the transformer's entry has `evicts=[]` (P 2292-2294). It is not released before `_prepare_transformer`.
  Same result as a fresh ref2va build at 915bba64fe7a and the tip; at 68ead95632ea and d929be7e91de the load raised
  instead; at 3159993419c8 it loaded and stayed.
- The audio encoder (P 2333-2334) and audio decoder (2335) have no evicts and are listed by no coresident entry.
- f08d45a1ebf1 against 915bba64fe7a: no change in `_register_residency`; the transformer setter refills the table
  at assignment (P 2092-2099).

## RV-F fixes named, not made

1. No code: `H3_VAE_ENCODER_BF16=1` in the worker's environment (read at the pipeline build, P 1237). Both encoders
   go back to bfloat16 as at 3159993419c8. Cost: start pictures lose what 07d96d4d2f21 bought (latent gain 0.9928
   in float32 against 0.9865 in bfloat16: slightly darker highlights), also on a reference worker that is later
   switched to start pictures.
2. Smallest code fix for the encode: `MiniMaxH3Vae._make_encoder` (V 399-414) builds the 17-frame video encoder
   (`temporal_taps=3`) in bfloat16 and keeps float32 for the picture encoder, with `_encoder_subfolder` (V 441-446)
   and the input cast in `_run_encoder_units` (V 688-694) taking the encoder's own dtype. Serving's switch calls
   `_make_encoder`, so it is covered with no change on serving's side.
3. For the denoise's start (sulphur's direction): in `_register_residency`'s coresident branch (P 2291-2308,
   2333-2334) register the video encoder and the audio encoder with `on_evict=()` and list them in the
   transformer's `evicts`. `load` evicts on every call, so each job's `_prepare_transformer` frees them; without
   `on_evict=()` the default `release_traces` would drop the warm traces at every job. By the numbers above this
   frees about 168 MB a bank in float32 (78 audio + about 90 video).

By the log's numbers the denoise set-up needed at least 736 MB a bank (702 free before, 76 free at the failing
110 MB request). Fix 1 or 2 alone adds about 45-60 MB a bank there: too thin to count on. Fix 3 is needed for the
second failure.

## RV-X not checked

- No device run: no video reference was run by us on any tree.
- The 880,803,840 B allocation at the denoise set-up is not identified.
- The other commits of the merge range (main's 398 and ours) were not sized for what they add in steady DRAM.
- Fragmentation cannot be read from code.
- Whether a 1344x768 video-reference job rendered at 3159993419c8 in serving: asked sulphur (note
  76c17f80685ea7be), no answer by the hand-off; the bfloat16 cache folder of 12-01 says such an encoder was loaded.
- Weight sizes are computed from channel counts, not measured.
- The one check that would settle it: one video(+audio)-reference job, 1344x768, 8 s, on a fresh ref2va worker with
  `H3_VAE_ENCODER_BF16=1`. Not run.

## RV-S notes

- 76c17f80685ea7be: first note to sulphur (reply to 013552cd25b28551), about 12:35 PST 12-04, delivered.
- 8c81d84a85658bdf: verdict note to sulphur (reply to 013552cd25b28551), 12:46 PST 12-04: the verdict, the size
  match, fixes 1-3 as a, b, c.
- No answer from sulphur to either note by the hand-off.
