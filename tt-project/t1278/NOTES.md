# Task 1278: the device's 8-bit chunk join puts the decode switch on frame 17k+3

Worktree `tt-project/worktrees/t1278`, branch `ttp/t1278-fix-the-device-s-8-bit-chunk-join-puts-t`, base
ltx-rt `68ead95632ea`. Times PST.

## Step 1: the read (23:10 PST 2026-12-03, no device)

- The function: `_crossfade_uint8` in `models/tt_dit/models/vae/minimax_h3/temporal_minimax_h3.py` (blend two 8-bit
  frames with weights 1, .8, .6, .4, .2, `np.rint`). Only caller: `write_clip_part`, called by `assemble_clip_parts`
  (batch, 8 threads) and `StreamingClipAssembly._add` (streamed, 1 thread). `blend_clip_frames`' numpy branch is the
  same arithmetic on a whole seam; the tests use it as the reference.
- The chunks are 8-bit on the host: on the `yuv420` path the device converts and the host reads planar
  `(T, H*3//2, W)` uint8 (`vae_minimax_h3.py`, `_decode`). So a float fade on the host is not open without
  changing the device read-back.
- Served commit `3159993419c8`: the file is byte-identical to ltx-rt `68ead95632ea` (`git diff --quiet`): same fade.
- tt-metal main (`ef845e9eb28a`, the tree tasks 1186/1205 rendered from, and origin/main `33b770373827`): the same
  8-bit fade, `blend_clip_frames` in `vae_minimax_h3.py` line 190 (`np.clip(np.rint(head), 0, 255)`), called by
  main's `assemble_clip_parts` on the planar uint8 clips of its `yuv420` path. Main has no scratch-frame version.
- The authors' code: `diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py` (diffusers 0.40.0, in
  `/home/smarton/fasth3/data/t1124/venv-ref`): `_blend` lines 668-686 (float weights), `_decode` lines 793-830
  (line 823 `chunk = self._blend(overlap, chunk, self.frame_overlap, dim=-3)` on float tensors); the 8-bit
  conversion comes once, after the join, in the pipeline's postprocess.
- Task 1254's ranges: phase 3 "1.26-1.31" is the device's own frames (L.dev), leaves window 1.26 and grid 1.31;
  "1.26-1.35" covers L.dev and L.join (the CPU redo of the device's 8-bit join: leaves 1.29, grid 1.35). The
  sign-text window reads 1.09 / 1.11. The CPU arm (L.cpu) reads 1.00 in leaves and grid, 0.96 in the text window.

## Step 2: the change (commit `7a2733604bfa` on the task branch)

Way taken: keep the 8-bit fade and its per-thread scratch frames; `np.rint(a)` becomes `floor(a + thr)`, thr one
fixed per-pixel pattern per frame shape (`_fade_thresholds`, seed 0, values (r + 0.5)/256, kept by `lru_cache`).
Why not the float fade: the host never holds the chunks as floats (step 1). `blend_clip_frames`' numpy branch takes
the same thresholds, so the whole-seam reference test still pins the scratch-frame path. Adds per fade frame one
float add of the pattern (no time measured). No switch.

## Step 3a: CPU unit tests (23:16 PST)

Recipe: `harness/checks/h3-host-tests.sh`'s (`--noconftest -p fasth3_ltx_unit_fixtures`), by exact id, file
`models/tt_dit/tests/models/minimax_h3/test_temporal_stream_minimax_h3.py`:
- new: `test_one_level_apart_a_fifth_of_the_pixels_moves_at_each_fade_frame`, `test_equal_clips_fade_to_themselves`,
  `test_the_fade_is_the_float_blend_within_a_level_and_without_a_bias`: 3 passed.
- kept: `test_assembled_frames_are_the_whole_seam_blend` (6), `test_streamed_frames_are_the_batch_assembly` (18): passed.
  27 passed in all.
- `test_stitch_device_minimax_h3.py::test_temporal_crossfade_survives_the_yuv_conversion` (the 1 LSB bound): its file
  does not collect without a device conftest, so the test was called as a function: passed.
- On base `68ead95632ea`: the first new test fails (shares 1, 1, 1, 0, 0 against 1, .8, .6, .4, .2); the other two
  pass there (they pin what must not change: equal frames, the bound and no bias).
