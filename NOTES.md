# Task 1812: H3 decode and host bundle, byte-equal

Run 7133 started 18:22 PST 12-13. Branch ttp/t1812-..., base origin/ltx-rt e0173af8d3b3.

## Records read (step 1 done)
- New, never built: frame skip (6 of 28 frames a chunk: [0:3] and [20:23]) before colour conversion and read-back;
  keyframe-encode keep for a repeated picture; prompt encode beside the picture encode (no design on record:
  estimate 0.385 new against 0.021 cached).
- Already on ltx-rt: host tail (task 903 buffer reuse, landed via 957).
- Kernel work not built by 913: head split folded into q/k/v matmul, LayerNorm on the full grid (C++ + tree build).
- Closed, not redone: matmul blocking, overlap 32, LoFi, other stitch modes, audio beside video, 2/4 units a chip,
  traced decode, distilled decoder.
- Notes sent: FIRST decode bundle, DUE decode bundle 20:30 PST.

## Design
a. Keyframe keep: pipeline `__call__` around `rows = self._encode_keyframes(self._vae, keyframes + small)`;
   key = sha256 of each fitted picture (as prompt_reuse_key); bounded dict like `_prompt_reuse`.
b. Frame skip: `_read_canvas_yuv(rows_partitioned=True)`: keep frames [3:20] + [23:28] on device; host split
   `split_clip(clip, chunk_num_frames - frame_pre_padding, 0, token_drop)`.
c. Fold: drop the outer float32 `ttnn.clamp` (fast_device_to_host_yuv clips again on bf16).
d. Prompt overlap: both encoders are device jobs on the same chips; only host work can overlap. Time first.

## Device kit
- Box yyz2-c21u08, lane folder /mnt/raid/smarton/fasth3-c21u08; task 1801 kit copied to scratch/kit1801/
  (job1801.sh, drive1801.py, cases1801.json, env file: T1593_TREE=tree-e0173af8d3b3, T1700_BUILD=a29b7b89691c).
- My box folder: /mnt/raid/smarton/fasth3-c21u08/t1812/ (not made yet).
- Job: `ttp lock yyz2-c21u08 -- ssh ... job1812.sh ...`, detached, at most 600 s (body 570).

## Next step
Code a, then b+c with CPU tests that fail on base; write driver (before arm = base vae module swapped in) and job
script in tt-project/t1812/; stage tree; one device job; push what passes.
