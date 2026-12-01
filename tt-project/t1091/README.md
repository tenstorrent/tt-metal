# t1091: does the H3 video decode's blend stage take fresh memory every decode?

FastH3 task #1091, 12-01 (PST). CPU only: no device job ran, nothing ran on or read f102, f202 or f302.
Tree read: origin/ltx-rt tip ad0eadcc6592. Served tree on f102 and f302: 9cf21b09f31b.

## Answer

No. The premise does not hold, so no ltx-rt change was made (spec: steps 1 and 5 only).

- On the served path (strip stitch on device, YUV 4:2:0 readback, assembly beside the decode) the blend
  stage's buffers are already kept between decodes, in both trees: `host_buffers.py`, `temporal_minimax_h3.py`
  and `planar_concat.py` do not differ between 9cf21b09f31b and ad0eadcc6592, and the pool commits
  dd3ed8403e65, 6796f8d2b3e8 and dbf7ae3337ee are ancestors of 9cf21b09f31b (`git merge-base --is-ancestor`).
  A tree move alone does not fix f102.
- The log's `blend` is taken at `vae_minimax_h3.py:1731-1735`: the wait, after the device loop, for the one
  `h3-clip-stream` thread (`temporal_minimax_h3.py:104`). That thread writes each clip into the output buffer
  and then calls the consumer's `on_frames` (`temporal_minimax_h3.py:250-256`). `page_faults` and `system_s`
  are the whole process's `getrusage` over the decode (`vae_minimax_h3.py:1690`, `:1778-1782`).
- The fresh memory is in the consumer: sulphur's `StreamedEncode.feed()` (`ltx_server/h3_stream.py:115`, read
  only) does `frames.copy()` on every run (the first run goes through its pin copy). That is 14 runs of
  26.3 MB = 376 MB of new numpy memory a 10 s decode (150 MB at 4 s), inside our stream thread, so its seconds
  are in our `blend` and its faults in our `page_faults`. Its queue is unbounded: `feed()` does not wait on ffmpeg.

## Memory taken per decode (served path; MB = 10^6 bytes; frame = 1152 x 1344 = 1.548 MB)

| what | where | 10 s (243 frames, 14 chunks) | 4 s (97 frames, 6 chunks) | fresh each decode? |
|---|---|---|---|---|
| output buffer | `temporal_minimax_h3.py:235` | 376 MB | 166 MB (107 frames) | no: pooled, a spare mapped ahead (`vae_minimax_h3.py:1672-1682`) |
| planar canvas per wave | `planar_concat.py:224` (`yuv_d2h.py:304`) | 43.4 MB x 13 waves | 43.4 MB a wave | no: pooled |
| seam scratch | `temporal_minimax_h3.py:109-111` | 2 float32 frames, 12.4 MB | same | no: kept per thread |
| fade ramps | `temporal_minimax_h3.py:113-114` | a few bytes a seam | same | yes, negligible |
| latent batch of a wave | `vae_minimax_h3.py` strip path (`torch.cat`, `ttnn.from_torch`) | a few MB at most | same | yes, small |
| readback host tensors | `yuv_d2h.py:126` | about 43 MB per read in flight | same | **yes**: `decode()` empties them at its end (`vae_minimax_h3.py:1666-1670`) |
| consumer's copy of each run (sulphur) | `ltx_server/h3_stream.py:115` | 376 MB | 150 MB | **yes** |

Not on the served path: the `np.empty` canvases at `vae_minimax_h3.py:1493-1495` and the `np.concatenate` at
`:1511` belong to the neighbor-stitch path only (premise check #1093 counted them).

The readback host tensors are the one thing the tree itself still takes fresh every decode. They are kept out
on purpose: a host tensor of a non-blocking read that is alive when the mesh device closes aborts the process
(comment at `vae_minimax_h3.py:1666-1670`). They are not part of `blend`. blx04's own decodes of the served
tree (no server copy; `/home/smarton/fasth3/data/t1065/out/9cf21b09f31b-s10/batch/run.log`, 19 warm decodes)
show 6.1-9.9 thousand faults and 0.20-0.28 s system time a decode with blend at 0.011-0.014 s and the whole
decode at 1.26-1.28 s. Which part of those faults is the readback tensors was not measured apart.

## CPU repro (step 2)

`blend_repro.py` runs the tree's own `StreamingClipAssembly` and pool on synthetic canvases of the real shape,
5 decodes a process, through `tt-project/harness/bin/fasth3-cpu` (cores 16-23). blx04, THP `madvise` (enabled
and defrag), 16 GB free, 478 GB page cache, load 29-56. Huge pages off = `prctl(PR_SET_THP_DISABLE)` for that
process. "writer behind" = a writer thread that takes 40 or 300 ms a run, as an encoder under load would.
Values from the second decode on (logs in `out/`).

| consumer | writer | huge pages | faults a decode | callback s a decode | blend s | clip |
|---|---|---|---|---|---|---|
| none | - | as host | 0-12 | 0 | 0.0001 | 10 s |
| none | - | off | 0 | 0 | 0.0001 | 10 s |
| copy (like `feed()`) | 40 ms | as host | 141-150 | 0.030-0.034 | 0.0001 | 10 s |
| copy | 40 ms | off | 8,317 | 0.042-0.049 | 0.0001 | 10 s |
| copy | 300 ms | as host | 4,733-24,443 | 0.05-1.85 | 0.0001-1.52 | 10 s |
| copy | 300 ms | off | 53,276-72,531 | 0.16-0.20 | 0.0001 | 10 s |
| copy | 300 ms | as host | 1,721-2,047 | 0.02-0.41 | 0.0001-0.14 | 4 s |
| copy | 300 ms | off | 21,139-27,597 | 0.065-0.13 | 0.0001 | 4 s |
| copy into a pooled buffer | 300 ms | as host | 0 | 0.031-0.064 | 0.0001 | 10 s |
| copy into a pooled buffer | 300 ms | off | 0 | 0.031-0.036 | 0.0001 | 10 s |
| copy into a pooled buffer | 300 ms | off | 0 | 0.014-0.026 | 0.0001 | 4 s |
| hold the view, no copy | 300 ms | as host | 0-2 | 0.0003 | 0.0001 | 10 s |
| hold the view, no copy | 300 ms | off | 0, one decode 10,585 | 0.0003-0.0008 | 0.0001 | 10 s |

- The tree's stage alone: 0 faults from the second decode on, huge pages on or off. The first decode of a
  process maps the pool once (85-219 thousand faults).
- With the copy and a writer that is behind, the fault count matches f102's log (53-65 thousand a decode) with
  huge pages off. The seconds on blx04 are 0.16-0.20 s there; with huge pages as the host gives them the same
  copies took up to 1.85 s and blend up to 1.52 s. So fresh memory costs seconds on a host short of free
  pages either way; which case f102 is in needs its host values (asked from sulphur).
- The writer saw the same bytes in every arm (sha of what it wrote = sha of the output buffer).
- `held_view_check.py`: 24 runs a consumer kept without a copy stayed unchanged over 4 decodes, pool on and off
  (4 output buffers used): the pool reuses a buffer only once nothing refers to it (`host_buffers.py:60-72`,
  `:163-165`), so a held run keeps the next decode off its buffer.
- The one 10,585-fault decode with held views: the repro's writer (4.2 s of writing a 3.2 s period) still held
  earlier buffers, so the pool had to map another one. Likely cause, not checked further.
- Not proven: the 300 ms writer lag is a free setting of the repro, and f102's host settings are unread.

## What fixes f102

In sulphur's `feed()`, same bytes to ffmpeg: take the copy's memory from the tree's pool
(`buf = host_buffers.empty_uint8(frames.shape); np.copyto(buf, frames)`), or drop the copy and queue the
read-only view. Sent to sulphur as reply note 118a73a126a2ea9f (03:34 PST 12-01), with the request for f102's
and f302's THP settings, the worker's AnonHugePages, MALLOC_* and LD_PRELOAD, its memory cgroup limit, and
free memory with /proc/buddyinfo at the time of a clip. Our side needs no host setting.

## Not run

Steps 3, 4 and the landing of step 6: no change, so no byte-equality check of a change, no blx04 device job,
no push.

gap: the 10 s clip is 9.06 s on blx04 (task #1065) against the 3.7 s target, 5.36 s over, unchanged by this
task. f102's extra 0.5-0.9 s a clip is open until sulphur's change is live.
reconcile: 9.06 s = prompt encode 0.42 + frame encode 0.14 + forwards 1.98 + 1.86 + 1.86 + 1.38 + audio decode
0.06 + video decode 1.29 + rest 0.07 (0.01 between forwards, 0.05 after decode, 0.01 rounding).
export: none; this task wrote no clip.
