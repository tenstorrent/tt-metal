# H3 VAE decode on the 10 s clip: its parts, the cuts, and whether 0.4 s is reachable

Task #894, written 2026-11-27 17:56 PST from this project's records and code reads. No new measurement, no
device job (section 8 says why). Clip: 10Eros-Max, 10 s, 243 frames, 1344x768, one 4x8 Blackhole Galaxy.
This sizes and ranks. It closes nothing: a cut that does not pay is listed with its numbers.

## 1. Answer

- **The decode is chip compute, not host time.** Of the 1.29 s, the 32 chips compute for about 1.20 s.
  Host and transfer time on the critical path is about 0.09 s. The "readback wait" in our log line
  (0.24-0.42 s) is the host waiting for the chips to finish, not a readback cost.
- **The decoder is a 36-layer transformer, not a conv stack.** 392 tile-units (14 time chunks x 28 tiles),
  one unit per chip per pass, 13 passes of about 91 ms. 80% of the chip time is four matmuls and attention.
- **0.4 s is not reachable with this decoder on one Galaxy.** Every cut on it, all at their ceilings and
  with both output-changing ones passing quality, ends near 0.65-0.85 s. The bit-identical ones alone end
  near 1.0-1.2 s.
- **One cut gets near it: NVIDIA's distilled decoder, Sol-H3-VAE** (public, 24 layers, whole frames, no
  tiles, no time overlap). Estimated 0.4-0.6 s on our hardware, 0.7-0.9 s saved. It is a new port, its output
  differs from the H3 VAE (its card: 45.4 dB, 38.2 dB on a generated 768p clip), and it cannot stream frames
  chunk by chunk. No record in this project had it.
- **The 0.36 s target figure was for a different clip.** It is NVIDIA's decode of the 5 s clip (124 frames,
  196 tiles) on 8 GPUs with compile on. For the 10 s clip (392 tiles) NVIDIA publishes no decode time.
  Scaled by tiles it is about 0.72 s, or about 1.2 s with the repo's default (compile off). Both are
  assumptions. NVIDIA's 3.73 s run uses the original tiled decoder, not the distilled one.
- **Gap:** the 10 s dense 4-forward clip took 9.42 s (blx04 job 894) against 3.7 s: 5.7 s away, 1.29 s of it
  the decode. On the gap table's best-case stack (3.16 s without the decode) 3.7 s needs a decode of 0.54 s
  or less: only the distilled decoder gets there.

## 2. The target, corrected (sources)

| Claim | Source |
|---|---|
| 0.3593 s decode: 1344x768, **124 output frames**, 7 clips x 28 tiles = 196 tile decodes, 8 GPUs, tiles batched on each GPU and the decoder compiled. Steps: 7.55 s on one GPU, 1.1597 s over 8 ranks, 0.6021 s batched, 0.3593 s compiled. "Compilation is not bit-identical to eager decoding; the recorded maximum absolute deviation is approximately 0.021." | Sol-H3 paper, arXiv 2609.35110v1, section 3.6 (copy: /home/smarton/fasth3/data/t775/web/solh3.txt lines 236-266) |
| Compile is off by default in the released code (`H3_VAE_COMPILE=default` turns it on); batching is on. | Sol-H3 repo, `h3_runtime/vae_parallel.py` lines 9-44, 70-78 (copy: tt-project/state/runs/3048/src/sana/models/minimax_h3/Sol-H3/) |
| 3.732 s for 10 s / 243 frames on 8 GPUs; "The multi-GPU profile uses INT8 QKV transport, FP8 output transport, and parallel video/audio VAE decoding." So the 3.73 s run decodes with the original tiled 36-layer VAE. | Sol-H3 repo, `README.md` lines 28, 55, 65 |
| A decode time for the 10 s clip | none in the paper or the repo. Table 1 has whole-clip times only. |

Assumption, not a cite: the 10 s decode scales with tiles, 392 / 196 x 0.3593 = **0.72 s** compiled, 1.20 s
with the default. Per tile on one GPU: 0.3593 x 8 / 196 = 14.7 ms. Ours: 1.20 s x 32 / 392 = 98 ms per unit on
one chip. One GB200 is about 6.7x one of our chips on this decoder, and we have 4x the chips: NVIDIA's 8 GPUs
are about 1.7x our Galaxy here (0.72 against 1.20 s).

The gap table (tt-project/t879/GAP.md, lines 20-21 and section 5) sets our 10 s decode beside 0.36 s. That row
should read: NVIDIA's decode of this clip is not published; 0.36 s is its 5 s decode; about 0.72 s scaled.
Task #899 is editing that file now, so I did not; the note went to the coordinator.

## 3. How we decode (code on origin/ltx-rt)

- Units: each time chunk is 5 new latent frames plus 2 of overlap, cut into 4 x 7 tiles of 256 px with 64-96 px
  overlap. 10 s: 14 chunks x 28 tiles = 392 units of 1824 token rows. 6 s: 252 units.
  (`models/tt_dit/models/vae/minimax_h3/vae_minimax_h3.py` lines 94-142, 700-704)
- One unit per chip per pass; 392 / 32 = 12.25, so 13 passes is already the least. Each pass: 36 transformer
  blocks (width 2048, 32 heads, MLP x4, bf16, HiFi2), then the tiles are stitched on the chips, turned into
  8-bit YUV on the chips and read back (43 MB a chunk, 606 MB a clip).
- The decode is not traced. Tile size, overlap, chunk length and trim are the reference code's defaults.
- The log line's `device` phase is the time to queue the ops: nothing synchronizes unless `profile=True`
  (vae_minimax_h3.py line 522), and the pipeline does not set it. `readback_join` is the main thread waiting
  for the last ops and reads to finish.

## 4. The parts of the 10 s decode

### 4a. As the log line gives it (measured; blx04 job 894, ended 16:35 PST 11-27, box load 75-88)

| Phase of 'VAE decode profile' | Seconds | What it is |
|---|---|---|
| device | 0.813 | host queues 13 passes of ops (0.69-0.71 s on back-to-back decodes) |
| readback | 0.091 | host queues the 14 colour conversions and reads |
| readback wait | 0.238 | host waits for the chips to finish the queued work |
| host prep, tiling, upload | 0.111 | host builds and uploads each pass's inputs; all but the first pass's run while the chips compute |
| joining | 0.013 | host cross-fades the chunks (task #864's code) |
| unnamed in the profile | 0.007 | |
| outside the profile | 0.015 | |
| **Total** | **1.288** | |

The first three are one thing seen from the host: queue + wait = 1.14 s. A loaded host queues slower and
waits less; the sum stays (t792 rows: 0.666 + 0.073 + 0.413 on busy blx04, 0.670 + 0.070 + 0.514 on an idle
exabox node).

### 4b. By what the time is (device profile of the same decode: blx06 job 702, 11-20, set to today's total)

| Part | Seconds | Device or host | How known |
|---|---|---|---|
| Chips computing, 13 passes | 1.20 (1.19-1.22) | device | job 702: 1.232 s with the profiler on, minus its overhead |
| Chips idle between ops inside the passes | 0.02 | host (queueing) | job 702: 0.126 s idle per chip, less the one 0.105 s gap after the last pass |
| Before the first pass reaches the chips | 0.01 | host | 0.111 s / 13 |
| After the last pass: last chunk read back, joined, returned | 0.06 | host and transfer | residue; joining 0.013 and 0.015 outside the profile are measured, 0.03 is not timed alone |
| **Total** | **1.29** | | job 894: 1.288 |

Job 702's 0.105 s gap was the host joining the clip after the decode. Joining beside the decode (#823, on by
default) and #864 removed it: 1.33-1.36 s then, 1.26-1.29 s now.

### 4c. The chip time by layer group (job 702, seconds per 10 s clip, profiler on)

| Group (program) | Calls | ms a call | s a clip | Share |
|---|---|---|---|---|
| MLP up matmul, 2048 to 16384 | 468 | 0.817 | 0.382 | 31% |
| q/k/v matmul, 2048 to 6144 | 468 | 0.346 | 0.162 | 13% |
| attention (SDPA, 32 heads x 1824 x 64) | 468 | 0.314 | 0.147 | 12% |
| MLP down matmul, 8192 to 2048 | 468 | 0.298 | 0.139 | 11% |
| q/k norm (fused RMS norm) | 936 | 0.085 | 0.080 | 6% |
| LayerNorm | 936 | 0.058 | 0.055 | 4% |
| attention output matmul, 2048 to 2048 | 468 | 0.111 | 0.052 | 4% |
| split into heads | 468 | 0.110 | 0.052 | 4% |
| **36 blocks, all passes** | | 2.282 a block | **1.069** | 87% |
| stitch on the chips: 3 gathers, concat, 3 blends | 13-123 | | 0.107 | 9% |
| colour conversion, clamp, slices, casts, patch in and out | | | 0.056 | 5% |
| **Chips computing** | 5806 ops | | **1.232** | |
| of which profiler overhead (1.373 s profiled against 1.33-1.36 s unprofiled, same box and head) | | | 0.01-0.04 | not assigned to a group |

### 4d. Device time against host time, and the swings

- Steady decode: device 1.20 s, host and transfer 0.09 s.
- The 1.65-3.76 s decodes on busy blx04 were host time: the old joining took 0.4-2.4 s when its fresh
  output buffer page-faulted (#851; fixed by #864: 0.013 s). The chip side summed to 1.24-1.26 s every time.
- When the threads that drive the chips lose the CPU the chips starve: 28 CPU hogs on an exabox node took
  queueing from 0.67 to 1.93 s and the decode to 3.0 s (#792). blx04 keeps serving on its own cores, so this
  does not show there.
- A process's first decode pays compiles and page faults: 7.78 s at 10 s (job 894). Warm-up covers it.

## 5. Each bucket beside its earlier A/B (ab-check)

| Bucket | Profile | Earlier A/B of the same stage | Agree? |
|---|---|---|---|
| One pass: 36 blocks, stitch and colour conversion on each chip | 91-95 ms a pass | #792 overlap 32: 13 to 11 passes saved 0.175 s at 10 s = 87 ms a pass | yes (`fasth3-reconcile bucket` exit 0) |
| Host joining after the decode | 0.105 s chip gap in job 702 | #823 job 812: joining beside the decode, 9.345 to 9.241 s whole clip (0.10 s); #792: 0.06 s on an idle host, 0.15 s on busy blx04 | yes |
| Joining, steady | 0.013 s (job 894) | #864: 0.025-0.043 to 0.012-0.013 s on the same latents | yes |
| Units per chip per call | 1 | #792 jobs 738/743/750: 2 or 4 per call is 7% slower (1.254 to 1.34-1.36 s) | A/B only |
| Tracing the decode | host queueing leaves the chips idle 0.02 s | #697 and t412: traced VAE gave no gain (6.887 against 6.934 s whole clip) | yes: nothing to win |
| The four matmuls, attention, norms, heads, stitch | 0.735 / 0.147 / 0.135 / 0.052 / 0.107 s | none on record for the VAE (#748 sized LoFi from the DiT's ratios; no run) | open |
| Profiler overhead | 0.01-0.04 s | unprofiled 1.33-1.36 s against 1.373 s profiled (#697) | a bucket |

## 6. The cuts, ranked (seconds per 10 s clip)

| # | Cut | Saves | Basis | Effort | Quality risk |
|---|---|---|---|---|---|
| 1 | Port Sol-H3-VAE (distilled 24-layer decoder, whole frames, windowed attention) | 0.7-0.9 (decode 0.4-0.6) | estimate: 0.23-0.31 of today's tokens x layers, and its card's 0.40 on an RTX 5090 (12.5 to 5.0 s); plus exchanges between chips each layer | large: a new decoder port | medium: a different decoder (card: 45.4 dB held out, 38.2 dB on a generated 768p clip); VBench and a look decide. Frames arrive all at once, not chunk by chunk |
| 2 | Tile overlap 32 px (4x6 tiles, 11 passes) | 0.175 | measured (#792, blx04; 0.19 on exabox) | small: code at tag archive/t792-overlap32-packing | medium: 45.5-52.6 dB against overlap 64; column step at tile edges up to 1.39x in the difference panel, no seam seen in 2 stills. VBench and a moving look were never run |
| 3 | Matmul blocking for the four 1824-row shapes (all run on the default 8x8x8 today) | up to 0.18, likely 0.05-0.10 | ceiling: MLP up, q/k/v and output matmuls reach MLP down's rate (0.103 + 0.057 + 0.017) | small: a sweep, a table entry each | none expected: same math; check sha256 |
| 4 | LoFi on the VAE's matmuls and attention | up to 0.20 | estimate from the DiT's ratios (#748) | small | high: the VAE writes the pixels; bf8 weights gave 20-24.5 dB. No run on the VAE yet |
| 5 | Fold the small ops (split into heads into the q/k/v matmul; LayerNorm on 57 cores) | up to 0.10, likely 0.03-0.05 | ceiling: heads 0.052 + part of LayerNorm 0.055 | medium: kernel work | none expected |
| 6 | Stitch on the chips (gathers, concat, blends) | up to 0.107, likely under 0.05 | profile bucket; the code has three exchange forms (gather, strips, neighbor), no A/B found in our notes | small to medium | none expected |
| 7 | Host tail and readback (task #903's steady part) | up to 0.06 | residue of 4b | small | none |
| 8 | Audio decode beside the video decode (NVIDIA does this) | up to 0.057 | the audio stage's whole time (job 894); same chips, so likely less | small | none |

Tried and did not pay (numbers stand; nothing is closed): 2 or 4 units per chip per call, 7% slower (#792);
tracing, no gain (#697); fewer passes, 13 is the least for 392 units on 32 chips; bf8 weights, 20-24.5 dB.

Where the stacks end:
- Bit-identical cuts on today's decoder (3, 5, 6, 7 at their likely values): 1.29 to about 1.1 s. At their
  ceilings: about 0.85 s, not expected.
- Plus overlap 32 and LoFi, if both pass the quality verdict: about 0.65-0.85 s.
- Sol-H3-VAE: about 0.4-0.6 s. Cuts 2 to 6 do not carry over (no tiles, other shapes).

## 7. Model cards and settings beside what we run

| Setting | Card or reference | We run | Difference |
|---|---|---|---|
| 10Eros-Max card (https://huggingface.co/TenStrip/10Eros-Max, v1.0), VAE decode | no advice; "Supply compatible text encoder and video/audio VAEs"; its workflows use plain VAEDecode with the H3 video VAE (int8 file) | the H3 video VAE, original 36-layer decoder, bf16 on the chips | none in the decoder. Which VAE file sulphur's checkpoint folder holds was not checked here |
| Tiling (reference code and Sol-H3's `vae_parallel.py`) | tile 256, 4 x 7 tiles, units of 7 latent frames | the same | none |
| Sol-H3-VAE card (https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) | optional faster decoder: "It takes the same normalized latents and returns the same frames as the H3 VAE decoder"; 5 s clip, 720p, GB200: 6.16 to 0.34 s; "Noncausal: it decodes a whole clip at once, so it cannot stream latent by latent"; code Apache-2.0, weights under the MiniMax-H3 license | not used | cut 1 above: a proposed task |
| Steps, sparsity, passes, upscaler, resolution (card: 8-12 steps, 10% VSA or 13% SLA, first pass at 0.4-0.6 MP then an upscale pass) | | 1344x768 single pass, 4 or 8 forwards | not VAE settings: tt-project/t807/report-final.md and the gap table carry these arms |

## 8. No device job

Every part is on record: the log line's phases unprofiled (job 894, t792 rows), the chip time by program
(job 702), and they agree within the profiler's 0.01-0.04 s. Two numbers are derived, not timed alone: the
unprofiled chip compute (1.19-1.22 s) and the 0.03 s tail after the last pass. Neither changes a rank. The
first device job of cut 3 times both with the VAE's own `profile=True` timers.

## 9. Reconcile and gap

- reconcile (blx04 job 894, second clip): whole clip 9.420 s = text encoder 0.369 + 0.040 between stages +
  denoise 7.666 (set-up 0.132 + 4 x 1.875 + 0.034) + audio 0.057 + VAE 1.288; residue 0.001 s.
  VAE 1.288 = 0.813 + 0.091 + 0.238 + 0.111 + 0.013 + 0.007 + 0.015; residue 0.
- gap: 9.42 s (dense, 4 forwards) against 3.7 s: 5.7 s. The decode is 1.29 s of it. Open decode cuts: 0.7-0.9
  (cut 1), or 0.175 + up to 0.18 + up to 0.20 + up to 0.10 + up to 0.107 + up to 0.06 (cuts 2-7). The denoise
  cuts and their seconds are in the gap table, /home/smarton/fasth3/private/gap-table/index.html. Its
  best-case stack is 3.16 s plus the decode: 4.45 s with today's decode, about 4.3 s with the likely
  bit-identical cuts, 3.6-3.8 s with Sol-H3-VAE.

## 10. Proposed tasks

1. Sol-H3-VAE on TT, CPU first: run its reference decoder on our saved 10 s latents, compare with our decode,
   plan the 32-chip layout, estimate from op counts; then the port.
2. VAE matmul blocking sweep for (1824, 2048, 16384), (1824, 2048, 6144), (1824, 8192, 2048) and
   (1824, 2048, 2048) on the 11x10 grid; bit-identical.
3. Overlap 32: the verdict that was never run (VBench against overlap 64 and a moving side-by-side).
4. LoFi on the VAE: one first-pass run, then the same verdict if it is worth it.
5. Task #903's spec says the readback wait is host memory. In steady state it is the chips computing; the
   host part is about 0.06 s. Its first-decode goal stands.

## 11. Every cut as its own code task (added 18:00 PST 11-27 for user msg #1281)

The user's order (msg #1281, 17:30 PST): go after every gap-table row at once, "and the VAE decode toward 0.4 s.
Each lands as soon as it passes". So each cut below is a code task of its own. Ranked by seconds toward 0.4 s.
Today: 1.35 s in the gap table, 1.29 s measured with #864's joining (job 894). Timing runs on blx04's broker
(preemptable, at most 600 s a job); exabox has no free node of ours tonight.
V = models/tt_dit/models/vae/minimax_h3/vae_minimax_h3.py, D = decoder_minimax_h3.py beside it,
P = models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py (lines on origin/ltx-rt).

| Rank | Cut: what changes | Files and functions | Saves, s per 10 s clip | Output identical? | Device check |
|---|---|---|---|---|---|
| A | Sol-H3-VAE: a second decoder (24 layers, whole frames, windowed attention, global tokens) behind a switch | new decoder module beside D; `MiniMaxH3Vae._make_decoder` (V:373), `_decode` (V:1646), `load_state` (V:442); the `MiniMaxH3Vae(...)` call near P:1097; `_warm_vae_decode` (P:3139) | 0.7-0.9 (estimate) | no: distilled decoder | first a CPU task (reference decode, quality first pass, plan); then per-block PCC against the reference, 5 seeds at 10 s timed, VBench and a side-by-side |
| B | Tile overlap 32: 4x6 tiles, 11 passes | restore from tag archive/t792-overlap32-packing: `decode_tile_overlap` in `MiniMaxH3Vae.__init__` (V:266), `_decode_tile_grid` (V:1558), spare-column packing in `_decode_clips_strip_stitched` (V:1069); `H3_VAE_TILE_OVERLAP` near P:1097 | 0.175 (measured, #792) | no: 45.5-52.6 dB against overlap 64 | VBench and a moving side-by-side on job 800's saved planes (re-decode in one job if gone); after a pass, one whole-clip job on the default |
| C | Matmul blocking for the four 1824-row shapes | tables read by `get_matmul_config` in models/tt_dit/utils/matmul.py; used by `_proj_add_residual` (D:59-74) and the Linear layers of `MiniMaxH3ViTAttention.forward` (D:189) and `MiniMaxH3TransformerBlock.forward` (D:305) | up to 0.18, likely 0.05-0.10 (estimate) | yes, expected: sha256 of the frames | one candidate set per job; the first job also times the chips with `profile=True` |
| D | LoFi math on the decoder's matmuls and attention, behind a switch | `sdpa_compute_kernel_config` in `MiniMaxH3ViTAttention.__init__` (D:120); the Linear layers' compute config (`MATH_FIDELITY`, models/tt_dit/layers/linear.py:25-28) set in the decoder's `__init__`s (D:85, D:245); switch through `MiniMaxH3Vae._make_decoder` (V:373) | up to 0.20 (estimate from the DiT) | no | one job: 5 seeds, baseline and LoFi as blocks, time and PSNR; then VBench and a side-by-side if it holds |
| E | Fold the small ops: head split into the q/k/v matmul; LayerNorm on the full grid | `ttnn.experimental.nlp_create_qkv_heads` call (D:207) and `_norm_rope` (D:168) in `MiniMaxH3ViTAttention`; `LayerNorm` in models/tt_dit/layers/normalization.py (runs on 57 cores) | up to 0.10, likely 0.03-0.05 (estimate) | yes, expected: sha256 | one A/B job, arms as blocks |
| F | Tile stitch on the chips: A/B the three exchange forms at 10 s, then trim the winner | `stitch_exchange` (V:283); `_decode_clips_strip_stitched` (V:1069: `stage`, `row_stage`), `_decode_clips_neighbor_stitched` (V:1286), `_decode_clips_gather_stitched` (V:926) | up to 0.107, likely under 0.05 (estimate) | yes, expected: sha256 | one job, three arms as blocks |
| G | Host tail and readback after the last pass | `readback` in `_decode_clips_strip_stitched` (V:1204), `_read_canvas_yuv` (V:1495), `fast_device_to_host_yuv` (models/tt_dit/utils/yuv_d2h.py) | up to 0.06 (residue) | yes | task #903's jobs (its steady-state goal becomes this) |
| H | Audio decode beside the video decode | `_denoise_and_decode` and its `decode_audio` (P:2681, P:2743), `_decode_audio` (P:4079), `_decode_video` (P:4012); check first whether they already overlap | up to 0.057 (the audio stage; outside the decode's 1.29 s) | yes: sha256 of frames and audio | one whole-clip job |

Gap left after all of them, against 0.4 s:
- B to H on today's decoder, all passing, at their ceilings: 0.65-0.85 s, so 0.25-0.45 s short. At their likely
  values with B and D passing: about 0.8-0.9 s.
- A with G and H: 0.4-0.6 s, so 0 to 0.2 s short. B to F do not add to A (no tiles, other shapes).
- So the route to 0.4 s is A. B to F are worth their seconds until A lands and only then.
