# Task 1067: can clip N's decode overlap clip N+1's forwards on one 4x8 box?

Answer: **no**. Read from the code on 2026-11-30, 18:44-19:00 PST. Nothing was measured and no device was
used; every number is from a record or sized from one.

Sources
- ltx-rt at 8f79ff9811f4: `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py` (P),
  `models/tt_dit/models/vae/minimax_h3/vae_minimax_h3.py` (V),
  `models/tt_dit/models/audio_vae/minimax_h3/decoder_minimax_h3_audio.py` (A).
- sulphur's server, read only: `/home/smarton/sulphur/ltx-server` at d181c3f42, `ltx_server/h3.py`,
  `worker.py`, `streams.py`, `stream_hold.py`, `encode_cache.py`, `submesh.py`. `ltx_server` is not in tt-metal.
- Records: `tt-project/state/runs/3723/result.json` (the 8.70 s clip), `tt-project/t894/VAE.md` (the decode's
  parts, blx04 job 894 and the device profile of blx06 job 702), `tt-project/t851/table-decode.md`,
  `tt-project/t924/PLAN.md`, `tt-project/t879/GAP.md`.

## (a) Who holds which chips

One shared 4x8 mesh device (P:855-1205: every stage gets `self.mesh_device`; no submesh call in P or V).
sulphur's worker opens the mesh and hands the pipeline one "submesh" of the same full shape (worker.py:915,
:990); `submesh.py` only picks a smaller whole mesh when trays are down. Nothing runs side by side on
separate chips.

| Model | Chips | Layout | Device memory a chip | Source |
|---|---|---|---|---|
| Transformer | all 32 | 4-way tensor split (axis 0) x 8-way sequence split (axis 1) | about 16.6 GB | P:34, P:1086-1090 |
| Text encoder (Qwen3-VL and its vision tower) | all 32 | same split, weights sharded | about 1.6 GB | P:38, P:1092-1097, P:1141-1157 |
| Video VAE decoder | all 32 | full weights on every chip, one (tile, chunk) unit per chip per pass | about 9.8 GB by P:36; task 924's plan implies about 4.7 GB for the decoder alone | P:1163-1182, V docstring, t924/PLAN.md:50 |
| Audio decoder | same mesh | own exchange manager (Linear) | not on record (small) | P:1085, P:2300-2378 |
| Forward's working buffers | all 32 | K/V gather pair | 2.34 GB | P:554 |

A chip has 32 GB (P:567). On the 4x8 Blackhole preset all four models stay loaded (P:488-502, P:1196-1202).
Host: prompt build and tokens, keyframe fitting (prefetched by sulphur during the clip before, h3.py:1063-1080),
latent unpack and de-normalize, tiling, chunk joining and clip assembly, x264 and AAC encode, mux, upload.
Export and upload already run after the worker frees the device (worker.py:6786-6803, export_proc.py).

## (b) The decode's parts

The pipeline call is one blocking call in this order: forwards, audio decode, video decode (P:2797-2936).
The forwards end with a device sync and a read of the latents to the host (P:4496-4528).

- 10 s decode, 1.28 s: the chips compute for about 1.20 s; host work and transfer on the critical path are
  about 0.09 s (0.06 after the last pass, 0.02 between ops, 0.01 before the first pass). t894/VAE.md section 4.
- In the A/B split, "device" (0.73) is the host queueing the 13 passes (`device (dispatch)` in the log);
  nothing waits for the chips there. "other" (0.54) is the rest of the stage: the host waiting for the chips
  to finish the queued passes (about 0.3), queueing the 14 colour conversions and reads (0.09), host prep,
  tiling and upload (0.11). So "other" is mostly chip time. V:543-612 says the same: without `profile` the
  device wait shows up in `readback_join`.
- "joining" (0.01) is host work: the cross-fade of chunks and the clip assembly, which already runs beside the
  decode (`H3_VAE_ASSEMBLE_BESIDE_DECODE`, V:1684-1784).
- Audio decode, 0.06 s: on the chips (P:4597-4620, A:172-215), before the video decode. On sulphur's workers
  (`MINIMAX_H3_DYNAMIC_LENGTH=0`, h3.py:128-136) it replays a captured trace (P:1018-1030).

## (c) The options

1. Decode on chips the forwards do not use: **no**. There are none. To make some, the transformer would have
   to run on fewer columns (say 4x6) with the decoder on the rest: a new split with new compiled shapes and
   warm-up, forwards at least a third slower (estimate: 6.8 s of forwards, about +2.2 s) to move 1.2 s of
   decode, and a submesh load that neither ltx-rt nor ltx-server has. A net loss, and not a day's work.
2. Decode interleaved on the same chips: **no**. A chip runs one program at a time from one command queue
   (no `cq_id` in P or V: everything is on queue 0), so the decode's 1.2 s is moved, not removed. In the way:
   the forwards' `synchronize_device` (P:4231, :4468, :4496) waits for everything queued, the decode's too;
   each stage frees its exchange buffers when it ends (`transient_ping_pong_buffers`, `_audio_ccl_transient`);
   the traced audio decode replays fixed addresses (P:3218-3224); memory is close to full (about 25-30 of
   32 GB a chip by the code's notes).
3. Decode's host part on a host thread: **mostly done already** (clip assembly beside the decode, read-backs
   finished on a thread pool V:1116-1312, frames streamed to the encoder while the decode runs). What is left
   is the host tail after the last pass, at most 0.06 s, plus about 0.03 s. The audio decode on the host CPU
   would free its 0.06 s but competes with the x264 encode there. All of the video decode on the host: no,
   it is a 36-layer, 2048-wide transformer over 392 tiles (minutes of CPU a clip).

What the server would change to start clip N+1 before clip N's decode ends: split `_denoise_and_decode` into
a forwards call and a decode call (the boundary is already host tensors), and have sulphur's worker hold clip
N's latents and call the decode later. That changes the order, not the hold: both stages still need all 32
chips. Clip N would only come out later.

## (d) Device hold freed (sized from the records, not measured)

| Option | 10 s clip (hold 9.2-9.4 s on f302, 8.70 s in our record) | 4 s clip (hold 4.1-4.3 s) |
|---|---|---|
| Decode on other chips | 0 | 0 |
| Decode interleaved on the same chips | 0 to 0.03 | 0 to 0.02 |
| Host tail on a thread | up to 0.09 | up to 0.07 |
| Audio decode on the host CPU | 0.06 | 0.06 or less (no 4 s figure on record) |
| All of them | at most 0.15 (1.6%) | at most 0.1 (2.4%) |

Earlier results for the same stage: t894/VAE.md cut 7 (host tail and readback, up to 0.06 s) and cut 8 (audio
beside video, up to 0.057 s, "same chips, so likely less"). They agree with this table.

## (e) Build

None recommended for overlap. If the host tail is wanted anyway: V returns before the last read-back is
joined, P returns with the video pending, sulphur's worker frees the device at that point. About 150-250
lines in two repos. Risk: V:1617-1670 notes that a pending non-blocking read alive when the device closes
aborts the process. Test: blx04 through its broker, sha256 of 10 s and 4 s clips against today's.

What frees more and fits a day (outside this question): reuse the prompt encoding when a stream clip repeats
its prompt and frames. P:1690 says "Every call runs the encoder"; sulphur caches only the keyframe VAE encode
(encode_cache.py:281-308). 0.37 s a repeat clip in our record. See the follow-up in result.json.

## (f) User questions during a stream

Readable in sulphur's server. An answer is an ordinary H3 clip on the same stream, 4 s by default
(streams.py:98, rule 8 at :52-58). It runs the same model on all 32 chips: one full 4 s render, 4.1-4.3 s of
device by sulphur's figure. No language model runs on the device; the prompt filter is an outside text
service (docs/PROMPT_FILTER.md). An answer goes ahead of the chain's waiting clips and can cut in: the chain
clip rendering stops at its next forward (rules 9-10, at most 1.9 s) and the device time it used is lost.
On one box that lost clip (up to about 6.8 s of forwards), not the decode, is the larger cost of an answer.

## Gap

Clip time 8.70 s (Mystic, start frame, 10 s, 4 forwards, Sol; run 3723) against the 3.7 s target: 5.0 s left.
Overlap is not a cut (at most 0.15 s, sized). Open decode cuts on record (t894/VAE.md section 6): tile overlap
32, 0.175 s measured in task 792, changes pixels, verdict never run; matmul blocking, up to 0.18 s estimated;
host tail, up to 0.06 s; Sol-H3-VAE port, 0.7-0.9 s estimated, stopped as study by user msg 1371. Prompt-encode
reuse: 0.37 s on repeat clips, sized.
