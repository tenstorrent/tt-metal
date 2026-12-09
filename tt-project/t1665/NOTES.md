# task #1665: HyperFlow video + audio reference clip (13 s 1344x768, 32 chips): what fills the time outside the steps

Written 13:55 EST 2026-12-09. A read: no code change, no device job, no measurement of ours.
Tree read: ltx-rt tip 1eb139608025 (`git show origin/ltx-rt:<path>`); serving's code read only
(`/home/smarton/sulphur/ltx-server/ltx_server/`). Every second below is from the serving project's broker logs
(its data, one side's numbers): the two served clips
`/var/log/tt-device-broker/2026-12-09_150310_479.log` (clip 1, job 8665, 10:31 EST) and
`/var/log/tt-device-broker/2026-12-09_160955_486.log` (clip 2, job 8685, 11:48 EST), and its earlier video-reference
requests of 12-05 and 12-06 (same folder, logs `2026-12-05_042749_698`, `2026-12-06_085821_241`, `2026-12-06_032827_155`,
`2026-12-06_044452_178`). Follows task #1664 (`tt-project/t1664/NOTES.md`).

## conclusion

Outside the steps the clip spends about 38 s, and most of it is real work, not a fault:
about 17 s is the device VAE encode of the 328-frame reference video (560 tile units in 18 waves), about 8 s is host
work before it (serving's loader decodes the file twice, then the tree resamples and resizes it frame by frame on one
thread), 3.5 s reloads the two reference encoders, which the transformer evicts at every request by design,
2.4-3.0 s is the prompt and vision encode, and on clip 1 only, 6.2 s was a one-time kernel compile.
Same-picture cuts add up to about 10 s a clip (estimated, not measured). The larger cut is inside the steps:
serving runs the ladder (`MINIMAX_H3_DYNAMIC_LENGTH=0`), so 211,183 rows are padded to 240,640; a rung at the
request's own length saves about 26 s (estimated).

## Step 1

`packed sequence 211183 -> bucket 240640, 30080 rows/device` (clip 2; clip 1: 211207), 97,869 condition rows:
task #1664's full-length case (about 212,300 rows). The reference was as long as the clip.

## Stage table (clip 1 / clip 2, seconds, from log time stamps)

| part | s | where, how often | code | the authors' code |
| --- | --- | --- | --- | --- |
| serving: sandbox decode and re-encode of the uploads (`PERF|decode`, `PERF|prep`) | 1.65 / 1.67 (video 1.15, picture 0.34) | host CPU, per request | ltx-server worker.py:3955-4004, 4660-4690; media_sandbox.py:462-466 | no such step (serving's own safety step) |
| reference load and prepare, before the `ref2va` log line | 7.6 / 8.4 | host CPU, per request, on the device thread inside generate, after `PERF|prep`. Serving's loader decodes the video with PyAV once for the length check, throws the frames away and decodes it again (worker.py:986-989), no resize, no cache for videos. Then the tree's `prepare_references`: resample to 24 fps, cut to 328 frames, per-frame one-thread PIL LANCZOS resize unless the source already has the encode size. No line times either half | ltx-server h3.py:2533, 2664-2686, worker.py:957-997; references.py:124-190; packing_ref2va.py:466-523, 703-742 | same recipe (24 fps, cut to the clip's frames, not thinned; task #1664's read of diffusers abc5e9bf `packing_ref2va.py:654-712`); one decode; threading not checked |
| Qwen3-VL prompt + vision encode (13,350 tokens, 52,224 patches) | 2.4 / 3.0 | device, per request; 46 program builds, since each clip was its worker process's first video-reference clip | pipeline_minimax_h3.py:3038-3039 | same, once per request |
| audio encoder reload | 2.58 / 2.57 | weights to the device, per request by design: the transformer evicts both reference encoders in every mode | pipeline_minimax_h3.py:3048, 2555-2559, 2385-2392 | not checked (a GPU keeps or offloads models by the caller's choice) |
| VAE encoder load + split | 1.2 / 0.93 | same eviction; 304 MiB a chip | pipeline_minimax_h3.py:2385-2392; cache.py:411-469 | not checked |
| reference VAE encode (video: 340 frames = 20 chunks of 17 x 28 tiles of 256 px = 560 units, one per chip per wave, 18 waves one after another; picture) + audio encode + latent draw + packing | 17.5 / 16.9 | device, per request; per wave the host builds and uploads about 107 MB of uint8, synchronous; blend on the host; 253 program builds on these two clips | pipeline_minimax_h3.py:3050-3067; references.py:223-296; vae_minimax_h3.py:652-729, 805-832 | encoded once per request, no reference cache (task #1664); tiling of the encode not checked |
| preamble | 7.3 / 1.2 | clip 1: about 6.2 s kernel compile for the new 30,080 rows/device shape (about 30 `BuildKernels compiled` lines), on disk afterwards | pipeline_minimax_h3.py:4794, 4953, 5201 | no such step |
| denoise | 135.6 / 135.5 | first step 17.8 / 17.7, then 16.83 s x 7 | task #1664 | |
| VAE decode (+ handback) | 1.8 / 1.70 (+0.37) | device, host join | | |

## reconcile (clip 2)

16.83 x 8 = 134.64; first step's extra 0.87 (clip 1: 0.97); serving prep 1.67; encode stage 31.8 =
8.4 + 3.0 + 2.57 + 0.93 + 16.9; preamble 1.2; decode 1.70; handback 0.37; sum 172.25 against about 172.7 s
(`generate_wall=170.656s` + prep + handback; sulphur: 173 s). Residue about 0.45 s: audio decode and the tail of
generate, no stage of its own. Clip 1 adds 6.1 s of preamble: about 180 s.

## What the earlier serving logs say about warm against cold (serving's data, measured)

Each row: the same request twice in one worker process; time from the VAE encoder's `split load` line to the
`packed sequence` line (video encode + audio encode + packing).

| log | clip | waves | first pass | second pass (0 misses) | s a wave, warm |
| --- | --- | --- | --- | --- | --- |
| 12-06 `085821_241` | 107 frames | 7 | 8.6 | 5.0 (again 4.9) | 0.71 |
| 12-06 `044452_178` | 158 frames | 9 | 9.2 | 8.1 | 0.90 |
| 12-06 `032827_155` | 192 frames | 11 | not comparable (kernel compile) | 7.7 | 0.70 |
| 12-09 clips 1, 2 | 328 frames | 18 | 17.5 / 16.9 (253 misses) | none on record | at most 0.94-0.97 |

At 0.70-0.90 s a wave the warm 18 waves are 12.6-16.2 s: the 16.9-17.5 s is at least 3/4 steady work.
12-05 `042749_698` (older tree, float32 encoder, 124 frames, video + picture): `ref2va` line to `packed sequence`
19.5 s on the first clip (misses encoder 50, vae_encode 247, denoising 72) against 10.7-11.4 s on six later
identical clips (0 misses); preamble 2.3 against 0.4-0.6 s; first step 11.9 against 3.1 s.
So the in-memory program cache is not cleared between requests, and a worker's second such clip is warm.

## Cuts (all estimated, not measured)

Same picture:

| cut | s a clip | whose | note |
| --- | --- | --- | --- |
| A. host prep 7.6-8.4 s: one decode instead of two; the frame resize on a thread pool (same pixels); fewer copies of the 1 GB frame array | 4-6 | decode: serving's loader; resize and copies: our tree | split between the two halves not known |
| B. keep the audio encoder loaded (77 MB a bank) | 0-2.6 | our tree | a memory trade at 30,080 rows a chip; 12-05 job 8270 ran out of device memory before its first step. The VAE encoder (0.93 s, 304 MiB a chip) stays evicted |
| C. a video + audio reference in the idle warm, so a worker's first such clip pays no program builds | 2-6 on that clip (Qwen 1.5-2, VAE 1-4), + 0.9 first step; 0 on later clips | serving (its warm renders pictures only, worker.py:1849-1856); our pipeline's own warm-up has the path (pipeline_minimax_h3.py:3436-3466) | sulphur's estimate is 10-15 s; its 12-06 rows give less |
| D. kernel compile for a new rung, 6.2 s | 0 after the first clip on a box | | on disk afterwards |
| E. the steady VAE encode, 12.6-16.2 s: build and upload wave k+1 while wave k runs | not sized | our tree | no host/device split of a wave on record: the encode profile is collected but never logged (vae_minimax_h3.py:1712) |

Sum of A-C: about 10 s (6-15) of 38 s.

Changes the picture (a proposal each, checked by same-noise pairs):

| cut | s a clip | note |
| --- | --- | --- |
| tile overlap 64 to 32 px: 24 tiles instead of 28 | about 2 | differs from the reference at tile seams |
| Sol sparse attention for video and audio reference jobs | about 35 (task #1664, ground: task #1007) | inside the steps |
| a shorter reference (5 s: about 137,000 rows) | 75-80 | product choice; inside the card's limits either way |

Inside the steps, now known live (task #1664 had it as "0 if serving is already dynamic"): serving sets
`MINIMAX_H3_DYNAMIC_LENGTH=0` (ltx-server config.py:2375-2378), the ref2va 4x8 ladder has rungs 204,544 and
240,640 (pipeline_minimax_h3.py:429-432), and 211,183 rows pad to 240,640 (+13.9%). A rung at 212,992:
16.83 x (0.75 x 0.783 + 0.25 x 0.885) = 13.6 s a step, about 26 s a clip (task #1664: 20-27). Same picture up to
the padding's rounding; needs a same-noise pair and one kernel compile per box.
Also seen on both clips: `adaLN tile-row map not used for this request (21 tiles against 16 slots); per-token gather
instead` (pipeline_minimax_h3.py:4940-4958, `MINIMAX_H3_ADALN_MIXED_TILES`). Its cost a step is not known.

## gap

Clip now about 171-173 s; no target is set for this shape. Open cuts: A 4-6 s, B 0-2.6 s, C 2-6 s on a worker's
first such clip, E not sized, ladder rung about 26 s (all estimated). If A-C and the rung held: about 135 s.
The rest is the steps (8 x about 13.6 s) and the steady reference encode.

## ab-check

No profile bucket was measured here. Earlier A/Bs of the same stages in our records: none of a video or audio
reference encode (task #1664 found none; task #1308 and task #1309 hold its out-of-memory fix, no timing);
none of the adaLN tile-row map against the per-token gather (search of `tt-project/t*/NOTES.md`). The rows set
beside the estimates are serving's own warm and cold clips above. Nothing to reconcile.

## Not known, and what settles each

| unknown | settles it |
| --- | --- |
| the reference video's size and fps (did the LANCZOS resize run?) and the split of the 8 s between serving's loader and the tree | `ffprobe` of the stored upload; a time around `make_reference` (h3.py:2533) and one inside `prepare_references` |
| the steady encode of 18 waves, and the builds' true size | a second identical video + audio clip on the same worker: `split load` to `packed sequence`, with `program cache misses` all 0 |
| host against device time inside a wave | a log line of the encode profile (vae_minimax_h3.py), same output |
| the per-token gather's cost a step | an A/B with `MINIMAX_H3_ADALN_MIXED_TILES=32`, same noise |
| whether the audio encoder fits beside the transformer at 30,080 rows a chip | the `bank_free_mb` fields of `PERF|h3_audio_enc` at that length |

Asked of sulphur in one note, id 9db81ed101ffd777, sent 14:00 EST (the first two rows; they change the size of
cuts A and C); no answer yet. `ttp note --status 9db81ed101ffd777` shows whether it was read.
"30,080 rows a chip" in this file is the log's `rows/device` (240,640 / 8).

## The measuring job (written, not run)

Resource: a READY Beanfield lane of `tt-project/harness/bin/fasth3-lanes.txt` (`yyz2-c21u08` or `yyz2-d30u08`,
READY at 13:45 EST; under `ttp lock <its lock name>`), one preemptable job, time limit 600 s, both arms in one job,
one process, no denoise step. Stage times only, so it is short: per pass the time of `prepare_references`
(decode, resample, resize apart), `encode_prompt`, the two encoder loads, each VAE wave (host build, upload, device,
readback, blend), audio encode and packing, plus `program cache misses` and host load.
Input: a 13 s 1344x768 video + audio reference at a size that needs the resize (for example 1920x1080, 30 fps).
- load the HyperFlow pipeline with the transformer on the device (so the eviction is real);
- arm 0 (as served): 3 passes of prepare + `encode_prompt` + `encode_references`; pass 1 is the cold row,
  passes 2-3 the warm row;
- arm 1 (the cut under test: threaded resize; then audio encoder kept loaded): 3 passes, pass 1 dropped;
- check: the prepared frames and the condition rows of both arms are equal (same output), free memory a bank.
About 150 s of load + 6 passes of about 30 s. A second job, only if the first passes: one 13 s clip per arm for the
ladder rung at 212,992 against 240,640, same noise (about 170 s a clip, so one arm pair per 600 s job with a
checkpoint between the clips).
ab-check: each bucket beside the earlier A/B of the same stage (task, saving per step); profiler overhead a bucket;
a gap is reconciled or named.
gap: clip time against the target (none set for this shape; about 171 s now); each open cut with seconds per clip,
measured or estimated; the gap left.

## sources

As task #1664 (`tt-project/t1664/NOTES.md`, sources): MiniMax-H3 card and code
(https://huggingface.co/MiniMaxAI/MiniMax-H3 , https://github.com/MiniMax-AI/MiniMax-H3 ; diffusers modular pipeline
at abc5e9bf), HyperFlow (https://huggingface.co/VideoRebirthAI/hyperflow , https://github.com/Video-Rebirth/hyperflow).
No paper for H3 or HyperFlow. Not read again here; what this task adds is from our tree and serving's logs.
Vendor claims (theirs, not checked by us): Flash card, RTX 5090, picture + 5.2 s video + audio reference 503 s for a
5.2 s clip and 1,318 s for 15 s (https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash); SGLang cookbook, one H200,
2 pictures + 1 video 260 s for 5 s (https://docs.sglang.io/cookbook/diffusion/MiniMax/MiniMax-H3). Neither splits
the reference encode from the steps.

## model card

Card: 4-15 s output, 24 fps, 768 short side, reference videos 2-15 s each and 15 s in all; HyperFlow 8 forwards,
shifts 12/3, one pass, no upscaler, Sol optional and off. We run: 8 forwards, dense, one pass, the reference at
24 fps cut to the clip's length, encoded once per request. The request is inside the card's limits.

## Not done, and why

- No device job (a freeze on the serving boxes and the project host's device; the task is a read).
- The authors' VAE encode tiling and model placement were not read: marked "not checked" in the table.
