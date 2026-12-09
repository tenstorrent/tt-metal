# task #1664: 16.8 s a denoise step with a video + audio reference (13 s 1344x768 HyperFlow): the tokens' own price or a fault?

Written 12:50 EST 2026-12-09. A read and a verdict: no code change, no device job, no measurement of ours.
Tree read: ltx-rt 48f9f6a47a13 (served, per sulphur) and tip 1eb139608025 (28 commits on; nothing in them touches
the references path, `packing_ref2va.py`, `references.py` or `length_classes.py`).

## Verdict

16.8 s a step is the price of the tokens, if the reference video was about as long as the clip (12 s or more).
A full-length video + audio reference doubles the sequence (about 212,000 rows against 101,000 with a picture),
and attention, 3/4 of a step, grows with the square. Predicted from the 4.2 s picture row: 16-18 s. Measured: 16.8 s.
No fallback, no untraced-only shape and no per-step host work in the code.
Not known: the reference's length. With a 5 s reference the same sum gives about 7 s a step, and 16.8 s would be a fault.
One log line settles it: `packed sequence N -> bucket M` of the request (asked of sulphur, note 14d8f81e1748db4f,
read by its daemon, no answer by 12:50 EST).

## N (rows in the one self-attention sequence, prompt included)

1344x768 is 42x24 = 1,008 rows per latent frame; 17 pixel frames per 5 latent frames at 24 fps; audio 80 rows/s.

| case | rows | rows a chip (32) | dynamic pad (x256) | ladder rung (`MINIMAX_H3_DYNAMIC_LENGTH=0`) |
| --- | --- | --- | --- | --- |
| (a) 4 s, no reference | about 32,700 | 4,100 | | |
| (b) 13 s (328 frames, 97 latent frames, 97,776 video rows) + 1 picture | about 101,000 (task #1611: 100,894) | 12,600 | 101,120 | 106,496 |
| (c) 13 s + video reference of L s + audio reference of A s, L and A >= 13.67 | about 212,300 | 26,500 | 212,480 | 240,640 (+13%) |
| (c) with a 5 s video reference | about 137,000 | 17,100 | | 147,712 |

Case (c): reference video rows = (5n+2) x 1,008 with 17n+5 <= min(24 L, 328) (`packing_ref2va.py:512`
`frames = frames[:num_frames]`: cut to the clip's frame count, resampled to 24 fps, not thinned); about 1,016
text rows per second of reference video (Qwen3-VL sees it at 2 fps, `packing_ref2va.py:526-548`); audio rows
80 x min(A, 13.67). Ref2va 4x8 ladder: `pipeline_minimax_h3.py:427-429`, top rung 326,656; above it
`select_bucket` raises (457-464), there is no silent fallback.

## What the code does for this case (no fault path found)

- Every request on the 4x8 mesh runs eager; there is no denoise trace for any length (also the 4 s clips), so
  "untraced shape" does not single this case out (`pipeline_minimax_h3.py:357, 4783, 1110`).
- Attention is dense (`ring_joint_scaled_dot_product_attention`) for all three cases: Sol sparse attention is off on
  the dynamic path and has no table entry for video or audio reference jobs (`policy.py:322-332`).
- One forward per step, no CFG (`pipeline_minimax_h3.py:5068`); per-step uploads are scalars only (4960-5017).
- References are encoded once per request (`references.py:223-296`), not per step.
- Default is dynamic length (pad to 256 rows); the ladder is the backup (`MINIMAX_H3_DYNAMIC_LENGTH=0`, 564-565).
  Which one the serving box ran is not known to us (log line `denoise path:`).

## Prediction

Rows we hold (dense, 1344x768, 32 chips, blx04): 10 s Flash first+last 2.225 s at N 77,690, attention 1.476 of
2.206 s (67%); 15 s Flash 4.33-4.41 s, attention 3.355 of 4.399 s (76%) (task #1491, task #1629). Attention grew
2.27x for 1.46x the rows (exponent 2.17), the rest 1.43x (linear). Ref2va 15 s with 5 pictures: 4.03 s dense
(task #1007), 3.93-4.07 s served (task #851). No 13 s row and no video or audio reference row on record.

From the relayed picture row (4.2 s at 101k rows; attention share 72-76%):

| to N | exponent 2.0 | exponent 2.17 |
| --- | --- | --- |
| 212,480 (dynamic, full-length reference) | 15.9-16.3 s | 17.7-18.2 s |
| 240,640 from 106,496 (ladder) | 18.1-18.6 s | 20.4-21.0 s |
| about 137,000 (5 s reference) | 7.2-7.3 s | 7.5-7.6 s |

Measured 16.8 s is inside the dynamic row and 7-20% under the ladder row: within 25% either way.
Solving back, 16.8 s means N of about 207,000-218,000: a reference as long as the clip.
Our faster 10Eros/Mystic rows (0.68 s at 4 s, 1.88 s at 10 s, 3.34 s at 15 s; task #1065, task #864, task #1007)
predict 9.7-12.1 s at these N, but the served HyperFlow rows (0.9 s at 4 s, 4.2 s at 13 s + picture) already sit
30-40% above that family (base-H3 weights at 10 s: 2.23 s against 1.88 s). That is a separate, smaller open point.

## reconcile

8 x 16.8 = 134.4 s of about 171 s; 36.6 s is outside the steps. Our records hold only 2-4 s of it for 10-15 s
clips without a video reference (15 s Flash: text 0.50, picture encode 0.16, audio 0.07, decode 1.90, rest 0.14;
ref2va set-up 0.9-1.2 s). The other 33 s or so is not measured by us. Most likely once per request: the VAE
encode of the 328-frame reference video (the pipeline can build that VAE on the host, `pipeline_minimax_h3.py:2551`),
the Qwen3-VL pass over about 14,000 vision rows (1986), the audio reference encode and the upload of the condition
rows. task #1308 and task #1309 found the video-reference encode out of memory after the float32 encoder change;
the 8 s video + audio device check proposed there has no record of running. Stage split asked of sulphur.

## gap

Clip now: about 171 s. The token count predicts 8 x 16-18 = 128-146 s of steps (measured 134 s) plus the
unmeasured 37 s. Open cuts, all estimates, none measured:

| cut | seconds a 13 s clip | risk |
| --- | --- | --- |
| Sol sparse attention for video/audio reference jobs (no entry today; task #979, task #997) | about 35 (15 s ref2va with pictures: 4.03 to 2.98-3.00 s, -26%, task #1007) | changes the picture: a proposal; check = same-seed pairs and the background-stability row against dense |
| ladder padding, only if serving runs `MINIMAX_H3_DYNAMIC_LENGTH=0` (212k padded to 240,640) | 20-27 | dynamic length is a serving switch with history (sign-text wobble check); same-noise pair first. 0 if serving is already dynamic, which 16.8 s suggests |
| the 33 s outside the steps (reference encode, if on the host CPU) | up to about 30 | not sized until the stage split is read |
| shorter reference (request side: a 5 s reference is about 137k rows, 7 s a step) | about 75-80 | the model sees less of the reference; the authors do not cap below the clip length; a product choice |

No cut from tracing (nothing is traced on 4x8) and none from CFG (one forward a step already). Reusing the
reference rows across steps (a key/value cache) is not in the authors' code: a design study, not a quick cut.
Gap left after the first three, if all held: about 171 - 35 - 30 = about 105 s (dynamic) for this request shape.

## ab-check

No profile bucket was measured in this task. Earlier A/Bs of the same stage set beside the estimate: Sol against
dense on 15 s ref2va, 4.03 to 2.98-3.00 s a step (task #1007); attention share 67% at 10 s and 76% at 15 s
(task #1491). No earlier A/B of a video or audio reference exists; nothing to reconcile.

## sources

- MiniMax-H3 card and code: https://huggingface.co/MiniMaxAI/MiniMax-H3 , https://github.com/MiniMax-AI/MiniMax-H3 ;
  diffusers modular pipeline at abc5e9bf (`modular_pipelines/minimax_h3/packing_ref2va.py:22,83-86,654-712`,
  `before_encoder.py:306-309`, `denoise.py:99-176`). No paper for H3 or HyperFlow.
- HyperFlow: https://huggingface.co/VideoRebirthAI/hyperflow , https://github.com/Video-Rebirth/hyperflow ;
  Flash: https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash .
- The authors do the same as our tree: reference video at 24 fps, cut to the generated frame count, not thinned;
  same sequence, full self-attention; no reference cache; limits 9 pictures, 3 videos, 3 audios, 12 in all.
- Vendor claims (theirs, not checked by us): Flash card, RTX 5090, 5.2 s / 15 s clips: no reference 92 / 551 s,
  2 pictures 266 / 914 s, picture + 5.2 s video + audio 503 / 1,318 s (5.5x / 2.4x). SGLang cookbook, one H200, 5 s:
  text 37 s, references (2 pictures + 1 video) 260 s, "Most of the ref2va time goes to its long packed sequence"
  (https://docs.sglang.io/cookbook/diffusion/MiniMax/MiniMax-H3). A 4x step with a video reference is what they see too.

## model card

Card: 4-15 s output, 24 fps, 768 short side, reference videos 2-15 s each and 15 s in all. HyperFlow: 8 forwards
fixed, shifts 12/3, one pass, no upscaler, Sol attention optional and off by default. We run: 8 forwards, dense,
one pass, references not capped below the clip length. The user's request is inside the card's limits.

## Not done, and why

- No device job: the verdict hangs on one fact the serving log holds (reference length), not on a run. The
  serving log is not readable from here (`/home/smarton/ltx-server.log` absent, `journalctl -u ltx-host` empty).
- Next step: fold sulphur's answer to note 14d8f81e1748db4f in: `packed sequence N -> bucket M`, `denoise path:`,
  `denoise breakdown:` and the stage split of the 171 s.
