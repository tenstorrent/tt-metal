# Task 2051: Flash at 4 forwards, why the text clips flicker (records and saved states only)

State at 21:23 PST 2026-12-16: finished; the terminal reply went at 21:22 PST as note 51147528164e87c8 (request 780c68b11037966f) and result.json is written. No render, no device job, no CPU replay. The only new
numbers are two flicker scripts run on clips that were already saved (CPU, under `fasth3-cpu`).
Next step: none. Do not send the reply again (thread
5be02df7aeb2d8a3).

## Answer

The flicker at 4 forwards is the card's 4-forward recipe, not our port.

The authors' own code (commit dc67ea77de77, fp32 on CPU), on the same prompt (task 1801's cafe
text case st1), seed 42, the same start noise and the same text state, 4 s 1344x768, reads on
task 1801's own measure (`tt-project/t1700/flicker1634c.py`, key `on_own_mask`, the 4-forward
clip against its 6-forward twin):

| clips (4 forwards against 6 forwards, same code) | crf 23 | no codec loss |
| --- | --- | --- |
| authors' code, fp32 | 0.0035 -> 0.0219 = 6.24x | 0.1471 -> 0.2344 = 1.59x |
| authors' code, bf16 | 0.0035 -> 0.0233 = 6.62x | 0.1471 -> 0.2430 = 1.65x |
| our port on the device | 0.0111 -> 0.0446 = 4.03x | 0.1916 -> 0.2946 = 1.54x |

(grey levels, mean absolute luma change frame to frame on the clip's own stillest 10 % of pixels;
the line of task 1801 is at most 1.2x.) The authors' 6-forward clip at crf 23 sits at the codec's
skip floor (26848 pixels tie at zero change), so the 6.24x is inflated by that floor; the rows
with no codec loss are the clean ones: 1.59x for the authors, 1.54x for us.

A second measure (`tt-project/t1792/flick3-1792.py`, stillest 20 % of 16x16 blocks, frames
24-106), each clip on its own blocks, against the authors' fp32 6-forward clip:

| clip | crf 23 | no codec loss |
| --- | --- | --- |
| authors' fp32, 6 forwards | 0.043 (1.00x) | 0.413 (1.00x) |
| authors' fp32, 4 forwards | 0.063 (1.49x) | 0.534 (1.29x) |
| authors' bf16, 4 forwards | 0.068 (1.60x) | 0.549 (1.33x) |
| ours, 6 forwards | 0.051 (1.19x) | 0.449 (1.09x) |
| ours, 4 forwards | 0.106 (2.49x) | 0.596 (1.44x) |

Ours 4 against ours 6 on own blocks: 2.08x at crf 23, 1.33x with no codec loss (authors: 1.49x,
1.29x).

What does not fit the plain reading, said as it is:
- On the blocks that are still in all five clips, at crf 23, the authors' 4-forward clip reads
  1.04x its 6-forward clip and ours reads 1.49x; with no codec loss 1.13x and 1.13x.
- Our port sits above the authors' code at both step counts by about the same factor: with no
  codec loss 1.26x at 4 forwards and 1.30x at 6 (crf 23: 2.03x and 3.15x). That is a level offset
  of the port, not a 4-forward one. It is the known device excess (the ring attention op's
  product + softmax and HiFi2 matmuls, tasks 1843, 1874, 1876; owner ltx-rt-mac).
- An exact port at 4 forwards would still read 0.0219 at crf 23: about 2.0x our present
  6-forward twin (0.0111). No fix of the port brings 4 forwards under the 1.2x line on this clip.

Limits: one seed (42), one scene, a 4 s clip (32712 packed rows) and not the 10 s request of task
1801 (seeds 42-44). The measure reads a clip's own stillest area, so it cannot tell flicker from
content that is less still (the same holds for task 1801's rows).

## Records (step 2)

All on the project host under `/home/smarton/fasth3/data/flash-authors-ref/` (results page:
`/home/smarton/fasth3/private/flash-authors-ref/TABLE.md`).

| what | folder | marks |
| --- | --- | --- |
| authors' fp32, 4 forwards, text, seed 42 | `ref-text4-s42/` | final latents sha256 2b990aa6632b4434..., 148.1 min on 24 threads |
| authors' fp32, 6 forwards | `ref-text-s42/` | final latents sha256 d263071024d4f0c4..., 205.7 min |
| ours, 4 forwards (job t1792text4-1214005736, yyz2-c21u08, 16:57-16:59 PST 12-13) | `dev-text4-s42/` | frames sha256 53c5988628da5159..., tree 46dfa072d6a5, build a29b7b89691c, per-forward dumps f00-f03 |
| ours, 6 forwards | `dev-text-s42/` | per-forward dumps |
| start noise | `noise-text-s42/` | video sha256 205fdba9413a40ae... |
| text state | `text-text-s42/` | ours, fed to the authors' run |
| first+last, 4 and 6 forwards, both sides | `ref-fl4-s42/`, `ref-fl-s42/`, `dev-fl4-s42/`, `dev-fl-s42/` | |
| equal-encode clips (crf 23 and qp 0) | `bf16-flicker/` | sha256 below |
| per-forward and per-block rows | `rows/` | text4-forwards.txt, text-forwards.txt, t1843-*.txt |

Equal-encode clips read here (sha256): fp32-crf23.mp4 32ee406468f97342..., fp32six-crf23.mp4
ddf05feb6ce4182f..., bf16-crf23.mp4 f8e90880ba36ad7d..., ours-crf23.mp4 2201681d8557dea9...,
ourssix-crf23.mp4 6ce6039f77e6b234..., fp32-lossless.mp4 21c08b67165a1c9f...,
fp32six-lossless.mp4 58687a182e778c1c..., ours-lossless.mp4 0d3134eba03cb1e6...,
ourssix-lossless.mp4 d983f3133f4c17c9....

Not on record: the authors' code at 10 s 1344x768 or at seeds 43-44. Lost with yyz2-d30u08 and
yyz2-d35u02: the device job folders of tasks 1843 and 1874, the staged capture tree and the box
of the 4-forward first+last fp32 render; their rows were copied to the project host before.

## Bind table, our saved 4-forward run against the authors' (step 3)

| item | cell |
| --- | --- |
| checkpoint folder and config | same (fl2va_bf16, config.json sha256 c2bf235def9d9353...) |
| weights | same (the 6 BF16 shards, checked against one sha256 list on both sides; task 1911) |
| per-shard sha256 printed in each run's own record | not on record |
| raw grid | same (1.0, 0.681872, 0.205019, 0.036496, 0.0) |
| shifted video sigmas | same (largest gap 0.000000) |
| audio sigmas | same shift (3) in source; values not on record in our device row |
| step rule, generated rows | same (x + (r - t) * v, 0.00001 %) |
| pinned rows | none (text case) |
| guidance | same (none) |
| gate, dropped blocks | same (0.25, [6, 21, 22]) |
| attention | same (dense on all 4 forwards) |
| start noise | same (one noise in two layouts) |
| prompt and text state | same (prompt sha256 558b0278a1c39cfe...; our text state fed to the authors' run) |
| precision and arithmetic | differs: bf16 on the device, HiFi2 matmuls, ring attention op / fp32 on CPU (their bf16 run beside it) |
| source and build | differs: ltx-rt 46dfa072d6a5 on build a29b7b89691c / dc67ea77de77, diffusers 0.40.0, torch 2.14.0+cpu |
| forward-1 input | differs: bf16 of the noise (0.166 %) / fp32 noise |
| low-rank layers | differs: multiplied out to dense at load / not on record how the authors' loader keeps them |

No cell that differs is specific to 4 forwards.

## Earliest residual (step 4, from records; no replay)

Ours against the authors' fp32, text, seed 42:

| | forward 1 | forward 2 | forward 3 | forward 4 | final latent |
| --- | --- | --- | --- | --- | --- |
| 4 forwards, velocity rel err | 6.85 % | 38.94 % | 36.62 % | 41.11 % | 49.2 %, PCC 0.8757 |
| 6 forwards, velocity rel err | 6.83 % | 31.46 % | 38.21 % | 35.70 % | 48.0 %, PCC 0.8801 (after forward 6) |
| authors' bf16 against their fp32, 4 forwards | 2.92 % | 21.02 % | 25.49 % | 29.05 % | 31.0 %, PCC 0.9505 |

Forward 1 is at the 6-forward level (6.85 % against 6.83 %); the first departure inside it is
block 0 (2.75 % against 0.83 % for the bf16 control), in the ring attention op (task 1843).
Forward 2 is the first above the 6-forward level (38.9 % against 31.5 %). The authors' own bf16
run jumps at the same forward (2.9 % to 21.0 %), and the 4-forward grid takes a longer step
there (sigma 0.9626 to 0.7558; 6 forwards: 0.9827 to 0.9146). The final latent ends equally far
off at 4 and at 6 forwards. So the residuals show no place where 4 forwards leaves 6 forwards on
our port alone.

## Candidate to widen (listed, not proposed, no follow-up)

Seeds 43 and 44 of the same clip: the authors' fp32 4-forward and 6-forward text clips at 4 s on
yyz2-c31u02 (148 and 206 min each at 24 threads, several times that at 8 threads), one device
job of about 107 s per seed for our twins, then the two flicker scripts (under a minute each).

## Speed (records, task 2046)

Flash at 4 forwards, dense: 9.79 s text, 11.19 s voice for the 10 s clip; target 8.0 s; gap
1.79 s and 3.19 s. At 6 forwards 13.95 s and 15.40 s. Open cuts: byte-equal levers together about
0.5-1.0 s (estimated); factored ff1 + to_qkv 0.54 s text / 0.69 s first+last (measured, shelved
on picture lines, tasks 1634 and 1669); sparse forwards 2-4 reach 7.46 / 8.47 s but read
11.7-15.7x on text flicker (rejected). Nothing here changes a clip time.

## Files

`rows/four-vs-six-{crf23,lossless}.{txt,json}`: flick3-1792.py on the five clips.
`rows/f1634c-*.{json,log}`: flicker1634c.py, base -> arm as the file name says.
