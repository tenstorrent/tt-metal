# Task 1558: Flash pan step once a second, weights or our port

State: done in run 5974 (2026-12-08, 22:49 to about 23:10 EST). Nothing is running, nothing is detached, no machine
was touched but blx04's CPUs (reads only). No render was made: nothing of ours was started or written on
yyz2-c31u02, and no machine-change entry exists because no change was made.

## Verdict: weights

The once-a-second doubled pan step is in the authors' model as published, not in our port. The authors' own Flash
code, run in float32 on CPUs, steps at the same three frames by the same amount as our device clip.

Reference: the authors' Flash code (github Video-Rebirth/hyperflow-h3-flash at dc67ea77de77), weights `fl2va_bf16`
run in float32, the whole pipeline theirs (text encoder, 6 forwards, VAE decode, export), CPUs of yyz2-c28u02
(28 threads, torch 2.14.0+cpu, diffusers 0.40.0, 195 min), task 1446's render: the "mo" sideways tracking-shot
prompt (`/home/smarton/fasth3/data/t1446/in/mo-prompt.txt`, sha256 30290e69f342cc43...), seed 44, 124 frames
(5 s), 1344x768, text alone. Its start noise equals that of task 1445's device twin.

| clip | code | precision, hardware | seed | frames | size | median step (px) | long-step frames | ratio (phase corr.) | ratio (template) | fold by 24: top phase, median r |
|---|---|---|---|---|---|---|---|---|---|---|
| A32, lossless frames | authors' Flash code | float32, CPUs of yyz2-c28u02 | 44 | 124 | 1344x768 | 10.13 | 60, 84, 108 | 2.11, 2.03, 1.95 | 2.1, 2.0, 2.1 | 12, 1.494 (next 1.028) |
| A32exp, the authors' own export | authors' Flash code | float32, CPUs of yyz2-c28u02 | 44 | 124 | 1344x768 | 10.14 | 60, 84, 108 | 2.15, 2.03, 1.95 | 2.1, 2.0, 2.1 | not run |
| D1445, device twin (same start noise) | our port | bf16, blx04 device | 44 | 124 | 1344x768 | 10.72 | 60, 84, 108 | 2.06, 2.03, 1.99 | 2.0, 2.09, 1.91 | 12, 1.509 (next 1.032) |
| D1526, device (task 1553's FLmo124, speed defaults on) | our port | bf16, blx04 device | 44 | 124 | 1344x768 | 10.38 | 60, 84, 108 | 1.99, 2.02, 1.88 | 1.9, 2.09, 1.82 | 12, 1.465 (next 1.024) |

Long = a frame step over 1.6 times the median of its 12 neighbours each side (task 1553's step1553.py). Step into
frame 59 / 60 / 61: authors' code 10.1 / 21.4 / 10.0 px, device twin 10.1 / 21.1 / 10.0 px. No long step before
frame 60 on any of the four. By the rule (RULE.txt): D has the step, A has it at the same frames, A's mean ratio 2.03
against D's 1.96 to 2.03, so 'weights'.

Clips: A32 `/home/smarton/fasth3/data/t1446/post-yyz2-c28u02-s44-124f-track/ref-s44-124f-track.mp4`, A32exp
`/home/smarton/fasth3/data/t1446/ref-yyz2-c28u02-s44-124f-track/authors-export.mp4`, D1445
`/home/smarton/fasth3/data/t1446/post-yyz2-c28u02-s44-124f-track/dev-124f.mp4`, D1526
`/home/smarton/fasth3/data/t1526/out/flashon-b5/flashon-b5-mos-n124-f6-t-s44.mp4`. Rows: `rows/step.txt`,
`rows/step.json`, `rows/fold.txt`, `rows/sheet.txt`.

## Added read: the step is already in the latents the authors' transformer hands to the decoder

`latstep1558.py` on the reference's saved `final-latents.pt` (24 channels, 37 latent frames, 48x84): the sideways
shift between successive latent frames is long (over 1.15 times its 6 neighbours each side; 1.25 expected for one
doubled picture step in four) at exactly three of 36 latent steps: into latent frames 18, 24 and 32 (1.38, 1.22,
1.34). Those hold picture frames 60-63, 81-84 and 107-110: each holds one of the three doubled steps. So the extra
travel is in the output of the authors' 6 forwards, not made by the VAE decode. It is a rough measure (raw latents,
phase correlation, single-frame latents at chunk starts read low); it is not part of the verdict rule and was made
after the verdict. The 1.15 was set before the run; the frame layout in its last printed line was corrected after
the first run (17 picture frames per 5 latents, not 4 per latent). Rows: `rows/latstep-A32.txt`.

## Not known

- The authors' own bf16 or INT8 on a GPU: the reference ran their code in float32 on CPUs. No bf16 render of a
  pan prompt exists (task 1536's bf16 CPU clip is the hedgehog start picture, seed 42).
- The 10 s (243-frame) shape under the authors' code: our device steps at 52, 76, ... 220 there; no CPU reference
  of that shape exists.
- Other seeds or prompts under the authors' code: one clip (seed 44, "mo"). On our device 13 of 13 text clips at
  10 s step (task 1553).
- Why once every 24 frames, why only from 2 s on, and whether the 6-step schedule or the weights make it (both the
  authors').

## Stop check (step 1)

Task 1536's seed-42 pair does not tell: the hedgehog start-picture clip has almost no travel (median step 0.12 px
on the authors' bf16 CPU clip, 0.24 px on the device twin). First line posted 22:50 EST: `render needed`. Then I
found task 1446's reference above (a pan prompt, the authors' code, 5 s), which the spec and task 1553's notes
(line 56: "No authors'-code CPU clip with a pan exists") had missed. The second `FIRST:` line (22:53 EST) replaces
the first: `weights`, no render.

## The reading rule

`RULE.txt` (sha256 in `RULE.sha256`), commit 3b0abbfdadda on fasth3-opt, committed 22:52:27 EST 12-08, before
step1553.py first ran on these clips (22:52:46 EST) and before any pair existed. Addendum, not an edit: the rule's
header says "Written 23:05 EST"; that time is wrong, the commit time is the true one. The rule names what I had
already seen when I wrote it (task 1553's tables, task 1536's hand-off, task 1446's frame-difference rows).

## Pairs (colour on top, its difference to the previous frame directly under it, authors' code left)

`/home/smarton/fasth3/private/flash/pan-step/`:
- `mo-s44-124f-authors-cpu-left-device-twin-right.mp4` and `...-quarter-speed.mp4` (device twin of task 1445)
- `mo-s44-124f-authors-cpu-left-device-right.mp4` and `...-quarter-speed.mp4` (device clip of task 1526)
- `sheet-frames-59-61-83-85.png`: centre crops of frames 59, 60, 61, 83, 84, 85 with the step written on each
- `step-per-frame.png`: the step of every frame, three clips on one plot
- `README.txt`: the table
Made by `pairs1558.sh` and `sheet1558.py`.

## LightX2V 10 s pan clip (step 4's side read)

None exists on blx04 (bounded finds under `/home/smarton/fasth3/data`): LightX2V 243-frame clips exist only for
the hedgehog start picture (tasks 1419, 1428). Not rendered: device submits are paused.

## Step 5

`/tmp/t1553_*.py` on blx04: none there (`ls` 22:58 EST 12-08), nothing to remove.

## Scratch

I used `/home/smarton/fasth3/data/t1558/` for the row files during the run, moved them to `rows/` here and removed
the folder.

## Note text for sulphur (the coordinator sends it)

Nothing to change on serving for this: the once-a-second step in HyperFlow Flash pan clips is the authors' model's
own, not our port. On text clips with a steady camera pan, Flash moves twice as far in one frame once a second,
from 2 s on (5 s clips: frames 60, 84, 108; 10 s clips: 52, 76, ... 220). The authors' own Flash code, run in
float32 on CPUs with the same prompt, seed and start noise (5 s, 1344x768), steps at the same frames by the same
amount (2.11, 2.03, 1.95 times the normal step against 2.06, 2.03, 1.99 on our device). No switch of ours changes
it (speed defaults on or off, export, decode). Start-picture clips with little camera travel do not show it.
LightX2V 4 was clean on its one 5 s pan clip. Pairs to look at:
/home/smarton/fasth3/private/flash/pan-step/ on blx04. Not checked: the authors' code at 10 s, and their bf16 on a
GPU. If users report a tick in Flash pans, this is it. [Authored by AI]

## Mitigation, as a question (no change made)

1. Leave it and say so where Flash is offered (my pick): no cost.
2. Report it to the authors (an issue on their GitHub with the pair and the numbers): the user's to send; the
   draft is below.
3. A host-side re-timing of our own (spread the extra travel over neighbouring frames at the known frames): not
   the authors' method, unmeasured, it would add host time to every clip and could smear clips without a pan; it
   would need its own task with device clips, and device submits are paused.

## Draft of the report to the authors (not sent; the user's to send or drop)

Title: Flash text-to-video: camera pan moves two frames' worth in one frame once a second (frames 60, 84, 108 of 124)

With your code at dc67ea77de77 and the `fl2va_bf16` weights (run in float32 on CPUs, torch 2.14.0+cpu, diffusers
0.40.0), a text-alone clip of a steady sideways tracking shot (seed 44, 124 frames, 1344x768, 6 steps) pans about
10 px a frame, but 21 px into frames 60, 84 and 108 (2.1, 2.0 and 1.95 times the neighbouring steps, measured by
phase correlation of successive frames). The first 2 s are even. The saved final latents show the same extra travel
at the three latent frames that hold those picture frames, so it comes before the VAE decode. A second
implementation of the transformer gives the same frames and sizes. At 243 frames we see it at frames 52, 76, ...
220 (that shape only with the second implementation). We have not run your bf16 or INT8 path on a GPU. Is this
known, and is there a setting that avoids it? We can share the clip and the per-frame numbers. [Authored by AI]
