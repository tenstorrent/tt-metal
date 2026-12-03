# Task 1177, step 5: a CPU reference of Sulphur 3 at full steps, sized on paper (nothing was started)

Written 16:45 PST 2026-12-02. The run sized: Sulphur 3, 50 steps (49 forwards), 448x256, 22 frames (0.9 s, 7 latent
frames), fp32, 4 threads at nice 19 on cores 16-23 through `fasth3-cpu`, the hedgehog start frame, seed 44.

## Answer

It fits under 6 h: about 4 h (3.8 to 4.3 h) and about 136 GB of memory, by either route, if a step is one model
call (no guidance), which is how the tree runs Sulphur 3 at 50 steps and how task 1166 ran its ComfyUI reference.
Sulphur 3's card names no sampler, step count or guidance (task 1140's reading, on its page), so the recipe is base
H3's at full steps: Euler, shifts 12 video / 3 audio, one model call a step. A recipe with guidance as two model calls
a step would double the time to about 8 h and would not fit.

## The numbers it rests on (all measured on blx04, none by this task)

| Route | Measured run | Per forward | Whole run |
| --- | --- | --- | --- |
| ComfyUI, 22 frames at 448x256 | task 1166, the full ErosMax file (the same H3 network), 49 forwards, done 15:55 PST 12-02 (`tt-project/t1166/NOTES.md`) | 273 s on average (13,399 s for 49), about 299 s early in the run | 3 h 52 min from start (12:03 PST) to end (15:55 PST), decode 216 s |
| ComfyUI, 107 frames at 448x256 | task 1125 (`/home/smarton/fasth3/private/full-steps/SIZING.txt`) | 17 to 24 min | 13.9 to 19.6 h for 49 forwards: over 6 h |
| The official Diffusers pipeline, 124 frames at 448x256 | task 1140, Sulphur 3's folder copy + LightX2V (`/home/smarton/fasth3/data/t1140/ref-s3lx-ex4/progress.jsonl`) | 995 to 1,134 s | 63.9 min for 4 forwards: text conditioning 94 s, decode and export about 620 s |

- ComfyUI route for Sulphur 3 (`/home/smarton/models/sulphur-3/s3.safetensors`, the layout ComfyUI reads): the same
  network and length as task 1166's run, so 49 x 273 to 299 s = 3.7 to 4.1 h, plus load, text and decode (about
  10 min): 3.9 to 4.3 h. The spec's 293 s a forward gives 4.0 h + 10 min.
- Diffusers route (`/home/smarton/models/sulphur-3/h3-layout`): no run of this code at 22 frames exists. On ComfyUI the
  time a forward went down in step with the number of latent frames (107 frames: 17 to 24 min; 22 frames: 273 to 299 s,
  the same ratio as 7 to 32 latent frames). The same ratio on the Diffusers numbers (8 of 38 latent frames with the
  start frame's) gives 210 to 240 s a forward; I would plan with ComfyUI's 273 to 299 s as the upper end: 49 forwards
  in 2.9 to 4.1 h, plus text conditioning (94 s), load and a short decode: 3.0 to 4.3 h.
- Memory: a run holds about 136 GB (`tt-project/t1124/refrun.sh`: "blx04 has 566 GB and no swap, and a run holds
  136 GB"); the fp32 weights make up most of it, so the short clip does not lower it. The earlier runs start only with
  140 GB + 100 GB of headroom available and end themselves under 40 GB available. At 16:41 PST 374 GB were available,
  so one such run fits; two at once do not leave the headroom.
- One process, 4 threads: it takes one task's `fasth3-cpu` place for the whole 4 h.

## What a 22-frame reference can and cannot show

- It can show softness, blobs and colour of single frames, and the first frames' sharpness against the start picture.
- It cannot show what this task's rows are about: the scene cut at frame 104 or 114, flicker over seconds, the
  brightening over frames 4 to 8 of the 10 s clip at 1344x768, or the banner changing after frame 100.
- The tree refuses clips under 107 frames, so a device twin of a 22-frame reference needs a driver that lets the
  reference's length past that check, as task 1166's fixed driver does.
- A reference at the served length is out of reach on CPU: 107 frames already take 13.9 to 19.6 h.

## Not checked

- Whether the Diffusers pipeline's own default at 50 steps adds a second model call a step (guidance): the run must
  set the tree's recipe (49 forwards, shifts 12/3, one model call a step, as the records of the 50-step clips show)
  and count its forwards in the first minutes.
- The card itself was not re-read in this task; the line above on it is task 1140's.
