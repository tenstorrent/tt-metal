# Task 2019: the pass / miss rule for HyperFlow 8 with faster matmul and pin settings

Written 16:03 PST 12-16 before any clip of this task exists; never rewritten (message id 1701). Order: message id 6872.
The lines and bars are those of the same-noise rule of tasks 1971 and 1994 (t1971/NOTES.md lines 342-359), unchanged;
the reference is arm A in place of their 8 + 3.

## Arms (the switches are read at the model's build: one model load per arm, same noise, same request)

- A (cell hfA): HyperFlow 8 as served. None of the four matmul keys set: HiFi2 matmuls, accurate pins.
- B (cell hfB): ErosMax's served settings: MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced
  MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi.
- C (cell hfC): LoFi in feed-forward only: MINIMAX_H3_FF_UP_MM_FIDELITY=lofi.
- C2 (cell hfC2, the coordinator's update of 15:52 PST): MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_AGMM_MODE=balanced,
  attention as served. B against C2 isolates LoFi attention, C2 against C the pins, C against A the feed-forward.

## Cell judged first

HyperFlow 8 forwards (the adapter's own grid, serving's num_inference_steps=9), 10 s (243 frames) 1344x768, start picture,
sound kept, Euler, as serving sends it (MINIMAX_H3_PROMPT_KEYFRAMES=1, shifts 12.0 / 3.0, no low-res pass, dynamic length
off, no VAE tile overlap key). Scenes: ex4 (the hedgehog start picture, still camera, two speakers) and home (a still
webcam scene, one speaker). Seeds 42, 43, 44. Box yyz2-c21u08 through its broker. A verdict is per scene and arm; a
default goes only to cells that were judged.

## Lines and bars (arm = B, C or C2; all against arm A from the same noise)

- VBench (device backend): arm's mean of each dimension not below A's mean by more than A's seed SD; a line within 0.002
  of its bar is rescored on CPU.
- Background swim: ratio arm / A per seed inside 1 +- twice A's seed spread (SD / mean), never over 1.25.
- Still-pixel flicker on a common mask: arm's value per seed not above A's by more than A's seed SD.
- Detail and hair band at frames 0 / 8 / 24 / 120 against the start picture: arm not below A by more than A's seed spread.
- Luma at frames 0 / 8 / 24 / 120 against the start picture (raw clips): arm's offset not larger than A's by more than
  A's seed SD.
- Head shift in frames 1-8: arm's largest luma shift against frame 0 not above A's by more than 1.0 grey level.
- Sound, by its own quality: loudness within 1 LU of A's per seed, no new clipping; noise floor and side against mid
  reported for A and the arm alike; the speech is there where the prompt has speech.
- Look: worst frame of each pair and 2x crops: no seam, tile edge, banding, smear or artifact that A lacks; visibly
  softer texture at 2x is a miss. A frame-difference video on still regions sits under its colour video.
- PSNR / PCC / audio cosine against A: first pass only (a miss here is a row, not a drop).

An arm passes a scene when on seeds 42-44 no line misses on more than one seed, no miss is at 1.5 times its bar or more,
the background stays inside its limits, and the look passes on each seed. A flicker miss nearly twice the bar is not a
letter miss (message 6722). 'A speed gain that makes the background swim does not ship.' (message id 1532)
A miss goes to the user as rows with playable side-by-side pairs (A left, arm right), never as a landing.
Order of reading (update of 15:52 PST): flicker and background first, per arm, naming the setting that breaks them.
Landing: B if it holds; else the best arm that holds (C2, else C); else nothing. No further arm is proposed here.

## What the records say about these settings on HyperFlow (before this task)

- Accurate pins on HyperFlow come from commit 048cb852138d (11-28, task 769): a checkpoint that is not pruned gets
  ACCURATE because BALANCED pins 'were only checked on the pruned (10Eros) checkpoints': not checked, not judged worse.
- HiFi2 on HyperFlow is the tree default for qkv, feed-forward-up and ring SDPA; no commit chose it on HyperFlow rows.
- HyperFlow was never judged with LoFi attention, LoFi feed-forward or balanced pins (t1150/NOTES.md:19-23; no HyperFlow
  row in private/four-defaults/TABLE.txt).
- Nearest rows: task 1150, ErosMax 8 forwards seed 44, fast against precise: detail f24 / f120 0.844 / 0.910 against
  0.938 / 1.002, static text / leaves flicker 0.498 / 0.358 against 0.358 / 0.266, 1.808 against 2.298 s a forward (ring
  SDPA 0.35 s, pins 0.05, feed-forward-up 0.04, qkv 0.02). Task 1586, LightX2V first + last with LoFi ring matmuls:
  flicker 2.58x / 3.28x of as served, a fail. Task 1200: accurate pins alone bit-identical on Sulphur 3 + HyperFlow.
  The code's own comment (transformer_block_minimax_h3.py:174): LoFi SDPA gives 'slightly softer fine detail'.
- Seconds on record (task 2010, yyz2-c21u08 job 325, text clips, clean): A 2.195 s a forward, clip 19.02 s; B 1.716 s,
  clip 15.21 s: 3.81 s a clip. Estimates: C about 0.3 s a clip, C2 about 0.7 s.

## Jobs

J1 = arms A and B, J2 = arms C and C2 plus timed arm A clips (seconds are compared only inside one job). Each arm:
2 scenes x 3 seeds, clips exported (mp4 with sound, raw luma at frames 0 / 8 / 24 / 120 / 242, raw sound); the first clip
of each model load is not timed. At most 600 s a job; a job that runs out is sent again with the same tag and resumes.
