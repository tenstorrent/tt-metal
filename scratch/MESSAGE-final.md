**Old Eros 10 s first+last-frame clip: a 3-forward request now runs in 7.5 s on the device (target 8.0 s) and is offered to sulphur for its own A/B, with one condition missed (head travel). Nothing tried makes the clip sharper. Nothing served changed.**

One scene throughout: hedgehog start + last picture, 10 s 1344x768, every arm from the same noise as the served clip, on blx04.

| | seeds | seconds a clip | fur detail, frames 8 / 24 / 120 | flicker against served: fur / leaves / sign text | seeds over the pose-jump line | what it misses |
|---|---|---|---|---|---|---|
| served: one pass, 4 forwards, nodes 0 8 16 24 32 | 10 | 9.54 | 1.16 / 1.39 / 1.25 | | 3 of 10 | |
| **3 forwards, nodes 0 8 24 32 (offered)** | 10 | 7.70; 7.50 with the 32 px decode | 1.14 / 1.36 / 1.28 | 0.90 / 0.98 / 0.97 | 1 of 10 | head travel on 7 of 10 seeds |
| 3 forwards, nodes 0 10 21 32 (withdrawn) | 10 | 7.63 | 1.14 / 1.32 / 1.29 | 0.93 / 1.05 / 1.07 | 3 of 10 | pose jump, leaves and sign-text flicker, head travel, background swim |
| two passes, five arms | 3 | 6.16 to 7.09 | 1.08 to 1.21 / 1.33 to 1.53 / 1.07 to 1.25 | fur 1.04 to 1.09, leaves 1.09 to 1.20 | seed 44 in every arm | flicker, pose jump, head duck |
| TT Console LightX2V | 3 | | 2.39 / 2.45 / 2.31 | | | |
| line to reach | | 8.0 or less | 2.09 / 2.15 / 2.01 | under 1.03 | none | |

Fur detail is perframe.py on the head window (BOX=100,330,320,240, MARGIN=16), read on the raw export.

- **Speed.** Served's own grid without its middle node (0 8 24 32) keeps served's first and last step and drops one forward: 7.70 s against served's 9.54 s (blx04 jobs 263 and 245), and 7.50 s with the 32 px decode tile overlap that served's request already has. That is 0.50 s under the target.
- **What it holds, on 10 seeds (42 to 51), conditions written before the job.** Pose jump: 1 seed over the line (51) against served's 3 (45, 48, 51). Flicker of still areas: 0.90, 0.98 and 0.97 of served's. Background swim: 0.92 of served's, highest seed 1.02 (limit 1.05). Head fur: within 0.04 of served's.
- **What it misses.** Head travel in frames 1 to 8: more than 1 px further than served's on 7 of 10 seeds (limit 3), by 2 to 15 px. The head ducks on fewer seeds than served's (4 against 7).
- **Offer.** As decided in advance, it went to sulphur as an option for its own A/B with the head-travel numbers. <OFFER>
- **Motion** (VBench dynamic_degree, limit: not lower than served's by more than 0.10). <MOTION>
- **What landed on ltx-rt.** Two small commits: old Eros's 3-forward request steps nodes 0 8 24 32 (<GRID>), and its 10 s 1344x768 first+last job decodes at 32 px tile overlap (<CELL>). Serving asks for it by sending num_inference_steps 4 instead of 5 on old Eros's file; while it sends 5, nothing served changes. Every 3-forward request on that file (text, start picture and reference jobs too) now steps this grid; only the 10 s 1344x768 first+last clip was measured. Head test on the landed tree (blx04 job 275): the plain request gives the measured arm's frames, and served's request gives the same frames as before. Earlier: the code that lets a file like old Eros run the refine pass (https://github.com/tenstorrent/tt-metal/commit/8f7435b421881cebe048b541a5cf432f2ea2b7d3), off unless a request asks for it.
- **Blur.** No arm moves it. Every one stays 0.7 to 1.0 under the line (TT Console minus 0.30), as served does. Old Eros's own card recipe at 8 steps is under it too (1.52 / 1.62 / 1.29, task #1315). The softness comes with this file, not with the 4-step plan, a missing refine forward or the step grid.
- **Not offered.** The tree's earlier 3-forward plan (nodes 0 10 21 32) missed four conditions on 10 seeds and was withdrawn at sulphur. Two passes (small pass, learned upscale, one full-size forward) are faster still but add fur and leaves flicker and a pose jump on seed 44 in every arm. The text-only prompt saves 0.14 to 0.21 s but its leaves and sign-text flicker read 1.041 and 1.034 with 3 forwards.
- **Where the seconds go** (forwards + set-up + text + picture + sound + decode + rest). Served: 4 x 1.922 = 7.69 + 0.02 + 0.09 + 0.17 + 0.39 + 1.10 + 0.08 = 9.54 s. Offered, 64 px decode: 3 x 1.886 = 5.66 + 0.02 + 0.09 + 0.17 + 0.39 + 1.29 + 0.09 = 7.70 s; with the 32 px decode the decode is 1.12 s and the clip 7.50 s.
- **Gap to 8.0 s.** Served is 1.54 s over (9.54 s in job 245; 8.83 s on a quiet host). With the offered request the clip is 0.50 s under. It takes effect only when sulphur sends it. Open cut beyond it: the text-only prompt, 0.14 to 0.21 s measured, not held.
- **Limits.** One scene. The look at the frames is an AI's, not a person's. Console's row is its own 3 clips; the two-pass rows have 3 seeds. Host load was 69 to 81 in the 10-seed jobs.
