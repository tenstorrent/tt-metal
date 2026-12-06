**Old Eros 10 s first+last-frame clip: nothing tried makes it sharper, and the one cut under 8.0 s that serving could send does not hold on 10 seeds. Nothing served changed.**

The question was whether two passes, or another cut, bring this clip to the blur line and under 8.0 s on the device. One scene throughout: hedgehog start + last picture, 10 s 1344x768, every arm from the same noise as the served clip, on blx04.

| | seeds | seconds a clip | fur detail, frames 8 / 24 / 120 | flicker against served: fur / leaves / sign text | seeds over the pose-jump line | what it misses |
|---|---|---|---|---|---|---|
| served: one pass, 4 forwards, nodes 0 8 16 24 32 | 10 | 9.54 | 1.16 / 1.39 / 1.25 | | 3 of 10 | |
| 3 forwards, nodes 0 10 21 32 | 10 | 7.63 | 1.14 / 1.32 / 1.29 | 0.93 / 1.05 / 1.07 | 3 of 10 | pose jump, leaves and sign-text flicker, head travel, background swim |
| 3 forwards, nodes 0 8 24 32 | 3 | 7.62 | 1.17 / 1.37 / 1.22 | 0.98 / 0.99 / 0.98 | 0 of 3 | head travel on 2 of 3 seeds |
| two passes, five arms | 3 | 6.16 to 7.09 | 1.08 to 1.21 / 1.33 to 1.53 / 1.07 to 1.25 | fur 1.04 to 1.09, leaves 1.09 to 1.20 | seed 44 in every arm | flicker, pose jump, head duck |
| TT Console LightX2V | 3 | | 2.39 / 2.45 / 2.31 | | | |
| line to reach | | 8.0 or less | 2.09 / 2.15 / 2.01 | under 1.03 | none | |

Fur detail is perframe.py on the head window (BOX=100,330,320,240, MARGIN=16), read on the raw export (x264 veryfast crf 17 from lossless frames). On seeds 42 to 44 alone served reads 1.18 / 1.45 / 1.14.

- **Blur.** No arm moves it. Every one stays 0.7 to 1.0 under the line (TT Console minus 0.30), as served does. Old Eros's own card recipe at 8 steps is under it too (1.52 / 1.62 / 1.29, task #1315). The softness comes with this file, not with the 4-step plan, a missing refine forward or the step grid.
- **Speed.** One forward fewer saves 1.91 s: 7.63 s against 9.54 s for served in the same job (blx04 job 245), 0.37 s under the target. On 10 seeds that request (nodes 0 10 21 32) misses four of the six conditions written before the job: 3 of 10 seeds are over the pose-jump line (44, 45, 51; served is over it on 45, 48, 51), leaves and sign-text flicker are 1.05 and 1.07 of served's (limit 1.03), the head travels further than served's on 5 seeds (limit 3), and the background swims more than 1.03 of served's on seeds 45 and 48 (1.043, 1.037). I had sent it to sulphur as an option on its 3-seed rows; with these rows I withdrew it. Sulphur had not started an A/B.
- **Closest arm.** Served's own grid without the middle node (0 8 24 32) keeps served's first and last step: 7.62 s, no pose jump, a little less flicker than served and a steadier background (0.90 of served's at most). On 3 seeds it misses one condition: the head travels further than served's on seeds 43 and 44 (limit 1 of 3). It has only 3 seeds, and serving has no request key for the nodes, so it would also need a small tree change. A 10-seed job is in the follow-ups; I started none, the order allowed one job.
- **Two passes** (small pass, learned upscale, one full-size forward) are faster still but add fur and leaves flicker and a pose jump on seed 44 in every arm. Not offered.
- **Text-only prompt.** With served's 4 forwards: fur flicker 0.76 of served's, no head duck, 0.21 s saved (9.12 against 9.33 s in that job). With 3 forwards: 7.49 s, fur 1.22 / 1.36 / 1.35, chest fur 1.03 / 1.21 / 1.34 against served's 1.06 / 1.33 / 1.01 (Console 1.91 / 2.64 / 1.60), but leaves and sign-text flicker 1.041 and 1.034. It does not reach the line either.
- **Decode.** A 3-forward request does not get the 32 px decode tile overlap that served's request has: 1.28 s against 1.10 s. With it the clip reads 7.46 s, and the frames match the plain decode at 45.9 dB or better (largest difference in an 8 px band 1.84 grey levels). Not landed, because no 3-forward arm passed.
- **Motion** (VBench dynamic_degree). <MOTION>
- **VBench, earlier arms.** The two-pass and text-only arms are within 0.007 of served on subject, background, imaging quality and motion smoothness. One two-pass arm (3 small + 1 full) loses motion: 0.33 against 0.67.
- **Where the seconds go** (forwards + set-up + text + picture + sound + decode + rest). Served: 4 x 1.922 = 7.69 + 0.02 + 0.09 + 0.17 + 0.39 + 1.10 + 0.08 = 9.54 s. Nodes 0 10 21 32: 3 x 1.885 = 5.66 + 0.02 + 0.02 + 0.17 + 0.40 + 1.28 + 0.09 = 7.63 s.
- **Gap to 8.0 s.** Served is 1.54 s over in this job (9.54 s; 8.83 s on a quiet host). Open cuts: one forward fewer, 1.91 s measured, quality not held on 10 seeds with the grid serving can send today; the decode overlap for that request, 0.18 s measured; the text-only prompt, 0.14 to 0.21 s measured. No cut is ready, so the gap stays 1.54 s.
- **What landed.** The code that lets a file like old Eros run the refine pass is on ltx-rt (https://github.com/tenstorrent/tt-metal/commit/8f7435b421881cebe048b541a5cf432f2ea2b7d3). It is off unless a request asks for it. HyperFlow 8 still gets no refine pass: files with step endpoints are refused.
- **Limits.** One scene. Only the first two rows have 10 seeds; Console's row is its own 3 clips. The look at the frames is an AI's, not a person's. Host load in the 10-seed job was 51 to 69.
