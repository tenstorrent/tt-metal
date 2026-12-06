> Superseded 12-06 00:58 PST: the final chat message is MESSAGE.md (cut-arm rows added); the result.json field notes below still hold.

# task 1388: draft of the final hand-off (fill the VBench lines, then copy into result.json)

## message (posted to the chat as is)

**Old Eros 10 s first+last-frame clip with two passes: faster, not sharper.**

Two passes (a small pass, the learned upscale, then one full-size forward from sigma 0.28) bring the clip under 8.0 s, but they do not bring it toward the blur line, and they add flicker and a pose jump. By the rules written before any clip, all five two-pass arms miss (A and B, then D, F and G, which the coordinator added at 21:55 PST), so no 10-seed job ran, no two-pass recipe went to sulphur and no default changed.

Hedgehog start + last picture, 10 s 1344x768, seeds 42/43/44, blx04 jobs 179 (served, A, B, C) and 209 (D, F, G). Every arm starts from the same noise and changes one thing against the tree's served request. "Served" is this job's own clips.

| arm | seconds a clip | fur detail, head window, frames 8 / 24 / 120 | fur flicker against served | leaves flicker against served | fur flicker per unit of detail | seeds where the head ducks | pose jump |
|---|---|---|---|---|---|---|---|
| served: one pass, 4 forwards | 9.33 | 1.18 / 1.45 / 1.14 | 1.00 | 1.00 | 1.10 | 1 of 3 | none |
| A: 3 small + 1 full | 6.75 | 1.21 / 1.46 / 1.13 | 1.08 | 1.20 | 1.18 | 2 of 3 | seed 44 |
| B: 4 small + 1 full | 7.09 | 1.11 / 1.38 / 1.07 | 1.07 | 1.14 | 1.23 | 3 of 3 | seed 44 |
| C: one pass, prompt as text alone | 9.12 | 1.34 / 1.41 / 1.33 | 0.76 | 0.99 | 0.77 | 0 of 3 | none |
| D: A + prompt as text alone | 6.34 | 1.08 / 1.53 / 1.15 | 1.05 | 1.16 | 1.16 | 3 of 3 | seed 44 |
| F: 3 small + 1 full from node 24 (sigma 0.80) | 6.49 | 1.14 / 1.33 / 1.11 | 1.09 | 1.15 | 1.26 | 3 of 3 | seed 44 |
| G: F + prompt as text alone | 6.16 | 1.18 / 1.46 / 1.25 | 1.04 | 1.09 | 1.10 | 3 of 3 | seeds 42, 44 |
| TT Console | | 2.39 / 2.45 / 2.31 | | | 0.87 | | |
| line to reach | 8.0 or less | 2.09 / 2.15 / 2.01 | under 1.03 | under 1.03 | | no more than served | none |

- **Softness.** One more full-size forward at low sigma adds no fur detail on old Eros: A is level with served, B a little under, both 0.7 to 1.0 under the line. The card's own 8 steps read 1.52 / 1.62 / 1.29 in task #1315, also under the line. So neither a refine forward nor more steps gets this file to 1.9 or better at frames 8 to 120 on this scene.
- **Speed.** A saves 2.58 s and B 2.24 s a clip, but they fail the quality rows, so they are not cuts to serve. C saves 0.21 s with less fur flicker and no head duck; it misses one line, fur detail at frame 24, by 0.04 (it gains 0.16 and 0.19 at frames 8 and 120). C leaves the clip 1.12 s over 8.0 s. Served read 9.33 s in this job (host load 50 to 77) against 8.84 s on record.
- **Other rows.** Raw brightness against the start picture: served -4.3 / -4.5 / -4.7 grey levels, A -1.8 / -1.8 / -2.4, B -1.6 / -1.8 / -2.2, C -4.1 / -4.4 / -4.4, TT Console -0.8 / -1.2 / -1.1; as served all arms are within 0.7. Background swim against served: A 0.86, B 0.84, C 0.97 (none swims). Last frame against the last picture: served 31.9 dB, A 31.0, B 31.2, C 32.0. Chest fur: served 1.06 / 1.33 / 1.01, A 1.09 / 1.48 / 1.28, B 1.14 / 1.51 / 1.16, C 1.08 / 1.09 / 1.18, TT Console 1.91 / 2.64 / 1.60.
- **Arms D, F, G.** The text-only prompt does not remove the pose jump of the two-pass arms, and moving the full forward up to node 24 adds sign-text flicker (F 1.33, G 1.12 against served) and background swim (F up to 1.06, G up to 1.15 of served's; D 0.92). Each ducks its head on 3 of 3 seeds (served 1) and misses three or four of the six conditions for a 10-seed job; all three are fast (6.2 to 6.5 s, host load about 100 against 50 to 77 for served's job). F needed no code change: request keys alone give it. Chest fur: D 1.03 / 1.30 / 1.44, F 1.09 / 1.36 / 1.03, G 1.02 / 1.22 / 1.48. Last frame: D 31.0 dB, F 31.0, G 31.1. Seed 44's face at frames 4 to 7 (an AI look): served opens its mouth step by step; D, F and G go from closed or half-closed eyes to open eyes and a smile in one frame step.
- **VBench.** <FILL: per arm, the dimensions and whether any is more than 0.01 under served (0.10 for dynamic_degree)>
- **What landed.** The code that lets a file like old Eros run the refine pass is on ltx-rt (https://github.com/tenstorrent/tt-metal/commit/8f7435b421881cebe048b541a5cf432f2ea2b7d3). It is off unless a request asks for it; nothing served changes (the ErosMax two-pass clip of seed 42 is the same before and after by latent and frame hash).
- **HyperFlow 8.** The same code does not give it two passes: files with step endpoints are still refused a refine pass. They would need endpoints for the refine schedule and a device check this task was not allowed to run.
- **Limits.** One scene, 3 seeds, 2 timed clips an arm; the side-by-side look is an AI's, not a person's. The two-pass arms decode without the tree's 32 px tile overlap, which leaves about 0.17 s on the table for them.

Tables: /home/smarton/fasth3/private/blur-olderos/twopass/TABLE-a31.txt, TABLE-b41.txt, TABLE-tx.txt, TABLE-a31t.txt (D), TABLE-f24.txt (F), TABLE-f24t.txt (G) and CHEST-*.txt. Side-by-side pairs (served left, arm right, raw and as served): /home/smarton/fasth3/private/blur-olderos/twopass/pairs/. 2x crops: crops/ beside them.

## result.json fields (final)

- status done; outcome landed; cells: premise, code, cpu-tests, rule-first, arm-3p1-3seeds, arm-4p1-3seeds,
  arm-textonly-3seeds, vbench, pairs, landed, hand-off; cells_unrunnable: best-arm-10seeds (RULE-2P line 2:
  both two-pass arms miss (a),(b),(c),(f) lines, so rows go to the coordinator before any 10-seed job).
- self_check: new test `test_the_refine_pass_of_a_file_with_pdd_heads_steps_through_its_own_nodes` fails on base
  2e9396fa9340 with `ValueError: MINIMAX_H3_REFINE_STEPS: no refine pass for a file with PDD heads or step
  endpoints` (1 failed in 0.63s); 5 pass on head (state/runs/4994/out/clip-4.log); ttp checks --target
  origin/ltx-rt: 4 checks passed on 8f7435b42188; ponytail pass on that head.
- helpers reused: comfy_h3.pdd_plan, refine_sigmas. why this size: +31/-6 code, +36/-6 tests (67 added lines).
- verdict: first pass against served A 23.3 dB / PCC 0.925, B 23.0 / 0.920, C 24.6 / 0.943: a miss, reported
  (another step grid; C another prompt). VBench <FILL>. Look: AI's.
- background: bgstab ratio arm/served A 0.857 (max 0.950), B 0.839 (0.908), C 0.966 (1.001): no swim.
- export: x264 veryfast crf 17 mbtree=0 from lossless frames (raw) and as served beside it; same BOX/MARGIN.
- rule-first: RULE-2P.txt 20:48 PST 12-05 before any clip; arm C line added 21:27 PST before its numbers;
  sha256 6b53ef982519d78292243a6c8ba7a8906a8ec390f14abdc1cdb0e04c9e26f2a0.
- reconcile (forwards + set-up + text + picture + sound + decode + residue = clip):
  sv 4 x 1.888 = 7.55 + 0.02 + 0.02 + 0.17 + 0.38 + 1.11 + 0.09 = 9.33
  A 3 x 0.675 + 2.442 = 4.47 + 0.02 + 0.22 + 0.30 + 0.38 + 1.28 + 0.08 = 6.75
  B 4 x 0.666 + 2.360 = 5.02 + 0.02 + 0.02 + 0.29 + 0.40 + 1.28 + 0.06 = 7.09
  C 4 x 1.830 = 7.32 + 0.02 + 0.10 + 0.17 + 0.35 + 1.11 + 0.06 = 9.12
  the refine forward holds about 0.55 / 0.47 s of set-up over a steady 1.888 s full forward.
- gap: served 9.33 s here (8.84 s on record) against 8.0 s: +1.33 s (+0.84 s). Open cuts: text-only prompt
  0.21 s measured (misses (d) by 0.04 at frame 24); two passes 2.24-2.58 s measured but fail quality rows;
  inside two passes: decode overlap 0.17 s, refine set-up about 0.5 s (estimates). Gap left with C: 1.12 s.
  No fasth3-gap-row: nothing served got faster.
- model card: old Eros's contract is 8 Euler steps on nodes 0 4 ... 32 at shift 12; serving runs 4 (nodes
  0 8 16 24 32); the refine forward steps node 31 -> 32 (sigma 0.279) of the same grid.
- sources: tables above; blx04 jobs 179, 183, 185; RULE-GRID10.txt sha256 15dde267...; task 1315 (8-step row);
  task 1357 (served latents equal: s42 f072d254ebf698ac, s43 f00be2e40b5193c4, s44 9ec7b600811ffa21).
- context_gaps: REFINE_DENOISE must be 0.1 to get sigma 0.28 (default 0.3 picks node 26, sigma 0.73);
  serving's /home/sulphur/models/q7/q7a.safetensors is gone since 12-05 18:02 PST (same weights loaded from
  /home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors, proven by equal latents);
  decode changed since task 1357's tree (97b1dfc1ca7c), so served was re-rendered here; the policy's 32 px
  overlap key does not match a two-pass request; noise_sha256[0] is the full-size draw.
- arms2: note `ROWS olderos-2p-arms2` posted 22:48 PST 12-05 (text: state/runs/5010/note-arms2.txt). Six conditions:
  D misses i ii iii; F and G miss i ii iii iv. cells arms2-3seeds done; best-arm-10seeds unrunnable (no arm qualifies).
  reconcile D 3 x 0.655 + 2.255 = 4.22 + 0.01 + 0.10 + 0.28 + 0.37 + 1.28 + 0.08 = 6.34; F 3 x 0.661 + 2.258 = 4.24 + 0.02
  + 0.21 + 0.28 + 0.37 + 1.29 + 0.07 = 6.49; G 3 x 0.629 + 2.246 = 4.13 + 0.02 + 0.00 + 0.28 + 0.39 + 1.28 + 0.06 = 6.16.
  Sulphur note ff434fb0edb51947 went out about 22:29 PST (the progress note says 22:33). Spend: $28.48 before run 5010.
  TABLE quirk: line (b)'s 'seen on the sheets and missed by the measure' lists every seed the look saw, also ones the measure caught.
- followups: (0) old Eros text-only tree default (if arm C's note goes out); 0.17 s decode overlap only if an arm goes to sulphur (none does); (1) upstream: `ttp note "landed: <sha>"` checks the task branch head, not the named sha, so a
  notes commit on top records "not landed"; (2) old Eros text-only prompt on seeds 42-51 with VBench to settle
  line (d) (coordinator's call); nothing default-on.
