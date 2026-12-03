# t1273 notes (o426: alley plants under the moving camera, CPU only)

- Rule written first, 13:51 PST 12-03: /home/smarton/fasth3/private/full-steps/plants/RULE-PLANTS.txt
  sha256 d17902c28bad9f1a550ceef0bb72a76ff22d4e65719fd54bcdc19060cdd3dcac (read-only; never rewritten).
- Arms and clips: see the rule. Sulphur 3 on the ltx-rt tip has no 10 s alley clip on disk (tip job 331 was
  the hedgehog only); SD and SA (ltx-rt b6a097564b9a) are extra arms, labelled as not the tip.
- Script: tt-project/t1273/plants1273.py (stills, measure, table), run through tt-project/harness/bin/fasth3-cpu
  with ./python_env/bin/python -I.
- Outputs: /home/smarton/fasth3/private/full-steps/plants/ (boxcheck-*.png, BOXES-PLANTS.json, measure.json,
  pairs-*.json, null-*.mp4, sheet-*.png, TABLE-PLANTS.txt).

## Steps
1. stills -> boxcheck pictures -> BOXES-PLANTS.json (+ sha256) before any residual.
2. measure (detached if long) -> measure.json, sheets.
3. table, look at the sheets, verdict by the rule, result.json.

## State
- 13:56 PST: no fixed 192-px box holds the plants from frame 24 to 242 in any arm (strong push-in), so by the rule
  as written every arm is 'undecided: no plants window'. Addition written before any residual:
  /home/smarton/fasth3/private/full-steps/plants/RULE-PLANTS-AMEND-1.txt
  sha256 a2d04a4199d4dad53ec2999518094ba1b1493bfa090c7c97c597ee708e410820 (windows per 24-frame segment; an arm
  needs 5 of 9 segments with a box at least half foliage at both ends).
- 14:10 PST: boxes frozen before any residual: BOXES-PLANTS.json
  sha256 0de8929f4eeb0b96df55a4ce65245be96e21ee1a807131a0b2d122f79c27702f. Kept segments (of 9): E 5, D 3, T 2,
  SM 0, SD 8, SA 4. Boxes under half foliage stay in the file with meets=false and are measured for information
  only. Judged by eye on segcheck-<arm>-crops.png; the reasons are in box-notes.json, the wall boxes set to none
  in box-overrides.json.
- 14:17 PST: `plants1273.py measure` started detached (run 4625, measure1273.log; about 2.5 min an arm, resumable:
  an arm already in measure.json is skipped). Then `plants1273.py table` -> TABLE-NUMBERS.txt, the look at
  sheet-<arm>.png, TABLE-PLANTS.txt with the verdict, result.json.
- The one render that would decide (not started): the alley prompt with its first sentence changed to a still
  camera, seed 6, 10 s 1344x768, 50 steps, per arm; t1143's job 159 made the alley clip and a second clip inside
  one 600 s job.
- 14:25 PST: measure done for all six arms (measure1273 rc 0, 75-101 s an arm); `plants1273.py table` wrote
  /home/smarton/fasth3/private/full-steps/plants/TABLE-NUMBERS.txt (by segment, camera, detail, clip sha256, and
  the figures with the left-out pairs counted in: under 3% change).
- 14:27 PST: look done, six sheets sheet-{E,D,T,SM,SD,SA}.png. Speckle inside the leaves above the null in every
  arm; dimmest in D and T, densest in SD and SA. No sheet contradicts its numbers.
- 14:30 PST: verdict in /home/smarton/fasth3/private/full-steps/plants/TABLE-PLANTS.txt
  sha256 86794199068f64a5f55883f0896ca26f56df3442dd2fc4521f8cbb691e3ebfc1.
  By the rule as first written: every arm 'undecided: no plants window' (push-in of 7-15x, no fixed box holds
  plants). By the addition: E 'flickers beyond the camera motion' (5 segments, 6% left out, N 2.76, rho 0.65);
  SD 'undecided' (N 4.31, rB 1.85, rF 1.56, but 18% of pairs left out, line 10%); D (3 segments), T (2), SM (0),
  SA (4) 'undecided: no plants window'. No arm decided against base H3 full.
  Information: plants B2 over its null 2.0-4.5 in every arm; ErosMax arms 0.56-0.77 of E's B2 (1.03-1.36 per
  texture), Sulphur 3 1.2-2.0 (1.3-1.7); the wall is 1.5-3.0 times its own null too.
- Nothing is left to compute. The still-camera render is named in TABLE-PLANTS.txt and handed on as a follow-up;
  it needs a device task. ST (Sulphur 3 on the ltx-rt tip) has no 10 s alley clip on disk.
