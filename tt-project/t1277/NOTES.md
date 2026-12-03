# t1277: still-camera alley render at full steps (plants flicker against base H3 full)

Read this file alone after a compact. Times are PST.

## State (update at each step)
- 2026-12-03 15:00 step 1 done: rule written before any clip exists (no job submitted yet).
  RULE-STILL.txt: /home/smarton/fasth3/private/full-steps/plants-still/RULE-STILL.txt
  sha256 c36233efb2dc41f4cd61128198229067424d07809b17649ab187f5e115bb0052 (103 lines, made read-only)

## Head, build, weights (one head for every arm)
- ltx-rt head 4e1ea29b1714b0c15ccbcf8f19fb4981a3c03b08 (it is the full-steps matmul fix itself).
  Tree copy (read only for us): /home/smarton/fasth3/data/t1143/tree-4e1ea29b1714
  Build: worktree tt-project/worktrees/t1140-land, build commit e73131f2687c (tt-project/t1140/COMMIT.build)
- Weight leaves that exist (/home/smarton/fasth3/data/t1143/dit_cache/minimax-h3): transformer_resident_adaln
  (base H3), comfy_pruned_v1n_40222982192_resident_adaln, comfy_pruned_v1nm025_40222982264_resident_adaln.
- LEFT OUT: Sulphur 3. No converted leaf comfy_pruned_s3_40225724328_resident_adaln is left on blx04
  (bounded find under /home/smarton/fasth3/data, depth 6: no hit; the earlier tasks deleted theirs). The spec
  leaves out an arm that needs a leaf build. Cell sulphur3-still is unrunnable in this task.

## Arms and switches (identical for every job; label <model>.d, plan arm d)
Jobs: 1 base H3 full (label h3.d), 2 ErosMax full (v1n.d, /home/sulphur/models/v1/v1n.safetensors, layout
comfy_pruned), 3 ErosMax full + Mystic 0.25 (v1nm025.d, /home/sulphur/models/v1/v1nm025.safetensors).
At load: MINIMAX_H3_AGMM_MODE=accurate, MINIMAX_H3_QKV_MM_FIDELITY=HiFi2, MINIMAX_H3_FF_UP_MM_FIDELITY=HiFi2,
MINIMAX_H3_SDPA_MM_FIDELITY=HiFi2, MINIMAX_H3_STEP_CACHE=0, MINIMAX_H3_ADALN_PRECOMPUTE=0,
MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1.
On the request: H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0.
Clip: text only, seed 6, 10 s, 1344x768, 243 frames, 24 fps, 50 steps (49 forwards), token still-10-f49-d-s6.
Model card: none of the cards gives a full-steps recipe (task 1268), so 50 steps as the earlier full-steps arms.

## Prompt (the alley prompt of /home/smarton/fasth3/data/t1143/cases.json, camera sentences replaced)
A static, locked-off camera on a tripod looks along a narrow alley of an old Mediterranean village toward a blue wooden door at its end. Whitewashed walls, terracotta flower pots with leafy plants, green shutters, a hanging lantern and a parked scooter stand on both sides. The camera does not move. An old woman in a black shawl sits still on a chair beside the door. Nothing else moves. Cicadas and a distant dog barking.

## Same start noise: how checked
Each clip record carries noise_sha256 (video and audio). Expect video 4e80fa05c9671667 for seed 6 at this
shape (t1143's alley clips); the three records must be equal.

## Jobs (id, arm, box-minutes)
(none yet)
