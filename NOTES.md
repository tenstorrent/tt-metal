# Task #1143 notes (full steps as the quality baseline)

## Sizing, written before the first submit (03:35 PST 12-02)
- One 10 s clip at 50 steps is 49 forwards. As served (front door, lane logs of the chat agent): ErosMax full and
  Mystic full 88-94 s a clip (about 1.8 s a forward with the file's speed defaults), base H3 full 112-116 s (about
  2.3 s a forward at HiFi2 / accurate).
- With the speed defaults disabled: 49 forwards x about 2.3 s = about 113 s, plus decode and text encode: about
  120 s a clip warm. First clip of a shape: about 40-50 s more for the kernels. Model load 65-123 s.
- One clip in a job: about 290 s. Two clips in one load: about 415-490 s. Both fit one 600 s job (run1143.sh ends
  itself at 570 s; the driver starts a clip only when it fits before second 530). A job that runs out keeps what it
  rendered and one more job renders the rest. No 10 s arm needs to drop to 6 s.

## What the arms are (labels of run1143.sh, arms of drive_t1143.py)
- B / D = label `v1nm025.d` / `v1n.d`, arm d: load MINIMAX_H3_AGMM_MODE=accurate, MINIMAX_H3_QKV_MM_FIDELITY=HiFi2,
  MINIMAX_H3_FF_UP_MM_FIDELITY=HiFi2, MINIMAX_H3_SDPA_MM_FIDELITY=HiFi2, MINIMAX_H3_STEP_CACHE=0,
  MINIMAX_H3_ADALN_PRECOMPUTE=0; request H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0.
- A / C = label `v1nm025` / `v1n`, arm a: nothing sent (tree defaults: for these Comfy-pruned files on Blackhole
  to_qkv LoFi, FF-up LoFi, ring attention matmul LoFi, matmul mode balanced; no Sol-Attn, no low-res steps, no step
  cache at 10 s).
- E = label `h3.d`, arm d. Bisect labels `<model>.dg|dq|df|dx` = d with one default put back.
- 6 s step-cache pair: arm a against arm n (MINIMAX_H3_STEP_CACHE=0) in one load.

## Files
- Job set: tt-project/t1143/ (run1143.sh, drive_t1143.py, chain1143.sh, post1143.py, early1143.sh, prep1143.sh).
- Data: /home/smarton/fasth3/data/t1143 (tree of b6a097564b9a, linked caches, out/<label>/).
- Results: /home/smarton/fasth3/private/full-steps (RULE.txt written 03:05 PST before any clip was opened; clips/,
  diff/, pages/index.html, measures.json, windows.json).

## Chains (ttp detach names; marker tt-project/t1143/<name>.done)
- t1143-b: chain `b`, label v1nm025.d, plan alley-10-f49-d-s6, optional ex4s-10-f49-d-s44. blx04 job 143, submitted 03:29 PST.
- t1143-early-b: early1143.sh, exports and notifies B's alley clip beside the as-served Mystic full clip.
- t1143-a: chain `a`, label v1nm025, plan alley-10-f49-a-s6, optional ex4s-10-f49-a-s44.
Alley windows (fixed positions, the camera pushes in so nothing is static): plants (384,400,192), wall (848,96,192).
- t1143-c: chain `c`, label v1n, plan alley-10-f49-a-s6, optional ex4s-10-f49-a-s44.
- t1143-a: blx04 job 144, submitted 03:32 PST.
- `t1143-e` (gate1143.sh e h3.d ...): arm E, base H3 full with step cache off; `t1143-d` (gate1143.sh d v1n.d ...): arm D.
  Both wait behind the gate (at most 3 jobs of ours on blx04); e passes first. Launched 03:57 PST.
- Job 147 = chain c (arm C, v1n tree defaults), submitted 03:48 PST.

## State at 04:30 PST 12-02 (run 4155)
- Urgent update of 03:57 PST: job 147 (chain c) cancelled by `tt-device-mcp kill 147` (c.state moved to
  c.state.j147-cancelled). The freed place went to gate e: blx04 job 152 = arm E (h3.d), submitted 04:15 PST, behind
  task 1124's job 148. Chain c was relaunched in run 4155 as `t1143-c` (gate1143.sh c v1n ...): it and `t1143-d`
  (run 4138) wait behind the gate.
- Speed defaults on at 10 s, by code (to confirm from the first job record's `applied`): a comfy_pruned file builds with
  adaln_curve on (pipeline_minimax_h3.py:2019), so every job runs AGMM balanced (transformer_block_minimax_h3.py:98,
  agmm_config.py:100), to_qkv LoFi and FF-up LoFi (block :101-102, :157, :182) and ring attention matmuls LoFi
  (block :161; attention_minimax_h3.py:319-329 sets it back to LoFi). policy.py:124/128 cover only non-pruned presets.
  So A differs from B and C from D at 10 s: both arms per build stay. The `.d` labels run AGMM accurate and HiFi2.
- Control: task 1140's Sulphur 3 at 50 steps (comfy_pruned load, defaults disabled, HiFi4) on alley seed 6 is clean:
  /home/smarton/fasth3/private/sulphur3/clips/s3-alley-10-f49-d-s6.mp4. It is in our index by reference
  (`post1143.py --s3`; crop box in crops.json). Its hedgehog seed 44 clip did not exist at 04:20 PST: run
  `post1143.py --s3` and `--method` again when it does (milestone one-finetune-full, due 08:00 PST).
- 6 s step-cache pairs: not queued yet (the three places are taken by 143, 144, 152, then d and c). Plans checked with
  `run1143.sh <sha> v1n check`: label v1n plan `alley-6-f49-a-s6,alley-6-f49-n-s6` optional
  `ex4s-6-f49-a-s44,ex4s-6-f49-n-s44`; label v1nm025 plan `alley-6-f49-a-s6,alley-6-f49-n-s6`; label h3.d plan
  `alley-6-f49-d-s6` optional `ex4s-6-f49-d-s44`. Launch each through gate1143.sh under a new chain name (s6c, s6a,
  s6e) only after the 10 s chain of the same label is done (c.done, a.done, e.done), and after any bisect gates.
- Obligation o426: milestone mystic-full-pair (05:00 PST) needs B's clip path + its switches line posted, then
  `ttp obligation receipt o426 "<evidence>" --milestone mystic-full-pair`.

## State at 04:40 PST 12-02 (run 4155, second part)
- Jobs 143 (arm B) and 144 (arm A) FAILED at 04:27 / 04:29 PST, exit 6, about 90 s each, after the model load, on a
  line of my driver: `AttributeError: module ...policy has no attribute 'SOL_DEFAULT_ON_TEXT'` (drive_t1143.py:240, the
  record's policy dump). No clip kept. Fixed (the dump now walks `SOL_DEFAULT_ON_*` by getattr); every pipeline, policy
  and hook name the driver uses was then checked against the tree on CPU. Commit 80546cd4d351 on fasth3-opt.
- FastH3 may have at most 8 jobs waiting on blx04: a new submit is refused and retried each minute (chain d).
  So job 152 (queued 04:15 PST as arm E, label h3.d, chain e) was given to arm B: `tt-project/t1143/label.h3.d`
  (one-shot, read by run1143.sh at job start, then renamed `label.h3.d.used-<job>`) = label v1nm025.d, plan
  alley-10-f49-d-s6, optional ex4s-10-f49-d-s44. Its clips land in out/v1nm025.d/; early-b (run 4138, still
  running) exports and notifies the alley clip. Chain e's own post step runs on h3.d and exports nothing: run
  `post1143.py v1nm025.d` by hand for the hedgehog clip.
- Waiting to submit: chain d (arm D, v1n.d; retries under the cap), then gates `t1143-a2` (arm A, chain name a2) and
  `t1143-c` (arm C), both run 4155. Arm E: if job 152 ends 0, chain e is done without E: relaunch as
  `ttp detach --idle-ok "waits on the blx04 broker" t1143-e2 -- bash tt-project/t1143/gate1143.sh e2 h3.d
  alley-10-f49-d-s6 ex4s-10-f49-d-s44`. If it ends 7, chain e submits one more job itself, and that one is E.
- v1n is TenStrip's 10Eros_Max_h3_hybrid_beta5 (non-turbo beta 5, not v1.0); v1nm025 is our own 0.25 Mystic fuse.
- ltx-rt tip is d9c1e2311e22 (a main merge landed); the four pruned-file defaults are unchanged there
  (transformer_block_minimax_h3.py:102-106, :165). My jobs render tree b6a097564b9a.
- Fix shape if B and D are clean and A and C are not (not written yet, needs the evidence first): the block's own
  comment says only the 10Eros low-step output was checked at LoFi. Add a policy set of the three full-steps digests
  (EROS_MAX_V1_NON_TURBO, EROS_MAX_V1_MYSTIC_FULL, EROS_MAX_V1_MYSTIC_FULL_025), have `_build_transformer`
  (pipeline_minimax_h3.py:2028 on the tip; the digest is `self._lowres_weights()`) pass a flag so the block resolves
  AGMM accurate and HiFi2 for them (block :102 `pruned=`, :105 `lofi_default`, :165 `sdpa_matmul_fidelity`). Unit
  test: the config a pruned full-steps digest builds with. Land from a `-land` branch off origin/ltx-rt.

## Next step on wake
1. Read tt-project/t1143/e.results (job 152 is arm B now), early.b.notify.txt and out/v1nm025.d/v1nm025-alley-10-f49-d-s6.json (noise sha,
   `applied`, load switches, step_cache_log).
2. Look at the clip (frames 24, 120, 216), its difference video, pick the seated-woman crop box, add to crops.json,
   run post1143.py --crops; notify readings beside served-mysticfull-alley-s6 and the Sulphur 3 clip; file the receipt.
3. When A (out/v1nm025/) is exported: A against B by looking first, numbers after; then C, D, E; hedgehog: --method.
4. A wrong and B right: bisect gates (.dg/.dq/.df/.dx, one job each). B as wrong as A while Sulphur 3 is clean on the
   same path: the model or the recipe, not a default and not the load: say so.
5. Then the 6 s pairs (above), TABLE.txt, the page, the conclusion.

## State at 04:48 PST 12-02 (run 4155, third part)
- Milestone one-finetune-full done: task 1140's Sulphur 3 clips at 50 steps, both scenes, are in our index, table and
  page (`post1143.py --s3`, `--method`); readings in seen.json; crops under full-steps/crops/hedgehog-s3-*.jpg. Alley
  clean; hedgehog sharp (sharpness share f8/f24/f120 1.11/1.10/1.45), still to a scene cut at frame 114 (windows are no
  stillness measure after it). Notify queued, receipt filed (`--milestone one-finetune-full`).
- Sulphur 3 ran with all four pruned-file defaults disabled at HiFi4 plus the VAE decoder at HiFi4: the full list is
  variant d of tt-project/t1140/run1140.sh (lines 68-70); its record's load_env lists only 3 of the 7 (T1140_LOAD_KEYS).
  The table now reads the list from that script (post1143.py `switches()`, commit c2e903aabcc5 on fasth3-opt). Its
  record: ring attention built at HiFi4, 3.5 s a step. Task 1140 has no tree-defaults Sulphur 3 arm.
- blx04 disk gate: since about 04:40 PST every FastH3 submit is refused (`fasth3-blx04-disk`: data folder 1166 G,
  limit 1150). Queued jobs are not affected (job 152 = arm B stays). Chain d retries its submit 40 times (to about
  05:40 PST), then ends refused; gates a2 and c follow with their own 40 tries. High notify sent to the coordinator at
  04:55 PST. Our folder is 7 G (6 G the jit copy, needed). t1060/dit_cache is read by tasks 1124, 1122: not ours to
  delete. On wake: `tt-project/harness/bin/fasth3-blx04-disk; echo $?`; if a chain ended refused (d.state last line
  `refused` and its detach .rc present), relaunch it through gate1143.sh under a new name (d2, a3, c2) once the gate
  passes.
