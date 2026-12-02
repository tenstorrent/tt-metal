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

## State at 04:00 PST 12-02 (run 4138)
- Done: files-sha (private/full-steps/FILES.txt: v1n = TenStrip 10Eros_Max_h3_hybrid_beta5.safetensors, beta_5 non-turbo,
  not v1.0; v1nm025 = our fuse), cpu-reference-sizing and the main statement (SIZING.txt), RULE.txt, windows.json,
  as-served clips measured (measures.json, method-ex4s.json, diff/, crops/, pages/index.html).
- Queued user notify: the file finding (sent when a run ends).
- Obligation o426: milestone mystic-full-pair (05:00 PST) needs B's clip path + its switches line posted, then
  `ttp obligation receipt o426 "<evidence>" --milestone mystic-full-pair`; milestone one-finetune-full (08:00 PST)
  needs task 1140's Sulphur 3 clips (private/sulphur3/) read by the method.

## Next step on wake (t1143-early-b.rc exists)
1. Read $D/b.results, tt-project/t1143/early.b.notify.txt under /home/smarton/fasth3/data/t1143/tmp or $D, and the
   record out/v1nm025.d/v1nm025-alley-10-f49-d-s6.json (noise sha, load_env, step_cache_log).
2. Look at the clip (frames 24, 120, 216), its difference video, pick the seated-woman crop box, add to crops.json,
   run post1143.py --crops; notify readings beside served-mysticfull-alley-s6; file the milestone receipt.
3. When A (out/v1nm025/) is exported: A against B first pass (PSNR, PCC) and look; then C, D, E; hedgehog: --method.
4. After the 10 s arms: 6 s step-cache pairs (arms a and n under v1n, v1nm025; h3.d beside), bisect if A misses and B passes.
