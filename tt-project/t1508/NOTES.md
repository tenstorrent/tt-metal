# Task 1508: eros stack round 2 (ErosMax 50-step file and its Mystic fuse under LightX2V)

Run folder of the first run: tt-project/state/runs/5597. Times are PST (America/Los_Angeles).
Data: /home/smarton/fasth3/data/t1508 (ledger #8161). Results: /home/smarton/fasth3/private/eros-adapters/round2 (#8162).
Task 1442's folders are reused (ledger 7831, 7832, 7947, 7963 moved to end 12-12 12:00).

## Check first (05:05-05:25 PST 12-08, read only)

- Lh (hifi2 in the last forward only): not buildable without product code. The attention matmul fidelity is fixed
  when the module is built and is captured in the trace; no switch sets it per forward. Fallback by the spec: L4s,
  which is task 1442's arm Ls (4 forwards, SDPA hifi2 in all). Ls is on disk for seeds 44 and 42 (11.24 s); only
  seed 43 is rendered here.
- eyes-42-43: L, L3 and Ls3 have seeds 44, 42 and 43 on disk with per-seed eye and quill rows
  (VERDICT.txt, ROWS-L3-rule.txt, ROWS-Ls3-rule.txt in /home/smarton/fasth3/private/eros-adapters). Read, no render.
- 2pL3 / 2pLs3: never rendered. The tree (74d30a3909cd) can take v1n + LightX2V on its two-pass path with no code
  change: `_step_endpoints` is None for this load (only HyperFlow has step endpoints, which the refine pass refuses),
  the small pass needs `MINIMAX_H3_LOWRES_UPSCALER` named at load
  (/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors, 364309088 bytes) and the request keys
  LOWRES_STEPS / LOWRES_SCALE / LOWRES_UPSCALE=learned / REFINE_STEPS. task 1442's driver already has the arm (`2e`).
- ML / ML3: never rendered with L's keys. Task 1197's job 450 (v1nm025 + LightX2V, 4 forwards) ran with every speed
  default OFF: load keys H3_VAE_DECODER_MM_FIDELITY=HiFi4, MINIMAX_H3_QKV/FF_UP/SDPA_MM_FIDELITY=hifi4,
  MINIMAX_H3_AGMM_MODE=accurate, MINIMAX_H3_DYNAMIC_LENGTH=0, MINIMAX_H3_STEP_CACHE=0, MINIMAX_H3_ADALN_PRECOMPUTE=0,
  LTX_TRACED=1 (but not traced), request H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0, dense attention in all 4 forwards,
  shifts 6.0 / 3.0, start picture only (ex4s), seed 44, tree b6a097564b9a, render 22.34 s
  (record /home/smarton/fasth3/data/t1123/out/v1nm025lx.d/). So its fur blur and its darkening (about 11 grey levels by
  frame 120) were not caused by the speed keys. Its start noise (video sha256 3cf73970) is not task 1442's (66c38c4a):
  a start-picture request draws another noise than a first+last request.
- The v1nm025 folder and weight leaves of tasks 1123 and 1197 are deleted: the H3 layout is built again on CPU
  (hybrid1508.sh, started 05:20 PST, log state/runs/5597/hybrid1508.log), and the first device job has to write the
  62 G LightX2V leaf (about 510 s on task 1442's job 605, no clip in that job).
- HyperFlow arm: not built (task 1442: 22.81 s at 8 forwards on v1n, misses R2, rejected).
- Method part 4 (tt-metal main and CPU reference arms): out of scope of this task.

## Rule lines for the new arm kinds (written 05:25 PST 12-08, before any clip of this task was rendered or opened)

RULE.txt (R1-R8) and ADDENDA.txt (A1-A9) of task 1442 stand as written. Added for this task, not changed later:

B1. Request and noise: RULE.txt's request (stream request, hedgehog ex4, first and last picture, 243 frames, 1344x768,
    seeds 44, 42, 43), each arm from the start noise of task 1442's clip of that seed. The spec says "start picture";
    only the first+last request has same-noise baselines on disk (S, L, L3, Ls3, Ls), so that request is used.
B2. Lh is not built (no per-forward switch). L4s = arm Ls of task 1442 is its upper bound: seeds 44 and 42 read from
    disk, seed 43 rendered here with Ls's keys. Read against S on R1-R6 as written.
B3. 2pL3 / 2pLs3 = v1n + LightX2V x1.0 with the load keys of L3 / Ls3 (RECIPE-L-L3.txt, A9) plus the upscaler file at
    load, and per request the tree's two-pass keys: MINIMAX_H3_LOWRES_STEPS=4 (the adapter's own 4 forwards, on the
    sigmas of L, at MINIMAX_H3_LOWRES_SCALE=2/3 = 896x512), MINIMAX_H3_LOWRES_UPSCALE=learned,
    MINIMAX_H3_REFINE_STEPS=3 (3 full-size forwards; MINIMAX_H3_REFINE_DENOISE unset, the tree's default), Euler.
    The 3 full-size forwards cannot be L3's own schedule: it starts from pure noise (sigma 1.0) and would throw the
    small pass away. The recipe's refine pass is the form the tree has for full-size forwards after the upscaler.
    Read against S on R1-R6 as written, with L3 / Ls3 beside it. R8: warm seconds against 8.0 s and against S.
B4. ML / ML3 = the v1nm025 folder + LightX2V x1.0 with exactly L's / L3's keys. Two reads:
    (a) against S on R1-R6 as written (S has no Mystic, so this says what the rule asks of a served option);
    (b) Mystic on against off, same noise, ML against L and ML3 against L3:
        fur blur remains = head-fur detail (perframe.py, R3's window) at frames 8, 24 or 120 more than 3 % under the
        Mystic-off arm (three-seed mean, each seed listed);
        darkening remains = luma against the start picture at frame 120 more than 1 grey level further below than the
        Mystic-off arm. Job 450 read about 11 grey levels.
B5. Seconds per clip: from the render jobs' own logs, A5 and A7 as written; the warm-up clip and the first timed clip
    of each arm in a process are left out, so two steady clips per arm remain. No timing job.
B6. eyes-42-43: the rows on disk are read; nothing is rendered for it.

## Job plan (4 jobs, 600 s each, preemptable, blx04 broker; about 40 box-minutes)

1. ML leaf job: v1nm025 + LightX2V with L's keys, writes the weight leaf (about 510 s), no clip expected.
2. ML job: same load from the leaf; ML (4 forwards) and ML3 (3 forwards) on seeds 44, 42, 43.
3. 2pL3 job: v1n, L3's keys + upscaler; f4r3 two-pass Euler on seeds 44, 42, 43.
4. 2pLs3 job: v1n, Ls3's keys + upscaler; f4r3 two-pass Euler on seeds 44, 42, 43, then Ls (L4s) seed 43.
Jobs 3 and 4 need no new weights and go first while the layout builds. No slack: a lost job drops a two-pass arm
first (the Mystic on/off read is the named goal).

## State

- 05:20 PST layout build started (ttp detach hybrid1508); 05:41 PST done, rc 0: /home/smarton/fasth3/data/t1508/h3-layout/v1nm025
  (66.3 GB, 51 AdaLN linears, worst relative error 8.01e-04), cache folder /home/smarton/fasth3/data/t1508/dit_cache-v1nm025.
- Scripts written and committed (9a1ef1db4be9): run1508.sh, drive_t1508.py, blx04-submit.sh, chain1508.sh.
  `run1508.sh <label> check <plan>` passed for ML, 2pL3, 2pLs3; device-lint rc 0 for the three commands; killscan clean.
- Job order changed from the plan above (the layout was ready before any submit): one chain, steps file round2.steps:
  1 ML (leaf write), 2 ML (ML + ML3 clips, same plan, kept clips skipped), 3 2pL3, 4 2pLs3 (+ L4s seed 43).
  ML first: the Mystic on/off read is the named goal. Budget 570 s a step, job limit 600 s. Cap of 4 jobs is in the chain
  (jobs.count); a leaf job that fails stops the chain (exit 15) with 3 jobs left.
- 05:46 PST box checks: broker up, device not held; no live stream; host load 45.7 (the leaf job is sensitive to load).
- Chain: `ttp detach chain1508 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1508/chain1508.sh tt-project/t1508/round2.steps`
  Files in tt-project/t1508/: round2.state (job ids), round2.log, round2.results, round2.done (exit code), jobs.count, jobs.list.
  Clips: /home/smarton/fasth3/data/t1508/out/<label>/ (run.log, renders.jsonl, *.yuv).
- Wait probe: `test -e /home/smarton/fasth3/tt-metal/tt-project/t1508/round2.done`.
- Next after the chain: read round2.done and round2.results; in each out/<label>/run.log look for the fallback line
  "low-res first stage does not run for"; then the post steps through fasth3-cpu (adapt tt-project/t1442/post1442.sh,
  l3rule1442.py, table*.py, bgtable1442.py, look2_1442.py): raw exports, diff videos, rows for R1-R6, looks first,
  seconds from renders.jsonl (B5), ROWS notes, pairs and per-seed table under private/eros-adapters/round2, VBench through
  fasth3-score or 'VBench owed', result.json message for chat c3897f6, obligation receipts o408 and o423.
- Still owed without clips: eyes-42-43 rows table (from ROWS-L3-rule.txt, ROWS-Ls3-rule.txt, VERDICT.txt, crisp.jsonl),
  sha256 of the upscaler and of v1nm025.safetensors (fasth3-cpu sha256sum), model-card table from tt-project/t1442/CARD.md.
