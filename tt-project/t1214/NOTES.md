# Task 1214: Sulphur 3 at 50 steps, per-forward device check against ComfyUI's kept forwards

Order o426 (user msg #2385). Goal: say why the blx04 twin of Sulphur 3 at 50 steps (task 1188, job 345, final latent
PCC 0.99664 / 40.2 dB against the ComfyUI CPU reference) parts from the reference: small number differences that grow
over 49 forwards, or a fault in one forward or a range of them.

## State (run 4475, 2026-12-03)

- rule-first: done. `/home/smarton/fasth3/private/sulphur3/cpu-full/per-forward/RULE.txt`
  (sha256 6e1e8974...) and `RULE-EXT-F.txt` (sha256 5c61448b..., the float32-step pass F; decides nothing in RULE.txt)
  were written and hashed before any device result. Never rewrite them.
- setup: done. `prep1214.sh` ran (tree of ltx-rt b6a77fd244e6 on the build of task 1140's worktree e73131f2687c; a
  reflink copy of task 1187's Sulphur 3 leaf, see LEAVES.txt); `run1214.sh s3.d check <plan>` ok; collect-only ok.
  `post1214.py --selftest` gives the expected conclusion on three made-up cases.
- per-forward and free-run-steps: ONE blx04 broker job, submitted by `chain1214.sh pf` (detached as chain1214-pf in
  run 4475). Three clips in the one job, model loaded once, variant d of task 1188 (every change of ours off):
  - `ex4r-r-f49-b-s44` pass B: the free run, input and output of each forward and the latent after each step kept;
  - `ex4r-r-f49-a-s44` pass A: each of the 49 forwards fed ComfyUI's own x-in-N (the driver uploads it after each step);
  - `ex4r-r-f49-f-s44` pass F: the free run with the Euler step kept in float32 on the host (RULE-EXT-F.txt).
  Job ids: `pf.state` (chain), `pf.log`; the chain's exit code lands in `pf.done`. Kept files:
  `/home/smarton/fasth3/data/t1214/out/s3.d/` (`*.fwd.npz`, `*.lat.npy`, `*.json`, `setup.jsonl`, `run.log`).
  Box time: `/home/smarton/fasth3/data/t1214/box-seconds.txt` (a killed job leaves no line: count from the broker).
  Limits: at most 2 jobs and 10 box-minutes; the chain submits a second job only after exit 7 (stopped by the clock
  or a preempt; kept clips are skipped).
- table, conclusion: open.

## Next step (after `pf.done` exists)

1. Read `pf.done`, `pf.log`, `out/s3.d/run.log`. A failed job: quote its last 20 log lines and first error line.
2. `cd /home/smarton/fasth3/data/t1214/tmp && /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
   /home/smarton/fasth3/tt-metal/python_env/bin/python -I /home/smarton/fasth3/tt-metal/tt-project/t1214/post1214.py
   --out /home/smarton/fasth3/data/t1214/out/s3.d --ref /home/smarton/fasth3/data/t1188/ref/ex4-s44-f22
   --twin /home/smarton/fasth3/data/t1188/out/s3.d/s3.d-ex4r-r-f49-t-s44.lat.npy
   --dest /home/smarton/fasth3/private/sulphur3/cpu-full/per-forward`
   writes TABLE.txt, numbers.json, conclusion-inputs.txt.
3. Before trusting a validity failure, check these points of post1214.py against the real record:
   - `check_v4` (pass B) also fails when the latent after step N is not bit-equal to the input of forward N+1; that is
     stricter than RULE.txt's V4 and must be report-only if it trips;
   - `check_v1` assumes `step_cache` is a list of falsy values and `video_shift`/`audio_shift` 12.0/3.0 in the record;
   - R2(c) names whole windows of 5, so a bad range is named about 2 forwards wider on each side.
4. Write CONCLUSION.txt in the output folder: one of 'growth of small differences', 'a fault at forward(s) N',
   'undecided'. If growth: say from task 1166's records only whether base H3 or ErosMax full shows the same per-forward
   error (none found on record so far: say so).
5. Hand-off housekeeping: remove the leaf copy
   `/home/smarton/fasth3/data/t1214/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln` (look first),
   `/home/smarton/fasth3/data/t1214/jit-tip` and `/home/smarton/fasth3/data/t1214/tree-b6a77fd244e6`; add the removal
   to LEAVES.txt; ledger entries #7169 (data folder) and #7170 (result folder) stay; `tp-commit --check`;
   `ttp obligation receipt o426`; result.json with `no_push`, `cells` and the chat `message`.

## Log

- 05:26 PST chain1214-pf launched; its first submit was refused (blx04-submit.sh was not executable); fixed with
  chmod +x at 05:28 PST, the chain retries by itself every 180 s.
- 05:29:50 PST the chain submitted blx04 job 425 (broker log `/var/log/tt-device-broker/2026-12-03_132950_425.log`),
  place 4 in the queue behind jobs 420 (running), 422, 423, 424. Box-minutes used so far: 0. Run 4475 handed off
  `waiting` on `ttp detach --check tt-project/state/runs/4475/chain1214-pf.rc`.
- post1214.py: the latent chain check (latent after step N against the input of forward N+1) was made report-only
  before any device result (RULE.txt's V4 does not name it; V5 guards the split); point 3's first item is settled.

## Run 4489 (05:38-05:45 PST 12-03): the hold for message id 2779

- Spec update: no NEW blx04 job of this task while `/home/smarton/fasth3/private/urgent-2779-rows-out` is absent
  (the LCM sampler order, message id 2779, has the box first). Job 425, already queued, stays: not cancelled.
- `blx04-submit.sh` now refuses (exit 75) while that file is absent, so the chain's second submit (only after an
  exit 7 of job 425: the clock or a preempt) waits on it by itself, retrying every 180 s for up to 6 h. The running
  chain picks this up: it calls the script anew at each submit. Commit ff049df886ba.
- 05:40 PST: job 425 still queued, place 4 of 5 (420 running at 22 of 25 min; 422, 423, 424 ahead; 426 behind).
  Box-minutes used: 0. The wait is unchanged: `ttp detach --check tt-project/state/runs/4475/chain1214-pf.rc`.
- Stop condition rechecked at 05:41 PST: no later task or note says where the twin parts from the reference
  (the Sulphur 3 tasks on record are #1140, #1177, #1186, #1187, #1188, #1200; none compares per forward).
- For step 4, from records only (task 1166, `/home/smarton/fasth3/private/erosmax-full-ref/TABLE.txt`): ErosMax full
  (v1n) twin against its ComfyUI reference, same clip and recipe, tree defaults (the four off): final video latent
  PCC 0.99959, 49.2 dB, relative error 0.0287. Task 1188's Sulphur 3 twin: 0.99664, 40.2 dB. Task 1166 kept the
  reference's forward outputs but its twins kept only the final latent, and its base H3 run (Y) was a device run with
  no ComfyUI reference: no per-forward error is on record for base H3 or ErosMax full. Say so if the answer is growth.

## Run 4499 (05:55-06:15 PST 12-03): job 425 ran, the answer is written. TASK FINISHED: nothing is left to do.

- Job 425 was already running (from 05:57:02 PST) when the order to cancel a job that had not started arrived, so it
  was left to finish, as the update says. It ended 06:00:34 PST, exit 0, 212 s on the box: 1 of 2 jobs, 3.5 of 10
  box-minutes. All three passes kept (/home/smarton/fasth3/data/t1214/out/s3.d).
- post1214.py on the kept files: validity V1-V6 pass; conclusion by RULE.txt: **undecided**. 49 of 49 forwards pass
  R1 (e_N 0.027-0.060, median 0.030; PCC >= 0.9991); no spike (1.51) and no range (1.27); the only bar that trips is
  R2 d at forward 49 (G rises 0.0225, bar 0.0205), which does not count under R3 (0.0273).
- extra1214.py (reads beside the rule, never deciding; EXTRA.txt): the clean picture the forwards predict is 0.04 from
  ComfyUI's until forward 30, doubles to 0.08 between forwards 30 and 42, then stays (x1.01 at forward 49): the jump
  of G at the last step is the step size (c_48 = 0.2), not the forward. Pass B and pass F end 0.022 apart and 0.082
  from the reference on the same side (cosine 0.96). So the reading is growth, the rule's word stays 'undecided'.
- Written: TABLE.txt, numbers.json, conclusion-inputs.txt, EXTRA.txt, CONCLUSION.txt in
  /home/smarton/fasth3/private/sulphur3/cpu-full/per-forward/ (RULE.txt and RULE-EXT-F.txt unchanged, hashes checked).
- Removed (looked at first): the leaf copy, jit-tip and tree-b6a77fd244e6 under /home/smarton/fasth3/data/t1214
  (LEAVES.txt). Ledger entries #7169 and #7170 stay (the data folder and the result folder are kept).
- Not done, for a later task if ordered: which part inside a forward gives its 3%; the tree's float32 CPU code
  against ComfyUI on one forward; the same per-forward check on base H3 (none on record).
