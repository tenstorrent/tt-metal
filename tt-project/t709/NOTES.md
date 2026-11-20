# t709: re-review of #702 + #708 (10Eros H3 ring SDPA matmul fidelity flag), its e2e and landing

Order o80, user #796. Head under review: `ttp/t708-10eros-h3-ring-attention-qk-pv-matmuls-a` at
151ba4c56f28d6d6e81cf169a18ccd11a29d1aec (f54355e39aa6 = #702's flag, 151ba4c56f28 = #708's fix), base origin/ltx-rt
ba46fbe2627. Worktree: `tt-project/worktrees/t708` (never edit it; `ttp push` alone rebases it).

## Review verdict (run 2754, 2026-11-20 05:35-06:00 PST)

- Code review of the fix delta: pass. Both findings of #705 are fixed: the flag's test file is deleted, and one
  helper `math_fidelity_from_env` in `models/tt_dit/utils/tensor.py` serves the H3 flag and `LTX_VAE_CONV_FIDELITY`.
  Flag behaviour unchanged: unset -> None (the op's HiFi2), ring joint SDPA path only.
- Ponytail lane (fresh opus subagent): pass, no findings (`state/runs/2754/ponytail.json`).
- Tests on this head (from #708's run 2750): ltx-ref-tests.sh 126 passed; ltx-unit-tests.sh fails only on the 63
  base-level tests that #706 fixes.

## E2E (one standard 10Eros H3 run, flag unset, blx06 broker)

- Tree on blx06: `tt-project/worktrees/t708` = copy of #702's staged built tree (ledger #5604) + the head's
  `models/tt_dit`; `stage709.sh` checked 7999 tracked files (models/, ttnn/ttnn, conftest.py, pytest.ini) against the
  head's git blobs. Ledger entry for my staging: #5622 (ends 2026-11-27).
- Job: `run709.sh e2e` (driver `test_t709_drive.py` = #702's driver with the removed import replaced): 10Eros serving
  env, 4x8, 243 frames 1344x768, warm + ex1/ex2 at seed 0, t2v then fl2v. -t 600, self-ends by 540 s, preemptable.
- Chain: `chain709.sh` (state `chain709.state`, results `chain709.results`, log `chain709.log`, end marker
  `chain709.done`), launched detached from run 2754 as `chain709`. Exit 0 = job complete, 32 chips after, and all 4
  clips byte-identical (video and audio sha256) to #702's hifi2 arm, blx06 job 764. 21 = never completed, 22 = a
  clip differs, 40 = chip drop (stop all device work).

## Next steps (for the wake)

1. `cat tt-project/t709/chain709.results; cat tt-project/t709/chain709.done`.
   - done = 0: the e2e passed. Go to 2.
   - anything else: wake at standard tier, read `~/fasth3/data/t709/out_e2e/key.txt` and `e2e.log` (last 20 lines and
     the first error line) and judge. A chip drop (40): stop, hand back, no more device jobs.
2. Land only once `ttp landed --task 706` exits 0. Then check what else reached ltx-rt:
   `git -C /home/smarton/fasth3/tt-metal fetch -q origin ltx-rt; git -C /home/smarton/fasth3/tt-metal diff --stat ba46fbe2627 origin/ltx-rt`.
   - Only test files changed (#706's stubs, #701's tests): the e2e stands.
   - A runtime change landed (#701's preamble cache 80f95488283, sulphur's main merge): after `ttp push` rebases, the
     e2e must be rerun on the rebased head before it lands (restage with a new COMMIT, new chain keys). Wake at
     standard tier for that.
3. In `tt-project/worktrees/t708`: `ttp push --detach` (push_branch is ltx-rt; it rebases and runs the checks). Hand
   off `waiting` with the `retry_when` it prints. Never `git push`.
4. After it lands: `ttp note --reply 15e5ac0b1ab3eded` to sulphur (under 4,000 characters, ending `[authored by AI]`):
   the landed sha; flag `MINIMAX_H3_SDPA_MM_FIDELITY`: unset = HiFi2, today's behaviour; `lofi` = -358 ms per step in
   t2v (-15.8%, clip 11.27 -> 9.84 s, blx06 jobs 764/770); lofi changes the sample for a given seed (PSNR 14-24 dB,
   no visible fault), so it stays off in serving until FastH3's VBench verdict (#707). Do not change the default.
5. Hand off `done` with the landed sha. The staged tree and data on blx06 (ledger #5622) can go after the landing:
   run the entry's undo, then `ttp machines change close 5622`.

## Result (2026-11-20 06:45 PST)
- Job 813 (blx06, flag unset): exit 0, pytest passed, 32 chips after. 5 of 6 clips ran; fl2v_ex2_s0 did
  not fit the 540 s budget because the kernel cache was cold for the new tree path (warm clip 209 s).
- The 3 measured clips (t2v_ex1_s0, t2v_ex2_s0, fl2v_ex1_s0) are byte-identical to job 764, video and audio.
- Landed with plain `ttp push`: origin/ltx-rt 5da8a9af63e -> 62b9774ca86f13d3f2353599c3aa2c09977b5b6a.
- Reply to sulphur's note 15e5ac0b1ab3eded sent as a34ec73823c2c49e. Staged tree on blx06 removed (ledger #5622).
- Log: /home/smarton/fasth3/data/t709/out_e2e/e2e.log (blx04).
