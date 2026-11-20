# t731 notes (batch b731: lead #731, member #730) — written 2026-11-20 13:10 PST

## #731 step 1: ref2v quality check (running)
- Detached chain `chain731` (kit: tt-project/t731, commit 71f52941851 on fasth3-opt), blx06 broker, one job at a time.
  Log tt-project/state/runs/2806/chain731.log, rc file chain731.rc beside it, job ids in tt-project/t731/chain731.state.
  Wake check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/2806/chain731.rc`.
- Progress at 13:05 PST: hifi2 job 954 ended exit 0 with 9 of 10 clips (32 chips after); job 957 resumes it. Then lofi, then
  post731.sh on blx06 (PSNR/PCC, audio), fetch, vb731.sh on blx04 (VBench, about 1 h) and ref731.py.
- Chain exit code (tt-project/t731/chain731.done): 0 ok; 21/22 an arm did not finish in 5 jobs; 30 post failed; 31 VBench or
  ref check failed; 40 chip count changed. A failed device job: quote the last 20 lines and first error line of
  /home/smarton/fasth3/data/t731/out_<arm>/<arm>.log before naming a cause.
- Results to read (blx04): /home/smarton/fasth3/data/t731/cmp/table.txt (needs "0 clips byte-identical"),
  vb/vbench.txt, cmp/audio.txt, cmp/ref.txt, stills cmp/stills/ref2v_<case>_s<seed>_{hifi2,lofi,side}.png.
- Verdict rule (as #707): a row passes when |lofi - hifi2| <= hifi2's seed-to-seed sd, or the gap is not significant.

## #731 step 2 (prepared for a pass)
- Branch ttp/t731-10eros-h3-ref2v-lofi-ring-quality-check-, head f7838db0744 = c792a2c68de (#720) with review #725's cuts,
  on origin/ltx-rt e6de7f07de2. Its 3 CPU tests pass (tt-project/t731/cpu-tests.log).
- Pass: add the ref2v result to the commit message (amend), `ttp slop --diff origin/ltx-rt..HEAD`, `ttp checks`, hand off done.
- Fail: replace it with a t2v/fl2v-only default (the pipeline decides from the task and passes it down; ref2v stays HiFi2),
  with a CPU test that ref2v stays HiFi2.
- git fetch fails on blx04 (no ssh agent), so the base is the local origin/ltx-rt; the landing push rebases.

## #730: draft PR to main (queued)
- Worktree tt-project/worktrees/t731-main, branch ttp/t730-minimax-h3-ring-sdpa-fidelity-flag, head 57a777682a0 on
  origin/main a3f2867b12f (3 files, +68/-1). 8 CPU tests pass; pre-commit passes (logs in tt-project/t730).
- `ttp push --own` refuses this branch from a #731 run, so it went through `ttp push --publish` (workstation queue), and
  `gh pr create --draft` through `ttp gh-queue`. Both were queued at 13:05 PST (exit 75).
- Next: `bash tt-project/t730/open-pr.sh` re-runs the same two calls and prints their answers once the workstation ran them.
  If pr create answered before the branch was there, run it again. Record the PR URL, head sha and CI state.

## At the end
- blx06 staging is ledger entry #5655 (expires 2026-11-27): undo with
  `ssh -o BatchMode=yes g14blx06 'rm -rf -- /home/smarton/fasth3/tt-metal/tt-project/worktrees/t731 /home/smarton/fasth3/tt-metal/tt-project/t731 /home/smarton/fasth3/data/t731'`
  then `ttp machines change close 5655` (the review's e2e does not use these files).

## Verdict, 2026-11-20 15:25 PST: ref2v LoFi PASS (step 2a)
- chain731 ended rc 0 (blx06 jobs 954, 957 hifi2; 961 lofi; 32 chips before and after each). 0 of 10 clips byte-identical.
- VBench 5/5 rows, audio 8/8 rows and reference similarity 2/2 rows (DINO, colour histogram against the reference image)
  are within hifi2's seed spread. Same-seed PSNR is low (16.5-21.6 dB): the two arms are different samples of the same
  scene, not a degraded copy (looked at cmp/stills/ref2v_ex1_s3_worst_side.jpg, the clip with the largest audio gap and
  the one dynamic_degree flip: both arms clean). Speed: 1377 -> 1205 ms/step (-12.5%).
- Candidate stays f7838db0744 (= #720's c792a2c68de with review #725's cuts, checked by diff). Its 3 CPU tests pass
  (state/runs/2825/cpu-tests.log); `ttp checks --detach` runs in state/runs/2825. The tests need #702's built tree:
  `B=tt-project/worktrees/t702; env PYTHONPATH=.:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TTP_NO_DEVICE=1 python_env/bin/python -m pytest --rootdir=. --confcutdir=. -q -p no:cacheprovider <ids>`.
- blx06 staging removed and ledger #5655 closed. #730's publish and `gh pr create` are still queued for the workstation
  (exit 75 at 15:20 PST): `bash tt-project/t730/open-pr.sh` prints their answers once it ran them.

## Landing (15:25 PST 11-20, coordinator steer): cap + LoFi default as one push
- Branch head f4651b30096 = f7838db0744 rebased onto the 8-thread cap 2aa2c934a83 (unchanged under it).
- Landing e2e: tt-project/t731e/chain731e.sh (t725's drivers, compared with #707's out_lofi), detached as chain731e.
  Result: tt-project/t731e/chain731e.results, marker chain731e.done (0 = 10 clips byte-identical).
- Next: bash tt-project/t731e/land731e.sh (pushes only on marker 0), then close ledger #5662 with its undo.
