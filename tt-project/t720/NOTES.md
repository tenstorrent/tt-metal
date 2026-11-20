# t720 + t721 (batch b720, order o80, user #796): LoFi ring matmuls by default for 10Eros H3; FF up / to_qkv LoFi A/B

State 2026-11-20 11:00 PST (run 2789): stopped by the coordinator's update of 10:50 PST (batch budget).
No blx06 device job ran. #720 is handed off with its CPU tests only; #721 is handed back to run on its own.

## #720 (done, CPU only)
- Branch `ttp/t720-10eros-h3-make-lofi-ring-matmuls-the-def` (worktree tt-project/worktrees/t720), base origin/ltx-rt
  e6de7f07de2, one commit: c792a2c68de. Not pushed.
- Pruned-layout (`adaln_curve`) H3 blocks pass LoFi to their attention's ring SDPA matmuls;
  `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2` is the way back. Caveat: the hook is the pruned layout (comfy_pruned), so it
  covers every pruned checkpoint, not only the 10Eros file. Base H3 and Turbo keep HiFi2.
- CPU tests, 3 pass on c792a2c68de (models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py, exact ids
  `::test_ring_sdpa_default` (2 cases) and `::test_ring_sdpa_flag_beats_default`), with #702's build:
  `T=tt-project/worktrees/t702; env PYTHONPATH=$PWD:$T/ttnn:$T/tools LD_LIBRARY_PATH=$T/build_Release/lib TT_METAL_HOME=$T TTP_NO_DEVICE=1 python_env/bin/python -m pytest --rootdir=. --confcutdir=. -q -p no:cacheprovider <ids>`
- `ttp checks` passed on c792a2c68de (3 checks; state/runs/2789/checks.log).
- The e2e on blx06 (seeds 3 and 4, compared with #707's lofi arm in data/t707/out_lofi) and the landing are the
  coordinator's review task's: it stacks c792a2c68de on the reviewed torch cap 2aa2c934a83 and runs one e2e for both.

## #721 (handed back; code written before the update, no device work)
- Flags commit 93954fddefc is kept on local branch `b720/t721-flags` (parent c792a2c68de; not pushed, off #720's
  branch): `MINIMAX_H3_FF_UP_MM_FIDELITY` and `MINIMAX_H3_QKV_MM_FIDELITY`, default HiFi2 (nothing changes unset),
  with CPU tests `::test_ff_up_and_qkv_flags` (2 cases) and `::test_feedforward_routes_ff1_config` (6 pass with #720's).
  #721's own run can cherry-pick it.
- Stop-rule finding: #702's LoFi ring arm is 14-24 dB PSNR (yuv) from all-HiFi2 on the same clips (the 8-step
  sampler's trajectories diverge) and still passed #707's judging; hifi2 reruns are byte-identical. So a PSNR in the
  bf8 range (20-24.5 dB) does not by itself tell a bad family: judge a family by its saving first, then by #707's tools.

## Device stage, prepared and not run
- Staged on blx06 (ledger #5643, files only, ends 2026-12-04): overlay `worktrees/t720` = models/, conftest.py,
  pytest.ini at 93954fddefc (both commits; 7924 files checked against git blobs; stamp T720_COMMIT), task folder
  tt-project/t720, data/t720 (empty but tmp/). `TT_METAL_HOME` stays #702's built tree (ledger #5604, f54355e39aa),
  read only: the branch changes Python under models/tt_dit only, and the warm kernel cache data/t702/jit is keyed
  on that path. Collect-only check passed (collect720.sh). device-lint passed for `bash run720.sh default`.
  Undo: `ssh -o BatchMode=yes g14blx06 'rm -rf -- /home/smarton/fasth3/tt-metal/tt-project/worktrees/t720 /home/smarton/fasth3/tt-metal/tt-project/t720 /home/smarton/fasth3/data/t720'`, then `ttp machines change close 5643`.
- Arms (run720.sh, one broker job each, -t 600, preemptable): default (no flag, seeds 3-4), ring / ffup / qkv
  (seeds 0-2), `<arm>34` (seeds 3-4). chain720.sh runs them with chain_job, fetches results, runs post720.sh
  (cmp720.py: saving per family against the ring arm, 0.15 s threshold, PSNR/PCC/byte-identity against #702/#707 arms).
- The chain ran for under 2 minutes: it submitted broker job 912 (`run720.sh default`), which was cancelled while
  queued (`tt-device-mcp kill 912`, status killed, no runtime). chain720.state was moved to chain720.state.run2789
  so a relaunch does not adopt job 912.
- Reuse by #721: `ttp detach --step none --idle-ok "waits on the blx06 broker" chain720 -- bash tt-project/t720/chain720.sh`
  (drop the `default` arm if the review task already ran #720's e2e). Quad task #13447's glx_reset series holds
  `ttp lock blx06-device` during its jobs; blx06-submit.sh waits on that lock.
