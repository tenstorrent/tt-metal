# Task 2021 (H3 two-pass step loop: overlap host and device work): worker notes

Times PST. Run 8221 started 18:07 12-16.

## State (18:33 PST 12-16)
- Worktree is on local measure branch `t2021-marks` (82482c13efa1 + task 1996's marks + db9c8dcfac1f my marks). Never pushed.
  Push branch `ttp/t2021-h3-two-pass-step-loop-overlap-host-and-d` is clean at 82482c13efa1 (no code yet).
- Driver and job body: project root `tt-project/t2021/` (drive2021.py, drive1998.py, fasth3_ab.py, run2021-box.sh,
  stage2021-box.sh), root commit c0f5703ed7f4. Staged on the lane `/mnt/raid/smarton/fasth3-c21u08/t2021` (ledger #11247),
  tree `tree-db9c8dcfac1f`, collect-only check passed.
- Retime job sent 18:32 PST: detached `t2021-retime` (run 8221), broker JOB 365, tag `retime-1`.
  rc file: tt-project/state/runs/8221/t2021-retime.rc; record: tt-project/t2021/broker/retime-1.rec (line 1 `RC <code> SECONDS <n>`).
  Rows on the lane: t2021/out/retime/rows.jsonl (sides p1 = STEP_PARTS 1, p2 = STEP_PARTS 2; each 1 untimed + seeds 42-44).
- Driver uses serving's request steps 8/4/3 with MINIMAX_H3_LCM_DEVICE_STEP unset (the tree's table picks the device step).
- Order 6956 (18:09 PST): picker first+last 10 s comes off the device-step table (task 2032); my picker43 cell is measured on
  the tip's default path. No HyperFlow pins/precision arm here.
- o1095 progress recorded 18:33 PST.

## Next steps
1. Read retime-1: copy rows back (`rsync -a --max-size=400m -e "ssh -o BatchMode=yes -o ConnectTimeout=30"
   yyz2-c21u08:/mnt/raid/smarton/fasth3-c21u08/t2021/out/retime/ /home/smarton/fasth3/data/t2021/out/retime/`), bucket table from
   `parts` (upload = preamble_s - m_index_end_s per stage; static_s; refine scale_noise_s + clone_s; handoff_s - upscale_s;
   ops_dev per step from p2). Sum under 0.1 s a clip -> stop, report rows, build nothing.
2. Else build key (working name MINIMAX_H3_STEP_OVERLAP, on by default, "0" = today's loop) on the push branch; policy.py
   declaration + one no-device test; stage its tree (`stage1593.sh tree <commit> 91b739f8f40b` detached), job `web`
   (unset/on/off; byte-equal sha/audio_sha; misses 0), then p43, f31; other recipes need their env in run2021-box.sh.
3. checks, ponytail review (opus), land via -land branch + `ttp push --detach`, landed note, sulphur note, gap row, o1095 receipt.
4. tp-commit new files under tt-project/t2021/ (broker/*.rec, *.job, reader) and `tp-commit --check`.

## Results
(none yet)
