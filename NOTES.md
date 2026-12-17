# Task 2021 notes (state of 18:40 PST 12-16, run 8221)

Worktree is on local measure branch `t2021-marks` (never pushed): ltx-rt tip 82482c13efa1 + task 1996's marks + my marks
of the hand-off and refine scale_noise (db9c8dcfac1f). Push branch `ttp/t2021-h3-two-pass-step-loop-overlap-host-and-d`
is clean at 82482c13efa1 (no code yet).

## Done
- Lane yyz2-c21u08 staged: `tree-db9c8dcfac1f` (marks), job files in `$L/t2021/job` (`tt-project/t2021/stage2021-box.sh`).
  Ledger entry #11247.
- Job `retime-1` (broker job 365, 218 s, RC 0): WRONG RECIPE, rows dropped. I had set request steps 8; serving passes 9
  (scheduler runs one fewer). With 8 the clip ran one pass of 7 full forwards with the host step (16.0 s).
- Fixed driver (request steps 9 / 5 / 4 as drive1998), job renamed `retime2`, restaged.
- `retime2-1` sent 18:33 PST: broker job 369, detached as `t2021-retime2`
  (rc file `tt-project/state/runs/8221/t2021-retime2.rc`, record `tt-project/t2021/broker/retime2-1.rec`).
- Reader: `python3 tt-project/t2021/read2021.py /home/smarton/fasth3/data/t2021/out/retime2 parts`.

## Orders that changed the plan
- 6956 (18:09 PST): the picker first + last 10 s cell comes off the device-step table (task 2032); I measure the
  overlap there on the tip's default path. No HyperFlow pins / precision arm from me.
- 6976 (18:35 PST): until 19:45 PST read the box's broker status before each new submit
  (`ssh yyz2-c21u08 "tt-device-mcp status"`); wait while a t2035 job is queued. Never kill or cancel a job.

## Next
1. When `retime2-1.rec` line 1 says `RC 0`: copy rows back
   (`rsync -a --max-size=400m -e "ssh -o BatchMode=yes -o ConnectTimeout=30" yyz2-c21u08:/mnt/raid/smarton/fasth3-c21u08/t2021/out/retime2/ /home/smarton/fasth3/data/t2021/out/retime2/`),
   run the reader. Pieces: upload = `preamble_s - m_index_end_s` per stage, `static_s`, refine `scale_noise_s`, LCM
   `ops_dev` (side p2) x steps, preamble per stage. Sum under 0.1 s a clip: stop, report rows, build nothing.
2. Else build on the push branch: key `MINIMAX_H3_STEP_OVERLAP` (on by default, "0" = today's loop) in policy.py; host
   bf16 conversion of the latent rows (`tensor.from_torch(..., on_host=True)`) before the static block's
   `ttnn.synchronize_device`, `to_device` + `update` after; refine scale_noise overlap. One no-device test of the key.
3. Stage its tree (`bash tt-project/t1593/stage1593.sh tree <commit> 91b739f8f40b`, detached), job `web`
   (unset / on / off, byte-equal, misses), then checks, review, land, cells p43 / f31 / others, notes to sulphur.
