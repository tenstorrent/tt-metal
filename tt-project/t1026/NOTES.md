# t1026: old test cases for the low-res first-2 look (user msgs 1731, 1734; 19:32 and 19:34 PST 11-29)

48 clips: 10Eros-Max v1.0 Turbo (/home/sulphur/models/v1/v1t.safetensors), text, 10 s, 1344x768, 4 forwards,
cases 1-4 of /home/smarton/chat-run/fx-old/fixtures.json (key video_prompt) x seeds 42-44 x arms D, F, T, S, all on
the snapshot of ltx-rt 4dd5215c522c (t1022's tree, binaries, kernel cache and weights, read as they are).

## What is here
- `drive_t1026.py`, `run1026.sh`, `chain1026.sh`, `blx04-submit.sh`, `fasth3_ab.py`: copies of t1022's, changed
  only in the arm table (D, F, T, S), the case key (ex<case>_s<seed>), the clip name and the label `oldcases`.
  T is t1022's arm A and S its arm S, with t1022's path proof asserted. D and F are checked the same way, but a
  mismatch goes to `proof-mismatch.jsonl` in the output folder (and into the hand-off) instead of failing the job.
- `cases.json`: the 12 rows (4 prompts x 3 seeds).
- `collect1026.py`: run by the chain every 20 s; hard-links finished clips into the user's folder, rewrites
  `render-seconds.json` there and runs `ttp note "arm X done: ..."` once per arm (marker `noted-X` here).

## Where things are
- Job output: /home/smarton/fasth3/data/t1022/out/4dd5215c522c-oldcases/ (results.jsonl, setup.jsonl, clips,
  batch/run.log).
- User's folder: /home/smarton/fasth3/private/lowres-first2-v1t-10s-old-cases/ (<arm>_ex<case>_s<seed>.mp4 and
  render-seconds.json).
- Chain: `ttp detach chain1026` from run 3730 (rc file tt-project/state/runs/3730/chain1026.rc; run 3721's died
  with the host reboot of 20:12 PST 11-29, run 3725's ended failed with job 529); state chain1026oldcases.state, results chain1026oldcases.results,
  end marker chain1026oldcases.done. After another reboot: relaunch the same command
  (`ttp detach chain1026 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1026/chain1026.sh 4dd5215c522c`);
  it adopts the recorded job.
- Rank: "1026": 1 in harness/bin/fasth3-blx04-ranks.json (harness commit d51b2217). Remove the line and commit
  again in the harness repo at the final hand-off.

## State
- 19:54 PST 11-29: blx04 job 515 queued behind another project's job 514 (its 25 min limit ends about 20:05 PST).
- 20:12 PST 11-29: the broker power-cycled the box (1 of 32 chips off the bus) and the host rebooted. Job 515
  never ran: the broker marked it expired ("the host rebooted since it was queued"). No clip existed.
- 20:15 PST: chain relaunched from run 3725. chain1026.sh now counts a job with status expired as no try and
  submits the next one (before, it would have ended the chain as failed).
- 20:17 PST: job 529 queued, first in the queue behind another project's job 528 (25 min limit, started 20:17 PST).
- 20:42 PST: job 529 failed (exit 3) in 0.3 s, before any device use: run1026.sh's input check found no
  .../t1022/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json.
  t1022's cache links end in /home/smarton/fasth3/data/t807/dit_cache, and that folder was deleted at 17:48 PST
  11-29 (who: not found). The broker reset the mesh after the failed job (32 chips back, 20:45 PST).
- 20:47 PST: restored the leaf at t807's path as a reflink copy of sulphur's cache entry
  (/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln, read only;
  531 files, names and sizes equal; ledger #6713). run1026.sh's input checks pass.
- 20:49 PST: chain relaunched from run 3730. The failed step's rows in chain1026oldcases.state were renamed to
  `oldcases.2-job529-missing-cache` (chainlib re-reads a recorded end, so the key had to change). Job 540 queued
  behind 530 (FastH3 t983, running), 535 (quad), 536-539 (sulphur).

## Next step (when the chain's rc file exists)
1. `cat chain1026oldcases.results`; `ls /home/smarton/fasth3/private/lowres-first2-v1t-10s-old-cases/*.mp4 | wc -l`
   (48 wanted); `cat noted-*`; `cat /home/smarton/fasth3/data/t1022/out/4dd5215c522c-oldcases/proof-mismatch.jsonl`.
2. Fewer than 48 and the chain ended: read batch/run.log's last lines and first error, fix, relaunch the same
   chain (the driver resumes; clips on disk are kept).
3. 48 there: remove the rank line (commit in the harness repo), `tp-commit` this folder's changed tracked files,
   hand off done with per arm: clips of 12, mean render seconds beside 3.7 s, job ids, the path-proof lines.
