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
- `collect1026.py`: started by the chain every 20 s, and each start leaves three more passes 5 s apart, so a
  pass runs every 5 s (one at a time: `collect1026.lock`; every pass touches `collect1026.alive`). It makes the
  user's folder, hard-links each finished clip into it once its row is in results.jsonl (the driver writes the
  row right after the clip), rewrites `render-seconds.json` there and runs
  `ttp note "result: arm X done, 12 clips in <folder>"` once per arm (marker `noted-X` here; the coordinator
  posts the folder to the user from arm D's note). It prints only when it sends a note: an empty
  `collect1026.log` is normal, the heartbeat is the mtime of `collect1026.alive`.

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
  11-29 by the coordinator's disk cleanup, which also deleted /home/smarton/fasth3/data/t972/dit_cache
  (coordinator update of 21:02 PST 11-29). The broker reset the mesh after the failed job (32 chips back, 20:45 PST).
- 20:47 PST: restored the leaf at t807's path as a reflink copy of sulphur's cache entry
  (/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln, read only;
  531 files, names and sizes equal; ledger #6713). run1026.sh's input checks pass.
- 20:49 PST: chain relaunched from run 3730. The failed step's rows in chain1026oldcases.state were renamed to
  `oldcases.2-job529-missing-cache` (chainlib re-reads a recorded end, so the key had to change). Job 540 queued
  behind 530 (FastH3 t983, running), 535 (quad), 536-539 (sulphur).

- 21:11 PST (run 3736, coordinator update of 21:02 PST): inputs re-checked after the cleanup.
  `find /home/smarton/fasth3/data/t1022 -maxdepth 5 -xtype l` lists nothing. The four cache leaves the job loads
  resolve with every tensor file, as in t1022's own job of 13:55 PST 11-29: transformer 530 tensors (the leaf
  restored at t807's path), text encoder 452 and audio decoder 534 (both in sulphur's read-only cache
  /home/sulphur/tt_dit_cache, not ours to protect), VAE decoder 369 (t828's own folder). The only broken links
  behind them are two in the VAE leaf (`TP1_0_mesh4x8_fp32` and a `.staging-` name, to folders sulphur removed
  on 11-28); the job reads the hashed folder `TP1_0_mesh4x8_fp32_c42e2d98bd5de` beside them, not those. Nothing
  resolves into t972. /home/smarton/models/minimax-h3, t1022/jit and the snapshot tree have no broken links;
  the t889 binaries are there.
- 21:11 PST: collector. Its loop was alive all along (the one line in collect1026.log is from the first chain
  start, 18 s before the script was written), but it made the user's folder only after the first results row,
  and it printed nothing, so it looked dead. Changed as described above, dry-tested on fake rows in a scratch
  folder with a stand-in `ttp` (11 clips: no note; 12th: linked by a 5 s pass, note sent once, no temp files
  left), installed by rename; the chain's loop runs it (heartbeat moves). The user's folder exists, empty.
  A `ttp note` sent with the chain's own environment (run 3730, detached) returned 0.
- 21:11 PST: queue. Job 535 (quad, 25 min limit, started 20:53 PST) running; 536-539 (sulphur, 25 min limit
  each, preemptable, under sulphur's yield guard) queued; 540 fifth. Latest start of 540 if every job ahead uses
  its whole limit: about 22:59 PST. Request to sulphur to let 540 pass: note 395719f914339ce5 (20:52 PST), no
  answer seen. Nothing cancelled or preempted.

## Next step (when the chain's rc file exists)
1. `cat chain1026oldcases.results`; `python3 tt-project/t1026/final1026.py` (read only: per arm the clips in the
   user's folder of 12, mean render seconds beside 3.7 s, job ids, the path fields, mismatches from
   proof-mismatch.jsonl and one clip's stage times for the reconcile line; 48 clips wanted); `cat noted-*`.
2. Fewer than 48 and the chain ended: read batch/run.log's last lines and first error, fix, relaunch the same
   chain (the driver resumes; clips on disk are kept).
3. 48 there: remove the rank line (commit in the harness repo), `tp-commit` this folder's changed tracked files,
   hand off done with per arm: clips of 12, mean render seconds beside 3.7 s, job ids, the path-proof lines.
