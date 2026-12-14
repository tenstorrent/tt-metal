# Task 1901: Flash Fast, job kinds alternated in one process (order 5947, obligation o937)

no_push. One timing job (two at most) on yyz2-d30u08 through tt-buddy's broker with the kit (send.sh run, BROKER_BOX_QUIET=1).

## Files
- `drive1901.py`: task 1893's driver + watches per clip (new programs by stage mark and by forward, weight loads
  `cache.load_model`, frees `Module.deallocate_weights`, trace releases, live traces, loaded modules, device memory),
  a digest of the frames (`sha`) and of the sound (`sound_sha`) per clip, and at job start the sha256 of the build's
  loaded libraries, the driver files, the inputs and the weights manifest (`weights.json`, made by `box/stage1901.py`).
- `box/r1901.sh <job> <plan> fl`: the box script (tree c1386094baad over build a29b7b89691c, switches as served).
- `box/stage1901.py <job folder>`: CPU-only staging on the box (changed picture copies in `in/{D,E,F,G}`, `weights.json`).
- `plan-a1.json`: 12 clips, seeds 51-62, a new prompt and new pictures on each: fl (first of the process, no gate),
  text, fl, text, fl, text, text, fl, fl, then with syncs at the stage marks: text, fl, fl.
- Box folder: /mnt/raid/smarton/fasth3-d30u08/t1901 (ledger entry needed when made).

## What is known from code (origin/ltx-rt c1386094baad, read only)
- pipeline_minimax_h3.py 5185-5189: `if self.trace_denoise and not warm: self._release_traces_for_recapture()`; `warm`
  needs `cond_bound` (the condition-video buffer bound): suspect for a cost that returns at a change of kind.
- residency.py 80-94: `Residency.load` evicts the modules in `entry.evicts` (Offload.evict -> deallocate_weights) and
  calls `release_traces` on evict. Transformer registered with evicts = ref encoders that are not kept (2515-2530).

## State
- 08:53 PST 12-14: staged on the box (/mnt/raid/smarton/fasth3-d30u08/t1901, ledger entry 10495; checksums match), job a1
  sent = broker job 253 on yyz2-d30u08 (behind jobs 251 of task 1891 and 252 of task 1900). Jobs used: 1 of 2.
  Sender: `ttp detach` name t1901-a1, log and rc in tt-project/state/runs/7420/t1901-a1.{log,rc}
  (check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7420/t1901-a1.rc`). `ttp obligation progress o937` recorded.
- On the box: rows in t1901/out/a1/{results,setup}.jsonl, run log t1901/jobs/a1.log, quiet rows in
  /mnt/raid/smarton/fasth3-d30u08/quiet/rows.log. Exit 0 = all 12 clips, 7 = stopped on time (rows kept), 75 = nothing opened.
- 08:58 PST: (a) is DONE: FRESH-INPUT.md corrected (counts and seeds only; line 'Correction 08:56 PST 12-14'), answer sent
  as note 981d9335eb81af9f (reply to 15de16499ccfef3b). Do not redo.
- 08:59 PST: read1901.py written (`python3 tt-project/t1901/read1901.py tt-project/t1901/out/a1/results.jsonl [quiet rows.log]`).
  Second-arm option written LOCALLY ONLY (drive1901.py T1901_MESH=serving, r1901.sh fifth argument `serving`): the box still
  holds a1's copies (commit 336fe8955b09). For the second arm: scp drive1901.py and box/r1901.sh to
  yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1901/ (after a1 has ended), then send.sh run ... 1901 a2 570 ... --
  bash /mnt/raid/smarton/fasth3-d30u08/t1901/r1901.sh a2 plan-a1.json fl flash serving. Only if a1 shows no returning cost.
- Broker at 08:58 PST: job 251 (task 1891) running since 08:52, 252 (task 1900) next, then 253 (mine): start by about
  09:10 PST, end by about 09:20 PST. Host load 10.6 (the quiet gate waits up to 150 s, rows then say clean: no).
- Fetch after the end: `mkdir -p tt-project/t1901/out/a1 && scp yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1901/out/a1/{results,setup}.jsonl
  yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1901/jobs/a1.log tt-project/t1901/out/a1/` and the lines of
  /mnt/raid/smarton/fasth3-d30u08/quiet/rows.log that name 1901.
- Next: [(a) done] (a) task 1893's table corrections (counts and seeds only) in /home/smarton/fasth3/private/best-timings/FRESH-INPUT.md
  and the answer by `ttp note --reply 15de16499ccfef3b`; (b) when a1 has ended: copy out/a1 + jobs/a1.log to
  tt-project/t1901/out/a1/, write read1901.py (after t1893/read1893.py): per clip wall, before forward 1 by stage, each
  forward, decodes, new programs, loads, frees, trace releases, device memory, load, chip clock, clean, digests;
  compare fl_after_text_N with fl_after_fl; (c) cost returns: cause line (file:line) and whether text needs the memory;
  does not return: second arm with serving's device parameters (task 1891's g4), one more job at most;
  (d) `ttp note "ROWS kind change: ..."`, `ttp note --reply e507442db34a726d`, `ttp note --to sulphur`, section in
  FRESH-INPUT.md, box-hours row if collect did not book it, `ttp obligation receipt o937`, tp-commit --check, result.json.
