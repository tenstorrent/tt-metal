# t1081 notes (resume here)

Task: 20-seed check of H3_VAE_TILE_OVERLAP=32 at 10 s and 4 s, and the lofi decode arm, on Mystic stream clips.
Rule: /home/smarton/fasth3/private/streaming/cuts/RULE.txt + /home/smarton/fasth3/private/streaming/vae-cuts/AMENDMENT.txt
(written 23:39 PST 11-30 before any clip). Data: /home/smarton/fasth3/data/t1081 (ledger #6794), results:
/home/smarton/fasth3/private/streaming/vae-cuts (ledger #6796). Tree: ltx-rt ad0eadcc6592 snapshot in data/t1081.

## State, 23:41 PST 11-30
- Plan note posted 23:40 PST (4 jobs, about 28 box-minutes). Chain launched detached 23:41 PST from run 3913:
  `ttp detach chain1081 ... -- bash tt-project/t1081/chain1081.sh ad0eadcc659256d492a62aac3f377238979c4ea8`
  labels o10 o4 lofi d10; one line a job in tt-project/t1081/chain1081.results; chain1081.done holds its exit code.
  blx04 was in a broker hold (degraded, eth/fabric fault) at 23:39 PST, with task 1079's job 827 queued: the chain
  waits for both.
- Job outputs: data/t1081/out/ad0eadcc6592-<label>/ (results.jsonl, decodes.jsonl, renders.jsonl, setup.jsonl, run.log).
  After each job the chain makes crc-checked lossless copies in data/t1081/exports and frees the raw frames.
- The chain calls `hook1081.sh timed-done <sha>` once no timed job is left (scoring may start) and `hook1081.sh
  all-done <sha>` at its end, if the hook file exists by then.

## State, 00:12 PST 12-01
- score1081.py and hook1081.sh are in place and committed (tested end to end on task 1066's clips under this task's
  names; the test folder is removed). The chain runs the hook itself: `timed-done` beside the d10 job (measures in
  5-minute slices through fasth3-cpu, one serial VBench list through `fasth3-score --local --list`, about 3.6 h for
  96 clips), `all-done` at its end (stages again, VBench again for late clips, a first `judge`).
  Hook log: tt-project/t1081/chain1081.hook.log; VBench: data/t1081/vbench.out, logs data/t1081/vb/<clip>.log.
- First job 834 (label o10) was first in the blx04 queue at 00:11 PST behind a quad job (25 min cap, from 23:48 PST).
- The chain's rc file (run 3913's folder) appears only after the hook ends. By hand, if the hook did not run:
  `ttp detach score1081 --idle-ok "scoring on blx04's places" -- bash tt-project/t1081/hook1081.sh all-done <sha>`.

## State, 01:22 PST 12-01 (message id 2074 taken in)
- Jobs 834 (o10, 431 s) and 843 (o4, 286 s) ended clean: 40 decodes each, lossless copies made. About 12 box-minutes.
  Both ran with prompt reuse on (the default): 13 of 20 clips at 10 s and 14 of 20 at 4 s took a kept text encode.
- Message id 2074 (00:06 PST 12-01): no 8-forward runs; real streams send a new prompt every clip. No 8-forward
  clip ran in this task. Amendment 2 (01:13 PST, in AMENDMENT.txt, before any clip was opened or scored): the
  background reference is the all-dense 4-forward clip (dddd, H3_SOL_DENSE_JOB=1) of the same prompt, seed, frames
  and length, stems fl4-dense-4s-<key> (rendered in the lofi job) and fl4-dense-10s-<key> (job d10), for all four
  cells. run1081.sh sets MINIMAX_H3_PROMPT_REUSE=0 for the two jobs left and refuses a driver with an 8-forward arm.
- score1081.py: whole-clip times of jobs 834/843 are labelled 'prompt reuse on' and stand beside the time with a
  full text encode a clip (the kept encode replaced by the mean of the full encodes of the same job); verdict.json
  has clip_s (full encode), clip_timed_s, clip_reuse_on. Dry run (speed only): 10 s decode 1.30 -> 1.12 s, clip
  9.16 s as timed, 9.45 s with a full encode; 4 s decode 0.65 -> 0.54 s, clip 4.03 s as timed, 4.34 s.
- The old chain ended at the lofi input check (switched off by a skip file at 01:11 PST, removed at 01:18 PST).
  Relaunched 01:19 PST from run 3931, same command; done labels are skipped. Its log and rc file:
  tt-project/state/runs/3931/chain1081.log and chain1081.rc. Wait probe: tt-project/t1081/probe1081.sh (reads
  only the results lines after the last 'relaunch' line). At 01:21 PST the lofi submit was refused and retried
  every 60 s only because two FastH3 jobs (851 of task 1079, 852 of task 1082) already waited behind job 847.
- Data: `du` shows data/t1081 at 20 G, but jit/ (13 G) is a reflink copy of task 1030's kernel cache and shares
  its blocks; our own data is about 7 G. lofi adds about 2 G, d10 about 2.3 G plus about 9 G of raw frames that
  export1081 frees after the crc-checked copies.
- For table-end.txt at the last wake: task 1066's clip fl4-ctl-4s-ca-s6 took 10.47 s because the alley 4 s rung
  compiled inside that counted clip (its job 788), so the lofi-4s whole-clip mean (5.79 s) is not a steady time;
  the background reference has 4 dense forwards, not the rule's 8 (a ddds clip differs in its last forward only).

## State, 02:45 PST 12-01 (message id 2086 taken in; run 3943)
- Message id 2086 (01:45 PST): export = x264 veryfast crf 17 from the lossless frames, no sharpen, measures on that
  export, an `export:` line first in TABLE.txt; added cells dddd-vs-ddds-4s-20seeds and -10s-20seeds (CPU only, no
  new job), each sent as its own `result:` note as soon as its reference job ends, before the overlap/lofi scoring.
  Amendment 3 (AMENDMENT.txt, written 02:24 PST, before any clip was opened; first clip opened 02:32 PST).
- score1081.py: every measure reads data/t1081/stream/<clip>.mp4 (crf 17, made once from the lossless copy by
  `spath`); pairs are made from the lossless copies with the same recipe; stages `stream`, `dddd4`, `dddd10`,
  `bgd4`, `bgd10`; `score1081.py dddd 4s|10s "<job text>"` writes vae-cuts/dddd-vs-ddds-<len>.txt/.json and prints
  the note; judge puts the export line and the two dddd cells first. The served clip's stage seconds come from
  out/<sha>-o4|o10/renders.jsonl (name fl4-<len>-<key>).
- Jobs: 834 (o10, 431 s), 843 (o4, 286 s), 860 (lofi + 24 all-dense 4 s references, ended 02:21 PST, 40 clips),
  867 (d10, 24 all-dense 10 s references) submitted 02:32 PST, second in the queue at 02:40 PST.
- Scoring: `ttp detach score1081` from run 3943 at 02:40 PST runs `hook1081.sh score <sha>` (log
  tt-project/t1081/chain1081.hook.log; rc tt-project/state/runs/3943/score1081.rc): 4 s dddd cell and its note,
  VBench list beside the CPU stages, the 10 s dddd cell as soon as job 867's copies are there (checked before every
  slice), the wait for job 867, the stages again, judge, brief. Markers: data/t1081/dddd-<len>.note, .sent, .tries.
- The chain's own first `timed-done` hook (pid 1956906, the script text from before message id 2086) still waits on
  tt-project/t1081/hook.hold. It must never go on (it would score in the old order and post an old note). The hold
  file stays. The chain (run 3931) goes on with job 867 and its lossless copies, then blocks on that hook: at the
  last wake, once job 867's copies line is in chain1081.results, stop it with
  `ttp detach --stop tt-project/state/runs/3931/chain1081.rc --why "its first hook is replaced by score1081"`,
  then remove hook.hold. (The guard refuses a kill of that pid by hand.)
- Wait probe: tt-project/t1081/probe1081.sh (score1081.rc, or 07:05 PST: the orders' deadline is 08:00 PST).

## Next
0. Check data/t1081/dddd-4s.sent and dddd-10s.sent (the two result notes went out; else run the `dddd` command by
   hand and post its output). Stop the blocked chain as said above.
1. When the scoring ends: tt-project/t1081/chain1081.results (one line a job), chain1081.ran (job ids; box-minutes
   from `tt-device-mcp status` runtimes), chain1081.hook.log, data/t1081/judge.out, vae-cuts/TABLE.txt.
   A failed job: quote the last 20 lines of its broker log and its first error line; fix; relaunch the same chain
   command (chainlib adopts recorded jobs; done labels are skipped).
2. The look by AI: pairs/stills/pages/*.png (index.txt), then single stills where a page shows something. Write
   tt-project/t1081/look.json: {"<cell>": {"note": "...", "miss": "" or "what"}} for all four cells.
   Optional: gap.txt (open cuts, appended to the gap line), table-end.txt (not measured, proposal texts).
3. `fasth3-cpu $PY -I tt-project/t1081/score1081.py judge` (final TABLE.txt, verdict.json), `brief`.
   One `ttp note "result: ..."` per cell (PST times), proposal text for each pass with the line
   `open condition: the user's look at the pairs`, `ttp obligation progress o350`.
4. Cleanup: data/t1081/jit after the last device job; lossless copies stay while pairs or scores may be redone
   (data under 20 G); tp-commit --check; result.json with `message`, `cells`, `no_push`, job ids, box-minutes,
   follow-ups (default-on proposal for each pass, wider lofi check).
