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

## Next
1. When the chain ends: tt-project/t1081/chain1081.results (one line a job), chain1081.ran (job ids; box-minutes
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
