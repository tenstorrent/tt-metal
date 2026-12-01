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

## Next
1. score1081.py (from t1066/score1066.py; never edit t1066's tools) and hook1081.sh.
2. After the chain: measures, VBench list (fasth3-score --local --list, detached), bgstab, seams, sheets, pairs.
3. The look by AI on stills, verdict per cell, `ttp note "result: ..."` per cell, TABLE.txt, proposal text.
4. Cleanup: data/t1081/jit after the last device job; scratch; tp-commit --check; result.json with `message`.
