# t2010 notes (13:36 PST 12-16)
Done: code read of the defaults (FIRST note). Timing driver drive2010.py, run2010.sh, blx04-submit.sh, chain2010.sh (copies in /home/smarton/fasth3/data/t2010/job).
State: chain2010 detached (run 8086, rc file chain2010.rc). It submits J1 (hf8 x4 seeds, v1t p4 x4, hfx hf8 x3) to the blx04 broker when no other owner's job waits; a refusal is retried every 30 s (log /home/smarton/fasth3/data/t2010/chain.log). Then J2 (v1p vs v1t) if time.
Rows: /home/smarton/fasth3/data/t2010/out/<model>/ done-*.json and rows.jsonl.
Next: when chain2010.rc exists, read rows, make the table (s/forward median and spread, sampler apart, stages, AICLK, load1), the answer with causes and residue, ROWS note, box-hours, result.json (no_push, cells hf8 and em-full).
