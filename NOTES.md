# Task 1942 notes (updated 20:05 PST 12-15)
Done: kit in tt-project/t1942 (drive1942.py, run1942.sh, chain1942.sh, blx04-submit.sh, env1942.yaml), copied to
/home/smarton/fasth3/data/t1942/job; tree = t1936's (c43101b15110), dit cache leaves symlinked.
Arms: plain (t2va) p83 = 8 small+3 full LCM (f302 plain cell), p32 = 3+2 LCM; voice (ref2va) v1 = one pass Euler 8 steps
(as served), vs = 3+2 LCM split keys, load has MINIMAX_H3_WARMUP_SPLIT_VOICE (same keys), warm_split_voice() called.
Seeds 42-44, seed 42 of each arm untimed (saved), timed rows 43/44.
Running: `ttp detach chain1942` (run dir state/runs/7743: chain1942.log/.rc); steps c1: plain:p83,p32 then voice:v1,vs, 3 tries each.
Waits on blx04 occupancy (live user stream, 20:01 PST). Rows: /home/smarton/fasth3/data/t1942/out/c1/{plain,voice}/rows.jsonl,
clips/frames/audio next to them. Job log: data/t1942/chain-steps.log.
Next: when rc exists -> box-hours add, rows table (fasth3_ab.py table), quality reads (ECAPA /home/smarton/fasth3/data/ecapa,
background tool /home/smarton/fasth3/private/background-stability/TOOL), ROWS notes, sheet in /home/smarton/fasth3/private/,
reply to sulphur (ttp note --reply 6787fa22d24ca837) or fix path if vs falls back/errors/worse.
