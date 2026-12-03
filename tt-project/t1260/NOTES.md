# Task 1260: 4 small + 2 full against one pass 4 on a chain of four first+last-frame clips

State at 13:05 PST 2026-12-03: finished. Nothing is left to run.

## Result

At the joins of the 4-clip chain, 4 small + 2 full (token `f4r2-2p`) does NOT hold against one pass 4 as served
(token `f4-eu`): right after every join its hedgehog head dips. Head pulse by RULE-CHAIN.txt (3 px counts as a dip):
4+2 +1.3, +4.3, +6.8, +7.7 px at clips 1-4; one pass 4 +0.6, -0.9, -1.4, -1.4 px. The head sinks about 21 px over
frames 2-6 after each join and comes back. The look (J5) agrees. Do not put 4+2 on streams as it is.

- Times (blx04's, job 488, text encode paid on clips 2-4 of both arms): one pass 4 9.56, 9.91, 9.90, 9.90 s; 4+2
  9.58, 9.83, 9.87, 11.17 s (clip 4 carries a 1.1 s one-off outside its forwards). No gain on one footing.
- Join frame: 4+2 is less dark (-5.1 to -5.6 against -7.3 grey levels) and keeps more hair detail (0.97-0.99
  against 0.88). Flicker: sign text 0.70-0.72, leaves 0.79-0.82 of one pass 4's.
- Last frame against the last picture: 4+2 30.4-31.3 dB against 28.9-29.3 dB.
- One seed (44), one case (hedgehog ex4), one chain. VBench was not run.

## Where things are

- Table and files the user reads: `/home/smarton/fasth3/private/stream-split/chain/` (TABLE-CHAIN.txt, RULE-CHAIN.txt,
  clips/, pairs/, sheets/, crops/, rows/, records/, warmup/). `TABLE-CHAIN.txt` here is a copy.
- The rule was written before any clip was opened: RULE-CHAIN.txt, sha256 in RULE-CHAIN.sha256, never rewritten.
- The one blx04 broker job: 488 (12:34:34 to 12:38:54 PST, completed, exit 0), 11 renders: 2 warm-ups + 4 chain
  clips of one pass 4, 1 warm-up + 4 chain clips of 4+2. Tree copy of ltx-rt 51a4e808fa4c, build e73131f2687c,
  task 1236's v1t leaf (no new weight leaf).
- Scripts: chain1260.sh (the chain), run1260.sh and drive_t1260.py (the job), post1260.sh (exports, rows, look
  files), measure1260.py (the rule's rows). spec-chain1260.txt and chain1260.results are the job's spec and result line.
- The lossless frame dumps and the data folder /home/smarton/fasth3/data/t1260 are deleted (ledger entry 7215
  closed). The rows are re-made from the exports and the job's records:
  `T1260_O=/home/smarton/fasth3/private/stream-split/chain/records python -I measure1260.py rows` (checked: same rows).
- Note to sulphur: id cec68628d5222000 (text in note-sulphur.txt), read by sulphur's daemon.

## Not known

The dip's cause (the small pass, the learned upscaler or the second pass at the start frame); whether the served
stream worker pays the text encode on each chain clip; whether the 1.1 s one-off of 4+2's clip 4 comes back.
