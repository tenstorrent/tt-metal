# t1839 notes (state at 21:22 PST 12-13)

Run 7189 started about 21:01 PST; hand off by about 22:31 PST. Chat was told rows about 22:30 PST.

## Done
- Rule: tt-project/t1839/RULE-fair.txt (commit d0719a8a29fc), never rewritten.
- Device job t1839a1-051237 on yyz2-d30u08 (lane; moved there from yyz2-c21u08 after update 21:10 PST, message id 5636):
  rc 0, 456 s on the device, 21:12:37-21:20:14 PST. Tree 0443ec2fe0de (ltx-rt 721c4cfd08d2 + endpoint fix e22a55b68f4d,
  never pushed), lane build a29b7b89691c. Clips on the box: /mnt/raid/smarton/fasth3-d30u08/t1839/out/t1839-served/
  (warm 42 + seeds 42-51 of twin d3, arm d3-r, 6-step d5 planned). Job log: data/flash-4step-twothirds/joblogs/.
- Console LightX2V text clips: 10 (seeds 42, 43 on record from task 1762, 12-13 about 09:40 PST, in
  data/flash-still/console-text/clips; seeds 44-51 fetched 12-13 21:13-21:17 PST in
  data/flash-4step-twothirds/console-text/clips). Whether the Console honours the seed is unknown.
- Update 21:20 PST: after our job tt-buddy's broker install holds the locks of d30u08 and c21u08 for about 30 min:
  no new direct device job, none queued behind it; a second job only through the broker once it answers.
  watch1839.sh guarded the chain against a second send (job ended rc 0, nothing to do).
- Ledger #10196 open for the folder on d30u08 (expires in 3 days). Obligation o908: progress sent once, receipt owed.

## Next (in order)
1. read1839.py (modes bright, flick, crops; imports t1815/read1815.py) + post1839.sh; run on d30u08's CPUs at nice 19
   (`ttp lock --cpu yyz2-d30u08`; without it at nice 19 if it waits over 5 min behind the install).
   Kit on the box from $T/t1815/post (bgstab.py, enc1781a.py, read1815.py). Console clips copied to $X/console.
2. Brightness table and rule verdict; flicker rows beside Console; bgstab ratio_own for new text pairs (--viz);
   crops + sheets for each miss (1815's text s43, first+last s42 and s43, and new misses); view sheets, write
   swim / more motion.
3. ROWS notes (two), dated sections in data/flash-4step-twothirds/rows.txt and private/best-timings/FLASH-LEFT.md
   Table 2 (rewrite 'text darker' to the rule's verdict), tp-commit, tp-commit --check, obligation receipt o908,
   result.json (message under 2500 chars, cells rule/job/console-set/brightness/background/tables, no_push).
