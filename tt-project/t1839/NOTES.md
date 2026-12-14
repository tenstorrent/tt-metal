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

## State 21:31 PST 12-13 (after the 5th compaction)
- Device job t1839a1-051237 on yyz2-d30u08: rc 0, 456 s, 33 clips (warm + seeds 42-51 of twin, arm, 6-step dense), tree 0443ec2fe0de. Clips also on blx04: /home/smarton/fasth3/data/flash-4step-twothirds/out/t1839-served/ (chain1839b rc 0, 21:28 PST). No second job. A further one would go through the box's broker (update 21:27 PST).
- Console LightX2V set: 10 clips (seeds 42-51), see above.
- Read kit committed 9cfad634a5e3 (read1839.py, box1839.sh, post1839.sh). Started detached as `post1839` 21:27 PST; past the occupancy gate 21:29 PST; `put:` 21:30 PST. Log tt-project/state/runs/7189/post1839.log, rc file post1839.rc beside it.
- On the box: X=/mnt/raid/smarton/fasth3-d30u08/t1839; $X/logs/box.log (BOX1839 start / A done / B ... / BOX1839 DONE), $X/rows (bright.json, flick-s<N>.json, bg-*.jsonl, bg-miss.jsonl), $X/viz, $X/crops.
- Early results at any time: `bash tt-project/t1839/post1839.sh fetch` -> D=/home/smarton/fasth3/data/flash-4step-twothirds: rows-box1839/, logs1839/, viz1839/, crops1839/.
- Next: read bright.json (rule verdict), flick rows, bg rows (misses > 1.10 where static_frac >= 10 %), view crops1839/<name>-sheet1.jpg / -sheet2.jpg per miss and write swim / more motion; two ROWS notes; dated sections in $D/rows.txt and private/best-timings/FLASH-LEFT.md (Table 2 line 68, row L1 line 196; rows.txt line 9 wording); tp-commit; tp-commit --check; `ttp obligation receipt o908`; result.json (message < 2500 chars, cells rule/job/console-set/brightness/background/tables, no_push).
- If the run ends first: hand off waiting, retry_when `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7189/post1839.rc`, wake_tier standard.

## 21:45 PST 12-13: reads in, crops still running on the box

- Detached post1839 ended rc 1 at 21:35 PST (`run failed`: the ssh ended), but box1839.sh kept running on
  yyz2-d30u08 (pids 2543089, cropall 2763098 at 21:44 PST). No rerun needed unless crops.log shows CROPS-FAILED.
  Next: `bash tt-project/t1839/post1839.sh fetch`, `python3 tt-project/t1839/sum1839.py crops | cut -c1-300`,
  view `$D/crops1839/<name>-sheet1.jpg` / `-sheet2.jpg` per miss, write verdicts.
- Brightness (rule a, Y stored, frames 24-240, 10 seeds 42-51): twin 96.09 sd 7.77; arm 93.65 sd 6.56;
  6-step dense 93.95 sd 6.05; Console 99.24 sd 6.09. Paired arm - twin -2.44, SE 1.68 (brighter on s45, s46);
  arm - 6-step -0.30 (SE 1.10). None of the three conditions holds -> verdict: within the range.
  Arm, twin and 6-step all below Console's set mean (-5.6, -3.2, -5.3); Console stores Y 0-255, ours 8-242.
- Flicker (crf-23, own mask): arm/twin mean 1.17 (0.83-1.47); arm at or under Console on 6 of 10; twin 9 of 10.
- Background ratio_own, text arm vs twin: 1.06 1.16 0.81 1.17 0.95 0.42 1.32 1.02 0.41 0.81; over 1.10 on s43, s45, s48.
  Yardstick twin vs 6-step dense: over 1.10 on s43 (1.21), s48 (1.33). First+last (1815 clips): ex4s s42 1.70, s43 1.21.
- Seconds: twin 9.81, arm 8.59 (1.22 less; 0.59 over 8.0), 6-step 13.96.
- Left: crops verdicts, ROWS notes, rows.txt dated section, FLASH-LEFT.md lines 68/100/196, o908 receipt, result.json.

## 21:49 PST: rows.txt written, verdicts formed
- Dated section appended to /home/smarton/fasth3/data/flash-4step-twothirds/rows.txt (copy: tt-project/t1839/rows-section.txt); its two
  'the serving host corrects them for users' lines corrected. Crop videos all local (24 mp4 in crops1839/).
- Verdicts: text brightness within the range. Background misses: text s43 more motion, s45 swim (mild, low confidence), s48 more
  motion; first+last ex4s s42 swim, ex4s s43 more motion.
- Left: FLASH-LEFT.md (Table 2 4-step row, the 'darker by 3-10' line, row L1), two ROWS notes, o908 receipt, result.json.

## 21:53 PST: tables written, notes sent, receipt o908 filed
- FLASH-LEFT.md: Table 2 4-step row (line 68), the projection line (101) and row L1 (197) rewritten to the rule's verdict.
- rows.txt: section of 12-13 21:50 PST. Two ROWS notes sent. Obligation o908: receipt filed.
- Ledger #10196 (folder /mnt/raid/smarton/fasth3-d30u08/t1839 on yyz2-d30u08) stays open, expires in 3 days.
- Left: result.json only. Nothing else is planned; no further device job.
