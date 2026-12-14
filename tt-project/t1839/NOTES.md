# Task 1839 notes (Flash 4-step two-thirds first forward on text: fair brightness read, swim or motion)

State at 21:17 PST 12-13 (run 7189, started about 21:01 PST; hand off by about 22:31 PST).

## Done
- Rule file `RULE-fair.txt` committed before any new clip (d0719a8a29fc). Never rewrite it.
- Job kit committed (1a00ab7381af, d2e263fa5219): `chain1839.sh`, `job1839.sh`, `drive1839.py`, `cases1839.json`,
  `tasks/served-sol5d1-0443ec2fe0de-a29b7b89691c.env`.
- Tree of the job: local commit 0443ec2fe0de94d3f021b65cebea41cd307ca460 = ltx-rt tip 721c4cfd08d2 + endpoint fix
  e22a55b68f4d (never pushed; ref refs/fasth3-scratch/t1839-tree), served by lane build a29b7b89691c.
  All three sets (4-step dense twin, two-thirds arm, 6-step dense) are rendered again in one job: no clip of task 1815 reused.
- Finding: task 1815's arm ran the bicubic upscale (tree default), not the learned upscaler the spec assumed.
  Kept bicubic here so the arm is the same lever; say so in rows and in `context_gaps`.
- Box: moved from yyz2-c21u08 to yyz2-d30u08 (update 21:10 PST, message id 5636, order o913; c21u08's lock was held by
  task 1840, d30u08 was free). Folder on the box: /mnt/raid/smarton/fasth3-d30u08/t1839 (change ledger #10196, open).
  c21u08 ledger entry #10195 closed (empty folders removed).
- Update 21:15 PST: tt-buddy installs a broker on d30u08 tonight. Before any NEW device job check
  `ssh yyz2-d30u08 'command -v tt-device-mcp'`: if it answers, submit through it, else `ttp lock yyz2-d30u08`.

## Running (detached, run folder tt-project/state/runs/7189)
- `chain1839b`: device job t1839a1-051237 on yyz2-d30u08, started 21:12:37 PST. 33 clips: warm + seeds 42-49 of twin
  (st1s-n243-f4-t-s<N>-d3), arm (..-d3-r), 6-step dense (st1s-n243-f6-t-s<N>-d5), then seeds 50-51 of each.
  rc 7 (time ran out) is sent again by the chain and skips finished clips. Chain log:
  /home/smarton/fasth3/data/flash-4step-twothirds/chain1839/chain.log; last line `CHAIN1839 DONE rc=<rc>`;
  clips fetched to /home/smarton/fasth3/data/flash-4step-twothirds/out/t1839-served/; job logs in .../joblogs/<tag>.log.
- `console1839` (console1839.py): Console LightX2V clips, prompt st1, seeds 44-51, into
  /home/smarton/fasth3/data/flash-4step-twothirds/console-text/clips/ttc-lx-st1s-t-s<N>/. About 20 s a clip.
  On record from task 1762 (12-13 about 09:40 PST): seeds 42, 43 in /home/smarton/fasth3/data/flash-still/console-text/clips/.

## Next steps
1. Read kit `read1839.py` + `post1839.sh` (from t1815/read1815.py and post1815.sh): brightness per clip = mean Y as stored,
   frames 24-240, all four sets; set mean/sd/min/max; paired arm minus twin mean and SE; verdict by the rule; flicker
   (fine, own mask) on crf-23 copies beside Console; bgstab ratio_own for the new text clips; per background miss
   (1815's text seed 43, first+last seeds 42 and 43 in $T/t1815/out/t1815-served, and new text misses) a 2x crop pair
   with the difference video and the shift-removed variant + mean absolute difference left, arm beside twin.
   Run on d30u08's CPUs at nice 19 under `ttp lock --cpu yyz2-d30u08` (not c31u02, not d26u08).
2. Consistency line: new seed-42 twin against task 1815's record (tree 5d358a126b6f).
3. Notes `ROWS flash two-thirds text brightness: ...` and `ROWS flash two-thirds background: ...`.
4. Dated sections in /home/smarton/fasth3/data/flash-4step-twothirds/rows.txt and the 4-step row of Table 2 of
   /home/smarton/fasth3/private/best-timings/FLASH-LEFT.md; rewrite 'text darker' wording to the rule's verdict.
5. `ttp obligation receipt o908 "<evidence>"`; `tp-commit --check`; result.json (message under 2500 chars, cells
   rule, job, console-set, brightness, background, tables; no_push; say the box move for order o913).
