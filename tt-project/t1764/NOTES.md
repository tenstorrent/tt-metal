# Task 1764 notes (adapter v1.2 against v1.3: card, the move, scene 2 with 5 s)

## State at 07:53 PST 12-13 (run 6980)
- Part 1 done. Block: tt-project/t1764/ROWS-adapter-card.txt. `ROWS adapter card:` note written 07:52 PST.
- Sent to the serving project at 07:52 PST as replies on its note 94062a9a6b1a3695:
  a163a2c08dea3044 (authors), a0857a2864ad50d6 (the move), a0c3fcd22964a9b0 (what v1.2 loses).
  Texts: r1.txt, r2.txt, r3.txt here.
- Order o759 (message 5301): this task is an owner. `ttp obligation progress o759` after each commit;
  `ttp obligation receipt o759` once both blocks are out.
- Part 2 not started: no scene named, no rule line, no device job.

## Part 1 findings in one paragraph
The authors say nothing on what v1.3 changed. The served adapter moved from v1.0 to v1.3 on 11-14 13:19 PST
(the serving project's commit 003f3933c, its task #4052), on one blx04 A/B where v1.3 beat v1.2 on audio hiss
on one prompt. 11-07 is only the v1.3 file's time on blx04. Brightness and flicker were not measured then.

## Part 2 plan (next step)
1. Read tt-project/state/runs/6972/result.json, t1757/NOTES.md from line 60, job1757.sh, both1757.sh,
   chain1757.sh, rd1757.sh; t1712's plan and scene names.
2. Pick the second still-camera start picture (not the hedgehog ex4 prompt); add one dated line to
   tt-project/t1757/RULE.txt naming the scene and the 5 s length before any clip; tp-commit.
3. `df` on /mnt/raid/smarton/fasth3-c21u08 (80 G free or no start), `ttp machines change list yyz2-c21u08`,
   `ttp occupancy`, lock probe.
4. At most 4 device jobs, each 600 s or less (body 570 s) under `ttp lock yyz2-c21u08`:
   cold v1.2 fold (label t1757v12cold-served), then both arms 10 s seeds 42, 43 and 5 s seeds 42, 43.
5. Reads (A at crf 17 and 23, B1, B2, B3, seconds, D through fasth3-score), pairs under
   /home/smarton/fasth3/private/adapter-v12/scene2/, rows under /home/smarton/fasth3/data/adapter-v12-scene2/.
6. Remove the v1.2 cache entry I built, close my ledger entries, tp-commit --check, receipt, result.json.
