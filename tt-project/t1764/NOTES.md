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

## Part 2 set-up, state at 07:57 PST (3rd compaction; nothing on the box yet)
- No df, no ledger read, no lock, no rule line, no device job so far.
- Driver: tt-project/t1712/drive1712.py line 149 TOKEN takes scenes ex4|mo|sc1 only, frames 107|124|243|362,
  seeds 42-48; one start picture a job (T1205_FRAME, line 111, opened at 1018); line 244 asserts mo and sc1 are
  text alone; prompts from T1205_CASES[scene]["video_prompt"]. A new picture scene needs my own driver copy
  (one more scene token), my own cases file and T1205_FRAME on my picture. Task 1762 did the same for text
  scenes (drive1762.py, cases1762.json, job1762.sh).
- Job: <lane>/t1757/job1757.sh flash <tag> <seconds> <label> "<plan>" <env file> lightx2v; label t1757v12* picks
  v1.2; env lines 270-274 set T1205_CASES=$T/in/cases.json and T1205_FRAME=$T/in/frames/ex4-first.png.
  Cold job: label t1757v12cold-served with served-3dba04a274bc-a29b7b89691c-build.env (T1588_BUILD=1), 513 s.
  both1757.sh <tag> <plan> <env file> [570] [v13,v12]. 5 s = n124 (last frame 123; frame 120 exists).
- Scene: the as-served rows used only the hedgehog picture. Candidates with 1344x768 pictures on blx04:
  data/t772/key_first.png, data/t1065/frames/*-first.png, data/t1115/frames/lx-ex2-f4-first.png (frame grabs of
  our own clips). Choose a still-camera one, name it with the reason in the dated rule line.
- Job budget (at most 4): 1 cold v1.2 fold; 2 both arms 10 s seeds 42, 43; 3 both arms 5 s seeds 42, 43; 4 spare.
- Disk bar: 80 G free on the lane before a start (64 G at 07:09 PST after the fold was removed).
- Next: ledger list + df + lane pictures in one ssh under the cpu lock; RATE note; choose scene; rule line.
