# Task 2087: HyperFlow 8 hedgehog first + last + voice, which part of the two-speaker prompt loses the voice

Continues task 2082 (its kit, driver and reader; tt-project/t2082/NOTES.md). One blx04 job, no code lands (no_push).

## Baseline block (written 17:45 PST 12-17, before the job was sent)
- Ceiling: voice.wav against itself, 1.0.
- Validated baseline: task 1785's request on HyperFlow 8, likeness 0.76 (job 489 arm K; frames byte for byte task 1785's clip, sha ada344c95bac).
- Floor: the no-voice twins, -0.14 to -0.05.
- Local controls in the job: J (job 432's request; job 489 read 0.04, frames sha e2b5995f97d0) and P (only the prompt swapped
  to task 1785's; job 489 read 0.75 / 0.73 / 0.70 on seeds 42-44).
- Reading rule fixed before the data: an arm keeps the voice at 0.60 or more (P's range), loses it at 0.20 or less (J's range);
  between the two it is said as "between". Pitch near 113-119 Hz goes with the reference, 270-300 Hz with the other voice.
- Stop check: J about 0.04, P about 0.75, J's frames sha starts e2b5995f97d0. If not: stop, say so.

## Arms (tt-project/t2082/driveS2082.py, prompts in /home/smarton/fasth3/data/t2082/in)
- Q1 job 432's prompt, only the hedgehog speaks ("says cheerfully", 10 words); Q2 only the rabbit speaks ("in a curious way", 13 words);
  Q3 both lines "clearly, in a calm voice"; Q4 task 1785's prompt plus a second speaker with a calm line; Q5 task 1785's prompt "cheerfully".

## Job s3
- Spec tt-project/t2082/job-s3.spec (kit copy /home/smarton/fasth3/data/t2082/kit/job-s3.spec). Clip list: J:42,P:42,Q1..Q5:42, then
  seed 43 (Q4,Q1,Q3,Q5,Q2), then seed 44 (Q4,Q1,Q3,Q5,Q2). The arm that brings the voice back is not known before the one job,
  so every arm gets its extra seeds, in an order where a time cut loses only the tail. 16 clips fitted in job 489; the 17th is optional
  (the driver starts a clip only while it fits and ends with exit 7 if one is left).
- Kit changes: driveS2082.py in the kit was stale (no Q arms): replaced by the tracked copy. chain2082.sh: s3 books to task 2087, due 19:00.
- Sent with: ttp detach chain2082-s3 --task 2087 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t2082/kit/chain2082.sh s3
- Output: /home/smarton/fasth3/data/t2082/out/s3 ; chain state /home/smarton/fasth3/data/t2082/kit/chain2082.state ; done marker kit/chain2082-s3.done

## Next steps after the job
1. Stop check (rows.jsonl J frames sha; J and P likeness after the read).
2. ttp machines change add yyz2-c31u02 (folder /mnt/raid/smarton/fasth3-t1735/t2082), then bash tt-project/t2082/scratch/sound2082.sh s3 hf8-swap
3. ROWS: /home/smarton/fasth3/data/t2080/sound/t2082/s3/ROWS.txt ; contact sheets with scratch/look2082.py ; wavs to private/t2073-flash-sound/listen/hf8-prompt-*-raw.wav
4. Notes FIRST: and ROWS (nobody listened; a recognizer's text judges no word), remove the folder on yyz2-c31u02, close the ledger entry, result.json.

## State at 17:47 PST 12-17 (run 8506)

- Job s3 = blx04 broker job 494, sent 17:42:41 PST, running since 17:43:02 PST, ends by about 17:53 PST (600 s limit).
  Chain: detached `chain2082-s3` (rc file tt-project/state/runs/8506/chain2082-s3.rc); done marker
  /home/smarton/fasth3/data/t2082/kit/chain2082-s3.done (exit 0 = all 17 clips, 7 = time ran out, clips on disk kept).
- Stop check on frames passes: J-s42 frames sha256 e2b5995f97d0 (= job 478's and job 489's J), P-s42 c00e25756110
  (= job 489's P-s42). The likeness half of the stop check (J about 0.04, P about 0.75) waits on the read.
- After-job script detached as `after2087` (tt-project/t2087/scratch/after2087.sh; rc file
  tt-project/state/runs/8506/after2087.rc, log beside it): waits on the done marker, runs
  `tt-project/t2082/scratch/sound2082.sh s3 hf8-swap` (reader on yyz2-c31u02, change ledger #11669), the contact
  sheets (/home/smarton/fasth3/data/t2080/sound/t2082/s3/look/hf8-swap-sheet-<n>.png) and the listening copies
  /home/smarton/fasth3/private/t2073-flash-sound/listen/hf8-prompt-<arm>-s<seed>-raw.wav.
- Next, once after2087.rc exists:
  1. `python3 -I tt-project/t2087/scratch/sum2087.py $S/rows-s3.jsonl $S/sig/rows-signal.json /home/smarton/fasth3/data/t2082/out/s3/rows.jsonl`
     with S=/home/smarton/fasth3/data/t2080/sound/t2082/s3 (one line per clip, reading rule applied); full table $S/ROWS.txt.
  2. Likeness half of the stop check; if J is not about 0.04 or P not about 0.75: stop and say so.
  3. Read the contact sheets (first, 17th, 120th, last frame of each clip) and say what is seen.
  4. `ttp note "FIRST: ..."`, then `ttp note "ROWS ..."` (each: nobody listened; a recognizer's text judges no word).
  5. `ttp obligation receipt o1133 "<evidence>" --milestone hf8-prompt-part-rows` (due 19:30 PST).
  6. Box hours: check `bin/fasth3-box-hours` has job 494 under task 2087 (chainlib books it), else add it.
  7. Remove /mnt/raid/smarton/fasth3-t1735/t2082 on yyz2-c31u02 by the rule of message 5106, close ledger #11669.
  8. result.json with `message` (the chat answer), `cells` j, p, q1..q5, `no_push`.
- Arm Q4's per-line likeness is not split by the reader (it splits only job 432's two lines); the table counts the
  words of Q4's added line in both recognizers' texts.

## State at 18:15 PST 12-17 (run 8510): DONE
- Job 494 read: 15 of 17 clips (Q2-s44, Q5-s44 out of time). Stop check passes: J 0.04, P 0.75, J frames = job 478/489.
- Likeness s42/43/44: Q1 0.29/0.22/0.57 (hedgehog line alone 0.12/0.10/0.07), Q2 0.15/0.29, Q3 0.06/0.04/0.13, Q4 0.64/0.36/0.64, Q5 0.03/0.10.
- Reading: 'cheerfully' alone (Q5) loses the voice on task 1785's short one-speaker scene; calm style does not save job 432's long scene + two lines (Q3);
  a second speaker and line in the short scene with calm style mostly keeps it (Q4). Not separated: 432's long scene text vs word count vs who speaks first.
- Notes FIRST + ROWS posted, receipt hf8-prompt-part-rows recorded, ledger #11669 closed, reader folder removed, box hours booked (544 s).
- Nobody listened; a recognizer's text judges no word.
