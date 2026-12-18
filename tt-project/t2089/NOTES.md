# Task 2089: Flash voice on a cartoon-speaker prompt, wording arms (one blx04 job, seeds 42-44)

Nobody listened. All times PST (2026-12-17).

## State (18:47 PST)
- Kit made from task 2086's kit by `scratch/mk2089.py`: `drive2089.py`, `job2089.sh`, `chain2089.sh`, `blx04-submit.sh`,
  `env2089.yaml`, `job-w1.spec`. Copy on blx04: `/home/smarton/fasth3/data/t2089/kit` (ledger entry 11716, ends 12-24).
- Prompt files: `/home/smarton/fasth3/data/t2089/in/prompt-{W1,W2,W3,JW}.txt`.
- Dry run off the device passed (`scratch/dry2089.py ../drive2089.py`, made by `scratch/mkdry2089.py`): warm clip + 14 clips,
  each call gets its arm's prompt and job 432's pictures and voice; stop on time and resend work.
- One job only: phase `w1`, 14 clips, budget 570 s, TIMEOUT 600. Estimate 45 s warm + 14 x 18 s = about 300-350 s.

## Arms (all first + last + voice, job 432's pictures and voice)
- J s42: job 432's request as is. K s42: task 1785's cartoon one-speaker prompt (job 491's arm P).
- W1 s42-44: K with `says clearly, in a calm voice, speaking with the voice of <Audio 1>: "The quick delivery ...`
- W2 s42-44: K with `says clearly, in an adult man's calm low voice: "The quick delivery ...`
- W3 s42-44: K with `says clearly, in an adult man's calm low voice, speaking with the voice of <Audio 1>: "The quick delivery ...`
- JW s42-44: job 432's prompt with `and says cheerfully, in an adult man's calm low voice, speaking with the voice of <Audio 1>: "Welcome to Greenfield! ...`
- In K, W1-W3 the speaker of the line is the rabbit (task 1785's prompt); in JW the wording is on the hedgehog's line.

## Stop check (before any arm is read)
- J: likeness within 0.10 of 0.02, frames sha256 3531904d5342147f... (job 432).
- K: likeness within 0.10 of 0.02-0.06, frames sha256 starts b58d33c380e7b7e6 (job 491 `flash-swap-P-s42`,
  full sha in `/home/smarton/fasth3/data/t2082/out/f1/rows.jsonl`).

## Saved result to cite
- Packet `/home/smarton/fasth3/data/flash-fl-voice-packet/` arm p6 (task 1870): job 432's case with the tagged prompt
  ("<Audio 1> is the voice-timbre reference for <Subject 1>"), Flash 6, seed 42: likeness 0.04 (v6 0.02).

## Job (18:48 PST)
- blx04 job 502 running since 18:47 PST, started by `ttp detach chain2089-w1` (run 8519); chain log `/home/smarton/fasth3/data/t2089/kit/chain2089.log`.
- Read scripts ready: `scratch/sound2089.sh w1 '<glob>' <tag>` (rows to `/home/smarton/fasth3/data/t2089/sound/<tag>/ROWS.txt`),
  `scratch/rows2089.py`, `scratch/look2089.py <frames dir> <out dir> <prefix>` (14 clips a sheet).
  Stop check: `NO17=1 scratch/sound2089.sh w1 'flash-word-[JK]' stop`; arms: `NO17=1 scratch/sound2089.sh w1 'flash-word-?[W123]' arms`.
- Reader folder on yyz2-c31u02: `/mnt/raid/smarton/fasth3-t1735/t2089` (ledger entry made 18:48 PST, ends 12-24).

## Next steps (step 1 is done)
1. `ttp detach chain2089-w1 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t2089/kit/chain2089.sh w1`
   Done marker: `/home/smarton/fasth3/data/t2089/kit/chain2089-w1.done` (exit code); rows `/home/smarton/fasth3/data/t2089/out/w1/rows.jsonl`.
2. Sound read on yyz2-c31u02 (copy of `t2086/scratch/sound2086.sh`, reader folder `/mnt/raid/smarton/fasth3-t1735/t2089` + ledger entry),
   rows by a copy of `rows2086.py`, frames sheet by a copy of `look2086.py` (frames 0, 17, 120, 242; look at them).
3. Listening files `flash-word-<arm>-s<seed>-raw.wav` in `/home/smarton/fasth3/private/t2073-flash-sound/listen/`.
4. Notes FIRST then ROWS (baseline / look / verdict lines, wordings verbatim, 'nobody listened').
5. `ttp obligation progress o1133 ...`, `ttp obligation receipt o1133 "<evidence>" --milestone flash-wording-rows`.
6. result.json in this run's folder: `no_push`, `cells` (14), `message` for chat say-8f053ed8.
First-pass line: a wording holds when likeness >= 0.45 on at least 2 of 3 seeds, pitch 100-135 Hz, line >= 9 of 11 words, scene still the cartoon scene.

## State 18:52 PST 12-17 (after the 4th compaction)
- blx04 job 502 (the one job, 14 clips) runs since 18:47 PST; 5 clips saved at 18:51 PST. Chain: `ttp detach chain2089-w1`; done marker `/home/smarton/fasth3/data/t2089/kit/chain2089-w1.done` (0 = complete).
- New: `scratch/table2089.py <job rows.jsonl> <sound folder>...` prints one line per clip, the stop check and the first-pass line per arm.
- Next: 1) stop check read: `NO17=1 tt-project/t2089/scratch/sound2089.sh w1 'flash-word-[JK]' stop`, then
  `python3 tt-project/t2089/scratch/table2089.py /home/smarton/fasth3/data/t2089/out/w1/rows.jsonl /home/smarton/fasth3/data/t2089/sound/stop`;
  2) if it passes: `NO17=1 tt-project/t2089/scratch/sound2089.sh w1 'flash-word-?[W123]' arms`, frames sheet with `scratch/look2089.py`, look at it;
  3) notes FIRST and ROWS, obligation progress and receipt (o1133, milestone flash-wording-rows), box hours check, result.json with `no_push`, `cells`, `message`.
- Nobody listened to any clip.

## Results so far (18:54 PST)
- Job rows at 12 clips: J-s42 frames sha 3531904d5342147f = job 432's; K-s42 b58d33c380e7b7e6 = job 491's P seed 42; every clip's start noise equals job 491's of the same seed.
- Look, seed 42 of each arm (sheets `/home/smarton/fasth3/data/t2089/look/flash-word-sheet-{0,1}.png`, frames 0, 17, 120, 242, made with `ONLY=s42 PER=3 TW=640 look2089.py`):
  all six clips stay the cartoon garden centre scene (hedgehog left, hose reel, rabbit right, the Greenfield sign); frames 0 and 242 are the two pictures;
  in K, W1, W2, W3 the rabbit stands up and speaks (mouth open at frame 120) and the hedgehog turns to it; in J and JW the hedgehog spreads its arms at frame 17 and the rabbit speaks at frame 120. No person appears in any of them.
- Stop check sound read (`ttp detach sound2089-stop`) started 18:51 PST, running on yyz2-c31u02.

## State at 19:00 PST (after the 5th compaction)

- Job 502 done (14 clips, exit 0, box hours booked by the chain). No second job.
- Stop check J: PASS (frames equal job 432's; likeness 0.02 at 281 Hz; hedgehog 9/10, rabbit 13/13).
- Stop check K: frames equal job 491's seed 42 clip; its sound row is on yyz2-c31u02
  (`/mnt/raid/smarton/fasth3-t1735/t2089/rows-stop.jsonl`, 2 lines) and copied to
  `/home/smarton/fasth3/data/t2089/sound/stop/rows-stop.jsonl`. The collect call
  (`NO17=1 tt-project/t2089/scratch/sound2089.sh w1 'flash-word-[JK]' stop`) hung after the copy once
  (tool limit, 2 min); re-run detached as `sound2089-stop2` (run 8519).
- The first stop read lost its ssh session (rc 255) while the reader ran on; the reader skips
  labels it has, so the same call collects.
- Look, seeds 43 and 44 (sheets `/home/smarton/fasth3/data/t2089/look/s43/flash-word-sheet-0.png`,
  `.../s44/flash-word-sheet-0.png`, frames 0, 17, 120, 242): JW, W1, W2, W3 of both seeds stay the
  cartoon garden centre scene (hedgehog left, green hose reel, grey and white rabbit right, the
  same sign); frames 0 and 242 are the two pictures; in W1-W3 the rabbit stands with its arms spread
  at frame 120 and the hedgehog looks at it; in JW the hedgehog spreads its arms with its mouth open
  at frame 17 and the rabbit stands at frame 120. No person in any clip. Nobody listened.
- Next: table for the stop folder (`python3 tt-project/t2089/scratch/table2089.py
  /home/smarton/fasth3/data/t2089/out/w1/rows.jsonl /home/smarton/fasth3/data/t2089/sound/stop`);
  K within 0.10 of 0.02-0.06 -> arms read detached
  (`ttp detach sound2089-arms --step none -- env NO17=1 tt-project/t2089/scratch/sound2089.sh w1 'flash-word-?[W123]' arms`),
  then the table with both folders, notes FIRST and ROWS, obligation receipt, result.json
  (no_push, cells, message for chat say-8f053ed8).

## 19:02 PST

- Stop check passes on both: J likeness 0.02 at 281 Hz (frames equal job 432's), K likeness 0.02 at
  203 Hz, line 9 of 11 words, 25 of 34 heard words not of the line, -11.5 LUFS, 1 sample at full
  scale (frames equal job 491's seed 42 clip). Table: `python3 tt-project/t2089/scratch/table2089.py
  /home/smarton/fasth3/data/t2089/out/w1/rows.jsonl /home/smarton/fasth3/data/t2089/sound/stop`.
- Arms read started 19:00 PST, detached as `sound2089-arms` (run 8519); the 14 listening wavs are in
  `/home/smarton/fasth3/private/t2073-flash-sound/listen/` (`flash-word-<arm>-s<seed>-raw.wav`).
  First row: JW-s42 likeness 0.24 (whole clip). Nobody listened.
- Next: when `sound2089-arms.rc` exists (0): table with both folders (`.../sound/stop .../sound/arms`),
  notes FIRST and ROWS, `ttp obligation receipt o1133 "<evidence>" --milestone flash-wording-rows`,
  result.json. If its log says `READ rc=255`: wait for the remote reader, then the same call collects.

## 19:06 PST: arms read at 6 of 12 (6th compaction, state saved)

- WORDINGS.md holds the wordings verbatim (K, W1, W2, W3, J, JW) and the source of the `<Audio 1>` label.
- Arms read `sound2089-arms` (run 8519, detached) is still reading on yyz2-c31u02: 6 of 12 rows at 19:05 PST.
  Whole-clip likeness so far (pitch and level come when the read ends): JW 0.24 / 0.21 / 0.21 (seeds 42/43/44),
  W1 0.31 / 0.01 / 0.05. W2 and W3 not read yet. No clip at 0.45 so far. Nobody listened.
- Next: when `tt-project/state/runs/8519/sound2089-arms.rc` is 0, run
  `python3 tt-project/t2089/scratch/table2089.py /home/smarton/fasth3/data/t2089/out/w1/rows.jsonl /home/smarton/fasth3/data/t2089/sound/stop /home/smarton/fasth3/data/t2089/sound/arms`,
  save it as tt-project/t2089/ROWS-table.txt, post FIRST and ROWS notes, the obligation receipt, result.json.
  If the log says `READ rc=255`: wait for 12 lines in the remote rows file, then run the same sound2089.sh call again detached.

## 19:13 PST: all rows read, FIRST and ROWS notes posted, receipt filed

- Arms read ended rc 0 (12 clips). Table: tt-project/t2089/ROWS-table.txt (commit 7c6f017b6798), with per-speaker rows for J and JW.
- Result (likeness / pitch Hz / line words / invented words), seeds 42, 43, 44; nobody listened:
  - J-s42 0.02 / 281; K-s42 0.02 / 203 (both stop checks pass, frames equal to jobs 432 and 491).
  - W1 (label only): 0.31, 0.01, 0.05 / 176, 182, 198 / 11, 10, 6 of 11 / 0, 29, 2.
  - W2 (plain description): 0.52, 0.53, 0.54 / 146, 138, 137 / 11, 10, 7 of 11 / 0, 23, 0.
  - W3 (both): 0.48, 0.58, 0.53 / 151, 137, 137 / 11, 11, 10 of 11 / 0, 3, 6.
  - JW whole clip 0.24, 0.21, 0.21 / 258, 258, 232; hedgehog's line 0.49, 0.47, 0.37 at 137, 137, 139 Hz, 10/10 words
    (J: 0.01 at 291 Hz); rabbit's line 0.03, 0.02, 0.04 at 271, 271, 258 Hz.
- First-pass line: no wording passes every part. W2 and W3 pass likeness on 3 of 3 seeds and the scene; W3 keeps the
  line; both miss the pitch band 100-135 Hz by 2-3 Hz on seeds 43, 44 and 11-16 Hz on seed 42. Reported as between.
- Not separated: voice file against description alone (no twin without the voice file; record floor for a man's
  voice with no voice file is at most 0.13, task 2086 notes line 28); label on top of the description; which words;
  a voice the description does not fit; how it sounds.
- FIRST note posted 19:09 PST, ROWS note posted 19:12 PST (its text says 19:16). Receipt for milestone
  flash-wording-rows of o1133 recorded 19:12 PST.
- Left: result.json with the chat message. No second job was run. Nothing was sent to serving.
