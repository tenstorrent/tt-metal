# Task 1912: Momo start + end clips on Flash at task 1882's four settings

State at 11:53 PST 12-14 (run 7488).

- Inputs: /tmp/momo-case/{prompt.txt,home.png} copied to /home/smarton/fasth3/data/t1912/in/ (ledger 10600) and to
  yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1912/in/ (ledger 10601). sha256 equal on both sides:
  prompt.txt ec9cec83...a5bdf4 (1233 bytes), home.png a2bb84ae...988c9f (854097 bytes, 1344x768 RGB).
- Kit: tt-project/t1912/box/ = task 1882's kit (tt-project/t1882/box/) with the folder name t1912, the driver's clip
  token taking the scene name `momo`, cases1912.json holding the prompt byte for byte, and the two picture paths
  pointing at t1912/in/home.png (start and end picture). Tree t1847/tree-bd5ff4ccf50e, build a29b7b89691c, the env
  file tasks/nvsched-bd5ff4ccf50e-a29b7b89691c.env unchanged. Staged at /mnt/raid/smarton/fasth3-d30u08/t1912.
- Job: tag momo1, broker job 308 on yyz2-d30u08, sent 11:52 PST with send.sh run (quiet on, budget 570 s), detached
  as `momo1` of run 7488 (log and rc in tt-project/state/runs/7488/momo1.{log,rc}). Label t1912momo-served; plan in
  tt-project/t1912/plan-momo1.txt (warm f6, s42 6 dense, s42 arm A, warm f4, s42 4 dense, s42 arm B, then seeds 43
  and 44 of f4, then seeds 43 and 44 of f6).
- Output on the box: t1912/out/t1912momo-served/t1912momo-served-<token>.mp4, results.jsonl; job files
  t1912/jobs/momo1{.log,.rc,.clk,.clips,/flash.log}.

Next steps:
1. When momo1.rc exists: rc 0 = done; 7 or 75 = send again under tag momo2 (the driver skips clips whose mp4
   exists), with a `TIME momo:` note first.
2. Fetch into /home/smarton/fasth3/private/flash-sol/momo/ (clips unchanged, sha256 both sides), run
   tt-project/t1882/secs1882.py on it, write README.md, look at frames 0 / middle / last of each clip.
3. `ttp note "ROWS momo: ..."`, `ttp obligation receipt o941 ...`, result.json with cells.

## State at 11:56 PST (run 7488, after the 3rd compaction)
- Sent 11:52:25 PST: broker job 308 on yyz2-d30u08, tag `momo1`, label `t1912momo-served`, plan in `plan-momo1.txt`.
  Detach name `momo1` (rc file `tt-project/state/runs/7488/momo1.rc`, log `.../momo1.log`).
- Box log: started 11:53:34 PST, `clk at start: 32x800 load 9.95`.
- Checked in the tree at bd5ff4ccf50e: the picture (1344x768) is used unchanged (no resize, pad or crop), the
  prompt string is not altered.
- Next: when the rc file is there, read `RC <code> SECONDS <s>` in momo1.log. Code 0: fetch
  `out/t1912momo-served/` and `jobs/` into `/home/smarton/fasth3/private/flash-sol/momo/` (clips unchanged,
  sha256 both sides), `python tt-project/t1882/secs1882.py <dir> t1912momo-served`, README.md, frames look,
  `ROWS momo:` note, `ttp obligation receipt o941`, result.json. Code 7 or 75: `TIME momo:` note, send again as
  `momo2` (same label and plan).

## State at 11:59 PST (run 7488)
- Job 308 ended 11:57:38 PST, rc 0 after 247 s (sender: `RC 0 SECONDS 249`): 14 clips in
  `out/t1912momo-served/` on the box (2 warm clips, seed 42 at the four settings, seeds 43 and 44 at the four).
  Job log: edge ok=True in 14 of 14, dense tail flags as asked in 14, no ROWS-FAILED.
- Fetch runs detached: `tt-project/t1912/fetch1912.sh` (detach name `fetch1912`, rc file
  `tt-project/state/runs/7488/fetch1912.rc`). Clips flat in `/home/smarton/fasth3/private/flash-sol/momo/`,
  records in `momo/records/` (`box-sha256.txt`, `here-sha256.txt`, `t1912momo-served/`, `jobs/`).
  Ledger #10602 for the folder.
- Next: `python tt-project/t1882/secs1882.py /home/smarton/fasth3/private/flash-sol/momo/records t1912momo-served`,
  README.md (rows per clip; AICLK and load per clip from `records/jobs/momo1.clips`), sha256 compare, frames look
  of the four seed-42 clips, `ROWS momo:` note, `ttp obligation receipt o941`, result.json.

## State 12:02 PST (after the 4th compaction)
- Fetch ended 11:59:04 PST rc 0: 14 clips flat in /home/smarton/fasth3/private/flash-sol/momo/, sha256 equal both sides for all 14
  (records/box-sha256.txt against records/here-sha256.txt).
- records/secs1882.json made with tt-project/t1882/secs1882.py (arm n=6 call 10.576 s, twin n=6 call 12.515 s).
- Look (tt-project/t1912/look1912.sh, sheet /home/smarton/fasth3/data/t1912/look/sheet.png): the four seed-42 clips are
  h264 1344x768 24 fps 243 frames + aac; mean luma 114-115 at frames 0 / 121 / 242; sheet read once: no clip black,
  garbage or wrong size.
- Update at 12:01 PST (order o939, for task 1908): does not touch this task, no further device job from here.
- Left: readme1912.py -> momo/README.md; `ROWS momo:` note; `ttp obligation receipt o941`; box-hours check;
  tp-commit --check; delete /tmp/t1912-pipe.py and /tmp/t1912-cond.py; result.json (status done, message for chat c3897f6).

## State 12:08 PST: finished
- README.md written by tt-project/t1912/readme1912.py (asserts: sha256 of each of the 14 files equal on the box, in the
  fetched list and recomputed here; one noise per seed across the four settings).
- `ROWS momo:` note sent 12:06 PST; receipt on obligation o941 recorded 12:07 PST.
- Box-hours: booked by the sender at 11:57:51 PST (249 s, job 308).
- Clean (proof lines ok and host load under 8 at the clip's start and end): only seed 43's 4 dense and arm B.
  Seed-42 rows: 6 dense 14.88 s, arm A 12.10 s, 4 dense 10.34 s, arm B 9.05 s; forwards 2.13-2.17 s dense, 1.52-1.53 s sparse.
- Nothing left but the hand-off. The folder and the kit folder on the box are in the ledger (#10602, ends 2026-12-21).
