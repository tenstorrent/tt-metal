# t1513 notes
- Rule: /home/smarton/fasth3/private/mystic-ref/RULE-1513.txt sha256 d6d56efc8e9b3a0ac3c15499367b2860d7e1e957f179c332b4c8a95a7c570b37 (written 06:06 PST 12-08, before any new clip).
- Jobs: loop1513.sh runs chain1513.sh per arm O,S,SS,SA,SF on the blx04 broker (not before 14:26 UTC); logs loop1513.log, c<arm>.log/.results; out data/t1513/out/<arm>/ (yuv, latent.npy, renders.jsonl).
- Arm O job also decodes the reference latent through our device decode (reflat-decoded-ours.yuv).
- Next: after jobs: CPU decoder swap (authors' fp32 VAE on O latent; Beanfield host if >10 min), post step like t1437/post1437.sh, table, stage split per RULE, ROWS mystic residue note (<1100 chars), result.json.
- 12-08 06:50 PST (run 5646): arm O done (job 125). S, SS, SA, SF still queued behind the users-first hold (ends 07:10 PST at the latest); loop1513.sh (pid 2361741) retries on its own, writes "loop done" in loop1513.log. Beanfield hosts yyz2-d26u02 and d35u08 do not answer (tunnel down); direction A (authors' fp32 VAE on the O latent, ~31 min, 139 GB) needs one of them: check `fasth3-score-bean up` when the arms are done; if still down, say "cannot be told" for the stage split's decoder part. Direction B input: data/t1513/out/O/reflat-decoded-ours.yuv.
- Next: when "loop done": post step (crops 4x at frames 8/24/96 and x8 diffs for every arm, look first), L1/L2 measures, table, note ROWS mystic residue (<1100 chars), result.json.

## 2026-12-08 ~15:05 UTC: direction A set-up
- Arm S = broker job 136 (submitted 14:53 UTC by loop1513.sh); loop continues SS, SA, SF unattended; "loop done" in loop1513.log.
- Direction A on yyz2-d35u08 (idle, own folder /mnt/raid/smarton/fasth3-t1513; do not touch fasth3-dev1452 etc.):
  bf1513fetch.sh (venv, ComfyUI 89f6f3d, video VAE sha 7c1f1314) -> job/fetch.log, fetch.done.
  Input s44.latent5d.npy = unpatchify of arm O seed 44 latent rows[1008:] (scratch/mklat.py; corr 0.9965 with ref p2-latent-video).
  Next: run bf1513decode.py (detached) -> out/A-s44/frames/*.png + decode.done; fetch frames, encode like the reference clip (task 1437 bfenc1437.sh / post1437.sh), measure L1/L2.

## 2026-12-08 ~15:10 UTC state
- Direction A decode started 15:03:59 UTC on yyz2-d35u08: log /mnt/raid/smarton/fasth3-t1513/job/decode-A-s44.log, done marker out/A-s44/decode.done, frames out/A-s44/frames/*.png (est. 30 min).
  Next: encode with bfenc1437.sh-style command (the venv's imageio-ffmpeg, libx264 veryfast crf17 mbtree=0 yuv420p 24 fps, -framerate 24 -i frames/%04d.png), scp the mp4 to clips1513 source, add "A-s44|<mp4>" to clips1513.lst, run post1513.sh.
- Arm S (job 136) finished 15:04 UTC; loop1513.sh continues SS, SA, SF (about 11 min each). "loop done" in loop1513.log.
- post1513.sh (clips from clips1513.lst -> private/mystic-ref/{clips,diff,rows}; first1420 flicker, crisp band c) detached as post1513a for O and S three seeds + B-s44. Add new arms' yuv to the list as they arrive (names t13-<arm>-s<seed>; yuv names: O mysacc-ex4-4-E-s*, others mys-ex4-4-E-s*? check).
- Remaining: crops (CROPS=1 post1513.sh) and look, table + stage split + note per RULE-1513, result.json (no_push).

## 2026-12-08 10:55 EST (run 5678)
- A decode done (107 frames). Encode of frames (rsync to data/t1513/A/frames, fasth3-cpu ffmpeg same x264 flags; d35u08 venv has no imageio_ffmpeg) detached as encA1513 (tt-project/t1513/encA.sh) -> data/t1513/A/A-s44.mp4; "A-s44|..." added to clips1513.lst.
- Jobs: S 136, SS 140, SA 144 done, SF 149 submitted 15:29 UTC. Next: when encA rc=0 and "loop done": add SS/SA/SF yuv to clips1513.lst (yuv names under data/t1513/out/<arm>/), run post1513.sh (CROPS=1), look, table, stage split per RULE-1513, ROWS note, result.json.

## 2026-12-08 17:25 EST (run 5843): table done, answer being written
- All jobs done (blx04 broker, tree f0920c13c067): O 125 (also B), S 136, SS 140, SA 144, SF 149. Post, crops, look sheets done for every arm and seed.
- Table: /home/smarton/fasth3/private/mystic-ref/ROWS-1513.txt (and rows/table1513.json), made by
  `TTP_TASK_ID=1513 tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1513/table1513.py /home/smarton/fasth3/data/t1513/A/A-s44-f0-48.mp4`
  (the argument is the A clip: the partial one now; once all 107 frames are fetched, pass /home/smarton/fasth3/data/t1513/A/A-s44.mp4, and the table labels direction 1 as the full window. With no argument direction 1 reads 'cannot be told').
- L1 (band c, ratio eyes/quill): S+SDPA passes on 44, 42, 43 (0.996/1.005, 0.972/0.975, 1.005/0.990); S+AGMM misses (lowest 0.916), S+FF misses (lowest 0.937), S misses (0.941).
- L2 at seed 44 over the reference (text/leaves): O +15.3/+13.4 %, S +19.0/+25.3, S+SDPA +7.3/+7.6, S+AGMM +29.4/+27.8, S+FF +29.8/+33.5, B +7.3/+1.4.
- Stage split at seed 44: text: decode 0.47 / denoise 0.53 (direction 2, frames 24-106); frames 24-48 both directions: decode 0.35/0.46 -> both stages carry it.
  Leaves: denoise 0.89 (dir 2, full), 0.84/0.93 on frames 24-48 -> the denoise carries it. Direction 1 on the full window: cannot be told yet (A has 49 of 107 frames here).
- Seconds a forward at 4 s: S 0.598, O 0.709, S+SDPA 0.680, S+AGMM 0.619, S+FF 0.624. At 10 s (task 1430, Euler): 1.81 / 2.17 (SDPA alone) / 2.27 (all three).
- Served Mystic at 10 s: one pass, 8 full-size Euler forwards (serving's h3.py on github/main: Mystic not on the two-pass list). SDPA alone: 8 x 2.17 = 17.4 s against 14.5 s, +2.9 s a clip.
- Beside rows (bg1513.sh): background kept and swim of S+SDPA at 4 s are level with S and O on all three seeds.
- Task 1430 at 10 s says of SDPA alone: flicker +66/+65/+24 % over served on 44/42/43, background kept falls on 42, 43: the 4 s rows do not speak for 10 s.
- The other 58 frames of A are on yyz2-d35u08 /mnt/raid/smarton/fasth3-t1513/out/A-s44/frames (bridge down when tried in this run, last at 17:25 EST); ledger entry 8272 covers that folder.
  When the bridge is up: `bash tt-project/t1513/encA.sh` (detached), table with /home/smarton/fasth3/data/t1513/A/A-s44.mp4 as its argument (the look sheet look-s44-A through look1513.py if wanted), `ssh yyz2-d35u08 rm -rf /mnt/raid/smarton/fasth3-t1513`, `ttp machines change close 8272`.
- Next: the one note `ROWS mystic residue`, tp-commit --check, result.json (done, no_push, the follow-up for A's frames and the proposal).
- 17:27 EST: ten1513.py read task 1430's 10 s Euler clips with this task's flicker measure -> /home/smarton/fasth3/private/mystic-ref/ROWS-1513-ten.txt:
  SDPA alone over served, frames 24-256, text/leaves: +122.7/+14.0 % (s44), +17.8/+279.3 % (s42), +56.0/+15.1 % (s43); all three: -3.7/-1.9, +1.8/+134.2, +1.9/+0.7.
  On frames 24-106 of the 10 s clips SDPA alone is -7.5/-11.1 % at s44, +2.8/+144.8 % at s42, +41.6/+13.7 % at s43. So: no change proposed for served Mystic.
- 17:28 EST: the note `ROWS mystic residue` is posted (1,091 characters; text in /home/smarton/fasth3/data/t1513/note-rows.txt). Bridge to yyz2-d35u08 still down at 17:26 EST.
- Next: result.json only (done; follow-up for A's other 58 frames and the clean-up of ledger 8272).

- 17:33 EST: bridge to yyz2-d35u08 still down (rc 255). Hand-off: done, with a `continue:` follow-up for A's other 58 frames (full-window direction 1) and the clean-up of ledger 8272.

## 2026-12-08 18:13 EST (task 1547, run 5864): direction 1 on the full window, clean-up done
- Bridge to yyz2-d35u08 up at 18:07 EST. The 107 frames of decode A fetched to /home/smarton/fasth3/data/t1513/A/frames (md5 of the md5 list equal on both sides, 245725bc), encoded by encA.sh (detached encA1513, rc 0) to data/t1513/A/A-s44.mp4 (107 frames, 1344x768); copy at /home/smarton/fasth3/private/mystic-ref/clips/t13-A-s44.mp4 (sha256 7e9aeadd66f706c1...).
- Table re-made: `TTP_TASK_ID=1547 tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1513/table1513.py /home/smarton/fasth3/data/t1513/A/A-s44.mp4` -> ROWS-1513.txt and rows/table1513.json; only the direction-1 rows changed. The table with the 49-frame A clip is kept beside it as ROWS-1513-A49.txt and rows/table1513-A49.json.
- Direction 1, frames 24-106 (seed 44): text ref 0.3920, O 0.4522, A 0.4283, B 0.4205: decode share 0.40 (dir 2: 0.47), denoise 0.60 / 0.53; decode moves +6.1 % / +7.3 % of ref, denoise +9.2 % / +8.1 % -> both stages carry it.
  Leaves ref 0.2520, O 0.2857, A 0.2854, B 0.2555: decode share 0.01 (dir 2: 0.11), denoise 0.99 / 0.89; decode moves +0.1 % / +1.4 %, denoise +13.3 % / +12.0 % -> the denoise carries it.
  Task 1513's reading holds (frames 24-48 had read 0.35 / 0.46 on the text and 0.16 / 0.07 on the leaves).
- Look sheets: private/mystic-ref/t1513/look/look-s44-Afull-{f8,f24,f48,f96,meandiff}.png (look1513.py, tag s44-Afull, frames 8,24,48,96, clips ref, A, O, B). Mean-diff frame means: ref 1.04, A 1.16, O 1.16, B 1.04; no seams or artifacts seen in A at frame 96.
- Note posted about 18:11 EST (text in /home/smarton/fasth3/data/t1513/note-rows-1547.txt): `ROWS mystic residue` holds on the full window.
- Clean-up: the small job logs of the remote folder saved to data/t1513/A/remote-job/; `rm -rf /mnt/raid/smarton/fasth3-t1513` on yyz2-d35u08 done about 18:12 EST (test ! -e passed); machine change 8272 closed. Nothing of task 1513 is left on that box.
- Nothing left to do.
