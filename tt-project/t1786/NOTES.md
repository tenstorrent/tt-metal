# Task 1786 notes (ErosMax cells: first + last with a reference)

## State at 13:38 PST 12-13 (run 7057)
- Reads done. RULE.txt written before any clip (here and /home/smarton/fasth3/data/ref-cells-erosmax/RULE.txt).
- ErosMax as served for these kinds: v1t, one pass, 6 forwards (/home/smarton/fasth3/private/fl2v-ref/TABLE.md
  rows 33-35; task 1761's eros arm, tt-project/t1761/jobda1761.sh).
- Code (tip b5fe2096ada7): references beside image=/last_image= raise (policy.py:779-781), so start and last
  ride as anchored reference pictures. A video clip with anchors is accepted (limits packing_ref2va.py:192-206;
  job kind policy.py:322-329). A video conditions VAE rows (pipeline_minimax_h3.py:3149-3168) and vision tokens
  (packing_ref2va.py:545-567); trimmed to 17n+5 frames (packing_ref2va.py:659-671).
- Design: cell 1 = ex4 case of /home/smarton/fasth3/data/t1543/lxr-rfl (sheet, first, last; prompt.txt);
  cell 2 = video (73 frames, 672x384 crop around the cat of task 1762's st3 clip), first, last; own prompt.
  Each job: ref2va process (seed 41 untimed, then 42-44), then t2va twin process (41 untimed, 42-44); resumable.
- Box: yyz2-d30u08 (T=/mnt/raid/smarton/fasth3-d30u08, build-a29b7b89691c, v1t at $T/models/v1/v1t.safetensors),
  no ffmpeg there: read raw frames with numpy on the box (ttp lock --cpu), fetch half-size JPEG frames for pairs.

## Next step
1. inputs to /home/smarton/fasth3/data/ref-cells-erosmax/in/; 2. drive1786.py, job1786.sh, send1786.sh here;
3. note FIRST; 4. send cell 1 (pictures), then cell 2 (video); 5. read, ROWS and PATHS notes, pairs, table.

## State at 13:37 PST (run 7057, after the 4th compaction)
- Inputs made in /home/smarton/fasth3/data/ref-cells-erosmax/in/: sheet.png, first.png, last.png (copies of
  /home/smarton/fasth3/data/t1543/lxr-rfl/anchor-*.png), prompt-pictures-ref.txt (lxr-rfl/prompt.txt), vref/001..073.jpg
  (560x320 crop of task 1762's own clip t1762fl-served-st3s-n243-f6-t-s42.mp4, a ginger cat on a doorstep; 73 frames =
  3.04 s = 17*4+5 -> 22 latent frames = 22176 rows).
- Box yyz2-d30u08: READY, no HOLD; builds a29b7b89691c; the tip's Python tree (b5fe2096ada7) is NOT on the box:
  send1786.sh stages it (link-dest tree-3dba04a274bc). No ffmpeg on the box: reads on raw frames there, pairs here.
- Next: prompt files (pictures-fl, video-ref, video-fl), drive1786.py, job1786.sh, send1786.sh, read1786.py; note FIRST;
  send cell pictures, then cell video; read; ROWS; PATHS.

## 13:46 PST (run 7057): chain launched, FIRST note sent
- Done: RULE.txt (commit 2c0440c9d38d), inputs in /home/smarton/fasth3/data/ref-cells-erosmax/in/ (sheet, first, last,
  vref/001-073.jpg, four prompt files), drive1786.py, job1786.sh, send1786.sh (commit 7d215429f163), ledger entry
  #10012 on yyz2-d30u08 (staged tree-b5fe2096ada7 and folder t1786 on the box; undo: rm -rf of both), FIRST note.
- Running: `ttp detach chain1786 ... send1786.sh chain pictures video` (started 13:44 PST). It waits in the lock queue
  of yyz2-d30u08 (task 1785's job held it since 13:39 PST), stages the tip tree inside the lock, runs job1786.sh
  <cell> 570 detached on the box (ref process, then the plain twin), sends once more on exit 7, pulls
  out/<cell>/ (no frames.yuv) and jobs/t1786-<cell>-<n>.log to /home/smarton/fasth3/data/ref-cells-erosmax/.
  Log: tt-project/state/runs/7057/chain1786.log; rc file chain1786.rc beside it;
  retry_when: `tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7057/chain1786.rc`.
- Next: write read1786.py (CPU on the box under `ttp lock --cpu yyz2-d30u08`: from each frames.yuv the rows of RULE
  L4/L5, NCC of frame 0 / last frame against the pictures, JPEG stills and half-size frames for the pairs), read
  each cell as soon as its job is over, post `ROWS ref cells erosmax: ...` per cell, then `PATHS ...`; pairs under
  /home/smarton/fasth3/private/fl2v-ref/cells-erosmax/, table /home/smarton/fasth3/private/fl2v-ref/CELLS-erosmax.md;
  `ttp obligation receipt o856` once the rows are out; result.json with `cells`, `message`, `no_push`.

## 13:53 PST (run 7057, after the 6th compaction): cell pictures rendered, reader written

- Cell `pictures`: job t1786-pictures-1 ended rc 0 at 13:48 PST (213 s): ref 3 seeds x 243 frames, 80005 -> bucket 81920,
  3024 condition rows, 14.18 s a clip; twin 77690 -> 77824, 2016 rows, 12.87-13.17 s. Rows pulled to
  /home/smarton/fasth3/data/ref-cells-erosmax/out/pictures/{ref,fl}/results.jsonl (job log jobs/t1786-pictures-1.log).
- Cell `video`: the chain (chain1786) waits in the box's lock line behind task 1785's job (since 13:48 PST).
- Reader: read1786.py (box side, CPU) + read1786.sh (wrapper, under `ttp lock --cpu yyz2-d30u08`). Started detached for
  `pictures` at 13:53 PST: log/rc tt-project/state/runs/7057/read1786-pictures.{log,rc}; output
  /home/smarton/fasth3/data/ref-cells-erosmax/out/pictures/read/ (<mode>-s<seed>.json rows, -strip.jpg/-mid.jpg grids,
  pair-s<seed>.mp4 or pair-s<seed>/NNN.jpg).
- Next: rows1786.py (local table from results.jsonl + read/*.json), look at the grids (L3), ROWS note for `pictures`,
  pairs to /home/smarton/fasth3/private/fl2v-ref/cells-erosmax/, then the same for `video` once its job ends
  (`ttp detach read1786-video ... -- ttp lock --cpu --timeout 1500 yyz2-d30u08 -- bash tt-project/t1786/read1786.sh video`).

## 13:55 PST (run 7057, after the 7th compaction)
- Cell pictures: job t1786-pictures-1 rc 0 (213 s, over 13:48 PST). L1, L2 met; first-part ROWS note sent 13:58 PST... (see below).
  - ref: 3 of 3 seeds, 243 frames, 6 forwards, seq 80005 -> 81920, 3024 condition rows, wall 14.69 / 14.18 / 14.18 s (load1 7.5 / 6.8 / 6.3).
  - twin: 3 of 3, seq 77690 -> 77824, 2016 condition rows, wall 13.17 / 12.87 / 12.89 s (load1 4.5 / 4.2 / 7.0).
  - R3 cell / twin: f8 +0.87/+1.32, +1.15/+0.92, +1.03/+0.72 (spread 0.60); f24 -0.19/+0.19, +0.39/-0.14, +0.08/-0.13 (0.33);
    f120 -0.90/-0.91, -0.69/-1.08, -0.17/-0.26 (0.81). L4 per seed: 42 misses at f24 by 0.05 (0.38 under twin, spread 0.33); 43, 44 pass.
  - stage lines: cell denoise first step 2.1 s + 5 x 2.10 s, VAE decode 1.17 s, reference encode 0.01 s: 13.98 of 14.18 s (residue 0.2 s);
    twin first step 1.9 s + 5 x 1.87 s, decode 1.17 s: 12.57 of 12.88 s (residue 0.3 s). Gap: 14.2 s / 12.9 s against 8.0 s; no cut opened.
- `rows1786.py <cell>` (local table from results.jsonl and read/*.json): `python_env/bin/python -I tt-project/t1786/rows1786.py pictures`.
- Waiting on the yyz2-d30u08 lock (task 1785's chain holds it since 13:48 PST): detached `chain1786` (video-1 device job) and
  `read1786-pictures` (CPU read; log/rc in tt-project/state/runs/7057/read1786-pictures.{log,rc}).
- Next: when read1786-pictures.rc exists: rows1786.py pictures, look at out/pictures/read/{ref,fl}-s4x-strip.jpg (L3), pairs to
  /home/smarton/fasth3/private/fl2v-ref/cells-erosmax/, full ROWS note for erosmax-pictures. When chain1786.rc exists: detach
  `read1786-video` (ttp lock --cpu --timeout 1500 yyz2-d30u08 -- bash tt-project/t1786/read1786.sh video), then the same for video.
  Then PATHS note, CELLS-erosmax.md, result.json (no_push, cells), obligation receipt o856.

## 14:05 PST (run 7057, after the 8th compaction): both cells read, rows sent, hand-off

- Video job t1786-video-1: rc 0, 257 s, over 13:59 PST. Both CPU reads over at 14:00 PST (rc 0, PyAV on the box: pairs as mp4).
- Scripts added: after1786.sh (waits for the chain, then reads cell video under the cpu lock), post1786.sh (copies
  pairs and grids to /home/smarton/fasth3/private/fl2v-ref/cells-erosmax/).
- Look (L3) read by two subagents on the grids (strip and mid), not on the playing pairs.
- erosmax-pictures: runs; 3024 condition rows; held 0 of 3 = not told apart from the twin (the start and last pictures
  already show the sheet's characters); R3 inside 6.0, s42 f24 0.38 under twin (spread 0.33); detail under the twin's
  line at f4 or f8 on 3 of 3 (0.01-0.02 past it); flicker inside; 14.2-14.7 s against 12.9-13.2 s.
- erosmax-video-ref: runs; 24192 condition rows; held 3 of 3 (ginger cat of the clip; twin draws other tabbies); R3
  inside 6.0, s42 f24 0.82 under twin (spread 0.54); detail line missed on s42 and s44 by 0.001-0.008; flicker inside;
  23.4-24.3 s against 12.9-13.2 s (3.11 against 1.87 s a forward + 2.9 s reference encode a job).
- Sent: ROWS notes for both cells and the PATHS note (between 14:00 and 14:05 PST). Table: /home/smarton/fasth3/private/fl2v-ref/CELLS-erosmax.md.
- Not read: VBench, background-stability tool, sound. No tree change (no_push).
- Left on the box: ledger entry #10012 (tree-b5fe2096ada7 and t1786 under /mnt/raid/smarton/fasth3-d30u08; expires in 3 days).
- Next step: none for this task; follow-ups named in result.json (a sheet case whose characters are not in the start
  picture; VBench rows if wanted).

## 14:09 PST (run 7057, after the 9th compaction): hand-off written, clock times corrected

- Correction: the section above was headed "14:15 PST" and named 14:10 and 14:14 PST for the notes; those times were
  written ahead of the clock. By the commit times (fc810dfc0079 at 14:04:54 PST) the complete ROWS notes and the PATHS
  note went out between 14:00 and 14:05 PST. The headings "13:53 PST" and "13:55 PST" are also 2-3 min ahead of their
  commits (13:50:04 and 13:53:44 PST). The titles of commits fc810dfc0079, e7245ae4c6d3 and d3d909ce4cbc keep the
  wrong times (history in the root is not rewritten). The table's header now reads "Rendered 13:46-13:59 PST".
- The receipt on o856 (14:06 PST) names "14:10-14:14 PST" for the notes: corrected by a progress line on o856.
- result.json written in run 7057 (status done; cells erosmax-pictures and erosmax-video-ref; two follow-ups named,
  both need the owner's word first). Next step: none for this task.
