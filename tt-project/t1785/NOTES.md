# Task 1785 notes (run 7056)

13:36 PST 12-13. Done so far:
- Code read (origin/ltx-rt tip b5fe2096ada7): a video clip + anchored first/last pictures is accepted by the tree
  (packing_ref2va.py:83-141 reference class, 114-119 allowed media; nothing refuses clip + anchors); serving builds it at
  worker.py:986-992 with the clip's own soundtrack.
- Rule written before any clip: tt-project/t1785/RULE.txt = /home/smarton/fasth3/data/ref-cells-base/RULE.txt.
- Own prompt: tt-project/t1785/prompt.txt. Pictures: /home/smarton/fasth3/data/t1431/frames/ex4-first.png, ex4-last.png
  (on the box: /mnt/raid/smarton/fasth3-d30u08/in/frames/).
- Reference clip fetched: /home/smarton/fasth3/data/ref-cells-base/in/t1761-va-s42.mp4 (frames 18-90 used).
- Box: yyz2-d30u08 (free at 13:21-13:38 PST; build-a29b7b89691c runs the tip tree; all weights and leaves there).

Next step: write drive1785.py (copy of t1761/drive_da1761.py with a `vid` arm and a HyperFlow kind), job1785.sh, send1785.sh,
stage1785.sh; stage tree-b5fe2096ada7 on the box; FIRST note; send job 1 (lightx2v-video-ref), then job 2 (hyperflow-voice).
Obligation o856: `ttp obligation progress o856 "<evidence>"`, receipt once rows are delivered.

## State at 13:43 PST (run 7056, after the 5th compaction)
- Drivers committed: drive1785.py (462d32c25cec), job1785.sh, send1785.sh, chain1785.sh, stage1785.sh (9c5fbbee610d).
- Staged on yyz2-d30u08: tree-b5fe2096ada7 (COMMIT = b5fe2096ada7...), in/t1785/{drive1785.py,prompt.txt},
  bin/job1785.sh. Ledger entry #10008 (expires 2026-12-20; undo = rm of those four paths).
- Chain started 13:39 PST: `ttp detach chain1785 --idle-ok ... -- bash tt-project/t1785/chain1785.sh lx hf`
  (rc file state/runs/7056/chain1785.rc; log /home/smarton/fasth3/data/ref-cells-base/chain.log once the first job
  ends). Job lx-1 running at 13:40 PST (lx-vid-ref, compiling kernels: the first job may end with rc 7 and be sent again).
- retry_when: tt-project/harness/bin/ttp detach --check tt-project/state/runs/7056/chain1785.rc
- Left: read1785.py (R3 from raw/<name>/frames.yuv by rule1543's formula, luma / last frame / flicker / detail through
  the tree's h3_clip_measures as t1760/read1760.py does, stills for the subject sheet), run on the box's CPUs at nice 19;
  voice likeness with t1735/measure1735.py on yyz2-c31u02; pairs with PyAV; ROWS and PATHS notes per cell;
  CELLS-base.md; `ttp progress report result --key lx|hf`; `ttp obligation progress o856`; result.json.
- Note for the rows: task 1761 used the man pictures, only task 1777 the hedgehog ones, so voice figures are not
  directly comparable with task 1761's rows.

## 13:50 PST (run 7056, after the 6th compaction)
- LightX2V + video clip reference: job lx-1 rc 0 at 13:44:49 PST (304 s on yyz2-d30u08). RUNS 3 of 3.
  Cell vid-s42/43/44 device total 21.492 / 21.581 / 21.572 s (request 22.28-22.38 s with 0.8 s reference decode on the host),
  sequence 104,053 rows (padded 104,448). Twin fl-s42/43/44 11.996 / 11.988 / 12.022 s, 77,558 rows (padded 77,824).
  Split s42 cell: encoder 0.055, reference VAE encode 2.907, denoise 17.024, audio 0.056, VAE decode 1.39;
  twin: 0.017 / 0.166 / 10.312 / 0.058 / 1.399. Rows: /home/smarton/fasth3/data/ref-cells-base/out/lx-vid-{ref,fl}/results.jsonl
- HyperFlow job hf-1 sent about 13:45 PST by the chain (detached `chain1785`); result in $D/chain.log (D=/home/smarton/fasth3/data/ref-cells-base).
- Read scripts written: read1785.py (clips, refvid, sheet; runs on the box's CPUs), boxread1785.sh (on the box),
  spk1785.py (voice likeness + WER on yyz2-c31u02 in /mnt/raid/smarton/fasth3-t1785), post1785.sh <lx|hf> [read media voice pairs]
  (from blx04; pairs through fasth3-cpu ffmpeg into /home/smarton/fasth3/private/fl2v-ref/cells-base/).
- Next: `ttp detach post-lx --idle-ok "..." -- bash tt-project/t1785/post1785.sh lx`; read $D/read/pic-lx-vid-*.jsonl and
  measures-lx-vid-*.jsonl against RULE.txt; note `ROWS ref cells base: lightx2v-video-ref: ...`; the same for hf once
  chain.log has the hf line; table script -> /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md; PATHS note; obligation o856.
- A ledger entry is owed for /mnt/raid/smarton/fasth3-t1785 on yyz2-c31u02 once post1785.sh's voice step creates it.

## 13:58 PST (run 7056, after the 7th compaction)
- Both device jobs are done, rc 0, chain ended 13:54:48 PST (`$D/chain.log`): lx-1 (304 s) and hf-1 (356 s).
- hyperflow-voice RUNS: cell va-s42/43/44 23.206 / 23.244 / 23.203 s on the device (request 23.22-23.26), twin 22.548 /
  22.540 / 22.546 s; padded 79,872 against 77,824, 510 voice rows; denoise 21.37-21.39 against 20.51 s; eager audio
  decode in both (audio 0.38-0.42 s). H1 and H2 hold; H3 and B1-B4 unread.
- Reads, all detached in run 7056 (logs and .rc there):
  - `post-lx` (13:50): waits for the box's CPU hold (timeout about 14:05), then media, voice, pairs.
  - `side-lx`: `post1785.sh lx media voice` (media copied; voice measure with the `refclip` anchor: I made
    `$D/read/ref/ref.npy` on blx04 with ffmpeg, 97,334 samples, the span 0.75-3.79 s of `$D/in/t1761-va-s42.mp4`).
  - `cpuread-lx`: `cpuread1785.sh lx` = picture rows from the mp4s on yyz2-c31u02 (`$D/read/cpupic-<proc>.jsonl`,
    `$D/read/cpusheet-lx.jpg`); no frames.yuv there, so table1785.py takes R3 from the decoded mp4 and says so.
  - `read-hf`: `READ_TIMEOUT=2400 post1785.sh hf read` (box read: raw R3, picture rows, sheet).
  - `side-hf`: hf media, voice, pairs; then `cpuread1785.sh hf`; then lx pairs.
- Next: `python3 tt-project/t1785/table1785.py lx` (then `hf`) once `measures-*` and `pic-*` or `cpupic-*` are in
  `$D/read/`; check against RULE.txt; ROWS note per cell; CELLS-base.md; PATHS note; `ttp progress report result`;
  obligation o856 receipt. If the box read of lx timed out: `ttp detach read-lx --idle-ok ... -- env READ_TIMEOUT=2400
  bash tt-project/t1785/post1785.sh lx read`, then run the table again (the box rows replace the mp4 R3).
- Owed: ledger entry for `/mnt/raid/smarton/fasth3-t1785` on yyz2-c31u02 (made at 13:55 PST).

## 14:10 PST (run 7056, after the 9th compaction): both cells read, table and pairs delivered
- Done: both jobs (lx-1 rc 0, 304 s; hf-1 rc 0, 356 s), both `ROWS ref cells base:` notes (14:00 PST, R3 on the mp4), the
  raw-frame R3 note and the `PATHS ref cells base:` note (14:08 PST).
- Box read rows arrived: `$D/read/pic-{lx-vid,hf-va}-{ref,fl}.jsonl`, 3 rows each, R3 on `raw/<name>/frames.yuv`
  (243 frames each). `table1785.py lx|hf` rerun on them: tables say "R3 is read on: ... the raw frames". At most 0.4 grey
  levels off the mp4 read; no verdict line changed. `CELLS-base.md` rebuilt with these tables.
- lightx2v-video-ref: runs 3 of 3; clip's voice held 0 of 3 (0.137/0.194/0.122, line 0.68); R3 f8/f24/f120
  s42 -0.6/-3.2/-46.0; s43 -11.0/-54.4/-64.6; s44 -9.0/-10.6/-9.7 (twin within 0.7); last frame 33.1/33.5/33.1 dB
  (twin 36.1/36.2/36.2); flicker 3.11 (twin 0.985); seconds 21.55 against 12.00 (+9.55 s).
- hyperflow-voice: runs 3 of 3; voice held 3 of 3 (0.749/0.682/0.690); R3 s42 -1.7/-3.4/-2.7; s43 -2.0/-3.5/-2.7;
  s44 -2.3/-4.1/-3.6 (twin +0.7 to -0.9): inside 6.0, 2-4 levels under the twin; last frame 32.9/32.9/33.1 dB
  (twin 35.7/35.7/35.8); flicker 0.824 (twin 1.187); seconds 23.22 against 22.54 (+0.67 s).
- Sheet step fix: read1785.py's `sheet()` skips stills with a non-numeric frame suffix (`<name>-flast.jpg` broke the
  sort; post-lx and read-hf ended rc 1 only there). The sheets in the pairs folder are the CPU-host ones.
- Order o868 (message 5454): another task's code change; nothing changed here for it.
- Left: nothing of the spec. Ledger #10008 (yyz2-d30u08 staged files) and #10015 (yyz2-c31u02
  /mnt/raid/smarton/fasth3-t1785) expire 2026-12-20. No job of this task is running.
