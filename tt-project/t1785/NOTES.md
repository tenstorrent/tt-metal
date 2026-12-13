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
