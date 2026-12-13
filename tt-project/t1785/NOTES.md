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
