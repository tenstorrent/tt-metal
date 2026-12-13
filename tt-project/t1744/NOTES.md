# Task 1744: kept H3 audio encoder, device check in serving's order

State (2026-12-13 00:27 PST): nothing sent to a box yet, no device used.

Plan
- Box: yyz2-d30u08 (coordinator update 00:23 PST; not d35u02's line, no blx04 job). Folder there:
  /mnt/raid/smarton/fasth3-d30u08/t1744. Build there: build-a29b7b89691c with cache/jit (the build tasks 1709 and
  1725 ran trees a23a4f6660ac and a03c58046a92 on). Tree: t1744/tree-f262f850d736, hard links from
  t1725/tree-a03c58046a92 plus the files changed up to f262f850d736.
- Driver: drive1744.py = copy of tt-project/t1735/drive1735e.py with a keep switch (T1744_KEEP=default|off, set on
  the class before the build) and no forced keep_audio_encoder=True.
- Job: job1744.sh = copy of /home/smarton/fasth3/data/t1709/job/job1709.sh, model lx|eros, both arms (A default,
  B off) as two processes in one body of at most 570 s. ErosMax env from tt-project/t1735/job1735d.sh.
- Per process: warm-up first (traces captured before the audio encoder loads), then va, vb, va (seed 42).
- Pass: clips equal by bytes between arms (mp4 and sound), 1 'load-cache MiniMaxH3AudioEncoder' line in A, 3 in B.
- Results: /home/smarton/fasth3/data/t1744/.

Next step: write drive1744.py, job1744.sh, the chain; stage on the box; start the chain detached.
