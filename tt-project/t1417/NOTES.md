# Task 1417 notes (state at 00:20 PST 2026-12-07)

Question (user msg 3552): is old Eros as soft on NVIDIA; is old Eros older than ErosMax v1.0. Order since msg 3556: CPU run of the
authors' code stands in for NVIDIA; every reference render is 4 s (107 frames) at 1344x768, hedgehog ex4, seeds 44, 42, 43.
This task submits no device job and changes no code on ltx-rt (no_push).

## Done
- `ROWS eros-files` (notes/rows-eros-files.txt): old Eros = q7a = 10Eros_Max_h3_8stepTURBO_beta7_fix1 (uploaded 14:47 PST 11-01);
  ErosMax v1.0 = v1t (01:33 PST 11-21). Old Eros is older by 20 days.
- `ROWS eros-card-samples`: the authors publish no sample video or frame. gpu-check: blx04 has no NVIDIA GPU.
- `ROWS olderos-r2v-shape` (notes/rows-olderos-r2v-shape.txt): Jared's December shape (4 s reference-picture job, q7r file).
- `ROWS olderos-cpu timing` (notes/rows-olderos-cpu-timing.txt).
- RULE-REF4S.txt, sha256 62d85da3d0c45626e859c4ff3306bdf4c2b9496f87f4e6c3605ba8fdeec01974 (never rewrite).

## Running on blx04 (detached; logs and rc files in tt-project/state/runs/5116/)
- `refchain1417a`: seed 44, old Eros, the card's two-pass workflow -> /home/smarton/fasth3/data/t1417/ref/ex4-s44-f107-card-olderos.
  First small forward 3,462 s (ended 23:58 PST 12-06). Never stop it. Its first piece runs 8 threads set inside its command
  (started before the thread-cap entry); later pieces use FASTH3_CPU_THREAD_CAP=8 through fasth3-cpu.
- `queue1417b` (queue1417.sh): after it, the arms in /home/smarton/fasth3/data/t1417/queue.txt (served4 s44, r2v4 s44, served4
  s42 and s43, card s42 and s43, ErosMax v1.0 and Mystic with their card recipe). Each full-size arm is about a day on blx04.
- `watch1417`: posts a projection at the first kept forward and records o569 progress at each kept forward.

## Exabox (nothing runs there)
- Order of 23:57 PST 12-06: only bh-glx-120-a07u02 or bh-glx-120-a07u08. Both are drained ('dc-team-assignment-keep-drained :
  Not responding', sinfo at 00:07 PST 12-07). My one job so far: 260611, pre-check on bh-glx-110-a08u14 (23:40-23:41 PST 12-06,
  rc 0), before that order. Only /data/smarton/fasth3/t1417/precheck exists there.
- Ready, unrun: exa1417.sh (chain_job driver) with exabox/sub1417.sh (submit through fh-submit.sh, cpu mode), stage-job.sh
  (venv from requirements.txt, weights from Hugging Face with sha256 checks), render-job.sh, status1417.sh, arms.txt.
  To start once a listed node is in service: `echo <node> > tt-project/t1417/exabox/node`, then
  `ttp detach exa1417 --idle-ok "waits on exabox Slurm jobs" -- bash tt-project/t1417/exa1417.sh`, record the staging with
  `ttp machines change add exabox`, and take the arms exabox renders out of blx04's queue.txt.
- fh-submit.sh caps a cpu job at 30 minutes; the 23:35 PST order said up to 8 hours. My missing-entry note is with the
  coordinator; I did not edit the toolkit. A higher limit goes in exabox/minutes (never 20).
- ref1417.py now keeps the state inside a forward: with REF1417_DEADLINE set it saves the hidden state after a block and exits 8;
  the next piece goes on from it. Not run yet: first check on a small forward that a split forward gives the same output sha256
  as a whole one. The served4 and r2v4 paths of ref1417.py have not run either. mkref1417.py is out of date (ref1417.py was
  edited by hand after it).
- The published ref2va file has one tensor more (silu_t_emb_grid) than serving's q7r; whether ComfyUI loads it is untested.

## Next steps
1. When a clip is whole (probe1417.sh passes; then raise probe.seen): write post1417.sh from tt-project/t1420/post1420.sh
   (x264 veryfast crf 17 mbtree=0 from the lossless frames, the difference video under the colour video, 2x crops, perframe /
   first / dark measures at frames 8 / 24 / 96 with BOX=100,330,320,240 MARGIN=16), beside task 1424's device clip of the same
   seed (blx04 job 451, /home/smarton/fasth3/data/t1424, matched by start-noise sha256), the served clip and the Console row.
   Post `ROWS ref-s44`, then the verdict (A), (B) or (C) by RULE-REF4S.txt, naming CPU, seeds, frames and size.
2. Record o569 progress every 2 h; `ttp obligation receipt o569` once the verdict is posted.
