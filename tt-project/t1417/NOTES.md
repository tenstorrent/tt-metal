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

## Run 5150, 02:35 PST 12-07 (fresh context; reads capped)
- Committed exa1417.sh and exabox/sub1417.sh (feccaa5d4f53). wait1417.sh is the wait probe now (probe1417.sh is the old one).
- blx04 render (card two-pass, seed 44, pid 924454, never stop it here): pieces.log has 3 small forwards ended (01:54 PST the
  third), mean 3,421 s; forward 4 of 8 running; driver's projected end 23:22 PST 12-07 (estimate). pieces.seen = 3.
  Its start noise is at the small size (video 9682883efd7ea22f, audio bec517d1413bda23): not the device twin's, by design.
- Exabox, one read at 02:25 PST: b04u02 idle; b04u08 (our user's other job 260660) and b05u08 (sosborne) allocated; b03u02
  excluded; every other listed node drained. Chain exa1417b (run 5142) ended rc 1: pre-check Slurm job 260790 on b04u02 ended
  02:23 PST, PRECHECK_FAIL only on free hugepages 0 MiB of 1412 pages (160 GB memory free, 32 cores EPYC 9354P, load 4-8 on an
  idle node). The charter's node rule names free hugepages, so b04u02 stays out until a later pre-check passes. Nothing else
  submitted. Staging on exabox: folders only (ledger #7725); dl/up holds an empty .rsync-partial (the upscaler never arrived).
- machines.allowed read at 02:30 PST names yyz2-c28u02, yyz2-c28u08, yyz2-c31u02 (ours) and d26u08, d30u08, d35u02 (#1420's).
  This run was limited to four steps, so no ssh to them yet.
- NEXT RUN (spec step 3), in this order: `ttp occupancy yyz2-c28u02 --step test`; one ssh look (nproc, lscpu model, free memory,
  df /home, the two weka-pinned cores: `ps -eo pid,psr,comm | grep -i weka`); `ttp note --to Quad` (box, how long);
  `ttp machines change add yyz2-c28u02 ... --undo "ssh yyz2-c28u02 rm -rf /home/smarton/fasth3-ref1417" --expires 3d`; push the
  ComfyUI tree, venv requirements, q7a file, upscaler and inputs from blx04 with rsync under /home/smarton/fasth3-ref1417
  (detached, temp name then mv); render (a) first: served recipe, seed 44, one pass, 4 full-size forwards, Euler, the device
  twin's start noise 291b63a011ae4d3c / 52374fc7a3026b0c (ref1417.py's served4 path has never run: smoke it at a tiny shape
  first); start it with `ttp detach --remote yyz2-c28u02 ...` under taskset off the weka cores; then `touch
  tt-project/t1417/beanfield.started` and commit it, so wait1417.sh stops passing on the list alone. c28u08: card two-pass
  seed 44 only if its forward rate beats blx04's 3,421 s; c31u02: served seed 42, then 43.
