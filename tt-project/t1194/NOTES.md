# Task 1194 notes (append only while the chain runs: chain1194.sh adds a line per ended forward with `>>`)

Run 4375 (first run), started 20:41 PST 12-02. Run folder: /home/smarton/fasth3/tt-metal/tt-project/state/runs/4375

## What is where
- Rule (written before any frame of this run existed): /home/smarton/fasth3/private/hyperflow-8fwd/RULE-SIZE-LENGTH.txt,
  the lines of task 1194 appended 20:5x PST 12-02; sha256 after 696f82243fbc0e71145eae29092a96bc395954b69ee0800b31deb597ba999672.
- CPU chain: tt-project/t1194/chain1194.sh, detached as `chain1194` from run 4375 (--cores 4 --mem-gb 200 --resumable).
  rc: tt-project/state/runs/4375/chain1194.rc, log: tt-project/state/runs/4375/chain1194.log.
  State (task 1185's folder, taken up): /home/smarton/fasth3/data/t1185 (cpu-lx/, cpu-hf/, cpu-lx.log, cpu-hf.log,
  SIZING-1194.json = the stop condition as last judged, STOP-1194.json = it ended the run, chain1194.start = the
  cap's start, between1194.done/.log = LightX2V's clip read alone, post1194.log = the pair's read, notes.log).
  Task 1185's SIZING.json (stop: time under its 12 h cap) was moved aside to SIZING.json.t1185-stop, not deleted.
- Exits of the chain: 0 pair rendered and read, 3 the stop condition (20 h cap or 40 GB floor) ended it, 4 an arm
  ended itself at the memory floor, 6 an arm failed twice, 7 the pair's read failed, 75 no room to start.
- Waits (model-free, print every 10 min while the arm's CPU time grows): `wait1194lx` (ends when
  between1194.done exists = LightX2V's clip exists and was read alone, or the chain ended) and `wait1194end`
  (ends when the chain's rc exists). rc files: tt-project/state/runs/4375/wait1194lx.rc and wait1194end.rc.
- Reads: tt-project/t1194/post1194.py through between1194.sh (LightX2V alone, between the arms) and post1194.sh
  (the pair and the twins, after HyperFlow). fasth3-cpu runs one process of a task at a time, so no read can run
  beside an arm: every read on real frames sits in the chain.
- Results go to /home/smarton/fasth3/private/hyperflow-8fwd/cpu-1344/ (TABLE.txt and CONCLUSION.txt are extended
  by hand at the end; task 1185's partial text stays above).

## Next steps by wake
1. Wake 1 (wait1194lx ended): read /home/smarton/fasth3/data/t1185/between1194.log and
   /home/smarton/fasth3/private/hyperflow-8fwd/cpu-1344/lx-alone.txt, look at the stills and crops it names, send
   the one `ttp notify` of step 3 (the draft is in lx-alone.txt), hand back waiting on
   `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/4375/wait1194end.rc`.
2. Wake 2 (wait1194end ended): read the chain's exit code; exit 0: read rows.txt and the twins' rows, write
   TABLE.txt and CONCLUSION.txt, send the one `ttp notify` of step 6, receipts for o413 and o440, hand off done.
   Exit 3/4/6/7/75: write up what exists as partial, the same notify, hand off.

## Lines of the chain (one per ended forward, no model)
- 12-02 21:45 PST, worker (run 4375): the device twins are queued and the reads are written.
  - Twins: chains `twin1194hf` (blx04 job 349, HyperFlow 8 forwards, plan ex4s-n39-f8-a-s44) and `twin1194lx`
    (blx04 job 350, LightX2V 4 forwards, plan ex4s-n39-f4-a-s44), submitted 21:28 PST behind jobs 343-348 of other
    tasks and tenants; ltx-rt tip b6a77fd244e6, built libraries e73131f2687c, 39 frames, 1344x768, seed 44, tree
    defaults, 600 s, preemptable, one model load a job. 2 of the task's 5 jobs are used; each chain may add one
    more job if its first was cut (cap 4 in twin1194.sh). rc files: tt-project/state/runs/4375/twin1194hf.rc and
    twin1194lx.rc; chain logs and state: tt-project/t1194/twin1194{hf,lx}.{log,state,results,ran,done}.
    Clips and records: /home/smarton/fasth3/data/t1194/out/{hf,lx}/<plan name with hf- or lx- in front>.yuv, .json
    (planar yuv420p; ledger entry #7110 on blx04 for the folder).
  - Start noise (CPU-only test on the tip's code, no device): the tree's own seed-44 draw for 39 frames equals the
    CPU run's saved noise (video, audio and condition rows), so each twin's record should say noise "equal".
  - Reads: post1194.py is rewritten (modes `--only lx` and the pair with `--twins`), between1194.sh exists; both
    tested on made-up frames (synth1194.py; LightX2V alone 35 s, the pair with twins 64 s). The rule's outcome by
    the numbers is printed in rows.txt; the crops condition there is from the windows' numbers, the crops are
    read at the wake.
  - At wake 1 also: `ttp devq status` or the chains' logs for jobs 349 and 350; from each job's log the
    load_switches line and the record's switches (name every speed default that is on); a failed job: its last 20
    log lines and first error line. No timing is reported from the twins (no speed measurement).
- 12-02 22:10 PST, chain1194 (no model): LightX2V 4 forwards forward 2 of 4 ended (4130 s; this process at most 139.1 GB, lowest host memory available in it 114.0 GB). Projected end of the whole chain: 16.59 h of the 20 h cap (go).
- 12-02 23:15 PST, chain1194 (no model): LightX2V 4 forwards forward 3 of 4 ended (3903 s; this process at most 139.1 GB, lowest host memory available in it 63.9 GB). Projected end of the whole chain: 16.19 h of the 20 h cap (go).
- 12-03 00:42 PST, chain1194 (no model): LightX2V 4 forwards forward 4 of 4 ended (5214 s; this process at most 139.1 GB, lowest host memory available in it 63.9 GB). Projected end of the whole chain: 17.25 h of the 20 h cap (go).
- 12-03 01:55 PST, worker (run 4436, wake 1): LightX2V's CPU clip read alone and the one notify of step 3 sent.
  - Read (lossless frames, whole frame, share of the start picture's own, frames 0 / 8 / 24): CPU 1.17 / 1.34 / 1.33,
    39-frame device twin (blx04 job 350) 1.15 / 1.33 / 1.32; served export 1.07 / 1.21 / 1.21 against 1.05 / 1.20 / 1.21;
    sign text 1.04 / 1.07 / 1.07 against 1.04 / 1.06 / 1.07; leaves 1.21 / 1.45 / 1.43 against 1.22 / 1.41 / 1.43.
    Rule's LightX2V-alone line: Sc = 1.328 >= 1.10, "the authors' code sharpens LightX2V beyond the start picture at
    frame 24"; all three outcomes stay open until HyperFlow's CPU clip exists. Rule file hash unchanged (696f8224...).
  - Checks of the read on the real frames: 39 lossless frames, the export is h264 1344x768 39 frames; the lossless, png
    and served rows agree in order; first.py's own soft row (frame 0 at 0.88 of the later frames) matches 1.17 / 1.33;
    stills at frame 24 (CPU and twin) are whole pictures of the scene. An AI read stills and 4x crops (leaves f0 and
    f24, sign text f24, stills f24): CPU and twin look alike; nobody watched motion.
  - Twins: both ran before the 23:01 PST steer (job 349 HyperFlow 153.6 s, job 350 LightX2V 144.0 s; 2 of 5 jobs, about
    5 of the 45 box-minutes). load_switches line empty in both logs (tree defaults); records: all forwards dense
    (dddd / dddddddd), no low-res forward, no Sol schedule, no step cache; on by default: use_fused_agmm True, FF1 and
    QKV fidelity HiFi2. Start noise "equal" in both records.
  - Steer of 23:01 PST 12-02 (message id 2698) read: no blx04 job of this task is queued or pending, none is submitted
    until /home/smarton/fasth3/private/urgent-2698-answered exists. tt-metal main twins (only if the rule's outcomes
    disagree) wait on that probe too.
  - The notify text is over 2000 characters: the alert is cut after a whole sentence and points to
    tt-project/state/runs/4436/notify.jsonl; the full text is also the hand-off's message.
  - HyperFlow's 8 forwards started 01:37 PST 12-03; projected end of the chain 17.46 h of the 20 h cap = about
    14:26 PST 12-03 (at the latest 16:58 PST). Next wake: wake 2 above, on
    `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/4375/wait1194end.rc`.
- 12-03 02:57 PST, chain1194 (no model): HyperFlow 8 forwards forward 1 of 8 ended (4165 s; this process at most 186.9 GB, lowest host memory available in it 293.2 GB). Projected end of the whole chain: 14.77 h of the 20 h cap (go).
- 12-03 04:13 PST, chain1194 (no model): HyperFlow 8 forwards forward 2 of 8 ended (4552 s; this process at most 186.9 GB, lowest host memory available in it 285.4 GB). Projected end of the whole chain: 15.2 h of the 20 h cap (go).
- 12-03 05:26 PST, chain1194 (no model): HyperFlow 8 forwards forward 3 of 8 ended (4395 s; this process at most 186.9 GB, lowest host memory available in it 285.4 GB). Projected end of the whole chain: 15.23 h of the 20 h cap (go).
- 12-03 06:38 PST, chain1194 (no model): HyperFlow 8 forwards forward 4 of 8 ended (4298 s; this process at most 186.9 GB, lowest host memory available in it 192.0 GB). Projected end of the whole chain: 15.18 h of the 20 h cap (go).
- 12-03 07:50 PST, chain1194 (no model): HyperFlow 8 forwards forward 5 of 8 ended (4305 s; this process at most 186.9 GB, lowest host memory available in it 181.1 GB). Projected end of the whole chain: 15.16 h of the 20 h cap (go).
- 12-03 09:02 PST, chain1194 (no model): HyperFlow 8 forwards forward 6 of 8 ended (4334 s; this process at most 186.9 GB, lowest host memory available in it 169.0 GB). Projected end of the whole chain: 15.16 h of the 20 h cap (go).
- 12-03 10:13 PST, chain1194 (no model): HyperFlow 8 forwards forward 7 of 8 ended (4250 s; this process at most 186.9 GB, lowest host memory available in it 169.0 GB). Projected end of the whole chain: 15.13 h of the 20 h cap (go).
- 12-03 11:14 PST, chain1194 (no model): HyperFlow 8 forwards forward 8 of 8 ended (3694 s; this process at most 186.9 GB, lowest host memory available in it 169.0 GB). Projected end of the whole chain: 14.96 h of the 20 h cap (go).
