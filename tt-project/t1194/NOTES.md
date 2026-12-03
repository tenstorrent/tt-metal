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
