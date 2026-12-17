# Task 2005 notes
Done: task 1995's kit and rows saved (root commit b9cc807bcab3, tt-project/t1995). Profile kit written: tt-project/t2005/{drive2005.py,run2005.sh,chain2005.sh}, staged in /home/smarton/fasth3/data/t2005/job (ledger #11201).
Device-lint passes the script checks; blx04 refused (exit 75) at 12:55 PST because 2 jobs of another owner wait in its queue. Not sent.
Next: when `FASTH3_BLX04_REASON=... bin/fasth3-blx04-last-resort` exits 0, run
  FASTH3_BLX04_REASON="task 1995's kit and tree build are on blx04, and the profile needs the same box as job 158's rows." FASTH3_BLX04_DUE=18:00 \
  ttp detach t2005-chain --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t2005/job/chain2005.sh c1 p1:3:prime pf:1:prof:32
Prime (FIFO 1, no CSV) compiles the profiled kernels into data/t2005/jit_prof, then the prof job (32 MiB, CSV at mesh close).
Then: write split2005.py (CSV + prof json -> chip time per op group per clip), bucket table, ab-check/gap/reconcile lines; fold only if removable ops >= 0.05 s a clip.
Update 12:56 PST: chain c1 launched (ttp detach t2005-chain, rc file state/runs/8067/t2005-chain.rc; chain log t2005-chain.log, data/t2005/chain-steps.log); it retries the blx04 gate every ~36 s. Kit committed d3b1d59161c0.
Update 16:25 PST: chain c1's prof job 232 failed exit 2 at once: label "pf-1" fails run2005.sh's p<N>-<try> check ("T2005: label pf-1 is not p<N>-<try>"); my step name was the fault. Prime job 207 (exit 0) had primed jit_prof and made prof.p1-1.json (4 decodes of 4934 ops, sha es10 edce9347902dfb3d, fl10 df4a93daab34e53f).
Resent as chain c2: ttp detach t2005-chain2 (rc state/runs/8178/t2005-chain2.rc, steps in data/t2005/chain-steps.log), step p2:1:prof:32. Reducer written: tt-project/t2005/split2005.py (untested on a CSV).
Next: when c2 ends, python3 -I split2005.py data/t2005/out/p2/prof.p2-1.json data/t2005/out/p2/ops.p2-1.csv --unprofiled-s 1.205 (es10) via fasth3-cpu; fold only if small ops >= 0.05 s a clip.
