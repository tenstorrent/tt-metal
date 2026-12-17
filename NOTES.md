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
Update 16:45 PST: job 234 (chain c2, p2, FIFO 32, es10+fl10 in one job) ended rc 0. Reducer works (rows/p2/split.json, scale.txt).
Finding: the ops-csv consumer decodes about 0.1 GB/s while the four decodes make 11 GB each in 1.2 s, so it lost 38.2 of 48.5 GB ("missed 38222020160 bytes"), though host FIFO high-water was 0-1%. Only the LAST decode (fl10 timed) was caught: 4273/4934 ids (72% on every device, 71-73% in every op class, so no class bias). es10 timed 1%, es10 warm 2%, fl10 warm 0%.
fl10 timed decode at full count (class mean x calls, scale2005.py): small ops 0.064 s (seen 0.051 s), decoder 1.07 s, all classes 1.136 s against 1.12 s profiled chip in job 158; span 1.126 s, busy 0.816 s of the seen 72%.
Both cells run the same 4934-op decode, so es10 should match; to check, chain c3 sends step p3 with cells es10 only (es10 then is the last decode). run2005.sh has a 5th arg (cells), chain2005.sh passes T2005_CELLS.
Next: when state/runs/8185/t2005-chain3.rc exists, reduce data/t2005/out/p3 with scale2005.py and split2005.py; write the answer (small ops < or >= 0.05 s removable); no fold unless removable >= 0.05 s.
Update 16:50 PST: p3 (job 242, es10 only) reduced: small ops 0.065 s a clip (matches fl10 0.064). Removable 0.012-0.03 s < 0.05: no fold. Answer in tt-project/t2005/ANSWER.md, rows in tt-project/t2005/rows/p3. Box hours already booked by the chain.
