# Task 1407 state (short; times PST)

- 05:13 chain `mys` detached (chain1407mys, chain pid in mys.pid); job 287 submitted 05:13, running since about 05:26.
  Plan 31 clips (plan.txt) + 6 optional (opt.txt), at most 3 jobs of 600 s. Output: /home/smarton/fasth3/data/t1407/out/mys
  (mys-<token>.json/.yuv, run.log, renders.jsonl). Chain end: mys.done (rc), mys.results.
- 05:28 detached `post1407` (postwait1407.sh): waits for mys.done, then runs post1407.sh once
  -> /home/smarton/fasth3/private/mystic-twopass/{clips,rows,bg,pf,first,pairs,log}; table rows/table.txt, rows/table.json.
  rc file: state/runs/5061/post1407.rc (retry_when: ttp detach --check on it).
- post1407.sh was tested end to end at 05:26 on two earlier clips under data/t1407/tmp/ptest (export, both near-copy
  measures, cadence.py, bgkept, perframe fur + whole, first.py, a pair, the table): all outputs written, table parsed.
- Rule: /home/smarton/fasth3/private/mystic-twopass/RULE-NEARCOPY.txt sha256 901fffea...6080 (never rewrite).
- Done before the job: records, sulphur-ask, nearcopy-disk, stage, sulphur-finding-note (reply 2d01f5a223c68c15), rule-first.
- Left after the post step: see NOTES.md "Next".
