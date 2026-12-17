# Task 2022: review of ltx-rt b583dde65f83 and 02218692c3c6 (notes)

Reviewed head: 02218692c3c61217d476cf28ff1419e754516cd0 (origin/ltx-rt tip at 16:22 PST 12-16). Serve line before: 4f60c90b109a.

## Device proof (step 3)
- Task 1991's job j3 ran on tree 8cd2ea22cf38, which lacks the refine-sound commits the fl15 path runs on the head
  (pipeline_minimax_h3.py, policy.py), so it does not stand in: one job on the ErosMax lane of yyz2-c21u08.
- Job files: tt-project/t2022/ (drive2022.py job r3 = fl15, seed 42, sides default and offkey; lane2022.sh; lanechain2022.sh;
  judge2022.py; stage-lane.sh). Staged 16:31 PST 12-16: tree-02218692c3c6 on the lane (hard links against tree-4f60c90b109a,
  differs in policy.py and its test only), folder t2022, collect check `1 test collected`.
- Ledger: #11226 (yyz2-c21u08: tree + t2022 folder, a test), #11227 (blx04: /home/smarton/fasth3/data/t2022).
- Chain: `ttp detach t2022-lane --step none --idle-ok "waits on the c21u08 broker" -- bash /home/smarton/fasth3/data/t2022/job/lanechain2022.sh`
  State: /home/smarton/fasth3/data/t2022/lane.state; verdict: judge-lane.txt; rows: out/lane-r3/rows.jsonl; broker record: broker/q1.rec.
- After the job: remove t2022 and tree-02218692c3c6 from the box (undo of #11226), close #11226. No manual box-hours row (send.sh books it).

## Still open after the job is sent
- mutation tests on a scratch copy, `ttp checks --target origin/ltx-rt`, serving keys of the fl15 cell, evidence rows of tasks 1991 and 1971,
  tip re-read, result.json.
