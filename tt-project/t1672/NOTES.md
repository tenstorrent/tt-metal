# t1672 notes (Flash 10 s text: author's branch against our tip, per stage)

State 16:17 EST 12-09 (run 6392):
- rule: done. `RULE-1672.md` here = `/home/smarton/fasth3/private/flash/RULE-add-1672.txt` (commit 24b95ec7e8a6).
- Box: yyz2-d30u08 (lane `/mnt/raid/smarton/fasth3-d30u08`, lock `yyz2-d30u08`). Its lock is contended (Quad task 15516
  re-takes it every 5-10 min since 15:31 EST, FastH3 task 1669 waits since 15:33 EST), so the wait is over the spec's
  15 minutes; but yyz2-c21u08 has no box-back word (`/home/smarton/fasth3/data/t1659/box-back-yyz2-c21u08` absent) and
  f201's route was down at 16:13 EST (`ssh: connect to host 127.0.0.1 port 2223: Connection refused`; gate1597.sh
  check: `BUSY no status read from f201 (ssh)`). So the chain waits on d30u08's lock, detached, no worker place held.
- trees-ready: `stage1672.sh <tip>` copies our tip's tree (f45ee407c95d, build key a29b7b89691c is on the lane), his
  tree 4bf18ea1f153, his prebuilt main 87a83b29395d and task 1642's kernel cache to `<lane>/t1672/` and links the
  lane's converted leaves into `<lane>/t1672/dit/minimax-h3`. Log `/home/smarton/fasth3/data/t1672/stage/stage.log`
  (last line `DONE`), marker `<lane>/t1672/DONE-stage1672`. First try 16:04 EST failed (broken pipe on the shared
  connection while tasks 1668 and 1652 copied); restarted 16:16 EST with three tries per rsync.
- jobs: none sent yet. Layout: job 1 = ours then his in one job (570 s); job 2 = his then ours; job 3 = spare / ours
  then his again when job 1 cut his arm. All in one `ttp lock yyz2-d30u08` hold by a detached chain.
- Rows only from jobs that start after 15:46 EST 12-09 (Quad's reset of the box at 15:41-15:45 EST).

Next step: write drive_ours1672.py (task 1652's driver), drive_his1672.py (task 1642's driver + the stop file, ex4
from text, -rN clips), abjob1672.sh (lane job body, both arms), chain1672.sh; CPU collect checks on the lane; start
`ttp detach chain1672 --idle-ok "waits on the yyz2-d30u08 lock" -- tt-project/t1672/chain1672.sh`; hand off waiting.
After the jobs: rows -> `/home/smarton/fasth3/private/flash/timings/GAP-1672-*.txt`, `ttp note "FIRST: ..."`.
