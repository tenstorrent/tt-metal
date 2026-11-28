# t889 notes (review #889 of task 871: main's #66705 and the row-max cut for ltx-rt)

State at 01:25 PST 11-28 (run 3389):
- Landing head: worktree tt-project/worktrees/t889, branch ttp/t889-land-66705, head
  58578fbdb7b2e527dbdc77905028bf569d7eb4c7 = 99a82de4787 (main's #66705, cherry-picked unchanged) +
  58578fbdb7b (the row-max cut, task 871's 19957a5968b cherry-picked unchanged) on origin/ltx-rt 3a8e260ebf2.
  The op's files equal task 871's device-tested head 19957a5968b (git diff empty). Host build: COMMIT.build
  (637749d9365e); since then only Python, tests and the run-time compiled kernel header changed: no rebuild.
- Review verdict: pass for both commits (code review this run and the earlier run; no blocking finding).
  Ponytail lane (opus, fresh context): pass on 58578fbdb7b, 2 notes; verdict in t889/ponytail.json (push889.sh copies
  it to $TTP_RUN_DIR).
- e2e: chain889 (go889.sh -> chain889.sh -> blx04 broker jobs of run889.sh, preemptable, 600 s), detached from run
  3389: log and rc in tt-project/state/runs/3389/chain889.{log,rc}; end marker t889/chain889.done (0 = passed);
  job ids in t889/chain889.results; outputs /home/smarton/fasth3/data/t889/out_58578fbdb7b/.
  Stage 1: 10Eros-Max 10 s clips, dense seeds 0-2 and Sol seeds 0-1. Stage 2: 15 op device tests (ids889.txt).
- Earlier chain (run 3339) never submitted a job: blx04-submit.sh had no exec bit (216 refused tries, "Permission
  denied"). So no job of task 889 was on the device at the 23:15 PST 11-27 power cycle, and the chain log does not
  show whose job was.

## Next steps (mechanical; light tier while they pass)
1. chain889.done is 0: `bash tt-project/t889/push889.sh` in the worker run (gates: e2e pass, dense steady step
   <= 1812 ms, clean worktree, ltx-rt unmoved in the change's files; starts `ttp push --detach`; marker in
   t889/push.marker). Exit 0: hand off `waiting`, wake_tier light, retry_when
   `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp push --result <marker>`.
   Any other exit, or chain889.done not 0: hand off `waiting`, wake_tier standard, retry_after_s 0, saying which exit.
   A failed device job: quote the last 20 lines and first error line of /var/log/tt-device-broker/*_<id>.log.
   Never a raw git push; never edit the change; no 1200 s setting; timeouts stay at 600 s or less.
2. Push landed (`ttp push --result <marker> --pushed` exits 0): `bash tt-project/t889/after889.sh` (ttp note, note to
   sulphur, fasth3-gap-row pooled-cut 0.58 <row-max sha> 871, `ttp task FastH3 superseded 840 <sha>`, report889.sh;
   each once). Then `tp-commit "tt-project: t889 results" <changed or new files under tt-project/t889>`
   (`tp-commit --check` lists none of t889) and the final result.json.

## The final hand-off says
- status done, outcome landed, verdict pass, `pushed <sha> to ltx-rt` for both commits as after889.sh prints them,
  metrics.reviewed_head 58578fbdb7b2e527dbdc77905028bf569d7eb4c7.
- e2e numbers from report889.out beside job 927 (#857, 006e48b30d3: steady step 1725.5 ms, wall 15.95 s). No speed
  A/B in this review; the gap row uses task 871's measured 0.58 s a 10 s clip (#66705 0.52, row-max 0.06).
- Findings (notes, none blocking): two comment blocks in sparse_ring_streaming.hpp explain the same two-round row
  max, and one says "as before"; test_row_max_growth passes with and without the cut (the cut changes no output), so
  bit-identity rests on task 871's A/B (md5 equal), not on the test.
- Power cycle: no job of task 889 was on the device at 23:15 PST 11-27; the chain log does not show whose was.
- context_gaps: the review run has TTP_NO_DEVICE=1 although its spec orders a broker job.

## State at 02:31 PST 11-28 (run 3408, standard tier)
- `push889.sh` ran at 02:28 PST: e2e gate passed (dense steady step 1723.4 ms against job 927's 1725.5 ms),
  ltx-rt had moved to 7b1a6023041 (Sol preset #929, low-res cells) outside the op's files, so the e2e pass
  stands (coordinator's rule) and `ttp push --detach` rebased: b27a1906765 (#66705) + 5cb1f0c2f2e (row max)
  on 7b1a6023041. Marker in `push.marker`; the push then ran the checks.
- `landwatch889.sh` runs detached (run 3408, `landwatch889.rc`): when the push ends pushed it runs
  `after889.sh` (notes, sulphur note, gap row, superseded 840, report) and one `landed:` note.
  Its rc 4 = the push ended without pushing (log tail in `landwatch889.log`).
- Left after that: `tp-commit "tt-project: t889 results"` for new files here, and the final result.json.
- blx04 power cycle 23:10:53 PST 11-27 (broker `server.log`): the broker's own recovery ladder
  (`host power cycle: trigger=idle_escalation class=partial_offbus chips=[29 (0000:86:00.0, tray 4, root port
  0000:80:01.6)]`). Chip 29 was isolated at 23:08:20 PST after an AER burst in the broker's fabric check that
  followed job 984 (Quad task 14293, 23:03:43-23:06:00 PST, exit 0); job 983 before it was Quad task 14289
  (exit 8, galaxy reset 23:01). FastH3's job 985 (task 906) was next in line, was held by the clean gate and
  never ran. No FastH3 job was on the device.

## Landed 02:32:54 PST 11-28 (run 3408) - task finished
- origin/ltx-rt = 5cb1f0c2f2effbf04fdbf269c1f13298869c4fa0: b27a1906765 (#66705) + 5cb1f0c2f2e (row max) on
  7b1a6023041. `git range-diff` against 99a82de4787 + 58578fbdb7b: both `=` (a pure rebase); the op's files
  are identical to the e2e head. Push checks: 182 + 126 + 229 passed.
- `after889.sh` ran from the watcher: landing note, note to sulphur (b935048b1e3a46f9), gap row pooled-cut
  0.58 s (gap left 7.81 s), task 840 superseded by 5cb1f0c2f2e, `report889.out`.
- The tip (Sol preset #929 + low-res cells + this op change) has had no e2e of its own: the e2e ran on
  58578fbdb7b, before those landed (coordinator's rule: it stands, the move touched none of the op's files).
- Nothing left for this task.
