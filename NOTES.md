# Task 1488: Flash dense, matmul block-table floor per Flash cell

Base: 297e7379abb5 (Flash land head, task 1456's commits; never edit them). Floor source: 205e5558cda9 +
968d82851319 on branch ttp/t1474-... (never 2038227a9102). No push before
`git cat-file -e origin/ltx-rt:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py` passes.

## Candidate cells (from 1474: /home/smarton/fasth3/private/flash/timings/GAP-port-1474.txt)

| cell | rung as served (tiles a core) | floor off -> on, s a call | needs a ladder rung | note |
|---|---|---|---|---|
| 10 s first + last | 82688 (27) | 16.45 -> 15.15 | yes: 77824 (26, trapped) | rung alone -0.3 s; other noise length, so another clip than as served |
| 15 s text | 111616 (37, trapped) | 28.08 -> 26.63 | no | same rung and trace as 15 s first keyframe |
| 15 s first keyframe | 111616 (37) | 28.43 -> 27.48 | no | same rung as 15 s text |
| 5 s first keyframe | 41984 (14/17/17, trapped) | 6.28 -> 6.02 | no | |
| 15 s first + last | 120320 (40) | not run, estimate -1.6 | yes: 113664 (37) | D 29.63 |
| 5 s text, 5 s first + last, 10 s text, 10 s first keyframe | | no gain | | out |

The block size is baked into the trace of a ladder rung, so an entry is (Flash, rung). Rung 111616 carries two cells.

## Design

- agmm_config: the floor from 205e5558cda9 (naming of 968d82851319), reached by an argument, not the env.
- Flash pipeline: own table of rungs with the floor on; off key gives the base byte for byte.
- 10 s first + last: Flash-only ladder with rung 77824 (covers `__init__` and `adopt`/`release`).

## State

- 00:25 PST 12-08: read done, nothing rendered or opened, no code yet.
- Next: rule addendum /home/smarton/fasth3/private/flash/RULE-port-add-1488.txt (+ .sha256) before any new clip;
  then the 10 s first + last commit, its CPU tests, the blx04 job.
