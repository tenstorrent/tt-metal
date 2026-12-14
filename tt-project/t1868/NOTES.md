# Task 1868 notes (quiet kit + clean re-times)

State 01:35 PST 12-14 (run 7284): kit being written; nothing sent to a box yet.

## Part 1 (harness repo, tt-project/harness)
- templates/broker-box/quiet.sh (new): modes job / gate / mark / row / cont / helper / list / reg. State on the box in
  <lane>/quiet: pause.log, registry, state/<tag>.paused, state/<tag>.marks, rows.log, lock.
- send.sh: option BROKER_BOX_QUIET=1 stages quiet.sh into <q>, wraps the command
  (`bash <q>/quiet.sh job --dir <lane>/quiet --tag t<task>-<tag> -- <command>`), and after collect or give-up sends
  `quiet.sh cont <lane>/quiet t<task>-<tag> sender` over ssh. Usage lines 5-10 and collect() untouched (task 1863).
- device-lint.sh: one warning line (exit 0) for a what-text/command with timing|seconds and no quiet.
- Rule lines: quiet.sh usage, bin/fasth3-lanes.txt BROKER BOXES, prompts/coordinator.md "Device submit script" (ttp:local).
- Test: templates/broker-box/test-quiet.sh. Then `ttp note "FIRST quiet kit: ..."`, commit by file name, ledger entry per box.

## Part 2 facts (from records, 01:25 PST)
- Box yyz2-d30u08, T=/mnt/raid/smarton/fasth3-d30u08, build $T/build-a29b7b89691c, trees are Python overlays:
  TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$T/<tree> PYTHONPATH=$T/<tree>:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib.
- The tip tree bd5ff4ccf50e is NOT on the box (tree-56e843dbbcb0 is not the tip; tree-dc803793a692 is the parent).
  Staged copy on blx04: /home/smarton/fasth3/data/t1856/stage/tree-bd5ff4ccf50e (rsync with --link-dest=$T/tree-dc803793a692).
- Load 48.7 at 01:26 PST; our renders there: pid 2113660 (blk1843.py, task 1843), pid 2060876 (ref1841.py, task 1841),
  plus short compare scripts of 1843. A check run (cpu-spill-wrap, /mnt/raid/smarton/fasth3-checks) must never be paused.
- R1 kit: task 1847 on the box $T/t1847/{drive1847.py,cases1847.json,job1847.sh,run1847.sh}; repo copy
  tt-project/worktrees/t1847/tt-project/t1847/. Plan tokens: text st1s-n243-f6-t-s42-d5 / st1s-n243-f4-t-s42-d3,
  first+last ex4s-n243-f6-e-s42-d5 / ex4s-n243-f4-e-s42-d3; prefix w = warm clip. One model load, steps change per clip
  (MINIMAX_H3_FLASH_STEPS_JOB=4 set per clip for f4). Rows lack AICLK: add the read.
- R2 kit: tt-project/t1842/{drive1842.py,job1842.sh,brk1842.sh,send1842.sh}; arms a (twin 6f) c (voice 6f) a4 c4;
  each arm its own load, 2 warm + seeds 42-44; out $Q/out/<tree>/<arm>; `a c` one job, `a4 c4` another.
  Inputs in /mnt/raid/smarton/fasth3-t1793 (flash/ref2va_bf16, in/voice/*). Rows have load1, aiclk, seq [logical, padded].
- R3 kit: worktree tt-project/worktrees/t1856/tt-project/t1856/{send1856.sh,patch1856.py,rows1856.py,job.procs}; box
  folders were removed, the stage step of send1856.sh puts them back. Cut: 20 tokens (5 per block), budget 540, new label.
  In its rows "tip" (-at) means the parent dc803793a692 and "head" (-ah) the ltx-rt tip bd5ff4ccf50e.
- R4 kit: tt-project/t1857/{box1857.sh,drive1857.py,read1857.py}; on the box $T/t1857. Both arms (tw then s7) in one job:
  `send.sh run yyz2-d30u08 <task> <tag> 570 "<what>" -- bash $T/t1857/box1857.sh A-fl` (no quoted arms). A re-time
  needs a copy of box1857.sh with O= a new out folder. Tree there: $T/tree-b5fe2096ada7.
- Local state of my sends: BROKER_BOX_STATE=/home/smarton/fasth3/data/t1868/broker (out of the repo).
