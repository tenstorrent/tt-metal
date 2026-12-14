# t1809 Flash reference overhead: notes (run 7127)

State at 18:15 PST 12-13: no code change, no device job, no copy, no ledger entry yet.

## Settled
- Why the reference job is slower, from code: the Flash speed tables are keyed ("t2va", 4, 8) only
  (pipeline_minimax_h3_flash.py:28-67: FLASH_TABLE_FLOOR_RUNGS, FLASH_BALANCED_RUNGS, FLASH_FLOOR_ONE_CANVAS_RUNGS).
  A ref2va Flash pipeline gets no floor rungs, no BALANCED pins. Reference packs 78025 (voice) / 79700 (sheet)
  -> rung 79872 (9984 rows/device); twin 77510/77676 -> 77824 (9728 rows/device, floor + BALANCED).
- 1793 ran dit_fsdp=False, MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1: FSDP is not the cause.
- Recorded table gains (code comments): BALANCED at 77824 0.48 s a call, floor 0.2 s+ a clip: about 0.7 s of the
  +2.15 s (voice) / +2.52 s (sheet) a clip; +2.6% length about 0.06 s a forward; about 0.19 s a forward unexplained.
  Candidate: AdaLN tile-row map fallback to one-hot gather (pipeline_minimax_h3.py:5145-5154, log line
  "adaLN tile-row map not used") with ref2va's 12 slot rows / 4 roles. Not in 1793's logs (those keep no such line).
- Box: yyz2-c21u08 /mnt/raid has 62 GiB free; reference weights 26 GiB + cache leaf 37.3 GiB = 63.3 GiB do not fit;
  the leaf exists only on yyz2-d30u08; d30u08 cannot log in to c21u08; ttp copy through the project host is
  2000 KB/s. yyz2-d30u08 has all staged (/mnt/raid/smarton/fasth3-t1793: bin, in, weights; lane folder
  /mnt/raid/smarton/fasth3-d30u08: build-a29b7b89691c, tree-608e213b7de3, tree-b5fe2096ada7, venv), leaves about 19:30 PST.
  Its lock: #1810 at 18:06, #1808 at 18:11 PST.
- 1793 kit (templates): /home/smarton/fasth3/tt-metal/tt-project/t1793/{drive1793.py,job1793.sh,send1793.sh,read1793.py}
  logs /home/smarton/fasth3/data/flash-ref-weights/jobs/.

## Next step
1. Write tt-project/t1809/{drive1809.py,job1809.sh,send1809.sh} from 1793's kit: arms (a) twin, (b) twin with
   MINIMAX_H3_AGMM_TABLE_FLOOR=0, (c) voice ref, (d) voice ref with ("ref2va",4,8) lines added to the Flash tables
   by the driver; each arm its own process <= 570 s; first clip untimed; per-step times from on_event.
2. Stage worktree python on d30u08 (ttp copy rsync --link-dest tree-608e213b7de3), run under ttp lock yyz2-d30u08
   before 19:10 PST; results to /home/smarton/fasth3/data/flash-ref-overhead/.
3. Change tables, CPU test in models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py, device check, push.
