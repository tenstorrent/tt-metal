# Task 1612: quiet-box seconds, 8-step start-picture seeds 42/43, Flash at 75776 on the head

State of 02:47 EST 12-09 (run 6090, 3rd compaction).

## Orders
- Spec: one batch on one box for the Sol-against-Flash table of task 1605
  (`/home/smarton/fasth3/private/sol-vs-flash/TABLE.txt`), user msg 4406, obligation o639.
- Coordinator update 02:38 EST: every row on the ltx-rt tip a29b7b89691c; add the arm
  `H3_VAE_DECODER_MM_FIDELITY=off` beside the default on the Flash text clip (decode device part and
  joining apart, first two decodes left out), a `ROWS` note as soon as both decode rows exist; box = first
  READY lane, blx04 last; a seconds row carries the 1-minute load and is retaken when over 16.

## Done
- Tip build started detached 02:40 EST: `ttp detach build1612 --cores 8 -- fasth3-build --tree a29b7b89691c`
  (rc file `tt-project/state/runs/6090/build1612.rc`, build log `/home/smarton/fasth3/data/builds/a29b7b89691c.log`,
  result `/home/smarton/fasth3/data/builds/a29b7b89691c/.fh-build-ok`). 1042/1687 at 02:45 EST.
- Box: yyz2-c21u08 is the only READY lane (READY of 02:38 EST by task 1593; load 32-37 from task 1542's CPU
  render, not ours to stop). d30u08 and d26u08 have no READY. So seconds from c21u08 carry load > 16 and are
  marked "to retake"; the picture twins are valid.
- Facts read from the tip: `H3_VAE_DECODER_MM_FIDELITY` is read per request (`off` valid), so both decode arms
  run in one process. Flash text default on the tip is rung 73728 (`FLASH_TEXT_RUNGS`); 76800 needs the rung
  skipped (driver wraps `_request_ladder`). Start picture at 75776 needs the extra ladder rung
  (`T1488_LADDER=75776`); a start-picture request skips the text rung by itself.
- A stray folder `/home/smarton/fasth3/data/builds/a29b7b89691c ` (trailing space, 02:19 EST) is not ours.

## Next step
1. Write `tt-project/t1612/{drive1612.py,job1612.sh,stage1612.sh,chain1612.sh}` from task 1593's lane files
   (`tt-project/t1593/`): arm suffix per clip (s served, l low-res 2 forwards, a Sol, d decoder fidelity off,
   r text rung off = 76800), build `build-a29b7b89691c`, tree `tree-a29b7b89691c` on c21u08.
2. When the build rc is 0: stage build and tree to c21u08, launch the chain detached, hand off `waiting`.
3. Wake: read `out/<label>/*.json`, measure (`tt-project/t1605/measure1605.py`, `psnr1605.py`), update TABLE.txt,
   `ttp note "ROWS: ..."`, obligation o639 progress/receipt.

## State at 02:51 EST 12-09 (run 6090, after compaction 4)
- Build of tip a29b7b89691c: detached `build1612` (rc file tt-project/state/runs/6090/build1612.rc, log
  /home/smarton/fasth3/data/builds/a29b7b89691c.log, 1204/1687 at 02:48 EST).
- Box: only yyz2-c21u08 is READY (load about 40 from task 1542's CPU render: over 16, seconds rows are "to retake").
  d26u08 and d30u08 are quiet but have no READY file.
- c21u08 has no 8-step transformer leaf: the first 8-step jobs build it (env file with T1588_BUILD=1 and
  T1205_FIRST=hyperflow), as Flash's took 3 jobs.
- Flash at 76800 for a text request in the same process: flipping MINIMAX_H3_AGMM_TABLE_FLOOR per request does not
  work (the ladder is extended at load; `_request_ladder` only skips set(floor+text)-set(own)). The driver wraps
  `pipeline._request_ladder` and drops 73728, 75776 and 109568 for arm r (keeps the last rung).
- Flash start picture at 75776: extra ladder rung via T1488_LADDER=75776 at load; a start-picture request skips the
  text and floor rungs by itself and takes 75776; text requests still take 73728.
- Decoder fidelity: H3_VAE_DECODER_MM_FIDELITY=off is read per request, so arm d sets it around the render in the
  same process. Decode split from the log lines `VAE decode profile`, `device (dispatch)`, `blend` (fasth3_ab.PHASE).
- Arm env (tt-project/t1586/drive1586.py 135-150): s H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0; l LOWRES_STEPS=2
  LOWRES_SCALE=2/3; a H3_SOL_ATTN=1.
- Next: write tt-project/t1612/{drive1612.py,job1612.sh,stage1612.sh,chain1612.sh} from tt-project/t1593's lane files
  (drive_flash1593.py, job1593.sh, stage1593.sh, chain1593.sh); commit; when build rc is 0 stage to c21u08 and launch
  `ttp detach chain1612 --idle-ok "waits on yyz2-c21u08 jobs" -- tt-project/t1612/chain1612.sh`; hand off waiting.
