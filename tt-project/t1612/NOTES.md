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
