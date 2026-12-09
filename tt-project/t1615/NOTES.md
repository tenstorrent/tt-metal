# Task 1615: Flash text in serving, the eight speed-off keys

State at 02:58 EST 2026-12-09: done, no device job ran.

## Answer

No serving box sends any of the eight keys on a HyperFlow Flash text request, by serving's code.
No commit on any branch of the serving repo ever sent one. The 7.5 s of plan row 1
(21.5-21.7 s against 14.1-14.3 s, task 1525) was never paid in serving. Row 1 is 0 s.

The eight: MINIMAX_H3_AGMM_MODE=accurate, MINIMAX_H3_QKV_MM_FIDELITY=hifi4,
MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4, MINIMAX_H3_SDPA_MM_FIDELITY=hifi4, MINIMAX_H3_STEP_CACHE=0,
MINIMAX_H3_ADALN_PRECOMPUTE=0, H3_VAE_DECODER_MM_FIDELITY=hifi4, MINIMAX_H3_PROMPT_REUSE=0.

## Evidence (read only, /home/smarton/sulphur/ltx-server)

- Newest release branch: release-7942b336f8e288cac43c10f85288cc34c66460ae (01:20 EST 12-09).
- grep of the whole release, key by key:
  - AGMM_MODE, QKV/FF_UP/SDPA fidelity, STEP_CACHE: only in ltx_server/h3.py for the ErosMax V1
    modes and their twins (never hifi4; STEP_CACHE=0 only on mode "h3") and in tests. No Flash mode.
  - H3_VAE_DECODER_MM_FIDELITY: only in tests/test_h3_swap.py.
  - MINIMAX_H3_ADALN_PRECOMPUTE=, MINIMAX_H3_PROMPT_REUSE, hifi4: nowhere.
- `git log --all -S` for MINIMAX_H3_PROMPT_REUSE and for hifi4: no commit.
- The box switch H3_FLASH_TEXT_SPEED_OFF is read in ltx_server/h3.py only; no fleet config sets it.
  It puts back serving's own two keys (below), not the eight.
- Notes 79cde9a7022a4abd (after task 1509, "send them") and 492163c2585f9f74 were delivered and
  changed no code. The plan's question f16c88bfd549e1d1 is still in our outbox (hourly limit).
- Boxes that offer Flash (ltx_server/fleet.py): blx04, blx06, f101, f102, f201, f202, f302.

## Not checked

Box env files outside the repo (/etc/ltx-host/ on each box, unit drop-ins): not readable to us on
blx04 (permission denied), no sudo. Asked of sulphur in the note below.

## Side finding

Serving commit d6e35d383 (20:00 EST 12-08) took serving's own two keys MINIMAX_H3_LOWRES_STEPS=0 and
H3_SOL_ATTN=0 off the Flash text mode, citing our 14.1-14.3 s against 21.5-21.7 s. Those numbers are
the eight keys, both arms with the two keys at 0. For Flash, unset is the same as 0 for both keys
(tree a29b7b89691c and ltx-rt b3c81d4fdda5: Flash has no low-res default row, no SOL preset), so the
commit changed no time and no picture. Told sulphur: no revert needed; never send H3_SOL_ATTN=1 or
MINIMAX_H3_LOWRES_STEPS above 0 on a Flash mode.

## Sent

- Note to sulphur: tt-project/t1615/sulphur-note-1.txt, queued as 255fe4d871ffa890 (number 12 in
  the outbox, hourly limit). It carries the coordinator's two facts of 02:52 EST (ltx-rt
  b3c81d4fdda5 is test-only, serve name stays a29b7b89691c; rung 73728 6922546cce57 passed).
- Plan table: section 10 of /home/smarton/fasth3/private/flash-cuts/FLASH-CUTS-1606.txt (row 1
  closed, 9.1 marked superseded).
- /home/smarton/fasth3/private/flash/RULE-add-1615.txt ("timing only") with its .sha256.

## Per-key split

Not measured. Spec step 2: no key is sent, so no device job. Only if sulphur answers that a box env
sets one of the eight: time those keys alone (Flash 10 s text, n243, 6 forwards, seed 44, one arm
pair per job, 570 s budget, a READY lane, job1588.sh).

## Next step

None for this task. Read sulphur's answer to 255fe4d871ffa890 when it comes.

## Added 02:59 EST 12-09

- The eight appear in the release only in ltx_server/h3.py and three test files, nowhere under deploy/:
  the deploy scripts write none into a box env file, so only a hand edit on a box could set one.
- Our timing arm (tt-project/t1588/job1588.sh) runs serving's env for Flash text
  (MINIMAX_H3_DYNAMIC_LENGTH=0, MINIMAX_H3_LOWRES_STEPS=0, H3_SOL_ATTN=0): 14.34 s is the served arm.
- Since d6e35d383 served Flash text sends no off key: a new Flash default in the tree (plan row 4)
  reaches served text with the next tree deploy; the r2v twin still sends the two off keys.
- Obligation o639: progress and a milestone receipt (eight-keys-in-serving) filed 02:58-03:00 EST.
- Hand-off: status done, no_push.
