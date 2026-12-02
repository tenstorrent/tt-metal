# Task #1150 notes (order 2483: the four speed defaults off, pairs, split, cost, switches for sulphur)

Times are PST, 2026-12-02. Outputs: `/home/smarton/fasth3/private/four-defaults/` (RULE.txt, TABLE.txt,
pages/index.html, pairs/, crops/, clips/index.jsonl). Data: `/home/smarton/fasth3/data/t1150/`.

## State (08:45, end of run 4183)

- RULE.txt written 07:33, addendum 08:04, both before the clips they judge were opened. Never rewrite it.
- The four off switches (tree ltx-rt 9cf21b09f31b): `MINIMAX_H3_AGMM_MODE=accurate`,
  `MINIMAX_H3_QKV_MM_FIDELITY=hifi2`, `MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2`, `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2`.
  In serving they are `BASE_MATMUL_ENV` (sulphur `ltx_server/h3.py`), part of the DiT build env: worker start or
  model swap, never per request; switched per box by `BASE_MATMUL_BOXES` (f302 has them since c75421de8).
- Coordinator update of 07:40: no v1t arm and no Mystic 8 arm is rendered here; the front-door clips
  (`/home/smarton/chat-run/hf/{row44,alley,canary}`) and #1125's blx04 pair (jobs 155, 165) are on the page by path.
  Chains `mb`/`ma` (Mystic arms) were stopped before any submit.
- Reconcile (done, notified 08:15): the four-on arms differ (job 155 static 0.50 / 0.36, f301 0.33 / 0.23) because
  f301 alone runs a temporal denoise on its streamed encode (`TEMPORAL_VF`, `TEMPORAL_FILTER_BOXES`). The same
  filter on job 155 gives 0.303 / 0.218. No load or call switch differs. Files: `pairs/reconcile/`.
- Nine pairs built, with numbers, stills, face crops and reads: own-v1t8-ex4, fd-v1t8-ex4, fd-v1t8-alley,
  fd-v1t4-ex4, fd-v1t4-alley, fd-m8-ex4, fd-m8-alley, s3-49-ex4, s3-49-alley. All notified with paths.
- own-v1t8-ex4 (jobs 155 against 165) shows the gain by RULE.txt: detail +11% / +10%, static -28% / -26%,
  brightness no difference. Note to sulphur ccc4c2117fec789b (08:31): the switches, worker start, the pair, the
  cost; it promises the single switch once the split has run.
- Cost from logs: front door +2.8 to +3.7 s on 8 forwards (+15 to +21%), +1.4 to +1.7 s on 4; blx04 1.81 against
  2.29 s a forward. Per-switch cost: on no record; it comes from the split arms' forward times.

## The split (waiting in blx04's line)

Six one-clip jobs on the served tree 9cf21b09f31b, hedgehog start frame seed 44, 8 forwards, token
`ex4s-10-f8-a-s44`. Own ends, because jobs 155 and 165 ran on tree 3159993419c8 with #1125's driver.

| sequence | chain | label | arm |
| --- | --- | --- | --- |
| q1 | e0 | v1t | the four on |
| q1 | og | v1t.og | matmul mode accurate only |
| q2 | e1 | v1t.b | the four off |
| q2 | of | v1t.of | FF-up hifi2 only |
| q3 | ox | v1t.ox | ring SDPA hifi2 only |
| q3 | oq | v1t.oq | to_qkv hifi2 only |

- Launched 08:17 as detached jobs q1, q2, q3 of run 4183. Submits were refused while 8 FastH3 jobs waited;
  e0's job 201 got in at 08:41. Each chain writes `<name>.{log,state,results,ran,done,post.log,exported}` here.
- `pgs2` (detached, `after1150.sh`): waits for q1, q2, q3, reports each exported clip, then runs
  `page1150.sh pairs method index table`. Its end marker: `tt-project/state/runs/4183/pgs2.rc`.

## Next run

1. `pgs2.log`; each chain's `.results`; a failed job: its last 20 log lines and first error line.
2. Each arm's proof from `/home/smarton/fasth3/data/t1150/out/<label>/setup.jsonl` field `applied`
   (`agmm_pins` True = balanced, `ff1_fidelity`, `qkv_fidelity`, `sdpa_fidelity`, `fidelity_env`) and the clip
   json (noise sha `3cf73970d8b8d41b`, dense attention, low-res forwards 0).
3. TABLE.txt section "The split by the numbers", the split stills in `crops/`, RULE.txt's "carries" test.
   `check-tree` and `check-route` PSNR (own ends against jobs 155, 165 and the front-door clips).
4. Update the split and cost sections in `mkreads1150.py`, then
   `python3 -B mkreads1150.py && python3 -B mkpairs1150.py && ./page1150.sh table`.
5. Tell: `ttp note`, `ttp notify` with pair paths, the promised note to sulphur naming the switch, receipts on
   o423 and o439, final hand-off.
