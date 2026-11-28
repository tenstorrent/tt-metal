# t871 notes (worker hand-off state), rewritten 23:36 PST 11-27 (run 3365)

## Commits

- Task branch `ttp/t871-land-main-s-66705-faster-pooled-entry-bi`, head **19957a5968b** (rebased 23:29 PST 11-27):
  c74e3eba9f1 = main's #66705 (was b3470869ad5), then 19957a5968b = the row-max cut (cherry-pick of 9d0f210cb20), on
  origin/ltx-rt 006e48b30d3. `git diff 9d0f210cb20 HEAD -- <sdpa dir and test>` is empty. slop rc 0; `ttp checks
  --target origin/ltx-rt`: 4 of 4 passed on this tree (run 3365).
- Review #889 lands #66705 alone (express, user msg #1254) from its own worktree t889 (head 637749d9365e); not on
  ltx-rt yet at 23:29 PST. Once it lands, a rebase of this branch drops c74e3eba9f1.
- Side ref `ttp/t871-rowmax-cut` = 9d0f210cb20 (parent b3470869ad5): the device-tested commit. Its kernel equals
  5911b3c5ec6's (the one every device run used); only `test_row_max_growth` was reworked.
- The device arms c1 and c2 load worktree t871's `build_Release` libs and `ttnn/` Python, and their kernels and tests
  from `/home/smarton/fasth3/data/t871/snap/{c1,c2}` (md5 equal to c74e3eba9f1's and the head's files). Do not
  rebuild in worktree t871 while a t871 device job runs.
- Drivers in the root: `ab871b.sh`, `spec-ab871b.txt`, `wait871b.sh`, `chain871.sh`, `judge871b.py`.

## Measured (all unprofiled; n=6 op rows; 10 s shape, mask of step 5 layer 24, 21.8% kept)

| arm | blx04 jobs 944, 946 | exabox a06u08 job 242396 | #840 (a06u08) |
|---|---|---|---|
| rt (ltx-rt tip) | 13.171 ms a call | 13.213 | 13.21 |
| c1 (+#66705) | 11.881 | 11.892 | 11.78 |
| c2 (+row-max cut) | 11.726 | 11.743 | 11.61 |

Clip A/B, exabox job 242420 on bh-glx-120-a06u08 (run `t871-all-1128T024400`, ended 20:48 PST 11-27; fetched to
`/home/smarton/fasth3/data/exabox/t871-all-1128T024400/`): 10 s 10Eros-Max, Sol on, seed 0, 243 frames, 4 warm clips
an arm after a cold one. Both arms run the same model code (tree t871); before = ltx-rt tip's libs and kernels (tree
t764tip), after = c1 + c2.

| | before | after | change |
|---|---|---|---|
| ms a steady step | 1418.5 | 1342 | -76.5 |
| denoise s | 11.488 | 10.875 | -0.613 |
| whole clip s | 13.139 | 12.560 | -0.579 |
| encode / tail s | 0.229 / 1.421 | 0.230 / 1.449 | 0 / +0.028 |

- Reconcile: 1.470 ms a call x 48 x 8 forwards = 0.565 s against 0.613 s measured (residue 5.9 ms a step, 8%);
  `fasth3-reconcile bucket` rc 0 for both boxes' savings.
- Quality first pass: the two mp4 files are byte-identical (md5 b472f7f4baea51de0d7a4012a40c8427).
- 1342 ms a step = 1.405x over dense (1886); 1217 needed for 1.55x. Clip 12.56 s against 3.7 s; with the matmuls
  already on ltx-rt (1.03 s, #857, in neither arm) about 11.5 s estimated.

## Row-max cut's test

- Old test (scores near +200): failed on c1 and c2 alike, output 2% small (bf16 quantum 1 near 200), md5 equal
  c1 = c2 per id. blx04 job 949: 14 of 15 nightly ids passed on c2, the 15th was that test.
- Reworked test: the offset only lowers scores (-300 on the shard-parity pairs), growth after the local pieces
  287-322 raw units, past the exp's range above the stored max (about 228), so a missed rescale would fail.
  Offline check `/tmp/t871_growth.py` (fp64 reference finite, growth as said). Review lane (ponytail): 1 block
  (offset 200 was under 228) fixed; 1 nit not taken (`sparse_ring_streaming.hpp:711`: the second rescale test of a
  rescaling step could be skipped; it would change the device-proven kernel for a gain on rare steps only).

## Running: second blx04 round (chain871b), relaunched after the 23:15 PST host cycle

- Run 3332's chain never got a job in (69 refused submits, then the broker's recovery and the power cycle).
- Relaunched 23:27 PST in run 3365 with the same line: `ttp detach chain871b --idle-ok "waits on the blx04 broker" --
  bash tt-project/t871/chain871.sh chain871b spec-ab871b.txt /home/smarton/fasth3/data/t871/ab2`.
  **blx04 broker job 005** submitted 23:27:53 PST (queued behind #906's job 003 and #913's job 004).
- One job, units `growth.c2 growth.c1 ids` (76 + 117 + 198 s of 570).
- Results: `/home/smarton/fasth3/data/t871/ab2/{growth/growth.jsonl,ids/status.txt,ab871.log}`,
  `tt-project/t871/chain871b.{state,results,done}`.
- Probe: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/3365/chain871b.rc`.

## Next step (folded into the wait: on_pass_cmd `python3 tt-project/t871/judge871b.py`)

1. The judge reads the results. Pass = both growth ids `passed` on c2 and c1 with the same md5 per id, and 15 of 15
   ids passed on c2. On a pass it fetches ltx-rt, rebases if it moved (sdpa files must stay 9d0f210cb20's; checks
   rerun), writes the `done` hand-off to `$TTP_RESULT` (draft: `judge871b.result.json`), notes and sends the o93 receipt.
2. Exit 1 (a unit failed or is missing) or 7 (rebase or checks failed): no hand-off; `judge871b.out` has the reasons
   and the job log's last 20 lines and first error line. The wake then judges at standard tier.
   A trial of the judge: `T871_AB=<a results copy> T871_DRY=1 python3 tt-project/t871/judge871b.py`.
3. If the host cycled again and the chain is lost: relaunch the same `ttp detach` line (chainlib adopts job 005 if
   it is still in the state file).
4. The review runs one standard e2e on the exact landing head, lands with `ttp push`, then
   `tt-project/harness/bin/fasth3-gap-row pooled-cut <saved s> <landed sha> 871` (0.52 s for #66705 alone, 0.58 s
   with the row-max cut) and `ttp task FastH3 superseded 840 <landed sha>`.
