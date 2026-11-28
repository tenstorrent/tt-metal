# t871 notes (worker hand-off state), rewritten 21:02 PST 11-27 (run 3332)

## Commits

- Task branch `ttp/t871-land-main-s-66705-faster-pooled-entry-bi`, head **b3470869ad5** = main's #66705 (cherry-pick
  of 72f1222b6c4) on ltx-rt d7b4928b5ca. Review #889 lands it alone (express, user msg #1254).
- Row-max cut **9d0f210cb20** on side ref `ttp/t871-rowmax-cut` (parent b3470869ad5). Its kernel equals 5911b3c5ec6's
  (the one every device run used); only `test_row_max_growth` was reworked (5911b3c5ec6 -> d1a5fd0a033 -> 9d0f210cb20).
  It goes to review as its own piece once the second blx04 round below passes.
- Drivers in the root: tp-commit c753afdad1e (`ab871b.sh`, `spec-ab871b.txt`, `wait871b.sh`, `chain871.sh` with
  name/spec/results-folder arguments).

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

## Running: second blx04 round (chain871b)

- `ttp detach chain871b --idle-ok "waits on the blx04 broker" -- bash tt-project/t871/chain871.sh chain871b
  spec-ab871b.txt /home/smarton/fasth3/data/t871/ab2` (run 3332; rc file `state/runs/3332/chain871b.rc`).
- One job, units `growth.c2 growth.c1 ids` (76 + 117 + 198 s of 570). Until 20:58 PST every submit was refused: two
  FastH3 jobs already wait on blx04 (#913's chain holds the device). The chain retries about every 3 minutes, 90 tries (try 12 at 21:00 PST).
- Results: `/home/smarton/fasth3/data/t871/ab2/{growth/growth.jsonl,ids/status.txt,ab871.log}`,
  `tt-project/t871/chain871b.{state,results,done}`; summary `python3 tt-project/t871/sum871.py /home/smarton/fasth3/data/t871/ab2`.
- Probe: `ttp detach --check tt-project/state/runs/3332/chain871b.rc` (or `bash tt-project/t871/wait871b.sh`).

## Next step (the wake judges)

1. Read the results above. Pass = both growth ids `passed` on c2 and c1, same md5 per id, scale about 1.00,
   pcc_ref >= 0.999; 15 of 15 ids passed on c2. A failed job: last 20 log lines and first error line first.
   If the chain ran out of tries (queue stayed full): relaunch the same `ttp detach` line.
2. In worktree t871: `git fetch origin ltx-rt`; `git rebase origin/ltx-rt` (c1 drops out if #889 landed it);
   `git cherry-pick 9d0f210cb20`; `git diff 9d0f210cb20 HEAD -- ttnn/cpp/ttnn/operations/transformer/sdpa` empty.
3. `ttp slop --diff origin/ltx-rt..HEAD`; `ttp checks --target origin/ltx-rt`; `tp-commit --check`.
4. Hand off `done`: the review runs one standard e2e on the exact landing head, lands with `ttp push`, then
   `tt-project/harness/bin/fasth3-gap-row pooled-cut <saved s> <landed sha> 871` (0.52 s for #66705 alone, 0.58 s
   with the row-max cut) and `ttp task FastH3 superseded 840 <landed sha>`. Then `ttp obligation receipt o93`.
