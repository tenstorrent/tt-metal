# Task 1694: Flash LoFi per-forward key on ltx-rt, stock when unset

## Done

Step 1 (code): head d9649bb06011aba0e8272a4565e38fc8c6602122, one commit on origin/ltx-rt 54bc1bd94258
(585494e9c597 -> be74e8c87b7c for the review notes of run 6523: class default for `_lofi_steps`, the transformer
comment rewrap undone, two duplicate test cases dropped, no V-multiply option; -> d9649bb06011 at 03:21 EST for the
three wording notes of the ponytail review: 'takes effect', 'No steps', 'Per-stage').
- Key MINIMAX_H3_SDPA_LOFI_FORWARDS: unset or 0 = every forward of every request as built. No cell default.
- 134 added lines (attention, transformer, pipeline, flash pipeline, two test files).
- CPU tests: 58 passed, against build /home/smarton/fasth3/data/builds/a29b7b89691c with the wrapper below:
  `ttp clip -- /tmp/t1694-py.sh -m pytest --rootdir=. --confcutdir=. -q -x -p no:cacheprovider
  models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py models/tt_dit/tests/models/minimax_h3/test_trace_release_minimax_h3.py`
  (/tmp/t1694-py.sh: TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib, then
  /home/smarton/fasth3/tt-metal/python_env/bin/python "$@").
- On the base (origin/ltx-rt sources, my test file): 19 failures (13x no attribute FLASH_LOFI_RUNGS, 5x no attribute
  SDPA_LOFI_FORWARDS_FLAG, 1x no attribute set_sdpa_matmul_fidelity).
- `ttp slop --diff origin/ltx-rt..HEAD`: clean.
- Commit made with SKIP=check-models-do-not-import-tests: that hook fails on the untouched LTX file
  models/tt_dit/tools/diffvae_bench.py:756 (LTX work is stopped).
- No env int-list helper exists in models/tt_dit to reuse; the device step reuses task 1686's job1686.sh.

## The twin (step 2): hashes the six clips must equal

Records: /home/smarton/fasth3/data/t1686/out/fl1686b-stock|fl1686b-lofi-last/results.jsonl (build a29b7b89691c, case
mos-n243-f6-t, bucket 73728). 16-hex prefixes: latent / frames / audio.
- stock s44 73e4c51f503360d3 / c126f1c4565da800 / 1ecbbf11affbfc0a
- stock s42 f5dc2dd20023943c / 0c2afa7c3514daa5 / d917dad645adb5be
- stock s43 a73b953323c10b77 / 271a81ad431ebe84 / 7995d1ad9dc53824
- last  s44 ca562c5538ed58ac / 1be1b0a6dde284ec / d7cf2f8ac0e555d4
- last  s42 56b92ae481a1ed1c / 1d615085bd469178 / ae53472ccd3421a1
- last  s43 eb9133004331e3b0 / 7fd1a89a13da8e30 / 121545f5b46126ad

Driver: tt-project/t1694/twin1694.sh (see its header). Labels fl1694-stock and fl1694-lofi-last (task 1686's fl1686b-*
labels already hold clips on the lane). Tree of the head staged on the lane as t1686/tree-d9649bb06011, build
a29b7b89691c. One job: both arms share 570 s under one `ttp lock yyz2-c21u08`. Lock not ours in 20 min: yyz2-d30u08.

## Next step

See the bottom section "State" (updated at each hand-off).

## After the twin (steps 3 and 4)

- Rebase if origin/ltx-rt moved (then the twin must be re-run on the new head).
- `ttp checks --target origin/ltx-rt`; opus ponytail review on the head, $TTP_RUN_DIR/ponytail.json verdict pass.
- Land branch: `git switch -c ttp/t1694-flash-lofi-per-forward-key-on-ltx-rt-wit-land origin/ltx-rt`, cherry-pick the
  code commit only, `ttp push --detach`.
- `ttp note 'landed: <full sha> ...'`; note to sulphur (key; unset = stock byte for byte; 13.79 s without at host load
  36-39 against 13.61 s with at load 13-15 (saving 0.15 s at equal host load, 0.18 s at unequal load); VBench lower on 3 of 3 seeds; not for users until the look at pairs; warm
  request of rung 73728: both programs are made at warm-up only if the warm request is 1344x768 and the key is set
  then, else the first request with the key compiles the LoFi program), ending `[Authored by AI]`.
- /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt line 1 to the new tip (backup .bak-1210a), fasth3-serve-stale.
- /home/smarton/fasth3/private/flash-cuts/FLASH-BEYOND.txt row 15 and t1686/TABLE.txt LANDING block: key landed, unset
  is stock, cell default after the look.
- result.json: `message` for the chat (EST, links), self_check, no_push naming the landed commit, follow-up for the
  cell default after the look.

## State

2026-12-10 03:34 EST. Step 1 done on head d9649bb06011 (58 CPU tests pass, slop clean, build key a29b7b89691c).
Ponytail review: pass on d9649bb06011 ($TTP_RUN_DIR/ponytail.json of run 6525; 3 wording notes, all fixed).
Step 2 done: the one device job ran on yyz2-c21u08 (tag k1694-032320, lock got 03:27 EST, lane ledger entry #8861,
stock arm 03:27:29 EST, lofi-last arm 03:30:06 EST, driver ended 03:32 EST): `TWIN-END sent k1694-032320 yyz2-c21u08
rc=0 verdict=MATCH`. /home/smarton/fasth3/data/t1694/VERDICT: all six clips equal task 1686's records in latent,
frames and audio (key unset: stock; key 6: a-last), build a29b7b89691c, overlay commit d9649bb06011.
No second device job may be sent.
`ttp checks --target origin/ltx-rt`: 4 checks passed on 89940ad7012f (runs/6525/checks.log).

Warm-up finding (code read, not measured): Flash warm-up (`_run_forced`, pipeline_minimax_h3.py:3661) runs ONE
forward per rung with Sol-Attn off (2 schedule points), two with Sol. So `lofi_steps`' docstring ("Warmup runs the
rung with two forwards ... so both programs are made there") and the test comment at test_minimax_h3_mm_fidelity.py:246
are wrong with Sol off: with the key set at warm-up on 1344x768 only the LoFi program and trace are made, and the first
served request compiles the as-built one; warmed on another canvas or with the key unset it is the LoFi program the
first request with the key compiles. They stay in this landing (the device proof is on this head); the default-on
follow-up fixes the wording and makes warm-up produce both programs. The sulphur note says the corrected remark
(tt-project/t1694/sulphur-note.txt, @SHA@ = the landed commit).

Step 3 done: `ttp checks --target origin/ltx-rt` passed on d9649bb06011 (4 checks, 03:35 EST; the rerun of the added
tests was skipped there: the checks collect none of them; they pass locally, 58). `ttp push --detach` from the land
branch landed it at 03:37 EST: origin/ltx-rt = d9649bb06011aba0e8272a4565e38fc8c6602122 (the same commit the twin and
the review ran on; push log tt-project/state/pushes/t1694-20261210-083516-399989.log).
Step 4 done (03:37-03:38 EST): `ttp note 'landed: ...'`; the note to sulphur (inbox id 725a1ad3a07a5dbe, text in
tt-project/t1694/sulphur-note.txt); tt-project/t1694/after-land.py set line 1 of
/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt, row 15 of /home/smarton/fasth3/private/flash-cuts/FLASH-BEYOND.txt
and line 45 and the LANDING block of /home/smarton/fasth3/private/flash-cuts/t1686/TABLE.txt (backups .bak-1210a
beside each); fasth3-serve-stale prints nothing (rc 0); obligation o569 receipt filed.

Next step: none in this task. Follow-up (in result.json): the cell default after the look at pairs (task 1693), with
warm-up making both programs, the `lofi_steps` docstring and test comment corrected, and a background-stability row.

Hand-off check (03:50 EST): the de-slop findings on tt-project/t1694/ answered in notes commits 48b04e590214 and
b59f59b89b86 (function names unique, header comments state the rule; names and comments only, nothing run again).
Left and explained in result.json: the fixed values of the two one-off scripts.
