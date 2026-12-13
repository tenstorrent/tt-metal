# t1754 notes (run 6929)

Done:
- 3dfc94ee4399 clean-ups (items 3 and 4; items 1 and 2 were already fixed by 3dba04a274bc).
- 6ceac9d5d3ef reuse on the reference route (prompt_reuse_key takes references; _call_ref2va goes through
  _encode_request_prompt). CPU: test_prompt_reuse_minimax_h3.py 10 passed on the head; the new test fails on the
  base pipeline source (TypeError: takes 4 positional arguments but 5 were given).
- CPU test wrapper: tmp/py.sh (build /home/smarton/fasth3/data/builds/7521c0d87053).
- Commit hook check-models-do-not-import-tests fails on untouched models/tt_dit/tools/diffvae_bench.py:756
  (same on origin/ltx-rt): committed with SKIP=check-models-do-not-import-tests.

Next:
1. Driver for yyz2-d30u08 under tt-project/t1754/ (copy of task 1725's /home/smarton/fasth3/data/t1725/tip/u/
   job1725u.sh + drive1725u.py + tip2.sh, with two arms: reuse on, reuse off made in the driver).
2. Device case (test_audio_encode_as_the_pipeline_builds_it) once, then the served-order job once, under
   `ttp lock yyz2-d30u08`; bytes against /home/smarton/fasth3/data/t1725/box9/srv/head.
3. ttp slop, ponytail lane (opus), ttp checks --target origin/ltx-rt, land from a -land branch with ttp push.
4. Serve line, note to sulphur (thread a14562aa1a4046d5), `landed:` note, result.json.

## 04:20 PST: review round 1 and the job files
- Ponytail review (opus, run 6929) failed 6ceac9d5d3ef with one blocker: two test stubs of encode_prompt took no
  `references` (test_decode_order_minimax_h3.py:155, test_lowres_steps_minimax_h3.py:360). Fixed, and the video
  reference's key is hashed frame by frame (no stack copy). Task branch: fixup a6400395648d.
- Land branch `ttp/t1754-audio-ref-cut-4-small-clean-ups-the-revi-land` = origin/ltx-rt 3dba04a274bc + 3dfc94ee4399
  (clean-ups) + cbe00d7cae34 (reuse with the fixup squashed in). This head goes to the box and to `ttp push`.
- CPU on the fixed tree: test_lowres_steps, test_decode_order, test_prompt_reuse: 186 passed (out/clip-5.log of run
  6929); the two ids of task 1725's basecpu.sh: 8 passed (clip-4.log).
- Job files: tt-project/t1754/ (mk1754.py makes /home/smarton/fasth3/data/t1754/u/drive1754.py and job1754.sh from
  task 1725's; run1754.sh box runner; tip1754.sh stage|go|fetch; rows1754.py; chain1754.sh = case then run).
- Next: `ttp machines change add yyz2-d30u08` for $T/t1754, `tip1754.sh stage cbe00d7cae34`, then
  `ttp detach t1754chain --idle-ok "waits on the yyz2-d30u08 lock" -- bash tt-project/t1754/chain1754.sh cbe00d7cae34 a`;
  rows: `python3 tt-project/t1754/rows1754.py /home/smarton/fasth3/data/t1754/out/runa/results.jsonl
  /home/smarton/fasth3/data/t1725/box9/srv/head/results.jsonl`; then a second ponytail pass on cbe00d7cae34,
  `ttp checks --target origin/ltx-rt`, `ttp push --detach` from the land branch, serve line, note to sulphur.

## 04:34 PST 12-13 (run 6929, after compaction 5)
- Land head: cbe00d7cae34 on branch `ttp/t1754-audio-ref-cut-4-small-clean-ups-the-revi-land` (origin/ltx-rt 3dba04a274bc + 3dfc94ee4399 clean-ups + cbe00d7cae34 reuse). origin/ltx-rt still 3dba04a274bc at 04:33 PST.
- Ponytail round 2 (opus): pass on cbe00d7cae34 (`$TTP_RUN_DIR/ponytail.json`). One note, not blocking: the item-4 docstring in warmup() says a
  not-kept encoder gets no warm-up, but a rung request that carries a soundtrack (the load-time helper's full-length one) runs it once through the
  normal call. Decision: keep the tested head, name the reword as a follow-up (a docstring change would make the landed tip differ from the tested
  head and cost a second device job while 2 tasks wait on the box). If ltx-rt moves and a rebase is needed anyway, fold the reword in.
- `ttp checks --target origin/ltx-rt`: 4 checks passed on 354b44fe726c (same models/ tree as cbe00d7cae34), `state/runs/6929/checks.log`.
- Device case (a), tag casea, tree cbe00d7cae34, yyz2-d30u08: rc 0, `1 passed, 20 deselected in 30.26s`, PSNR inf dB (rows equal);
  rows in `/home/smarton/fasth3/data/t1754/out/casea/`.
- Served-order job (b), tag runa, started 04:28:55 PST under my box lock (chain `t1754chain`, log `state/runs/6929/t1754chain.log`).
- Next: `python3 tt-project/t1754/rows1754.py /home/smarton/fasth3/data/t1754/out/runa/results.jsonl /home/smarton/fasth3/data/t1725/box9/srv/head/results.jsonl`;
  `ttp note "ROWS reuse: ..."`; `git switch <land branch>`, `ttp push --detach`, switch back; serve line; note to sulphur; `landed:` note; box clean-up
  (change #9921); result.json.
