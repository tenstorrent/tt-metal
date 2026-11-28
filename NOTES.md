# t974 notes (run 3505, written 2026-11-28 10:25 PST)

## State: both cells judged, both heads ready, plain `ttp push` refused -> review #980 lands
- Landing heads (code only, on origin/ltx-rt 955a0ebe2aa):
  - **44cc6e6454c4211bd3c217e185ae25799d7a87fc** on `ttp/t974-lightx2v-image-jobs-under-realtime-one-d-land`:
    "minimax_h3: LightX2V 6 s image jobs keep one dense Sol-Attn step by default" (6 s cell).
  - **37631947cbe0b90433602a91fd0bb2fdfb943cd1** on `...-land10` (the 6 s head + one commit):
    "minimax_h3: LightX2V 10 s image jobs keep one dense Sol-Attn step by default" (10 s cell).
  - This branch (`ttp/t974-lightx2v-image-jobs-under-realtime-one-d`) = the 10 s head + notes commits. The old
    draft 48c741a162a is dropped (superseded by 44cc6e6454c).
- Each head: host test `ttp clip -- tmp/cpu974.sh models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py`
  (66 passed on the 6 s head, 67 on the 10 s head), `ttp checks --target origin/ltx-rt` passed, lean-code check
  (fresh opus subagent, skill tt-ponytail-review) pass with notes only (`$TTP_RUN_DIR/ponytail.json`,
  `out/ponytail-B.json` of run 3505), one blx04 device job on the head before a clean rebase over 955a0ebe2aa
  (step cache for the base model; it edits no function this change edits; patch-ids equal): job 153 on
  5a6971580361 (6 s head), job 155 on 869d9ab1b8d7 (10 s head).
- `ttp push --detach` from the `-land` branch at 10:12 PST: refused, "task #974's spec does not ask it to land on
  origin/ltx-rt ... only if the spec does ask to land on the push branch, say so with `ttp push --land --detach`".
  The coordinator's 09:45 PST update says plain `ttp push`, not `--land`, and needs_review with the exact head if
  refused. So: handed off `needs_review`.

## Numbers (blx04, 1344x768, 2 timed clips per arm; host load 30-40)
- Plan m (job 136, switches on c4776d4f357): 10 s first-and-last-frame: dense 12.47 s, 2 dense steps 10.90 s,
  1 dense step 10.12 s. 6 s first-and-last-frame: dense 6.81 s, 2 dense steps 6.23 s, 1 dense step 5.97 s.
- Plan l (job 153, the 6 s head's default): 6 s first-and-last-frame 5.973, 6.023 s (off switch 6.26 s, dense
  6.87 s); 6 s start-frame 5.620, 5.616 s (dense 6.60 s); 10 s image still 2 dense steps (10.87 s); 6 s text
  unchanged (5.29 s, 2 dense steps). No dense-flag mismatch.
- Plan k (job 155, the 10 s head's default, host load 50-73): 10 s first-and-last-frame 10.067, 10.095 s (off
  switch 10.90 s): still 0.08 s over. 10 s start-frame 8.972, 9.011 s (dense 11.31 s): under. 6 s
  first-and-last-frame 5.987, 5.977 s. 6 s text unchanged (5.27 s, 2 dense steps). No dense-flag mismatch.
- Read-outs: `/home/smarton/fasth3/data/t974/post/final.txt` (plan m), `plan-l/post/final.txt`, `plan-k/post/final.txt`;
  sheets `/home/smarton/fasth3/private/lightx2v-image-d1/index.html`, `start-frame/`, `start-frame-k/`
  (ledger #6579); look findings `tt-project/t974/look974.json`.

## After the landing (whoever lands)
- `ttp note "landed: <sha> <what>"`, `ttp note --to sulphur` per commit (cell, seconds, off switch
  `H3_SOL_DENSE_STEPS=2`, dense `H3_SOL_ATTN=0`), `ttp obligation receipt o176 "<evidence>"`.
- No row of the gap table (bin/fasth3-rows-owners.json) belongs to task 974: no `fasth3-gap-row` call.

## Left
- Step 2 of the spec (image set-up): not started. `vision_tower.prepare_pos_embeds` costs 0.057-0.067 s per image
  request and looks like an upload that can be kept per shape (byte-identical). Follow-up named in the hand-off.
- VBench: the first-and-last-frame cells have their three fast rows (one dense step level with dense). The
  start-frame cells' rows (plan l: 6 s, plan k: 10 s) and plan m's motion-smoothness rows were still scoring at
  10:20 PST, detached (post974.sh l and k): `/home/smarton/fasth3/data/t974/plan-l/post/vbsum.txt`,
  `plan-k/post/vbsum.txt`, `post/vbsum.txt`. The landing review reads the start-frame rows before each landing.
- Quality in hand for start-frame: look passes on both seeds of each length (look974.json); no clipping; served
  loudness 6 s -1.9 LU, 10 s +1.3 LU against dense; first pass against dense 24.5 dB / 0.979 (6 s) and
  25.3 dB / 0.983 (10 s): a miss to report, not a drop.
