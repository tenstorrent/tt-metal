# t2046 state (worker notes; records and source only, no device job)

20:25 PST 12-16. ltx-rt tip read: 0f426385c2fe. Saved task records: tt-project/state/runs/8280/rec/<id>.txt.

Done (from three read-only subagent reports, in this run's context; the table file carries the results):
- cuts table from records (every Flash timing on record is single-clip; no batch-of-10 row exists)
- stage split: voice + picture reference form, 6 dense forwards, blx04 job 236 D:52 15.423 s; job 257 15.40 s dense / 12.73 s N-E4 (not yyz2-c21u08: that route was refused, t2011/NOTES.md:79,181)
- K1 source read: gather is in the same program (SF:3917-3961), one marker per whole K+V shard (GW:656), reader blocks once per ring step (RD:938); partial readiness is asserted off for two inputs and for split forwarding (GW:98-101, GF:881-882; SF:3960 passes false); not built; ceiling 25 ms a forward = 0.15 s a clip (task 1685)

Coordinator update 20:14 PST: reply goes on note 780c68b11037966f (both notes); add the small first forward on Flash
(forward 1 at 736x416) as a lever read from source; K1 stays one row.

Next: read pipeline_minimax_h3_flash.py 482-498, 569-584 and pipeline_minimax_h3.py 4805-4991 at the tip; task 2040's
branch head (key MINIMAX_H3_LOWRES_SIZE); write FLASH-GAP.md here; send the reply; result.json.

## State 20:30 PST 12-16 (run 8280, after 4 compactions)
Done: records read (stage split, cuts table, floors), K1 from source (one row: ceiling 0.15 s, unbuilt), small first forward
on Flash read at ltx-rt 0f426385c2fe: gate flash.py:496-498 (4 forwards + text only); hand-off generic
(parent `_denoise_lowres` 4884-4991, Flash `_step_endpoints` 579-584); low-res layouts exist for first + last and for
ref2va voice + anchored pictures (parent 3265-3272, 3395-3413; refused otherwise 4859-4877); per-axis size only on
task 2040's branch ttp/t2040-erosmax-web-default-the-card-s-0-3-mp-fi (code 8147c9bed5a3, tests d6bd9cd803a3; key
MINIMAX_H3_LOWRES_SIZE=<width>x<height> px, only with MINIMAX_H3_LOWRES_STEPS; px / VAE ratio per axis, must be smaller
on both axes and on the patch grid; learned upscaler needs chip_shapes(frames, low, full, mesh) to pass; else one pass
with a log line). Coordinator update 20:14 PST: reply goes on note 780c68b11037966f, K1 a row only.
Next: (1) write tt-project/t2046/FLASH-GAP.md, commit; (2) `ttp note --reply 780c68b11037966f` (<4,000 chars,
`status: done`, ends [Authored by AI]); (3) result.json in $TTP_RUN_DIR with `message`, no_push.

## State 20:40 PST 12-16
- Done: tt-project/t2046/FLASH-GAP.md (commit 7aaae15153b5). Reply to ltx-rt-mac sent as note ca19448be2f12bd7
  (reply to 780c68b11037966f, 3,947 characters stored, queued for its daemon); its text is in the run folder (reply.txt).
- Small first forward estimate settled at 1.0-1.4 s a clip (ceiling 2.370 s), voice clip about 14.0-14.4 s.
- Next: only result.json in $TTP_RUN_DIR (message, no_push, one code follow-up for the opt-in Flash switch).
