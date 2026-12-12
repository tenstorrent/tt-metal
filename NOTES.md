# Task 1717 notes (audio ref cut 3)

State at 15:00 PST 12-12 (run 6690, ends about 16:17 PST). Head: notes only on top of d9649bb06011 (ltx-rt at dispatch).
No code change, no device job, no FIRST table yet.

## Box finding (why no measure-first job ran yet)
- Update 14:38 PST: jobs go to om-f3-gbh02 through its broker; blx04 takes no new job.
- om-f3-gbh02 lane /mnt/sulphur/fasth3 (read 14:52 PST): only `job1599.sh flash` (Flash proof plan), no transformer_ref,
  no lightx2v-h3-turbo adapters, tree-ba296b215de6 + build-f1d42f712847 only (not d9649bb06011 / build a29b7b89691c),
  no ref2va cache leaves. A ref2va job there needs: staging (weights, adapter, tree, build, leaves) and a ref mode in the
  lane's job script (task 1599's files).
- yyz2-d30u08 lane /mnt/raid/smarton/fasth3-d30u08: complete for ref2va (t1707/job1707.sh, drive1707.py, t1700/tree-d9649bb06011,
  build-a29b7b89691c, transformer_ref, ref2v adapter). But device open fails: Device 5 eth core 27-25 timeout
  (task 1707 13:44 PST, task 1712 14:30 and 14:32 PST). Quad told by 1707 (note 04c4368b64789043). Not usable until fixed.
- yyz2-c21u08 lane /mnt/raid/smarton/fasth3-c21u08: has t1700/tree-d9649bb06011, build-a29b7b89691c, transformer_ref; lacks
  the ref2v adapter (minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors), the t1707 driver and job script. Held
  exclusively by Quad task 15765 since 14:29 PST.
- f201 lane: lacks tree, ref2v adapter, leaves (task 1707's notes, 14:43 PST); its gate said BUSY.

## Code read (subagent report, pipeline_minimax_h3.py = P; verify before building on it)
- Reference audio = 80 packed rows a second; 4.46-8.0 s all on one rung (86016 quad, 90368 4x8): no rung crossing.
- `_BucketState` holds one shape_key; `_denoise` rebuilds RoPE tables (P:4893), prepare_static_sources (P:4932), AdaLN
  indices + tilerow_remap + tsi + assembly_idx (P:4954-4978), `_index_shape_key` block (P:4985) when the key differs.
  A return to an earlier length rebuilds everything. Traces are kept (warm rung) unless the block-stack trace key changes
  (transformer_minimax_h3.py:712-719), e.g. tile-row map present or not.
- tilerow_remap (models/tt_dit/models/transformers/minimax_h3/adaln_tilerow.py) raises above 16 mixed tiles a device:
  then per-token gather, other trace key. Candidate cause of 421 -> 714 ms. To check on CPU by reference length.

## Driver plan
- drive1717.py = /home/smarton/fasth3/private/audio-ref/t1707/drive1707.py + arm a65 (6.5 s wav) + timers on
  _device_metadata, _row_indices, _assembly_indices, _output_indices, _adaln_segment, StateTensor.update,
  tx.prepare_static_sources, tx.release_traces, forward (seconds, traced, program cache entries before/after),
  tilerow_remap (with fallback spy); keep log lines with "adaLN tile-row".
- Plan, mode ref: a5-s42,a8-s42,a5-s42,a65-s42,a8-s42,a65-s42,anc-s42,anc-s42.

## Next step
1. CPU: tt-project/t1717/tilerow1717.py: mixed tiles a device by reference length (ref2va layout, both ladders).
2. Cut in `_denoise`: bounded per-rung cache of host tables by shape_key; tile-row path that does not fall back.
3. Device job on the first usable box with a ref2va lane (d30u08 once its chips read; else stage c21u08).

## 14:55 PST: hypotheses from the code read (not yet proven), and the 14:50 PST update

- 14:50 PST update (acked): yyz2-d30u08 off (no job, no lock call); ltx-rt tip is 2714361fe8e8 (rebase at
  landing, no device re-run for that); a one-job before/after pair on a usable box counts, load named;
  after a landing move the `serve:` line in /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt (a
  .bak-1212<letter> copy first); chain jobs carry CHAIN_BOX/CHAIN_TASK=1717.
- (a) First step at a new length is about 2x a steady step (5.9 against 2.6 s): looks like one untraced
  forward, a trace recapture. Places: `warm` false in `_denoise` (P:4855-4864), the block-stack trace key
  (transformer_minimax_h3.py:712-719: pad_to, tile map used, step selector, sol dense step, rows pins, sdpa
  fidelity), or `StateTensor.update(..., traced=traced)` on a rebuilt table (utils/tracing.py:28-87).
  Host table rebuilds are counted in the preamble, not in the first step.
- (b) The tile-row AdaLN fallback is unlikely to cause 421 -> 714 ms: mixed tiles come only from run
  boundaries (about ten in a ref2va layout), not from the audio length. Confirm on CPU.
- (c) 421 -> 714 ms (x1.70; serving's "full H3" request, shape unknown) is most likely a rung crossing
  (ref2va ladders P:416-433; reference audio adds 80 rows a second). The 10 s 1344x768 first+last+audio
  request stays on rung 90368 (4x8) from 4.46 to 8.0 s. To settle: ask sulphur which request it was; a CPU
  table of rungs by reference length and clip shape.
- Next: read P:4973-5011, the step loop to P:5210, tracing.py:28-87; CPU script tt-project/t1717/tilerow1717.py;
  rows file in /home/smarton/fasth3/data/t1717/ before 16:10 PST; obligation progress o671.

## 15:00 PST (after compaction 7)
- Update 14:58 PST: before arm = ltx-rt tip 2e1ce1686eb7 (task 1716 cut 2: pipeline_minimax_h3.py, references.py,
  test_policy_minimax_h3.py). Rebase onto it before the device pair. Land, serve line and sulphur note only after the
  device before/after holds. Warm-up job first (task 1709's job 583 gave no rows: cold kernel compiles).
- Code read done (no device data): StateTensor.update(traced=True) copies in place, so a table rebuild on a warm rung
  does not recapture. The first step's time includes device work queued after the preamble's last synchronize
  (AdaLN rows, tile map, tsi, assembly idx, logical_n, out idx, AdaLN segment, upload_levels(0)).
- New suspect, unread: SolRouteConstants.set(geo, sink_tokens) runs at every new sink (the sink grows with the
  audio reference length): transformer_minimax_h3.py:978-988, _set_sol_attention P:4229.
- No clip rows in tasks 1707 / 1709 data. Only line (blx04 job 583, cold, untraced, 5.0 s ref): packed 78095 ->
  rung 90368; preamble 16.7 s (rope 0.6 s); first step 29.6 s; steady 2730 ms/step.
- Boxes 15:08 PST: om-f3-gbh02 free but no ref2va lane (no transformer_ref, no ref2v adapter); f201 free, READY,
  transformer_ref there, task 1707 staging t1707/ (adapter upload pending), shared with task 1716; yyz2-c21u08
  held by Quad 15765; om-f3-gbh01 held by task 1714; yyz2-d30u08 off; blx04 closed for new jobs.
- Next: CPU table tt-project/t1717/tilerow1717.py (rung, mixed tiles, RoPE host s by reference length), rows file
  /home/smarton/fasth3/data/t1717/, obligation progress o671, box-log WAIT lines, sulphur question, hand-off.
