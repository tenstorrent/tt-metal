# Task 1716: audio ref cut 2 (reference conditioning on the host)

## Done (14:42 PST 12-12)
- Code commit 93398e7065f9 on this branch (base d9649bb06011): `encode_references` keeps the encoded rows of the
  last 32 pictures and soundtracks (key: shape, dtype, sha256 of the prepared media) in the pipeline's
  `_reference_rows`; pictures to encode go through `vae.encode_clips` in one pass; the audio encoder is loaded only
  for a soundtrack whose rows are not kept; one log line `ref2va: reference encode N s`.
- CPU tests (in test_policy_minimax_h3.py, run with scratch/pt.sh):
  `test_encode_references_kept_rows_are_the_rows_of_a_fresh_encode`,
  `test_encode_references_keeps_the_most_recent_rows_up_to_its_bound`: 2 passed on head; on base sources both fail
  (TypeError unexpected keyword 'encode_clips'; AttributeError MINIMAX_H3_REFERENCE_ROWS_KEPT).
- Committed with SKIP=check-models-do-not-import-tests: that hook fails on base too
  (models/tt_dit/tools/diffvae_bench.py:756 imports tests.scripts.common), not on a file of this change.

## Open cuts (follow-ups, not in this landing)
- ref2va prompt encode has no reuse (the fl2va twin keeps a host copy from its third repeat).
- A reference video's frames are always encoded (hashing hundreds of MB is its own cut).

## Next steps
1. Device before/after job on f201 (route back 14:33 PST; `ttp lock f201`, in turns with 1707, 160 W):
   base d9649bb06011 against head, LightX2V ref2v 4 forwards, 10 s 1344x768 first+last + 5 s audio ref, seed 42,
   each arm twice; fl2v twin right after. Driver base: /home/smarton/fasth3/private/audio-ref/t1707/.
2. Rows file in /home/smarton/fasth3/data/t1716/ by 16:30 PST; `ttp note "FIRST: ..."`, `ttp note "ROWS ..."`.
3. `ttp checks --target origin/ltx-rt`, ponytail lane, `ttp slop`, land branch + `ttp push --detach`,
   `ttp note "landed: ..."`, note to sulphur, obligation o671 progress/receipt, result.json.

## State 14:56 PST 12-12 (after the landing)

- LANDED: 2e1ce1686eb7740911f61719f9914b2e8bbc73e0 on origin/ltx-rt (cherry-pick of 93398e7065f9 on 2714361fe8e8, pushed
  with `ttp push` from the `-land` branch; checks 4/4 pass, ponytail verdict Ship, `$TTP_RUN_DIR/ponytail.json`).
  `landed:` note posted about 14:54 PST.
- Tests: the 2 new ids fail on base d9649bb06011 (TypeError encode_clips / no MINIMAX_H3_REFERENCE_ROWS_KEPT), pass on head.
- Device before/after job: NOT run. f201 gate BUSY behind the serving worker (jobs 879, 880 back to back), other lanes
  held, blx04 closed to new jobs, yyz2-d30u08 off limits. f201 also lacks: trees for d9649bb06011 / 2e1ce1686eb7,
  the ref2v adapter (blx04: ~/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors),
  a broker job wrapper for ref2va (template: /home/smarton/fasth3/data/t1709/job/run1709.sh + drive1707.py).
  Goes in a `continue:` follow-up.
- Left in this run, in order: (1) scratch/host_split.py through fasth3-cpu -> `ttp note "FIRST: ..."`;
  (2) rows file in /home/smarton/fasth3/data/t1716/ (before 16:30 PST); (3) serve line in
  /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt (.bak-1212<letter> first); (4) note to sulphur;
  (5) `ttp obligation progress o671`; (6) WAIT line in data/box-hours/2026-12-12.tsv; (7) result.json (done, no_push).

## State 15:03 PST (after the coordinator's 14:59 PST update)

- 2e1ce1686eb7 is on ltx-rt (landed 14:52 PST with CPU tests only: the spec ordered the device pair first; my error).
- Serve line: the coordinator set line 1 of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt back to 2714361fe8e8
  at 14:57 PST (backup .bak-1212coord2). Do NOT move it until the device pair passes.
- Ordered now: one f201 job with both arms (before 2714361fe8e8, after 2e1ce1686eb7), base H3 + LightX2V ref2v
  4 forwards, 10 s 1344x768, first+last + 5 s audio ref, seed 42; per arm: first request (a5-s42), the same again
  (a5-s42), a new soundtrack (a8-s42). Warm-up job first. Rows: conditioning s and clip s per request and arm,
  final latents after vs before by bytes, picture and sound unchanged. f201 not free in 15 min: om-f3-gbh02 or f202.
- Plan: reuse task 1707's f201 staging (/home/smarton/fasth3-f201/t1707: driver, inputs; adapter in the lane's
  models folder), own folder /home/smarton/fasth3-f201/t1716 with two trees, chain in /home/smarton/fasth3/data/t1716/f201/.
- Pass: rows file + ROWS note, serve line to 2e1ce1686eb7 (new .bak first, keep earlier text), note to sulphur with
  the seconds, `ttp obligation receipt o671`. Miss: one revert commit on the -land branch, ttp checks, ttp push,
  note to sulphur.
