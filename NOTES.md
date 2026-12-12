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
