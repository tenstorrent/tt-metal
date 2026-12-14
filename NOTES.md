# t1886 H3 reference voice: encode at the voice's own length

Design (decided run 7353):
- The 604-hop zero pad (references.py pad_waveform_to_max_duration) exists so the device audio encoder has one
  shape (one set of programs). Rows past the voice were never masked, so the last ~15 rows differ (t1881).
- Fix: references.py only zero-pads to a whole hop (as the authors' VAE encode does) and calls encode_audio at
  the own length. MiniMaxH3AudioEncoder gets `pad_samples` (set by the pipeline to 604 hops): it pads on device
  to that one shape and re-zeroes every row past the voice's own length after each conv, with the tail mask the
  T-shard alignment pad already uses (`_zero_tail`, now also unsharded). Same device shape and ops as before on
  the 4x8: no new programs, no new trace.
- Authors' non-aligned treatment: vae_audio_authors.py:590-609 right-pads with zeros to a whole hop.

Steps: (1) code + tests, (2) CPU test fails on base cfce12888e58 / passes on head, (3) device rows via the
yyz2-d30u08 broker (before/after), (4) note to ltx-rt-mac (--reply 1179cf75653eeb40), push, landed note,
serve line, note to sulphur.

State log below.

## State at 04:18 PST 12-14 (run 7353, after the 3rd compaction)

Done:
- Code + tests: commit 7fb3b2075fbd (7 files, +79/-53) on base cfce12888e58. For the land branch cherry-pick only this commit.
  Commit with `SKIP=check-models-do-not-import-tests git commit` (the hook fails on models/tt_dit/tools/diffvae_bench.py:756,
  not ours); check `git log -1` after each commit.
- CPU parity (spec step 2): `ttp clip -- scratch/h3host.sh $PWD models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py
  -k encodes_a_voice_at_its_own_length` -> on base references.py (cfce12888e58): "1 failed, 190 deselected in 3.41s"
  (third row [-0.3632, 0.2638, -0.0017, 0.0971] against own-length [-0.3474, 0.2699, 0.0078, 0.1429]); on head: passes.
  Host files test_policy + test_flash + test_lowres_steps + test_transformer_switch + test_trace_release: 522 passed, 2 skipped.
- Notes posted: DUE (FIRST by 04:45 PST, ROWS about 06:30 PST), FIRST (04:18 PST).

Next:
1. Device check through the yyz2-d30u08 broker (kit tt-project/harness/templates/broker-box/send.sh; device-lint first;
   <=600 s, preemptable; BROKER_BOX_QUIET=1 for seconds rows). Before = cfce12888e58, after = 7fb3b2075fbd, same noise,
   one model load per job. Cells: Flash first+last+voice (t1870 hedgehog, 6 forwards, seeds 42-44), Flash reference voice
   6 forwards, LightX2V voice, ErosMax split voice. Device test test_encode_padded_on_device_gives_the_own_length_rows too.
   Drivers to reuse: tt-project/t1870, t1868, t1842, t1841.
2. Rows -> `ttp note "ROWS h3 voice encode: ..."`.
3. If no row is worse: note to ltx-rt-mac (`ttp note --reply 1179cf75653eeb40`), rebase, opus ponytail review, `ttp slop`,
   `ttp checks --target origin/ltx-rt`, land branch with only the code commit, `ttp push --detach`, then landed note,
   LTX-RT-SERVE.txt line 1, `ttp note --to sulphur`.
