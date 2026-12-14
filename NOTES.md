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
