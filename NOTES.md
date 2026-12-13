# Task 1776: keep the audio decode trace of each served clip length

Run 7028 started 10:39 PST 12-13. Base: ltx-rt 4faae95565f6 (task 1772).

## What the reading found (step 1, done)

- Why traces are released today: 48aa8e0d444d ("no eager decode may run under a live trace", before the
  capture hold existed) and 4faae95565f6 (an unwarmed length releases ALL this vocoder's traces, the
  tail-mask cache and the prepared records, then warms and captures). So each switch back pays 1.85 s.
- Grey first frame (7008ab7e0dc4): an encoder's weights landed in the audio trace's activation region and
  the first replay overwrote them. General fix since: `Tracer(hold_capture_frees=True)` (7bb508a3a719,
  b00ee9ed8905): the DRAM a capture frees stays reserved until the trace is released. The H3 audio decoder
  sets `self.decoder.hold_capture_frees = True` always (decoder_minimax_h3_audio.py:149); LTX leaves it off.
- Several live audio traces at once is an existing state (`_warm_audio_decode` + `_capture_audio`).
- Tail masks (`_tpad_mask_cache`) are per shape and read by traces at baked addresses: a per-length
  release must not clear the cache.

## Design (step 2)

In `Vocoder.forward_device_BTC`, H3 prepare path only (`prepare_audio_ccl`), and only when
`hold_capture_frees` is set (without it: today's behaviour, so LTX and every existing test stay as is):

- an unprepared length releases only its own trace (if any), warms eagerly and captures; other lengths'
  traces stay live;
- recency is the order of `_tracers_keyed[self]` (a used key moves to the end);
- `_AUDIO_TRACES_KEPT = 12`: the pipeline's own full warm (`_audio_warm_inputs`, one length per
  distinct frame count of `MINIMAX_H3_DURATIONS_S` = 4..15 s) captures 12 audio traces together, so a
  lower cap would make that warm release and recapture. Serving's five lengths are never dropped. Before
  a capture that would make a 13th, the least recently used live trace is released (its prepared record
  and the tail masks stay: the buffers belong to the CCL manager and the mask cache);
- the untraced branch raises under a live trace only without the hold;
- `release_trace()` (all traces + masks + records) unchanged.

## Tests (step 3)

`models/tt_dit/tests/unit/test_h3_audio_ccl_preparation.py`: with `v.hold_capture_frees = True`:
a length change keeps the earlier trace; the cap releases the least recently used; no handle to a
released trace survives; a stale record releases only its own trace. Run on head and on base.

    PYTHONPATH=$PWD /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest --rootdir=. --noconftest \
      models/tt_dit/tests/unit/test_h3_audio_ccl_preparation.py -q -p no:cacheprovider

## Device jobs (step 4), not started

Stack to copy from `../t1772/tt-project/t1772/` (drive1772.py, job1772.sh, send1772.sh, read1772.py).
Facts about it:
- token regex `TOKEN` at drive1772.py:150; LightX2V clip `lex4s-n<frames>-f4-a-s44`; frames 4 s 107,
  5 s 124, 6 s 158, 8 s 192, 10 s 243 (all in the regex); mixed lengths in one process work;
- no ErosMax letter and no voice (audio reference) clip: both must be added. ErosMax is picked only by
  `H3_TRANSFORMER_FILE` (+ `H3_TRANSFORMER_LAYOUT`); job1772.sh runs under `env -i` and its env file
  refuses that key. `../t1755/tt-project/t1755/jobda1755.sh:47` + `drive_da1755.py` pass it and run
  ref2va with voice wavs (ErosMax file there `$T/models/v1/v1t.safetensors`): adapt from there;
- one tree per job (`T1593_TREE`); two arms = two sends, or a job loop with one process per tree
  (t1755's `run_proc`);
- records: `_render` builds `rec`, `_append("results.jsonl", rec)` at line 949; audio decode seconds =
  marks `audio:end - audio:start`; `host` has load1; shas `frames_sha256`, `audio_sha256`,
  `latent_sha256`; no memory fields yet: add between 948 and 949 (`ttnn.get_memory_view(mesh, DRAM)`,
  each audio tracer's `capture_hold_bytes`, host RSS);
- send: `send1772.sh stage|send <box> <tag> <budget>`; overlay tree `cp -al` of a tree on the box +
  rsync of the changed files; results back under `/home/smarton/fasth3/data/t1772/out/<label>/`.

Plan: about 6 jobs, about 45 box-minutes, on yyz2-c21u08 or yyz2-d30u08 (whichever has an empty lock
queue; coordinator update 10:52 PST): LightX2V before, LightX2V after (order A), LightX2V after (order B
+ voice), ErosMax before, ErosMax after, voice before. First pass 10,5,4,6,8, then mixed
10,5,10,4,6,8,5,10, then steady 10,10.

## State

- 10:56 PST: plan + RATE note filed.
- 11:00 PST: code edit applied in `models/tt_dit/models/audio_vae/vocoder_ltx.py` (uncommitted until the
  tests are in; it goes in one code commit with the tests).
- Next: extend the unit test file (helper `constant`, `_AUDIO_TRACES_KEPT` in the `vocoder()` namespace,
  `live_trace` adds instead of replacing, new tests with `v.hold_capture_frees = True`), run on head and
  the new tests on base 4faae95565f6, commit, `ttp checks --target origin/ltx-rt`, then the device stack.
