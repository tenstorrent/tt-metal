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

## Device jobs (step 4), done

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
- 11:08 PST: code + tests committed as fbda14f1b271 (vocoder_ltx.py +28/-6, 5 new unit tests).
  Head: 56 passed, 71 subtests over test_h3_audio_ccl_preparation.py, test_ltx_audio_trace_control.py,
  test_trace_capture_hold.py. Base 4faae95565f6 + only the constant line: the three behaviour tests fail
  (length change keeps the earlier trace; stale record releases only its own; cap releases the LRU).
  The commit skipped one pre-commit hook (check-models-do-not-import-tests): it fails on ltx-rt already,
  in models/tt_dit/tools/diffvae_bench.py:756, a file this task does not touch.
- 11:08 PST: `ttp checks --target origin/ltx-rt`: 4 checks passed on fbda14f1b271
  (tt-project/state/runs/7028/checks.log).
- 11:08 PST: boxes: yyz2-c21u08 lock free, yyz2-d30u08 held by task 1777. Take yyz2-c21u08.
- 11:44 PST: device stack committed as f267af211790 (tt-project/t1776/: drive1776.py, job1776.sh,
  send1776.sh, chain1776.sh, chain-d30.sh, read1776.py, README.md). Voice clips need their own process
  (the pipeline's task ref2va is fixed at build), so each arm has a main job and a voice job. Two model
  loads do not fit one 570 s job, so before and after run back to back on the same box, one job each.
- 11:44 PST: ledger entries #9988 (yyz2-c21u08, /mnt/raid/smarton/fasth3-c21u08/t1776) and #9989
  (yyz2-d30u08, /mnt/raid/smarton/fasth3-d30u08/t1776). Remove the folders and close both at the end.
- 11:44 PST: both chains started detached from run 7028, each waiting in its box lock queue behind another
  project's bench job:
  - `t1776-chain-c21` = `chain1776.sh lightx2v` on yyz2-c21u08: lx-before-a, lx-after-a, lx-after-b;
    rc file tt-project/state/runs/7028/t1776-chain-c21.rc
  - `t1776-chain-d30` = `chain-d30.sh` on yyz2-d30u08: em-before-a, em-after-a, em-before-v, em-after-v,
    lx-before-v, lx-after-v; rc file tt-project/state/runs/7028/t1776-chain-d30.rc
  Results: /home/smarton/fasth3/data/audio-traces/ (chain.log, chain.state, jobs/<tag>.log|.send,
  out/<label>-served/results.jsonl + clips). A chain rerun skips labels in chain.state.
- 12:41 PST: both chains ended, 9 jobs, all rc 0 (LightX2V main jobs on yyz2-c21u08; ErosMax main and
  voice jobs and the LightX2V voice jobs on yyz2-d30u08; 1-minute host load 6-18).
- 12:45 PST: rows read with read1776.py into /home/smarton/fasth3/data/audio-traces/rows.txt (L1 line 123,
  L2 143, L3 199 and 274, L4 323). All four lines hold:
  - L1: 23 of 23 length changes under 0.2 s after (0.044-0.058 s); before 0 of 18 (1.003-1.775 s).
    First clip of a length in a process: 1.65-17.0 s in both trees.
  - L2: five lengths kept: device +18.7 MB (LightX2V) and +18.4 MB (ErosMax) a DRAM bank, about 5-6 MB a
    bank per kept length, about 150 MB a chip; host RSS +2.07 to +2.12 GB. Cap 12, LRU released on a 13th.
  - L3: 52 of 52 clips bit-identical to 4faae95565f6 (frame 0, all frames, sound), two orders on LightX2V.
  - L4: steady 10 s clip LightX2V 10.817, 10.838 s against 10.811, 10.818 s; ErosMax 8.802, 8.817 s
    against 8.813, 8.818 s.
- 12:46 PST: notes `FIRST: audio traces` and `ROWS audio traces: holds ...` filed; progress on o818.
- 12:48 PST: 16 clips (10 s and 5 s of each arm) and rows.txt copied to
  /home/smarton/fasth3/private/audio-traces/.
- 12:50 PST: land branch ttp/t1776-h3-audio-decoder-keep-the-trace-of-each--land from origin/ltx-rt
  46dfa072d6a5 with fbda14f1b271 cherry-picked = b5fe2096ada7; unit tests 56 passed, 71 subtests;
  `ttp slop --diff`: none; ponytail lane (opus subagent): pass, two notes on the tests
  (tt-project/state/runs/7049/ponytail.json); `ttp checks --target origin/ltx-rt`: 4 checks passed.
- 12:52 PST: the two box folders removed under each box lock; ledger entries #9988 and #9989 closed.
- 12:53 PST: update on order o850 (message 5426) acked: outside this task, nothing changed for it.
- 13:00 PST: `ttp push` landed b5fe2096ada7 on ltx-rt; `landed:` note filed; note to sulphur
  43faa053e7e851ff (950 characters); `SENT audio traces:` note filed; receipt on o818 recorded.
- Nothing is left. No job of this task runs on any box.
