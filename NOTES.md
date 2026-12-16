# t1942 NOTES (22:35 PST 12-15, run 7773: fix round after review round 1)

## What stands (tree c43101b15110 = ltx-rt tip, build 91b739f8f40b, blx04 broker)
- The form works: voice + split arm (vs) runs 3 small forwards at latent 32x56, the learned upscale, 2 full forwards, 0 program-cache
  misses (jobs 951 male3, 956 voice B). Lowest commit with it b660986d6069, warm key d57307c1cdd5 (MINIMAX_H3_WARMUP_SPLIT_VOICE, 38.8 s at load).
- Arms: plain p83 (8+3, f302's cell) and p32 (3+2); voice v1 (one pass, 9 steps) and vs (3+2, split keys as h3.py sends them).
- Jobs: 947 plain (20:52-20:55 PST), 951 voice male3, 956 voice B (female, LibriSpeech 121). Box-hours recorded.
- Seconds of those jobs rest on 2 timed clips an arm, seeds 43 and 44 (seed 42 is each arm's untimed first clip):
  p83 15.45/15.14, p32 8.76/8.83, v1 17.6, vs 8.76/8.85 (951) and 8.82/8.87 (956).
  CAVEAT (review round 1): every clip of a job sent the same pictures and the same voice, so the timed clips reused the prompt,
  keyframe and reference encodes. "+0.05 s over p32" holds only for a repeated voice. A new voice per clip pays the voice encode
  (0.86 s reference encode on the first v1 clip, pictures included): my estimate 0.7-1.2 s more, to be measured. The text encode
  does not add to the gap: its reuse key holds the pictures but not the voice, so new pictures cost both arms the same.
- Keep rule, stated once: an arm keeps the voice when the ECAPA span cosine against the sent voice is >= 0.68 (rows1886.PASS;
  rows1942.py reads it from there). The twin column is context only.
- Voice match: no arm keeps the voice with first + last pictures. male3 span 0.03-0.19 (v1 0.03/0.07/0.19, vs 0.11/0.08/0.06),
  voice B span -0.04-0.10; plain controls 0.03-0.11. vs is not worse than v1. That the voice is not followed is task 1946's bug
  (orders 6465, 6470): not fixed here.
- Picture rows now come from the shared measures (pic1942.py: rows1886.measure_pair + measure1923.flick; run through fasth3-cpu as
  `pic1942.py <data>/out <data>/rows/pic.jsonl p83:plain/plain~v1:voice/voice p32:plain/plain~vs:voice/voice` (rowsB: voiceB/voice); re-run 22:27 PST on the kept
  clips, old rows kept as rows*/pic.before-fix.jsonl). Luma and PSNR moved by at most 0.05 / 0.01. Flicker changed scale
  (the private copy read 0.25-0.31): shared measure p83 0.056, p32 0.069, v1 0.125 (voice B 0.126), vs 0.073 (voice B 0.074).
  Sheet README restated; the sulphur note carries the flicker line.
- Sheet: /home/smarton/fasth3/private/erosmax-fast-voice-split/ (README, clips, diff videos, tables, pic and bg rows).
- Notes to sulphur so far: 0a4054e702602994 (commit and warm key), 58dd7aeb972d728a (hand-over), 1884be0e7a1171e5 (voice B update).

## This run (7773)
- Fix 2: tt-project/t1942/c21/ deleted (never ran: no detached job of it, no process on yyz2-c21u08). Its leftover folder
  /mnt/raid/smarton/fasth3-c21u08/t1942 (3.6 G) removed 22:31 PST, ledger #10920 (self-closed); ledger #10902 closed; no open entry of task 1942.
- Fix 3: pic1942.py uses the shared measures; rows1942.py takes the keep rule from rows1886; unused names dropped.
- Fix 1: timing job. Kit: drive1942.py plan mode (T1942_PLAN), run1942.sh 5th argument plan=<letters>, time1942.py (table + reconcile).
  Chain `t1942-time` (detached, run 7773: log state/runs/7773/t1942-time.log, rc .../t1942-time.rc), one blx04 broker job, 600 s, preemptable:
  step `time:p32:vs:2:<voiceB-ref.wav>:plan=w,w,a,a,a,b,b,r,r`, seeds 42+i. Letters: w untimed (job's own picture and voice),
  a new pictures + new voice, b new pictures + the voice of the clip before, r the inputs of the clip before again.
  In the plain arm a and b both mean new pictures. It gave task 1946 a 90 s head start (order 6470: 1946's job goes first on blx04).
  Rows land in /home/smarton/fasth3/data/t1942/out/time-j<job id>/{plain,voice}/rows.jsonl; steps in data/t1942/chain-steps.log.
- Next, once the job has run:
  1. `python tt-project/t1942/time1942.py /home/smarton/fasth3/data/t1942/out/time-j<job> /home/smarton/fasth3/data/t1942/rows-time`
     (python: /home/smarton/fasth3/tt-metal/python_env/bin/python). Read: gap vs - p32 for a (new voice), b (repeated voice), r; reconcile lines.
  2. ROWS note (under 900 chars); corrected note to sulphur (replaces the +0.05 s of 58dd7aeb972d728a and 1884be0e7a1171e5; clip counts;
     ask whether its callers repeat a voice across a stream's clips; the flicker line); sheet README seconds line; o953 receipt, o951 receipt.
  3. If the new-voice gap is over ~0.5 s: cut list with seconds per clip (voice encode, longer sequence, traces), the largest named;
     gap to the 3.7 s target.
  4. box-hours check (chainlib records it), ponytail lane, `ttp checks --target origin/ltx-rt`, result.json (no_push; cells plain-split, voice-1pass, voice-split).

## State 22:45 PST 12-15 (run 7773, handed off waiting)
- Head 5ee9206823cb. Review lane (opus) passed on a61f6b135c14 (state/runs/7773/ponytail.json, no findings left); the commit after it
  only adds rowsnote1942.sh and the note text in time1942.py. `ttp checks --target origin/ltx-rt --detach` started on a61f6b135c14
  (state/runs/7773/checks.out, held behind the live stream): run it once more on the final head.
- Sulphur has the caveat on +0.05 s, the restated flicker line and the question whether a stream repeats its voice: note c8b6722647ca4aa3
  (`ttp note --status c8b6722647ca4aa3`; look for its answer in the inbox).
- Detached, both survive the run: `t1942-time` (the chain; waits on our users-first check for blx04, a live stream since 22:23 PST or earlier;
  task 1946's job goes first) and `t1942-rows` (rowsnote1942.sh: when the chain's rc file exists it runs time1942.py on the newest
  out/time-j* folder into /home/smarton/fasth3/data/t1942/rows-time/ (time.md, note.txt, ab-*.jsonl; log rows-time.log) and posts note.txt as the ROWS note).
- On wake: read rows-time/time.md (if missing: chain-steps.log, the job's run-*.log last 20 lines and first error line), then steps 2-4 of the
  list above. If the wake came from the clock (01:30 PST 12-16) with the stream still live: post the new time in a note, hand off waiting again.
