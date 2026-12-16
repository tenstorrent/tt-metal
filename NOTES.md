# t1942 NOTES (23:16 PST 12-15, run 7782: fix round after review round 1; newest state at the end)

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
     (python: /home/smarton/fasth3/tt-metal/python_env/bin/python). Read: gap vs - p32 for a (new voice a clip), b (the same voice from a new file: a stream as serving's reference client
     sends it), r (same inputs again); the 'voice has the bytes of an earlier clip' lines; reconcile lines.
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

## State 23:16 PST 12-15 (run 7782: the 23:06 PST addendum, handed off waiting)
- Head 5019a4faa124 (+ this notes commit). Addendum 23:06 PST (serving's facts, note 10446300142437aa): each stream clip is its own create
  with its own references; a voice sent inline is stored as a new file per clip; the reference client repeats the references; cs04 had 0 of
  9,338 stream clips with an audio reference in 14 days.
- Read, no device job: the voice encode cache is keyed by CONTENT, not by path. references.py:238-241 `reference_media_key` = (shape, dtype,
  sha256 of the prepared waveform); :333 key ("audio", audio_pad_to_max_duration, that key); kept per pipeline object
  (pipeline_minimax_h3.py:1147 `_reference_rows`, passed at :3266), last 32 pictures and soundtracks (references.py:235, 346-347).
  Serving's worker hands us the decoded waveform, never the path (/home/sulphur... ltx_server/worker.py:1037-1039, read only).
  CPU check (fasth3-cpu, build 91b739f8f40b): voiceB-ref.wav under two paths -> the same key ae20cdd22289de6c; decode 0.165 s first, 0.023 s second.
  So a repeated voice stored as a new file per clip hits from the stream's second clip on that worker; a new worker process, another box or
  more than 32 other references in between pay the encode again. No tree change needed (addendum point 4 does not arise).
- The job was not sent yet (a real user's stream holds blx04: read 23:12 PST), so its plan changed inside the one job (same plan string
  w,w,a,a,a,b,b,r,r, the detached chain was not relaunched): letter b is now new pictures + the job's voice read again from a copy of its
  file under a new path (`_stored_again`); rows carry `voice_sha` and, for b, `voice_decode_s`. time1942.py labels a/b/r by case and says per
  letter in how many vs clips the voice has the bytes of an earlier clip's. Both staged by rename to /home/smarton/fasth3/data/t1942/job/.
  Dry run of time1942.py on made-up rows: rc 0, note 614 characters.
- Notes: update + new time (23:14 PST), ROWS note on the cache key, answer to sulphur 13123f56b7337e1d (reply to 10446300142437aa).
  o953 and o951 progress recorded. Chat was told 23:20 PST likely, 02:00 PST latest: the new time (about 15 min after the stream ends) is in
  the 23:14 PST note and in this run's chat message.
- On wake, as above (steps 1-4). In the corrected ROWS note and the note to sulphur name each seconds figure by its case (a: new voice per
  clip as the API allows; b: repeated voice as the reference client sends it), with its caveats (voice encode kept or not, same job, host
  load, clip count), and the `conclusion:` line (which case the corrected seconds stand for; the cache is keyed by content).
  If the wake came from the clock (01:30 PST) with the stream still live: say the new time in a note before 02:00 PST, hand off waiting.
  task 1946 was sent to f201 (its 22:43 PST update), so its job may no longer stand ahead of ours on blx04: device-lint decides.

## State 00:05 PST 12-16 (run 7789): three-arm timing job runs on blx04 (broker job 962)
- Orders: o953 (second box), o956 (message id 6481: new voice per timed clip, split stage with and without the voice
  encoder's time split; rows in chat by 02:00 PST, due 02:30 PST), o951. Coordinator 23:55 PST: the 00:30 PST start on
  yyz2-c21u08 was dropped; whichever box starts first runs it, never both.
- The encoder's time split is LOAD-TIME: MINIMAX_H3_AUDIO_T_SHARD read once at pipeline build (pipeline_minimax_h3.py:1093,
  property audio_t_shard :2647-2654; preset default on for 4x8 since c17e9ede81bb, task 1926). Serving pins it off:
  /home/smarton/sulphur/ltx-server/ltx_server/config.py:2464 (`environ.get("MINIMAX_H3_AUDIO_T_SHARD", "0")`, a host setting
  wins). So sulphur's switch = host setting MINIMAX_H3_AUDIO_T_SHARD=1 at worker start. Served tree 54bc1bd94258 holds
  neither c17e9ede81bb nor b660986d6069 (git merge-base --is-ancestor: rc 1 both); tip c43101b15110 holds both.
- The job: one broker job, three processes in turn (the switch is per process): plain (p32, t2va twin), voice8 (arm vs8,
  key 1), voice (arm vs, key 0); plan w,w,a,a,a,b (w untimed; a = new pictures + new voice, the recording rolled by
  16000*n samples; b = new pictures + the job's voice from a new file, same bytes); seeds 42+i; voice B.
  The tree logs one figure `ref2va: reference encode X s` (pictures + voice): voice alone = a minus b.
  Driver cut rule: out of time with >= 2 timed clips of an arm -> a `cut` row, the arm counts as done (repetitions cut, not arms).
- Launch: `ttp detach t1942-race --step none --results 'out/time3-j*/*/rows.jsonl'` from /home/smarton/fasth3/data/t1942 ->
  race1942.sh tm3 "time3:p32:vs8,vs:2:<data>/in/voiceB-ref.wav:plan=w,w,a,a,a,b" <epoch>. It looked at `ttp occupancy blx04
  --step test` every 30 s; blx04 read free 23:58:39 PST -> chain1942.sh -> job 962 started 00:01:13 PST (tm3.box = blx04).
  First two submits were refused by device-lint (run1942.sh named a path under /mnt): the second box's paths moved to
  c21u08.inc (only on that box). Rows step: `ttp detach t1942-rows` -> rowsnote1942.sh <rc of t1942-race> tm3 (table by
  time1942.py into <data>/rows-time1, ROWS note posted by itself).
- yyz2-c21u08: kit staged at /mnt/raid/smarton/fasth3-c21u08/t1942 (ledger entry 10929, ends 07:59 PST; 0.4 G; kernel cache =
  hard links to task 1946's objects and linked kernels, copies of the small files, no *.xip.elf), collect check passed, lint
  passed; NOTHING was sent there (c21.ready never written). Remove the folder after the rows:
  `ssh yyz2-c21u08 'find /mnt/raid/smarton/fasth3-c21u08/t1942 -xdev -depth -delete'`, df before/after, `ttp machines change close 10929`.
- Next: read <data>/rows-time1/time.md (gap of vs and vs8 to p32 on the a clips, reference encode off/on, reconcile lines,
  load1, misses); sound check: `fasth3-cpu python job/snd1942t.py prep <data>/out/time3-j962 <data>/rows-snd <data>/in/voiceB-ref.wav`,
  `HF_HUB_OFFLINE=1 FASTH3_CPU_THREADS=4 fasth3-cpu /home/smarton/fasth3/data/ecapa/venv/bin/python -I
  tt-project/t1886/rows1886.py ecapa <data>/rows-snd /home/smarton/fasth3/data/ecapa/dl-ecapa`, `snd1942t.py table <data>/rows-snd`;
  then the note to sulphur (keys, MINIMAX_H3_AUDIO_T_SHARD=1 host setting, lowest commit c17e9ede81bb, served tree lacks it,
  warm, rows) if a new voice lands under 0.5 s with the split on and the sound check holds, a ROWS note that it went out,
  obligations receipts, result.json (`message` for the chat, no_push).

## State 00:11 PST 12-16 (run 7789): job 962 ended 0, rows read, ROWS note posted by the rows step

- Job 962 on blx04 (00:01:13-00:09:24 PST, exit 0, one try): folder `/home/smarton/fasth3/data/t1942/out/time3-j962/{plain,voice8,voice}`, table `/home/smarton/fasth3/data/t1942/rows-time1/time.md`, note `rows-time1/note.txt` (posted).
- a clips (new pictures, new voice a clip, 3 an arm): p32 9.43 s; vs (encoder split off) 10.06 s, gap +0.63 (over the 0.5 s line); vs8 (on) 9.57 s, gap +0.13 (under). b clip (same voice, new file, 1 an arm): vs 9.24, vs8 9.42.
- Reference encode, new voice: off 0.99 s (voice alone 0.67), on 0.43 s (voice alone 0.13). No hang with the split on (4 new-voice encodes after sound decodes).
- Stage split of the gap, vs8 minus p32: picture/voice encode +0.13, sound decode +0.34, small steps -0.10, full steps -0.29, other +0.04, export +0.02. The voice form (ref2va, pictures as references) runs its forwards faster than the plain twin (fl2va, anchors first + last): 721 / 1937 against 778 / 2137 ms a forward; the same was in jobs 947 / 956 (8.80 against 8.85 s). So the voice-only stages add +0.52 s and the forwards give 0.39 s back.
- First reference encode of the process with the split on: 58.6 s (291 compile lines in the log: kernels of the split encoder were not in this job's kernel cache), off 7.0 s; warm at load 88.6 s on against 34.2 s off. One load each: the warm figure with a filled kernel cache is not measured.
- Caveats: blx04, one job, load1 23-49 (p32 23-24, vs 23-29, vs8 41-49), AICLK 1212-1350, no QUIET row on blx04.
- Tree: the split's device hang (serving's pin, config.py:2460) was fixed by 5b8e5dee0004; 6e3ab229be9b turns the 4x8 preset's split on again and holds b660986d6069 (split-voice form); c17e9ede81bb is its test. Served tree 54bc1bd94258 holds none of them. Lowest commit for the hand-over: 6e3ab229be9b; tested at tip c43101b15110.
- Next: sound check (snd1942t.py prep, rows1886.py ecapa, snd1942t.py table; commands in the section above), note to sulphur, ROWS note that it went out, remove the kit on yyz2-c21u08 and close ledger entry 10929, receipts for o956 / o953 / o951, sheet README line, result.json (message for the chat, no_push).

## State 00:21 PST 12-16 (run 7789): sound check done, hand-over out, c21 kit removed, repeat job 970 runs

- Sound check (rows-snd on blx04, `tt-project/t1942/results/sound-job962.md`): clips of the encoder split on and off are byte-identical on 6 of 6 seeds (mp4 sha256, and the raw tracks: max difference 0), so level, clipping and noise are equal. Speaker similarity 0.06 on both arms (task 1946's bug). A different voice does change the clip (sheet clips male3-vs-s42 against voiceB-vs-s42 differ), so the identity is the encoder split being exact, not the voice being ignored.
- Hand-over: note ab2c8d2f5c876a59 to sulphur, sent 00:16 PST, read by its daemon; text in `tt-project/t1942/results/handover-sulphur-ab2c8d2f5c876a59.txt`. One loose label in it: "forwards -0.39" is the denoise stages' net (forwards -0.59, their set-up +0.20); the sum and the gap are right.
- ROWS notes: timing (by the rows step), hand-over, kit removal, and a correction of two times I wrote wrong (00:38 and 00:42 for 00:16 and 00:17).
- yyz2-c21u08: my folder /mnt/raid/smarton/fasth3-c21u08/t1942 removed 00:17 PST (free 167071M -> 167340M), ledger entry 10929 closed. Receipt filed for o953.
- Sheet: README section and time-job962.md, sound-job962-encoder-split.md in /home/smarton/fasth3/private/erosmax-fast-voice-split/.
- Box hours: blx04 513 s, job 962 (written by the chain).
- Repeat: blx04 broker job 970, submitted 00:18:55 PST, same command as 962 (chain tm4, label time4, one try), detached step `t1942-time4` (rc `tt-project/state/runs/7789/t1942-time4.rc`). It gives the load and warm seconds with the kernel cache filled and 3 more timed clips an arm. Folder `/home/smarton/fasth3/data/t1942/out/time4-j970`.
- Next: when 970 ends, `fasth3-cpu python job/time1942.py <data>/out/time4-j970 <data>/rows-time2`; read warm seconds of voice8 and the gaps; a ROWS note; a short second note to sulphur only if the warm figure or the gap changes what it was told; receipts o956, o951; result.json (message for the chat, no_push).
- Open cuts seen in job 962 (not started here): sound decode 0.40 s on the voice form against 0.06 s plain (0.34 s a clip); set-up +0.20 s on the voice form; the plain form's forwards 0.59 s a clip slower than the voice form's (778 / 2137 against 721 / 1937 ms).

## State 00:35 PST 12-16 (run 7789): repeat job 970 read, coordinator's 00:27 PST update acted on, hand-off next

- Job 970 (blx04 broker, 00:18:55-00:26:58 PST, exit 0, folder `/home/smarton/fasth3/data/t1942/out/time4-j970`, table
  `tt-project/t1942/results/time-job970.md`): a clips p32 9.38 s; vs (encoder split off) 10.12 s, +0.74; vs8 (on) 9.50 s, +0.12.
  b clip: vs 9.33, vs8 9.47. Reference encode new voice 0.99 s off (voice alone 0.68), 0.42 s on (0.12). Misses 0. load1 26-33.
  Load with the kernel cache filled: plain 36.8 s; vs8 34.5 s + warm 36.8 s; vs 33.6 s + warm 35.1 s (job 962's 88.6 s warm = one-time compile).
  Clips: vs8 = vs on 6 of 6 seeds, and = job 962's vs8 clips on 6 of 6 (sha256). Box hours row written by the chain (483 s).
- Coordinator update 00:27 PST (turn 7798.3): task 1946's run (a) follows voice B (0.45-0.52) on the same tree with 6 forwards and
  one pass; my split clips read 0.06, so the split loses the voice. Second note to sulphur b04f6dd38f83e148 (00:29 PST): do not serve
  voice jobs on the split before the fix lands; text in `tt-project/t1942/results/correction-sulphur-b04f6dd38f83e148.txt`.
  Reply 1f61d5fdc457fcae to tt-buddy's 00da0127ed5044f1: no job of mine ran on yyz2-c21u08, kit removed.
  The voice fix is a new code task of the coordinator: not mine, not filed again.
- What the earlier "small stage takes the voice" proof measured (jobs 947, 951, 956): the split form runs (rows passed, clips
  rendered, picture rows, seconds). Its sound rows already read low against the sent voice: split 0.03-0.10 (voice B), 0.06-0.11 (male3);
  my one-pass arm v1 (9 steps) -0.04 to 0.07 and 0.03-0.19. The 0.44-0.80 columns are against the twin clip, not the voice.
  No row of mine ever showed the split following the voice. No sound latents saved: decoded tracks `audio-<arm>-s<seed>.npy` and mp4 only.
- Reconcile of the sound decode (job 962): vs8 minus p32 = sound decode +0.34, voice encode +0.13, set-up +0.20, other +0.05 = +0.72,
  less forwards -0.59 (3 x 57 ms + 2 x 200 ms shorter on the voice form) = +0.13 s. Cause of the forwards difference: not read (open).
- Next step: write `$TTP_RUN_DIR/result.json` (status done, no_push: notes and drivers only). Nothing runs detached.

## State 00:45 PST 12-16 (task #1948, run 7803): the two cells already have valid rows; nothing rerun

- CORRECTED 01:14 PST 12-16 (section below): the gaps against p32 in this section and in the 00:11 / 00:21 / 00:35 PST sections (+0.13 / +0.12 "under", +0.63 / +0.74, the stage split and the +0.72 / -0.59 reconcile) are not like for like and are withdrawn; on against off stands.
- voice-new-encsplit-off = arm `vs`, voice-new-encsplit-on = arm `vs8` of #1942's jobs 962 (blx04 00:01-00:09 PST) and 970 (00:18-00:27 PST), clips a (3 seeds, new pictures, new voice). Tables: `tt-project/t1942/results/time-job962.md`, `time-job970.md`.
- Job 970: p32 9.38 s; off 10.12 s (+0.74); on 9.50 s (+0.12). Job 962: 9.43 / 10.06 (+0.63) / 9.57 (+0.13). Misses 0. Clips on = off on 12 of 12.
- Sound: split does not follow the voice (0.06); not this task's fix: the coordinator's new code task owns it. No device job started here.

## State 01:14 PST 12-16 (task #1948, run 7815: fix round after review round 1; notes and drivers only, no device job, nothing rerun)

- CORRECTION 01:14 PST 12-16: the gap of the voice arms to the plain twin (encoder split on +0.13 s in job 962 and +0.12 s in job 970, "under
  the 0.5 s line"; off +0.63 / +0.74 s) is NOT like for like and is withdrawn, with the stage split of that gap (00:11 PST section)
  and its reconcile (+0.72 voice-only stages, -0.59 forwards; 00:35 PST section). Cause: drive1942.py (784ed2cc2d97, lines 309-313) gave
  serving's 2048-row ladder and trace_audio=False only to the voice processes. Run logs of both jobs
  (`/home/smarton/fasth3/data/t1942/out/time3-j962` and `time4-j970`, `packed sequence ... -> bucket ...`): plain 77722 -> 82688
  (small 36282 -> 38912); voice arms 78241 / 78269 -> 79872 (small 36801 / 36829 -> 36864). So the plain twin's forwards ran on
  82688 rows against 79872 (small 38912 against 36864; 778 / 2137 ms against 721 / 1937 ms a forward), and the voice arms ran an
  untraced sound decode (0.40 s against 0.06 s). "The voice form runs its forwards faster" is not shown: the two forms were never
  timed on the same padding.
- STANDS: encoder split on against off (two voice processes, same ladder, same sound-trace state): 9.57 against 10.06 s (job 962) and
  9.50 against 10.12 s (job 970), 0.49 and 0.62 s a clip saved; reference encode of a new voice 0.43 / 0.42 s against 0.99 s; clips
  byte-identical on 12 of 12 pairs; 0 misses on timed clips.
- Also corrected: the new voice of an `a` clip is the recording rolled by 16000*n samples = n/2 s at 32 kHz (the hand-over said n s).
  Sound check: "holds" withdrawn; neither arm follows the voice (0.06 against the 0.68 keep line).
  Added 01:24 PST 12-16: Task #1947's read (about 01:11 PST 12-16, blx04 job 987, relayed by the coordinator at 01:16 PST): task 1942's clips read near 0 at one pass too, because of their scene (one picture as both first and last, a prompt that describes another voice); on the woman scene the split follows the voice as well as one pass does.
  So the 0.06 of these clips says nothing about the split, for or against: "the split loses the voice" (sections 00:21 and
  00:35 PST above, note b04f6dd38f83e148) is not shown by them. Task #1947 owns that answer and tells sulphur.
- Not mine: task #1949 measures the arms on equal padding, task #1947 owns the split's voice answer. Sulphur and the chat were told at
  00:56 PST (coordinator's note bc7c867431fca359); the hand-over ab2c8d2f5c876a59 is marked superseded in `tt-project/t1942/results/README.md`.
- Kit (tt-project/t1942), so a copy does not repeat it: drive1942.py puts every process on serving's ladder and leaves the preset's
  sound trace, and writes `ladder` and `trace_audio` in the load row; time1942.py gives a gap to p32 and a verdict only when the load
  rows agree on both (else "not like for like"), and its own stage split is gone (the fasth3_ab table and reconcile stay);
  snd1942t.py holds only when both arms' mean span cosine is at or over rows1886.PASS (0.68); rowsnote1942.sh takes the job folder
  (or a pattern) as its 2nd argument. Removed, never ran: send1942c.sh, c21u08.inc, the yyz2-c21u08 branches, plan letter r, the
  QUIET paths, arm vs2, T1942_HEAD_START, the `cut` row. Removed too: race1942.sh, which launched job 962 (the commit message of
  e1d9e4604f91 lists it under "never ran": wrong for this file); without the second box it only repeated the wait
  blx04-submit.sh and chain1942.sh make. The earlier sections name these files as they were run; they read at commit
  784ed2cc2d97 (`git show 784ed2cc2d97:tt-project/t1942/send1942c.sh`). Order 6511 (01:22 PST) sends tasks #1949 and #1951 to
  yyz2-c21u08: the route cut here never ran there, so it is a draft at most for them. No job or copy from this task.
- The staged copy `/home/smarton/fasth3/data/t1942/job/` is the old kit as jobs 962 and 970 ran it: not edited. Stage the new files
  before any new job.
  Not run on a device: the edited driver (a voice process with the preset's sound trace and no tree warm-up; task #1949's
  drive1949.py has the same form). A failure there is a `failed` row, not a wrong second.
- Proof on recorded rows, no device (outputs in `tt-project/state/runs/7815/proof/`): snd1942t.py table on job 962's rows: base
  "holds", head "does NOT hold". time1942.py on job 962's folder: base "encoder split on +0.13 s (under)", head "not like for like"
  (the load rows record no ladder); on copies of the rows with equal ladder and trace state in the load rows the head gives
  "+0.13 s (under)" again, with a different ladder or trace state on the plain row "not like for like".
- Checks on be882ff08ac9: py_compile and bash -n clean, `ttp checks --target origin/ltx-rt` 4 of 4 passed, ponytail lane (opus,
  fresh context) verdict pass with no block; its one remark (race1942.sh did run) is corrected above.
