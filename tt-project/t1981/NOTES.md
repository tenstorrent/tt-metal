# t1981: audio artifacts, distilled recipes against full H3 (same prompt and seed)

Order: owner's agent, message id 6650 (08:41 PST 12-16), chat c3897f6. Obligation o1043, milestone
`model-distilled-vs-full`, due 11:00 PST. Run dir of the first run: tt-project/state/runs/7966.

## State (09:03 PST 12-16)
- Charter has no exception for message id 6650 yet (`grep -c 6650 tt-project/harness/CHARTER.md` = 0).
  Coordinator update 08:57 PST: its batch adds them (to B1, B3, B5). Until the grep passes: no device job,
  no read or measure of ErosMax or old 10Eros clip sound. Prepare only.
- No job submitted, nothing rendered, nothing read.

## Records (text only so far)
- Scene ex4 (hedgehog), prompt and pictures in /home/smarton/fasth3/data/t1422/cases.json (also t1143, t1315),
  seeds 42-44, 10 s (243 frames), 1344x768. Spoken lines: "Welcome to Greenfield! We have the best new garden
  tools!" and "Hold on... Does this dirt make carrots grow instantly? Asking for a friend."
- Full base H3: only #1143 h3-ex4s-10-f49-d-s44 (start picture only, 49 forwards, 121 s a clip), sound only as
  AAC in private/full-steps/clips/. No raw vocoder output: render needed.
- ErosMax v1t first+last, raw aud.npy (32 kHz): data/t1422/out/srv/srv-ex4fl-10-f3r1-2e-s{42,43,44} (fast 3+1),
  srv-ex4fl-10-f4-eu-s{42,43,44} (one pass 4), tree 74d30a3909cd; data/t1315/out/v1t/v1t-ex4fl-10-sv-s{42,43,44}.
- Old 10Eros q7a first+last 4 forwards, raw aud.npy: data/t1315/out/q7a/q7a-ex4fl-10-sv-s{42,43,44}
  (tree f08d45a1ebf1).
- Authors'-code CPU render of ErosMax fast seed 42 is #1940; it has no decoded sound (not usable).
- Serving (sulphur ltx_server/h3.py, read only): base H3 FULL_STEPS=50; old 10Eros EROS_STEPS=5 (4 forwards);
  ErosMax fast = 3 small + learned upscaler + 1 full, Euler; "quality high" exists only for ErosMax and Flash, so
  "full H3 quality high" = base H3 at 50 steps.

## Plan
- All arms on the served tree c43101b15110 (tree /home/smarton/fasth3/data/t1942/tree, build
  /home/smarton/fasth3/data/builds/91b739f8f40b), ex4 first+last, seed 44 (then 42, 43 for full H3 if time).
- Job A (blx04 broker, <=600 s): base H3, 50 steps. Job B: ErosMax fast (p31), then old 10Eros (one clip).
- Reads on yyz2-c31u02 (venv /mnt/raid/smarton/fasth3-t1735/venv): band energy >4/8/12 kHz against the speech
  band, flatness, clipped samples, LUFS, Whisper word error and confidence (tt-project/t1966/read1966.py pattern).
- Pairs (distilled | full H3, same loudness, 16-bit wav): /home/smarton/fasth3/private/audio-artifacts/model/.

## Next step
Write drive1981.py, run1981.sh, blx04-submit.sh, chain, read script; then, once the grep passes, submit.

## 09:08 PST state (after compaction 4)
- Charter has the msg-6650 exceptions since 09:04 PST (grep -c 6650 harness/CHARTER.md = 5): device jobs and
  ErosMax / old 10Eros sound reads for this check are open.
- Next step (exact): write the kit in tt-project/t1981/ (drive1981.py, run1981.sh, blx04-submit.sh, env1981.yaml,
  unset.inc, chain1981.sh) from the t1966 kit, stage /home/smarton/fasth3/data/t1981/{job,cwd,tmp,in,out}, commit,
  `ttp note "scale: ..."`, then `ttp detach t1981-chain --idle-ok "waits on the blx04 broker" -- bash chain1981.sh`
  with FASTH3_BLX04_DUE=10:15. Job B: v1t arm p31 seed 44 + q7a arm q4 seed 44 (one clip). Job A: base H3 arm full50
  seed 44 (then 42, 43 if the budget allows). Then reads on yyz2-c31u02, pairs, ROWS note, obligation o1043 receipt.

## 09:16 PST: kit written, cache staged, chain launch next
- Kit in tt-project/t1981/ (drive1981.py, run1981.sh, blx04-submit.sh, env1981.yaml, unset.inc, chain1981.sh), copies in /home/smarton/fasth3/data/t1981/job/.
- Inputs in /home/smarton/fasth3/data/t1981/in/ (ex4 prompt, first.png, last.png, 1344x768). Clips: 10 s (243 frames), seed 44, first+last pictures, served tree c43101b15110, build 91b739f8f40b.
- Cache: /home/smarton/fasth3/data/t1981/dit_cache; base H3 and q7a transformer leaves are own reflink copies of sulphur's cache folders (535 and 531 files; nothing of mine can write into serving's cache), other leaves are links to t1936's.
- Job B (v1t: p31 fast as served, p4 one pass 4; q7a: q4), then job A (base H3 full50: 50 steps, step cache off, no sparse attention; seed 44, then 42 if time), both blx04 broker, 600 s.
- Outputs: /home/smarton/fasth3/data/t1981/out/<base|v1t|q7a>/audio-<arm>-s<seed>.npy (raw vocoder output), rows.jsonl; chain done marker /home/smarton/fasth3/data/t1981/chain.done; chain log chain-steps.log.
- Next: `ttp detach t1981-chain --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1981/job/chain1981.sh`; then read script + pair maker (pairs to /home/smarton/fasth3/private/audio-artifacts/model/), Whisper reads on yyz2-c31u02 (t1966 reader), ROWS note, obligation o1043 receipt, result.json.

## 09:26 PST: chain running, read kit ready
- Chain launched 09:16 PST as `ttp detach t1981-chain` (log tt-project/state/runs/7966/t1981-chain.log, rc file beside it); job B = broker job 095 submitted 09:24 PST; job A follows.
- read1981.py + stage-read1981.sh (reads and pairs on yyz2-c31u02), final1981.sh (after the chain: reads the new clips, makes the pairs, copies them to /home/smarton/fasth3/private/audio-artifacts/model/).
- Record read done (/home/smarton/fasth3/data/t1981/reads/rec/read.jsonl): ErosMax fast s42-44, one pass 4 s44 (task 1422, tree 74d30a3909cd), old 10Eros s44 (task 1315): LUFS -16.1..-18.0, peak -1.4..0.0 dBFS (1 clipped sample on fast s43), above 4 kHz -14.7..-15.5 dB, above 8 kHz -19.5..-22.1 dB, above 12 kHz -32.1..-34.4 dB against the 300-3400 Hz band, flatness 0.3-8 kHz 0.0010..0.0024, Whisper word error 0..0.043, mean word probability 0.977..0.986.
- Cards (subagent read): base H3 README: 32 kHz stereo, shift 12 video / 3 audio, CFG-distilled, no step count or sampler given; ErosMax card (tt-project/t1422/CARD.md): Euler/simple 4-8 steps, two-pass LCM 8 + 3; old Eros: 8 steps Euler, shift 12/3 (t1315/NOTES.md:33); none says anything about sound quality.
- Next: when the chain ends, `bash tt-project/t1981/final1981.sh`, read rows, ROWS note, obligation receipt, result.json.

## 09:36 PST: both jobs done, final read running
- Job B = broker job 095 (177 s on the device): v1t p31 + p4 at seed 44, q7a q4 at seed 44. Job A = broker job 099 (364 s): base full50 at seeds 44 and 42 (49 forwards at 2.56 s). Both exit 0, booked in box-hours. Chain ended rc 0.
- Raw vocoder output of all in /home/smarton/fasth3/data/t1981/out/{v1t,q7a,base}/audio-*.npy (32 kHz, 2 x 324000). Peaks: ErosMax 0.987, full H3 s44 0.730. The vocoder ends in clamp(-1, 1) (decoder_minimax_h3_audio.py:11), no tanh.
- Today's ErosMax fast / one pass 4 / old 10Eros rows at seed 44 equal the record rows (tasks 1422 and 1315) to the printed digits.
- Reader now also gives over_0p9, over_0p7, crest_db, and reads real recordings (LibriSpeech, 16 kHz) at 32 kHz as calibration rows.
- Final read started 09:35 PST: `ttp detach t1981-read2` = final1981.sh (rc file tt-project/state/runs/7966/t1981-read2.rc); table: `python3 tt-project/t1981/tab1981.py /home/smarton/fasth3/private/audio-artifacts/model/rows.jsonl text`.
- Next: read the table, ROWS note, obligation receipt o1043, result.json (cells erosmax-fast, old-10eros, full-h3).
