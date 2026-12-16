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

## 09:46 PST: final read (read3, with side/mid) done; rows and pairs in place

- Coordinator update 09:41 PST (acked): task 1980 found our export, audio decoder and vocoder match the authors' code from
  the same latents (-65 dB residual), so the sound is in the transformer's audio latents. My rows are the awaited answer
  (by 11:00 PST). After posting: one records-only read (tasks 1940 and 1841, authors' transformer on CPU, saved sound or
  audio latents) against the device clip of the same noise, at most 20 min, no render, no device job; note
  'ROWS audio authors' transformer against ours'; hand-off says whether the many-hours CPU render is still needed.
- Final rows: `/home/smarton/fasth3/private/audio-artifacts/model/rows.jsonl` (8 rows; print with `tab1981.py`).
  Pairs (12 wavs, 16-bit 32 kHz stereo, same loudness) in `/home/smarton/fasth3/private/audio-artifacts/model/`,
  raw wavs in `model/raw/`.

| clip | LUFS | peak dBFS | clipped | >=0.9 | >4k | >8k | >12k dB | flat 0.3-8k | roll-off Hz | L/R corr | side/mid dB | WER | word prob |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| erosmax-fast-s44 | -17.13 | -0.11 | 0 | 22 | -15.06 | -20.80 | -32.28 | 0.0014 | 2734 | 0.890 | -12.35 | 0 | 0.986 |
| erosmax-4step-s44 | -16.12 | -0.11 | 0 | 9 | -14.71 | -19.79 | -32.10 | 0.0018 | 2546 | 0.929 | -14.39 | 0 | 0.986 |
| old-10eros-s44 | -17.38 | -1.40 | 0 | 0 | -15.46 | -22.05 | -33.15 | 0.0024 | 2500 | 0.954 | -16.31 | 0 | 0.985 |
| full-h3-s44 | -18.44 | -2.73 | 0 | 0 | -15.52 | -21.88 | -32.20 | 0.0046 | 3156 | 0.986 | -21.64 | 0 | 0.989 |
| full-h3-s42 | -20.64 | -3.54 | 0 | 0 | -16.10 | -21.53 | -32.89 | 0.0029 | 3093 | 0.985 | -21.35 | 0 | 0.988 |
| erosmax-fast-rec-s42 (task 1422) | -17.96 | -0.31 | 0 | 12 | -15.39 | -21.35 | -34.41 | 0.0017 | 2625 | 0.888 | -12.26 | 0.043 | 0.977 |
| real-speech-m (LibriSpeech, mono 16 kHz) | -26.55 | -3.63 | 0 | 0 | -20.19 | n/a | n/a | 0.0064 | 1593 | n/a | n/a | n/a | 0.940 |
| real-speech-f | -24.84 | -6.29 | 0 | 0 | -14.00 | n/a | n/a | 0.0112 | 2593 | n/a | n/a | n/a | 0.926 |

- Side/mid by band, 1-2 kHz / 2-4 kHz: ErosMax fast -8.3 / -5.9 dB, one pass 4 -11.1 / -6.7, old 10Eros -13.2 / -9.1,
  full H3 s44 -19.4 / -14.8, s42 -22.5 / -16.2. Left and right disagree 9 to 11 dB more on ErosMax fast in the voice band.
- Reading: no missing highs, no clipping, speech fully readable on all, full H3 included. Only on distilled: left/right
  disagreement (9 dB more side), a more tonal voice (flatness a third to a half of full H3), peaks at full scale.
- Next: post 'ROWS audio model' note, receipt for o1043, then the records read, then result.json.

## 09:53 PST: both notes posted; records read of the authors' transformer done

- 'ROWS audio model' note posted about 09:46 PST (text: /home/smarton/fasth3/data/t1981/rows-note.txt). Mono listening aids for pairs 1 and 2
  (`mono1981.py`): `model/<pair>-mono-a-then-b.wav`.
- Coordinator's extra read (records only, no render): note 'ROWS audio authors' transformer against ours' posted 09:52 PST
  (text: /home/smarton/fasth3/data/t1981/authors-note.txt).
  - Flash with a voice, seed 42, same start noise (task 1841's files: `private/flash-ref-weights/voice/final-authors-a2-s42.wav` against
    `data/flash-voice-arms/out/vpic/a2/s42/audio.npy`), authors' code on CPU | our device: LUFS -15.90 | -15.59, peak -0.0 | 0.0 dBFS,
    clipped 61 | 86, above 4 / 8 / 12 kHz -15.25 / -27.69 / -41.65 | -15.49 / -27.29 / -43.46 dB, flatness 0.0028 | 0.0027,
    roll-off 1062 | 1031 Hz, L/R corr 0.950 | 0.932, side/mid -15.88 | -14.50 dB, word probability 0.915 | 0.911.
    Both sides alike: the sound is the model's, not our device transformer's. Pair and rows: `/home/smarton/fasth3/private/audio-artifacts/authors/`.
  - ErosMax fast: task 1940 kept the authors' final audio latents (`data/t1940/rec/s42/p2-latent-audio.npy`, (1, 32, 2, 405), per-channel std
    0.31-0.61, mean 0.45: the scale of normalized latents; our device latents of task 1980, normalized, have 0.50), no wav. Not decoded here.
    Decode route: reorder to (2, 32, 405), `x * latents_std + latents_mean` (audio_vae/config.json), then `tt-project/t1980/ref1980.py` on
    yyz2-c31u02. Device side of the same noise: only the mp4 track of `data/t1940/c21/out/s42c/base-s42-*.mp4`.
  - The many-hours CPU render is not needed: task 1940 already holds its result.
- Left: nothing in this task. Follow-ups in result.json (decode of task 1940's latents; the cause of the left/right disagreement on distilled recipes).

## 10:03 PST: ErosMax fast, the authors' transformer's latents decoded (coordinator's order of 09:53 PST, CPU only)

- Done: `dec1981.sh` decoded task 1940's final audio latents (`/home/smarton/fasth3/data/t1940/rec/s42/p2-latent-audio.npy`, ComfyUI on CPU,
  fp32, Momo scene, seed 42, the device's start noise) with the authors' audio decoder and vocoder (fp32, yyz2-c31u02, host cores), then read1981.py.
  Rows: `/home/smarton/fasth3/data/t1981/reads/authors-erosmax/read.jsonl`; the denorm row and the device row are appended to
  `/home/smarton/fasth3/private/audio-artifacts/authors/rows.jsonl`; pair `authors/erosmax-fast-authors-momo-vs-device-hedgehog-s42-a-then-b.wav`.
- The saved latents are normalized: decoded after `x * std + mean` the latent std is 1.11 (device's of task 1980: 1.19), Whisper reads all
  10 words, silences exist. Decoded as saved: one word misheard, no silence. Only the denorm reading is handed out.
- Authors' ErosMax fast (Momo s42): LUFS -15.33, peak -0.09 dBFS, 0 clipped, 18 samples >= 0.9, flatness 0.0020, side/mid -16.95 dB
  (1-2 kHz -14.92, 2-4 kHz -13.78), above 4/8/12 kHz -18.17/-27.35/-41.57 dB, L/R corr 0.9605, word prob 0.922, 10 of 10 words by hand
  (the script's word_err is against the hedgehog lines: ignore it on this scene).
- Device side of the same clip is MISSING: task 1940's device clips (`data/t1940/c21/out/s42c/*.mp4`) are video only and its latent dump stops
  before step 2. The b side is the device's ErosMax fast on the hedgehog scene, seed 42 (task 1422's record): another scene and noise.
  So the 4.7 dB more side/mid on the device (-12.26 against -16.95) is not split between scene and device. Flash, same noise: 1.4 dB.
- Note 'ROWS audio authors' transformer against ours, ErosMax fast' posted 10:00 PST (text: `/home/smarton/fasth3/data/t1981/authors-erosmax-note.txt`).
  Slip in it: the hedgehog lines are 23 words, not 22 (device row: 23 of 23 and one inserted).
- Left for a follow-up (needs a device job, about a minute): render task 1940's Momo clip (ErosMax fast, seed 42, same start noise) with its
  raw sound saved, read it beside `yyz2-c31u02:/mnt/raid/smarton/fasth3-t1735/t1981/authors-erosmax-dec/erosmax-fast-authors-momo-s42-denorm.npy`.
