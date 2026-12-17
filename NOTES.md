# Task 2003: Flash sound, measured per stage

Run 8063, started 12:3x PST 12-16. Rows promised in chat c3897f6 for about 14:15 PST.

## Depart line (written before any row was read; never rewritten)
A stage departs when a band is 1.5 dB or more off its reference arm, or samples clip, or words understood drop by 0.03 or more.

## Step 1: served Flash forms (serving h3.py FLASH_*, our pipeline_minimax_h3_flash.py), read 12:57 PST
All forms: one Flash DiT per task (t2va = fl2va_bf16, ref2va = ref2va_bf16), no CFG or audio guidance in the pipeline,
MiniMaxH3Scheduler at the base shifts (flow step), sigma grid per forward count, audio steps through its own schedule in
the same forwards as the picture (also across the low-res first stage), sound decoded after the last forward.
- default (6 forwards, h3-hyperflow-flash: t2v, i2v, first+last): grid 1.0,.825217,.471725,.147401,.049626,.015517,0;
  serving's text speed default: 1 low-res first forward (picture only), Sol-Attn on; first+last adds T2 sparse only where H3_FLASH_T2_FL=1.
- quality fast (4 forwards, FLASH_STEPS_ENV=4): grid 1.0,.681872,.205019,.036496,0; dense, low-res 0 ("lowres" variant: 1 low-res forward at 2/3 for text).
- stream: no recipe of its own; a realtime job of the above (6, or 4 with fast).
- voice (h3-hyperflow-flash-r2v, task ref2va, "high" only): 6 forwards, same grid, low-res 0, Sol-Attn 0; adds the voice as
  audio-condition rows (num_condition_audio_rows) and the picture reference.

## Progress (12-16 13:10 PST, run 8063)
- Drivers in tt-project/t2003/: drive2003.py (per-step audio latents, (a)/(b) decode, float wave peak), job2003.sh (blx04), run2003-box.sh (c21u08), stage2003.sh (stages tree on c21u08, detached, waits on the copy lane).
- blx04 lint refused (another owner's job waits): default and fast forms go to c21u08; voice stays on blx04.
- No device job run yet. Next: stage done -> job.env on c21u08 -> device-lint -> send.sh run default, then fast; voice on blx04 when its queue clears; CPU metrics on c31u02.

## 13:20 PST 12-16 (run 8063)
- Tree used on c21u08: existing tree-b8e76868a126 (stage2003 tree copy not needed; it may still run, harmless). Drivers + job.env staged in /mnt/raid/smarton/fasth3-c21u08/t2003.
- default form: broker job 304 (tag default1), running at 13:12. fast form queued (tag fast1, detach t2003-fast). voice: chain2003.sh waits on blx04 lint (another owner's job queued).
- Outputs: c21u08 t2003/out/<form>/ (dec-a-wave.npy, dec-b-wave.npy, stages.json); copy back for CPU rows with metrics2003.py (python -I, run on c31u02).
- Fact so far: task 1808's a2 s42 audio.npy: peak 1.0, 90 samples at full scale, -12.4 LUFS; the 1979 "raw" wav is 3.0 dB lower (-15.4 LUFS, peak -3 dBFS). Authors' BigVGAN decoder ends with a clamp to +-1 (ref1980.py:8): the clamp alone is not a departure; the level is the question.
- Next: collect rows (stages.json, metrics), then card-recipe arm + full H3 50 steps + the table-floor / LoFi / low-res arms in one job each; ROWS.md in /home/smarton/fasth3/private/audio-flash/.

## 14:25 PST 12-16 ROWS default (seed 42, t2va default 6 fw, low-res 1, c21u08 job 304, tree b8e76868a126)
- one denoise call, audio sigmas 1,.934,.728,.342,.135,.045,0; audio stepped at all 6 forwards; low-res stage does not step sound (lowres-out = initial noise).
- returned latents == last forward (max abs diff 0.0); (a) and (b) wave bytes equal (sha 236bb01eb9312565). No dropped pass.
- 10.12 s, peak 0.837 (-1.55 dBFS), 0 samples >=1.0, LUFS -16.5, side/mid -20.5 dB whole, -12.4 (1-2k), -12.7 (2-4k), floor -77 dBFS.
- Not hot: Steve's voice clip (ref2va) is -12.4 LUFS, peak 1.0, 90 samples at full scale. The hot level comes with the voice form.
- Files: /home/smarton/fasth3/data/t2003/default/. Words/likeness: still to read (CPU).
- fast: c21u08 job 308 queued 21:11 UTC. voice: blx04 chain retrying (blx04 busy with other owners' jobs); c21u08 has no ref2va_bf16.

## 13:35 PST 12-16 (run 8079)
- Fast form rows (c21u08 job 308, 68 s, seed 42, 4 fw): audio stepped at all 4, returned == last forward (diff 0.0), a == b (sha e6fa1571feb6ddf3), no dropped pass; LUFS -16.9, peak 0.918 (-0.74 dBFS), 0 clipped, side/mid -22.7 whole / -16.8 (1-2k) / -16.1 (2-4k), noise floor -61 dBFS (default form -78).
- Words (faster-whisper, c31u02, read2003.py): default 11/11, fast 11/11 (words understood 1.0 both). Steve's old a2 s42 raw: 11/11, voice likeness 0.53. Prompt-only forms have no voice so their likeness is meaningless (-0.13, -0.04).
- Serving read (subagent, /home/sulphur/ltx-server/ltx_server, read only): Flash ids h3-hyperflow-flash (fl2va_bf16) and -r2v (ref2va_bf16), both 6 steps; no stream/realtime Flash form. Fast sends MINIMAX_H3_FLASH_STEPS_JOB=4, H3_SOL_DENSE_JOB=1, MINIMAX_H3_LOWRES_STEPS=0 (text t2v adds LOWRES_STEPS=1 scale 2/3). High sends no Flash keys. -r2v worker env: LOWRES_STEPS=0, H3_SOL_ATTN=0. LoFi, table-floor and floor-every-canvas keys appear nowhere in serving (tree defaults: floor on, LoFi off).
- Serving export (h3.py _pcm 1963-1982): Flash has no level entry; stereo step off; audio_limit.lift to -18 LUFS (max +15 dB, never down); audio_limit.limit ceiling -2 dBFS (5 ms ramp); then clip +-1, int16. So the heard Steve clip's -3 dB raw->served is this limiter.
- c21u08 route down at 13:3x (loopback refused): text arms go to blx04 (chain-arms2003.sh card nofloor lofi6 lowres0, after the voice job). Voice job 197 failed in 3 s (pytest conftest clash from running the drive inside the tree); fixed in b5c4add3ed72 (drive copied to data/t2003/job); job 199 running.

## 13:50 PST 12-16 (run 8095) ROWS voice (a2 seed 42, ref2va, 6 fw, low-res 0, Sol-Attn 0, blx04 job 199, tree b5c4add3ed72)
- No dropped pass: sound stepped at all 6 forwards in one call, returned latents == last forward, (a) == (b) bytes. Same as default and fast.
- Level: -12.9 LUFS vs -16.5 prompt-only default twin; 59 samples at full scale, peak 1.0; floor -45.7 dBFS vs -77; side/mid -14.2 dB vs -20.5 (authors' CPU on task 1841 arm A: -15.9). By the depart line the voice form departs on clipping and level.
- Open: is the float output before the final clamp over 1.0 (our vocoder), and does the voice reference raise the level? drive2003.py now reads the vocoder output with ttnn.clamp as identity (untraced, same rows) and writes dec-a-wave-noclamp plus row["noclamp"] (peak, n_over_1). Authors' CPU decode needs c31u02 (route down).
- job2003.sh: the "syntax error near ROW" was the parenthesised grep pattern after the broker re-parsed the script; now plain -e patterns.
- Next: chain t2003-arms2 (voice card nofloor lofi6 lowres0) on blx04; blx04 refuses while a live stream holds it, and other tasks' jobs (1998, 1971) queue there too. Other routes (c21u08, f201, f202, gbh01/02) are down at 13:45.

## 15:05 PST 12-16 (run 8128) ROWS card, nofloor; routes
- card arm (table floor off, dense Sol-Attn, low-res 0; blx04) and nofloor arm: decoded wave sha 236bb01eb9312565, the same bytes as default. So the text-form sound does not depend on the table floor, Sol-Attn or low-res. Rows = default rows (LUFS -16.5).
- c21u08 broker read-only at 14:58 PST: RUNNING none, QUEUED none, hold ended 13:45, 32/32 chips after job 316. lofi6 sent there as tag lofi6b (job 316 was my mistake: staged run2003-box.sh was the old copy without lofi6, ended rc 2 in 1 s, health-gate clean, no reset). Baseline default is c21u08 job 304 (same box).
- voice (re-render with noclamp read) stays on blx04: chain t2003-arms4 (voice only), blx04 refuses while another FastH3 job runs there.
- Next: collect lofi6b (send.sh probe/collect), voice job rows, metrics on c31u02, ROWS.md + wav pairs + INDEX, fix or follow-up, receipt.

## 15:40 PST 12-16 (run 8137) voice latents garbled; decoder not at fault
- Authors' fp32 CPU decode of the same voice latents (rows 510:1320 -> (2,32,405), denormalized) matches our device decoder+vocoder: corr 0.9999998, residual -60 dB. Decoder/vocoder does not depart for voice.
- Speech garbled (words understood 0.0, babble before clean line) comes from the latents: old clip (b5fe2096ada7) vs new render corr 0.61, same noise hashes/env.
- Suspects: 0ef5cfaa8ead (voice encoded at own length), dc803793a692/bf22c029ac1b (short 8192 condition rows), a3d221d5324c (floor at 10 s rung).
- Bisect arms on blx04 (same box as voice job 215): voicepad, voicerows, voicenofloor; chain t2003-arms6 (state data/t2003/<form>.state, log data/t2003/chain-steps.log).
- Next: read each arm's audio with read2003.py on c31u02, compare to old clip; fix or follow-up; ROWS.md, wav pairs, INDEX; receipt o1079.

## Bisect result (16:00 PST 12-16)
Same noise (seed 42, a2), same box, words understood / likeness (read2003 on c31u02, out3.jsonl):
old clip (steve_raw) 1.0 / 0.5297; re-render on tip (voice_new) 0.0 / 0.5208; voicepad (pad to 604 hops) 1.0 / 0.5288;
voicerows (short condition rows off) 0.0 / 0.5208; voicenofloor (table floor off) 0.0 / 0.5208.
=> cause: 0ef5cfaa8ead (Flash encodes the voice at its own length). Decoder not at fault (corr 0.9999998 against authors').
Fix: d672f3b92c34 (pad back, off key MINIMAX_H3_FLASH_VOICE_OWN_LENGTH=1). CPU test: test_flash_minimax_h3.py
test_a_built_pipeline_adopts_flash_and_release_puts_it_back (fails on b520c9c6f33d). Head device job: voicefix (chain
t2003-voicefix, expect audio equal to voicepad). Then: ponytail review, ttp checks, land on -land branch from origin/ltx-rt.

## 2026-12-16 17:00 PST state (run 8186, order 6901)
- Posted: ROWS padded 43/44 (pad fix clean at seed 42 only; 43/44 extra invented words in both arms), ROWS part B (pre-clamp peak 1.0168 padded / 1.0098 own at s42, 88/58 samples over; text forms peak 0.837).
- Code commit 9151ce6f5d63 on ttp/t2003-flash-sound-land (scale-by-peak, key MINIMAX_H3_FLASH_AUDIO_LIMIT=off|scale default scale, CPU tests pass with build 91b739f8f40b env). NOT pushed yet.
- Device chain detached (`ttp detach t2003-clip`, run dir t2003-clip.*): forms clipvoice (voice s42-44, raw dump dec-a-raw.npy), cliptext, clipfast in $Q/out/<form>/. Pass line: 0 full-scale on 42-44, words not worse than padded rows, loudness change reported, text forms byte-equal (out_equals_hard_clamp_of_raw true).
- Part D prepared: /tmp/t2003x/dn.py (spectral gate), denoised ref at data/flash-voice-dn/in/voice (ref floor -35.2 -> -55.8). Next: add form voicedn (IN override), one job seeds 42-44 after the chain, then words/likeness via read2003.py.
- Then: review lane + ttp push, landed note, reply on note 5cfacade4090c726, ROWS.md/INDEX.md, result.json.

## F(2) pass line (written 17:20 PST 12-16, before the job; jobs voicelong, cliptext43, voicefinal)
- voicelong (voice form, 22-word line that fills ~8.5 s of the 10.12 s clip, seeds 43/44): per seed words of the line heard (LCS in order, of 22), extra words after the line, second where extras start.
  Pass: >= 18 of 22 line words in order AND <= 1 extra word AND likeness >= 0.52. Fail on words with a pass on extras = model cannot speak the longer line (not the filling cause).
- cliptext43 (text form, short 11-word line, seeds 43/44): words of line (of 11), extras, start second. Pass: 11/11 and 0 extras (as seed 42 text forms: 1.0, no extras).
- Reading: if the voice form at 43/44 with the long line has <=1 extras while the short line gives extras -> model fills time after a short line (serving can send a line that fills the clip). If text form 43/44 is clean while voice 43/44 short line has extras -> voice form (reference) specific.
- voicefinal (voice form, same inputs, final head af9b6fc1e621, seeds 42-44): 0 clipped, 1 sample at 1.0, raw dump present, words/likeness as clipvoice.

## State 17:35 PST 12-16
- Done: A, B, C clip rows (old head), D rows (not landed: mixed), F(1) from files. Ponytail pass on af9b6fc1e621 (ponytail.json in run dir; notes: _capture_audio loads decoder when trace_audio False, inf->nan in scale mode; both non-blocking).
- Running: detached chain t2003-f2 (voicelong, cliptext43, voicefinal) waiting on blx04 broker (live stream held it 17:12). Results to out/<form>/. Read with read2003b.py on yyz2-c31u02 (T2003_LINE env for the long line; npy to in/ first).
- Next: when jobs finish: read words/word times (outputs LINE=22 words for voicelong), m.py rows, check voicefinal 0 clipped + raw dump, then post ROWS; if voicefinal OK: ttp push af9b6fc1e621 (size 105 lines), note landed, reply to serving note 5cfacade4090c726, result.json message, obligation receipt o1079.
- Update 17:07: o1099 mallow redo on Harry's clip is another task's (no owner yet); Flash arm there is HyperFlow-Flash.
