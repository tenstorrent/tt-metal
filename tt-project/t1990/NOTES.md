# Task 1990: refine pass audio (ErosMax fast two passes)

## FIRST: refine pass audio (read-only step, no device)
- Our `_denoise_refine` (pipeline_minimax_h3.py) re-noises a CLONE of the audio rows at the audio refine schedule (shift 3/12, as the card's MiniMaxH3SigmaShift 12/3), steps it in the pass's full-size forwards, then returns the FIRST pass's rows as the sound. History: commit 8f79ff9811f4 (opt-in refine pass, 2026-11-30): "The sound stays the first pass's" (no measured reason on record). Commit 31bad7d5adc0 (12-13) already returns the pass's own sound, but only for a request with reference-audio rows (own_sound and num_condition_audio_rows), key MINIMAX_H3_REFINE_SOUND (on/off, default on).
- Authors/card: the audio latent goes through pass 2 (re-noised, denoise 0.3) and the final audio decode takes pass 2's output; task 1940's CPU run did the same (p2 audio noise, final sound after pass 2).
- Plan: (1) lines written below, before any clip. (2) one blx04 job, one load, recipe of job 124: arm a first-pass sound, arm b second-pass sound, Momo s42 + hedgehog s44. (3) if same/close and no quality row worse: drop the reference-rows condition so the default two-pass cells return the pass's sound; off key = existing MINIMAX_H3_REFINE_SOUND=off; CPU test; picture byte-identical run; review; ttp push.

## Lines (written before any clip, never rewritten)
Side against mid of the device's second-pass sound against the authors' final sound (-16.95 whole / -14.92 at 1-2 kHz / -13.78 at 2-4 kHz): 'same' = within 1.5 dB on all three; 'departs' = over 3 dB on any; else 'close'.
Quality rows (read alike on pass-1 and pass-2 sound): LUFS, peak and clipped samples, noise floor, words understood, start of speech against the picture (within one frame of the first-pass clip), length. A row worse for the second-pass sound = no landing, proposal only.
Speed: arm b slower than arm a by over 0.05 s a clip = say so and stop before landing.
Picture: byte-identical between the head before and the landing head.

## State (11:05 PST)
Kit committed (19d8e931818a). Job R submitted via chain1990.sh (detached t1990-chain; state /home/smarton/fasth3/data/t1990/R.state, log chain.log, done marker chain.done). Plan order momo.a, momo.b, hedge.a, hedge.b, momo.a2 (repeat for steady a seconds + determinism).
Next: read rows in data/t1990/out/v1t (rows.jsonl, done-*.json, audio-*.npy); run t1981 reader (stage-read1981.sh, tab1981.py) vs authors' final/pass-1; apply the pre-registered lines; pairs in private/audio-pass2/; ROWS note; if same/close and no worse row: land (drop `and layout.num_condition_audio_rows`), tests, checks, default-path run, ponytail, push, sulphur note.
