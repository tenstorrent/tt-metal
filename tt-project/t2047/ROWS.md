# Task 2047: the Flash sound rows of task 2003 and task 2037 with two more reader columns

This head was written at 20:22 PST 12-16, before the reader ran over any clip (the commit that adds this file holds
only the head, the reader read2047.py and its run script). It is not changed after; rows and reading come below it.

## Rule (from the spec, word for word)

'a clip with 1 s or more of unread speech-level sound, or with words heard in such spans, is not clean'

How it is applied: a clip is NOT CLEAN when column `unread s` is 1.0 or more (the clip's total), or when column
`span words` is over 0. A row that fails only on scattered seconds (no single stretch of 1 s) shows it in the side
column `longest span s`.

## The two new columns (reader read2047.py = task 2003's read2003b.py + task 2037's gap2037.py)

- `unread s`: seconds of sound at speech level that no heard word covers. The mono sound in 0.1 s frames; a frame is
  at speech level when its RMS is over -35 dBFS. A word that the whole-clip read hears from t0 to t1 covers
  t0 - 0.25 s to min(t1, t0 + 1.0) + 0.25 s. The cap of 1 s is new here: a stretched word cannot hide sound. The cap
  keeps the first second from the word's start, because the reader stretches a word at its end (to the start of the
  next word).
- `span words`: each stretch of such frames of 1 s or more (one frame that is quiet or covered inside it is bridged,
  as in gap2037.py) is given to the reader alone; the words it hears there count only where it rates the segment as
  speech (no_speech < 0.5).
- Side columns, not part of the rule: `longest span s`; `unread s, no cap` (gap2037.py's number, for task 2037's rows).

## Old columns and old verdict (unchanged)

Words heard, line words found in order, extra words (heard minus line words in order), share of the line understood,
likeness to the reference voice (bar 0.52, voice forms only): as in task 2003's rows and task 2037's rows2037.py.
Old verdict, task 2003's line: INSIDE the line = at most 3 extra words and 0.7 or more of the line understood; else
OUTSIDE. The line is the 11-word line "The quick delivery arrives on Tuesday morning before the market opens."; for
vl43 and vl44 it is the 22-word line "The quick delivery arrives on Tuesday morning before the market opens, so please
check the front door and sign for the boxes." (rebuilt from task 2003's transcript; checked by its recorded word error
of 4 in 22 on vl43).

New verdict: a row that was INSIDE and is NOT CLEAN by the rule changes its verdict. A row that was OUTSIDE stays
OUTSIDE; its two new numbers only say how much more sound the word count left out. The old columns of the new read
are set against task 2003's saved rows; a row whose words differ from the saved read is named.

## Clips (40; a clip that cannot be read is listed as missing, never as a pass)

- Task 2003's saved inputs, yyz2-c31u02:/mnt/raid/smarton/fasth3-t1735/t2003/in (28): default, fast, lofi6, steve_raw,
  voice_new, voicepad, voicerows, voicenofloor, voicefix, own43, own44, pad43, pad44, cv42, cv43, cv44, ct42, cf42,
  dn42, dn43, dn44, vl43, vl44, ct43, ct44, vf42, vf43, vf44.
- Task 2037's clips, yyz2-c31u02:/mnt/raid/smarton/fasth3-t1735/t2037/in (12): text and voice form, seeds 42, 43, 44,
  plain and with the silence cue.

## Rows (read 20:24 to 20:28 PST 12-16 on yyz2-c31u02, CPU only; rows2047.py over rows/read-*.jsonl)

| clip | what it is | words heard | line words in order | extra words | understood | likeness | old verdict | at speech level s | unread s | longest span s | span words | unread s, no cap | by the rule | verdict changes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | text form, 6 forwards (default), seed 42 | 11 | 11 of 11 | 0 | 1.00 | - | INSIDE | 7.2 | 1.9 | 1.8 | 0 | 0.0 | NOT CLEAN | YES |
| fast | text form, 4 forwards (fast), seed 42 | 11 | 11 of 11 | 0 | 1.00 | - | INSIDE | 7.4 | 2.3 | 1.0 | 3 | 0.0 | NOT CLEAN | YES |
| lofi6 | text form, LoFi arm, seed 42 | 11 | 11 of 11 | 0 | 1.00 | - | INSIDE | 7.2 | 1.9 | 1.8 | 0 | 0.0 | NOT CLEAN | YES |
| ct42 | text form, default, with the limiter, seed 42 | 11 | 11 of 11 | 0 | 1.00 | - | INSIDE | 7.3 | 1.9 | 1.8 | 0 | 0.0 | NOT CLEAN | YES |
| cf42 | text form, fast, with the limiter, seed 42 | 11 | 11 of 11 | 0 | 1.00 | - | INSIDE | 7.4 | 2.3 | 1.0 | 3 | 0.0 | NOT CLEAN | YES |
| ct43 | text form, default, seed 43 | 20 | 7 of 11 | 13 | 0.00 | - | OUTSIDE | 7.5 | 1.7 | 0.0 | 0 | 1.7 | NOT CLEAN | no |
| ct44 | text form, default, seed 44 | 27 | 10 of 11 | 17 | 0.00 | - | OUTSIDE | 7.2 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| steve_raw | voice form, the raw clip Steve heard (task 1808), seed 42 | 11 | 11 of 11 | 0 | 1.00 | 0.530 | INSIDE | 9.1 | 4.9 | 4.9 | 20 | 4.9 | NOT CLEAN | YES |
| voice_new | voice form, reference at its own length, before the fix, seed 42 | 35 | 11 of 11 | 24 | 0.00 | 0.521 | OUTSIDE | 9.1 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| voicerows | voice form, bisect arm (voice rows), seed 42 | 35 | 11 of 11 | 24 | 0.00 | 0.521 | OUTSIDE | 9.1 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| voicenofloor | voice form, bisect arm (no floor), seed 42 | 35 | 11 of 11 | 24 | 0.00 | 0.521 | OUTSIDE | 9.1 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| voicepad | voice form, padded reference, seed 42 | 11 | 11 of 11 | 0 | 1.00 | 0.529 | INSIDE | 9.1 | 4.9 | 4.9 | 20 | 4.9 | NOT CLEAN | YES |
| voicefix | voice form with the padding fix, seed 42 | 11 | 11 of 11 | 0 | 1.00 | 0.529 | INSIDE | 9.1 | 4.9 | 4.9 | 20 | 4.9 | NOT CLEAN | YES |
| own43 | voice form, reference at its own length, seed 43 | 49 | 9 of 11 | 40 | 0.00 | 0.579 | OUTSIDE | 8.9 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| own44 | voice form, reference at its own length, seed 44 | 36 | 9 of 11 | 27 | 0.00 | 0.573 | OUTSIDE | 8.9 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| pad43 | voice form, padded reference, seed 43 | 39 | 10 of 11 | 29 | 0.00 | 0.584 | OUTSIDE | 9.0 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| pad44 | voice form, padded reference, seed 44 | 37 | 11 of 11 | 26 | 0.00 | 0.570 | OUTSIDE | 8.9 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| cv42 | voice form with the limiter (part C), seed 42 | 11 | 11 of 11 | 0 | 1.00 | 0.529 | INSIDE | 9.1 | 4.9 | 4.9 | 20 | 4.9 | NOT CLEAN | YES |
| cv43 | voice form with the limiter (part C), seed 43 | 39 | 10 of 11 | 29 | 0.00 | 0.584 | OUTSIDE | 9.0 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| cv44 | voice form with the limiter (part C), seed 44 | 37 | 11 of 11 | 26 | 0.00 | 0.570 | OUTSIDE | 8.9 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| dn42 | voice form, denoised reference (part D), seed 42 | 18 | 11 of 11 | 7 | 0.36 | 0.573 | OUTSIDE | 9.0 | 2.8 | 2.8 | 14 | 2.8 | NOT CLEAN | no |
| dn43 | voice form, denoised reference (part D), seed 43 | 43 | 10 of 11 | 33 | 0.00 | 0.602 | OUTSIDE | 9.3 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| dn44 | voice form, denoised reference (part D), seed 44 | 12 | 10 of 11 | 2 | 0.82 | 0.564 | INSIDE | 8.8 | 5.4 | 5.4 | 29 | 5.4 | NOT CLEAN | YES |
| vl43 | voice form, 22-word line, seed 43 | 24 | 20 of 22 | 4 | 0.82 | 0.573 | OUTSIDE | 9.1 | 1.0 | 1.1 | 2 | 0.0 | NOT CLEAN | no |
| vl44 | voice form, 22-word line, seed 44 | 34 | 19 of 22 | 15 | 0.32 | 0.520 | OUTSIDE | 9.5 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| vf42 | voice form, final head af9b6fc1e621, seed 42 | 11 | 11 of 11 | 0 | 1.00 | 0.529 | INSIDE | 9.1 | 4.9 | 4.9 | 20 | 4.9 | NOT CLEAN | YES |
| vf43 | voice form, final head af9b6fc1e621, seed 43 | 39 | 10 of 11 | 29 | 0.00 | 0.584 | OUTSIDE | 9.0 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| vf44 | voice form, final head af9b6fc1e621, seed 44 | 37 | 11 of 11 | 26 | 0.00 | 0.570 | OUTSIDE | 8.9 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| text-s42-cue | task 2037: text form, seed 42, with the silence cue | 12 | 11 of 11 | 1 | 0.91 | - | INSIDE | 5.2 | 1.1 | 0.0 | 0 | 1.1 | NOT CLEAN | YES |
| text-s42-plain | task 2037: text form, seed 42, plain | 11 | 11 of 11 | 0 | 1.00 | - | INSIDE | 7.3 | 1.9 | 1.8 | 0 | 0.0 | NOT CLEAN | YES |
| text-s43-cue | task 2037: text form, seed 43, with the silence cue | 17 | 10 of 11 | 7 | 0.36 | - | OUTSIDE | 4.9 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| text-s43-plain | task 2037: text form, seed 43, plain | 20 | 7 of 11 | 13 | 0.00 | - | OUTSIDE | 7.5 | 1.7 | 0.0 | 0 | 1.7 | NOT CLEAN | no |
| text-s44-cue | task 2037: text form, seed 44, with the silence cue | 18 | 10 of 11 | 8 | 0.27 | - | OUTSIDE | 5.8 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| text-s44-plain | task 2037: text form, seed 44, plain | 27 | 10 of 11 | 17 | 0.00 | - | OUTSIDE | 7.2 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| voice-s42-cue | task 2037: voice form, seed 42, with the silence cue | 12 | 10 of 11 | 2 | 0.82 | 0.471 | INSIDE | 3.5 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| voice-s42-plain | task 2037: voice form, seed 42, plain | 11 | 11 of 11 | 0 | 1.00 | 0.529 | INSIDE | 9.1 | 4.9 | 4.9 | 20 | 4.9 | NOT CLEAN | YES |
| voice-s43-cue | task 2037: voice form, seed 43, with the silence cue | 11 | 11 of 11 | 0 | 1.00 | 0.465 | INSIDE | 3.9 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| voice-s43-plain | task 2037: voice form, seed 43, plain | 39 | 10 of 11 | 29 | 0.00 | 0.584 | OUTSIDE | 9.0 | 0.0 | 0.0 | 0 | 0.0 | clean | no |
| voice-s44-cue | task 2037: voice form, seed 44, with the silence cue | 12 | 10 of 11 | 2 | 0.82 | 0.479 | INSIDE | 6.5 | 3.1 | 2.0 | 12 | 3.1 | NOT CLEAN | YES |
| voice-s44-plain | task 2037: voice form, seed 44, plain | 37 | 11 of 11 | 26 | 0.00 | 0.570 | OUTSIDE | 8.9 | 0.0 | 0.0 | 0 | 0.0 | clean | no |

Rows read: 40 of 40. Missing: 0.
Verdict changes (INSIDE by the old line, NOT CLEAN by the rule): 15: default, fast, lofi6, ct42, cf42, steve_raw, voicepad, voicefix, cv42, dn44, vf42, text-s42-cue, text-s42-plain, voice-s42-plain, voice-s44-cue.
OUTSIDE by the old line and also NOT CLEAN by the rule (verdict stays OUTSIDE): 4: ct43, dn42, vl43, text-s43-plain.

### Stretches read alone, and words whose cover the cap cut

- default: 2.9-4.7 s, -26.6 dBFS, 0 words: ""
- default: word "on" timed 1.62-6.02 s, cover cut to 1 s
- default: word "Tuesday" timed 6.02-7.8 s, cover cut to 1 s
- fast: 5.7-6.7 s, -21.0 dBFS, 3 words: "The quick delivery."
- fast: word "on" timed 1.5-3.94 s, cover cut to 1 s
- fast: word "Tuesday" timed 3.94-7.94 s, cover cut to 1 s
- lofi6: 2.9-4.7 s, -26.7 dBFS, 0 words: ""
- lofi6: word "on" timed 1.62-6.02 s, cover cut to 1 s
- lofi6: word "Tuesday" timed 6.02-7.8 s, cover cut to 1 s
- ct42: 2.9-4.7 s, -26.6 dBFS, 0 words: ""
- ct42: word "on" timed 1.62-6.02 s, cover cut to 1 s
- ct42: word "Tuesday" timed 6.02-7.8 s, cover cut to 1 s
- cf42: 5.7-6.7 s, -21.0 dBFS, 3 words: "The quick delivery."
- cf42: word "on" timed 1.5-3.94 s, cover cut to 1 s
- cf42: word "Tuesday" timed 3.94-7.94 s, cover cut to 1 s
- steve_raw: 0.1-5.0 s, -19.9 dBFS, 20 words: "The quest is a looming herald-havers, those via tar, guni-ondi-nag-teller, mizindiz, and weir-lidi-zerkin-wesh."
- voicepad: 0.1-5.0 s, -17.0 dBFS, 20 words: "The quest is a looming herald-havers, those via tar, guni-ondi-nag-teller, mizindiz, and weir-lidi-zerkin-wesh."
- voicefix: 0.1-5.0 s, -17.0 dBFS, 20 words: "The quest is a looming herald-havers, those via tar, guni-ondi-nag-teller, mizindiz, and weir-lidi-zerkin-wesh."
- cv42: 0.1-5.0 s, -17.1 dBFS, 20 words: "The quest is a looming herald-havers, those via tar, guni-ondi-nag-teller, mizindiz, and weir-lidi-zerkin-wesh."
- dn42: 2.3-5.1 s, -19.3 dBFS, 14 words: "him on da talent isn't is and where it is at in which he"
- dn44: 4.5-9.9 s, -19.3 dBFS, 29 words: "The gate hit mostly and the homage was a change, and I'm thankful they didn't reveg him and I had to blame it again, and I'm a freak jerkwass."
- vl43: 6.5-7.6 s, -20.3 dBFS, 2 words: "rent opens."
- vl43: word "check" timed 5.16-7.86 s, cover cut to 1 s
- vf42: 0.1-5.0 s, -17.1 dBFS, 20 words: "The quest is a looming herald-havers, those via tar, guni-ondi-nag-teller, mizindiz, and weir-lidi-zerkin-wesh."
- text-s42-plain: 2.9-4.7 s, -26.6 dBFS, 0 words: ""
- text-s42-plain: word "on" timed 1.62-6.02 s, cover cut to 1 s
- text-s42-plain: word "Tuesday" timed 6.02-7.8 s, cover cut to 1 s
- text-s44-cue: word "Teulemautikos," timed 5.22-6.34 s, cover cut to 1 s
- voice-s42-plain: 0.1-5.0 s, -17.1 dBFS, 20 words: "The quest is a looming herald-havers, those via tar, guni-ondi-nag-teller, mizindiz, and weir-lidi-zerkin-wesh."
- voice-s44-cue: 4.3-6.3 s, -16.9 dBFS, 7 words: "Yes, he can, but you have to."
- voice-s44-cue: 6.8-7.9 s, -18.4 dBFS, 5 words: "since you're still a hacker."

### This read against the saved reads (40 of 40 clips have a saved read)

The words of every clip equal the saved read.


## Reading (20:35 PST 12-16)

Rows read: 40 of 40, none missing. The words, the understood share and the likeness of every clip equal the saved
reads of task 2003 and task 2037 (vl43 and vl44 give the saved word error of 0.182 and 0.682 with the rebuilt long
line), so the old columns are unchanged and only the two new columns move a verdict.

One row where task 2003's own result and this head's formula differ: vl43. Task 2003 counted only words after the
line's end (0) and wrote `pass`; the head's formula counts the 4 words changed inside the line as extra and gives
OUTSIDE. It is NOT CLEAN by the rule (1.0 s unread inside a stretched "check", 5.16-7.86 s; "rent opens." heard at
6.5-7.6 s alone), so its pass falls too. It is the mildest of the changes.

Verdict changes: 16 rows that passed are NOT CLEAN by the rule (15 by the head's formula, and vl43).
- Voice form, seed 42, every head (steve_raw, voicepad, voicefix, cv42, vf42, and task 2037's voice-s42-plain: six renders
  from the same noise, the same numbers): 9.1 s at speech level, 4.9 s of it unread at 0.1-5.0 s at about -17 dBFS, before the line starts
  at 5.3 s. Read alone the reader hears 20 nonsense words there. The whole-clip read dropped them and gave 11 of 11.
- Text form, seed 42, 6 forwards (default, lofi6, ct42, task 2037's text-s42-plain): 1.9 s unread; the reader
  stretched "on" from 1.62 to 6.02 s over a stretch at 2.9-4.7 s at -26.6 dBFS. Read alone the reader gives no word
  for that stretch (task 2037's read of the wider window 1.9-5.9 s gave 11 nonsense words). Without the cap of 1 s on
  a word's cover this stays hidden (`unread s, no cap` 0.0).
- Text form, seed 42, 4 forwards (fast, cf42): 2.3 s unread; "Tuesday" stretched from 3.94 to 7.94 s; at 5.7-6.7 s the
  reader alone hears "The quick delivery." (3 words), the line's start said again inside the line.
- dn44 (voice form, denoised reference, seed 44; 2 extra words, 0.82 understood by the old read): 5.4 s unread after
  the line, 4.5-9.9 s, 29 invented words read alone. The whole-clip read had dropped the whole tail.
- vl43 (voice form, 22-word line, seed 43): above.
- Task 2037's clips with the silence cue: voice-s44-cue (3.1 s unread, 12 words alone; task 2037 named it already) and
  text-s42-cue (1.1 s unread in scattered frames, no stretch of 1 s and no word: NOT CLEAN only by the total, the
  weakest row of the 16). Task 2037's verdict (the cue is a MISS) does not rest on them and stands.

Rows that failed before and stay failed: 22 (23 by the head's formula, which has vl43 among them). In 19 of them the
new columns add nothing (0.0 s unread: the reader already turned every sound into words, so their extra-word counts
were not short). Three have more sound than their word count showed: ct43 and text-s43-plain (two renders from the
same noise, 1.7 s in scattered frames, no stretch of 1 s) and dn42 (2.8 s, 14 words).

Rows that pass the old line and are clean by the rule: voice-s42-cue and voice-s43-cue only, both task 2037's and
both under the likeness bar there (0.471, 0.465 against 0.52). No row of task 2003 passes the old line and the rule.

Which of task 2003's conclusions hold
- "Seed 42 is clean": falls, on both forms. The voice form babbles for 4.9 s before the line; the text forms carry
  1.9 to 2.3 s of sound inside the line that the reader hid under a stretched word.
- "The forms and lengths that passed" (text 6 forwards, text 4 forwards and LoFi on seed 42; voice on seed 42;
  the 22-word line on seed 43): all fall under the rule. The 22-word line on seed 43 is the nearest to clean
  (1.0 s, 2 words), so "a line that fills the clip helps" holds as a direction, not as a cure.
- "The voice form on the final head is clean on seed 42 and invents words on seeds 43 and 44": seeds 43 and 44 hold
  (29 and 26 extra words, nothing more unread); seed 42 falls (vf42). The voice form on the final head is not clean on
  any of the three seeds.
- Holds, and is wider now: the invented words are not specific to the voice form or to seeds 43 and 44; Flash fills
  the time around a short line on all three seeds, on both forms.
- Holds, does not rest on word rows: no stage of ours departs (the returned sound is the last forward's; our decoder
  matches the authors' CPU decode, correlation 0.9999998).

The Flash limiter (ltx-rt b5e3a106d715, key MINIMAX_H3_FLASH_AUDIO_LIMIT): its line was 0 full-scale samples on all
three seeds, with "words not worse than before on any seed" as a guard. The guard holds with the new columns: before
(voicepad, pad43, pad44), after (cv42, cv43, cv44) and the final head (vf42, vf43, vf44) give the same rows, old and
new columns alike (seed 42: 4.9 s unread and 20 words on all three; seeds 43 and 44: 0.0 s); the text forms too
(default against ct42, fast against cf42). The limiter changes level, not words. Nothing changes for it.

The second-pass sound fix (task 1990, ltx-rt d9b4f57fe8db, key MINIMAX_H3_REFINE_SOUND): its line is side against
mid measured against the authors' final sound; words understood is one of its not-worse guard rows, on ErosMax fast
clips. Those clips are not among these 40 and were not read here. By its records it does not rest on task 2003's
word rows; nothing here changes it.

For later Flash sound rows: read2047.py takes the place of read2003b.py (same call, same old fields, plus
`loud_s`, `unread_loud_s`, `span_words`, `longest_span_s`, `spans`); on yyz2-c31u02 at
/mnt/raid/smarton/fasth3-t1735/t2047/read2047.py.
