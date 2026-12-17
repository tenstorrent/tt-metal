# Task 2037: the silence cue after the quoted line (HyperFlow-Flash, 10 s 1344x768, seeds 42-44)

Order: message id 6983 (18:40 PST 12-16). Pass line: `PASSLINE.md` (written and committed before any render, 83cbd6bb6142).
Cue, added after the quoted line: `After saying this he stops talking and stays silent, smiling, until the end.`
Each seed's two clips come from the same start noise in one job (the row's noise shas are equal; the cue arm draws as its plain arm).
Tree: ltx-rt 44077ab2fda3. Readers: task 2003's (faster-whisper medium.en, ECAPA likeness, metrics2003.py).

Columns: `words heard` = words the reader hears in the whole clip; `line words in order` = how many of the line's 11 words
are heard in order; `extra words` = heard minus those (the invented words); `understood` = task 2003's measure,
1 - word error rate against the line (invented words count against it); `inside` = at most 3 extra words and understood >= 0.7.

## Text form (task t2va, 6 forwards) - lane yyz2-c21u08, broker job 373, 170 s, 19:02 PST 12-16

| form | seed | prompt | words heard | line words in order (of 11) | extra words | line ends (s) | last word (s) | understood | likeness | clipped (>=0.9999) | LUFS | inside the line |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | 42 | plain | 11 | 11 | 0 | 9.76 | 9.76 | 1.00 | - | 0 | -16.5 | yes |
| text | 42 | cue | 12 | 11 | 1 | 4.8 | 4.8 | 0.91 | - | 0 | -16.7 | yes |
| text | 43 | plain | 20 | 7 | 13 | 3.14 | 7.4 | 0.00 | - | 0 | -15.8 | no |
| text | 43 | cue | 17 | 10 | 7 | 4.42 | 6.14 | 0.36 | - | 1 | -12.0 | no |
| text | 44 | plain | 27 | 10 | 17 | 8.8 | 9.8 | 0.00 | - | 0 | -16.4 | no |
| text | 44 | cue | 18 | 10 | 8 | 4.42 | 8.0 | 0.27 | - | 0 | -17.0 | no |

What the reader hears:
- text-s42-cue: "The quick delivery arrives on Tuesday morning, Karg, before the market opens."
- text-s42-plain: "The quick delivery arrives on Tuesday morning before the market opens."
- text-s43-cue: "The quick delivery arrives on Tuesday morning, before the market of or rather named it to get."
- text-s43-plain: "The quick delivery arrives on Tuesday morning, on Thursday, and on Thursday, on Sunday, on Sunday, on Sunday, on Sunday."
- text-s44-cue: "The quick delivery arrives on Tuesday morning before the market ache on Teulemautikos, the thirdly in the departments."
- text-s44-plain: "The quick delivery arrives on Tuesday morning on Trelle cake, on Trelle Modo Retrosil cake that will be sold there before the market over in Nüblas."

Picture (stills at 2 / 6 / 8 / 9.5 s):
- text-s42-plain: mouth open at 2 and 6 s, closed at 8 and 9.5 s.
- text-s42-cue: talking at 2 and 6 s, closed-mouth smile at 8 and 9.5 s: follows the cue.
- text-s43-plain: mouth open in all four (talks to the end).
- text-s43-cue: talking at 2 s, open smile at 6 s, closed-mouth smile at 8 and 9.5 s: follows the cue.
- text-s44-plain: open at 2 s, slightly open at 6 s, closed at 8 s, slightly open at 9.5 s.
- text-s44-cue: talking at 2 and 6 s, closed-mouth smile at 8 and 9.5 s: follows the cue.

Other sound rows (metrics2003.py): peak / LUFS / side against mid (dB) / noise floor (dBFS)
- s42 plain 0.837 / -16.5 / -20.5 / -77.0; cue 0.846 / -16.7 / -22.1 / -83.1
- s43 plain 0.999 / -15.8 / -24.7 / -62.2; cue 1.000 (1 sample at full scale) / -12.0 / -24.1 / -76.6
- s44 plain 0.826 / -16.4 / -23.4 / -57.3; cue 0.673 / -17.0 / -22.8 / -80.1

Text verdict: MISS. Seeds 43 and 44 with the cue stay outside the line (7 and 8 invented words, understood 0.36 and 0.27).
The cue about halves the invented words (13 to 7, 17 to 8) and the speech ends earlier (last word at 6.1 s and 8.0 s against
7.4 s and 9.8 s), and the picture obeys it (closed-mouth smile at 8 and 9.5 s on all three seeds), but the sound still carries
invented words after the line. On seed 42 the cue is inside the line but not free: one invented word ("Karg") inside the line,
and the line is spoken by 4.8 s instead of stretched over the clip. Seed 43 with the cue is 3.8 LU louder with 1 sample at full scale.

The plain clips repeat task 2003's rows: same words on seeds 43 and 44 (20 words, "on Thursday ... on Sunday" x4, line ends 3.14 s;
"on Trelle cake ... over in Nüblas"), seed 42 clean. This table counts extra words as heard minus line words in order, which gives
13 and 17 where task 2003 counted 9 and 15 after the line; the verdicts agree.

Since condition 1 of the pass line fails on the text form, the cue is a MISS whatever the voice form gives.

## Voice form (task ref2va, references [plain picture, voice], 6 forwards) - blx04

Pending: the chain submits through blx04's broker at 19:45 PST 12-16 (serving moves its trees until 19:40 PST).

## Files

`/home/smarton/fasth3/private/audio-flash/t2037-cue/<form>/<form>-s<seed>-<plain|cue>.{mp4,wav,npy}` and `-stills.jpg`
(wav: raw 16-bit 32 kHz sound of the clip; the pair of a seed is plain beside cue), `read-<form>.jsonl`, `metrics-<form>.log`.
