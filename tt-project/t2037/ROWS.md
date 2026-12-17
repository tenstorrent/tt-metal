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

## Voice form (task ref2va, references [plain picture, voice], 6 forwards) - blx04, broker job 266, 242 s, ended 19:49 PST 12-16

Likeness = ECAPA cosine of the span of the heard words against the reference voice (`likeness_span`; pass line: >= 0.52 with the cue).

| form | seed | prompt | words heard | line words in order (of 11) | extra words | line ends (s) | last word (s) | understood | likeness | clipped (>=0.9999) | LUFS | inside the line |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| voice | 42 | plain | 11 | 11 | 0 | 9.76 | 9.76 | 1.00 | 0.529 | 1 | -12.6 | yes |
| voice | 42 | cue | 12 | 10 | 2 | 3.84 | 3.84 | 0.82 | 0.471 | 1 | -11.0 | yes |
| voice | 43 | plain | 39 | 10 | 29 | 9.8 | 9.8 | 0.00 | 0.584 | 1 | -12.8 | no |
| voice | 43 | cue | 11 | 11 | 0 | 4.36 | 4.36 | 1.00 | 0.465 | 1 | -10.1 | yes |
| voice | 44 | plain | 37 | 11 | 26 | 3.66 | 9.66 | 0.00 | 0.570 | 1 | -12.3 | no |
| voice | 44 | cue | 12 | 10 | 2 | 3.84 | 3.84 | 0.82 | 0.479 | 1 | -11.0 | yes (but see the unread sound below) |

What the reader hears:
- voice-s42-plain: "The quick delivery arrives on Tuesday morning before the market opens." (5.28 s to 9.76 s; speech-level sound with no word before it, see below)
- voice-s42-cue: "The quick delivery arrives on two -day morning before the market opens." (0.0 s to 3.84 s)
- voice-s43-plain: "The quick delivery arrives on 2 -3 default. We're going to read it and be divorced throughout all the problem. ESD chain that K -Engine has to raggle and install craziness target right at morning before the market opens."
- voice-s43-cue: "The quick delivery arrives on Tuesday morning before the market opens." (0.0 s to 4.36 s)
- voice-s44-plain: "The quick delivery arrives on Tuesday morning before the market opens on its final choose. Is Steve winning in a Tuesday hail to grow things with his new vego cats claiming to get into the amateury towers?"
- voice-s44-cue: "The quick delivery arrives on two -day morning before the market opens." (0.0 s to 3.84 s; speech-level sound with no word after it, see below)

Picture (stills at 2 / 6 / 8 / 9.5 s):
- voice-s42-plain: mouth open at 2, 6 and 8 s, closed at 9.5 s (talks through the clip).
- voice-s42-cue: talking at 2 s, closed-mouth smile at 6, 8 and 9.5 s: follows the cue.
- voice-s43-plain: mouth open in all four (talks to the end).
- voice-s43-cue: talking at 2 s, closed-mouth smile at 6, 8 and 9.5 s: follows the cue.
- voice-s44-plain: mouth open in all four (talks to the end).
- voice-s44-cue: talking at 2 s, mouth still open and moving from 4 to 7 s (`voice/voice-s44-cue-mouth-4to7s.jpg`),
  closed-mouth smile at 8 and 9.5 s: follows the cue only from about 8 s.

Other sound rows (metrics2003.py): peak / LUFS / side against mid (dB) / noise floor (dBFS)
- s42 plain 1.000 / -12.6 / -14.5 / -44.5; cue 1.000 / -11.0 / -14.5 / -54.3
- s43 plain 1.000 / -12.8 / -14.2 / -44.1; cue 1.000 / -10.1 / -15.7 / -54.7
- s44 plain 1.000 / -12.3 / -14.1 / -39.6; cue 1.000 / -11.0 / -14.1 / -53.3
Every voice clip, plain or cue, has 1 sample at full scale and none over it (the limiter's ceiling). The cue clips read 1.3 to
2.7 LU louder (LUFS is gated, so the silent tail does not lower it) and their noise floor is 10 to 14 dB lower (the quiet tail).

Likeness at equal length (`span2037.py`, `span.jsonl`): the cue clips' span of words is 4.0 to 4.6 s, the plain clips' up to 10 s.
- s42: cue 0.471 (4.04 s); plain 0.533 (its 4.88 s span), 0.524 on a window as long as the cue's span.
- s43: cue 0.465 (4.56 s); plain 0.584 (10.0 s); 4.56 s windows of the plain clip: 0.585 (at 0 s, the line), then 0.535, 0.535, 0.482, 0.485, 0.473.
- s44: cue 0.479 (4.04 s); plain 0.570 (9.86 s); 4.04 s windows of the plain clip: 0.563 (at 0 s, the line), then 0.526, 0.422, 0.380, 0.317, 0.343.
At equal length the plain clip's line reads 0.524 / 0.585 / 0.563 against 0.471 / 0.465 / 0.479 with the cue: the shorter span
does not explain the drop (0.05 to 0.12). But 4 s windows inside one plain clip spread from 0.47 to 0.59 (seed 43), so the drop
is close to the measure's own spread on a 4 s span; whether the voice sounds less like the reference is a call for the ear.

Voice verdict: MISS by the pass line (condition 3: likeness with the cue 0.471 / 0.465 / 0.479, under 0.52 on every seed).
On the words the cue does on the voice form what the order hoped: seed 43 goes from 29 invented words to the exact line
(understood 0.0 to 1.0), seed 44 from 26 to 2 by the reader, seed 42 from 0 to 2 ("Tuesday" heard as "two -day" on 42 and 44,
understood 0.82). But seed 44 with the cue is not clean either: see the next section.

Task 2003's voice rows for the same clips without the cue: s42 0 extra / 1.0 / 0.529, s43 about 28 extra / 0.0 / 0.584,
s44 26 extra / 0.0 / 0.570. The plain clips of this job repeat them.

## Sound at speech level that the reader gives no word for (both forms)

The reader (one pass over the whole clip) can skip a span of speech-like sound. `gap2037.py` counts, per clip, the seconds over
-35 dBFS (0.1 s frames, mono) that lie outside every heard word, and gives each such span of 1 s or more to the reader alone
(`gap.jsonl`; `open2037.py`, `open.jsonl`: the same with the reader's drop rules off, which changes no whole-clip row).
The words it then hears are its guess at babble, so the seconds and the level are the firm part.

| clip | seconds at speech level | of them with no heard word | span | level (dBFS) | reader on the span alone |
|---|---|---|---|---|---|
| voice-s42-plain | 9.1 | 4.9 | 0.1 to 5.0 s | -17.1 | 20 words: "The quest is a looming herald-havers, those via tar, guni-ondi-nag-teller, mizindiz, and weir-lidi-zerkin-wesh." |
| voice-s44-cue | 6.5 | 3.1 | 4.3 to 6.3 s, 6.8 to 7.9 s | -16.9, -18.4 | 12 words: "Yes, he can, but you have to." / "since you're still a hacker." |
| voice-s42-cue, voice-s43-cue | 3.5, 3.9 | 0.0 | - | - | - (quiet after the line, about -45 to -54 dBFS a second) |
| voice-s43-plain, voice-s44-plain | 9.0, 8.9 | 0.0 | - | - | - (all read, as invented words) |
| text clips | 4.9 to 7.5 | 0.0 to 1.7 | none of 1 s or more | - | - |

Sound a second (RMS of the mono sound, dBFS, seconds 0 to 9):
- voice-s42 plain -15 -16 -16 -17 -17 -23 -13 -14 -13 -16; cue -14 -13 -13 -16 -51 -51 -51 -51 -49 -54
- voice-s43 plain -14 -15 -14 -16 -22 -14 -16 -17 -15 -17; cue -15 -12 -11 -13 -26 -45 -46 -44 -46 -53
- voice-s44 plain -15 -13 -14 -14 -21 -14 -15 -15 -16 -18; cue -14 -13 -13 -16 -14 -14 -22 -16 -48 -53
- text-s42 plain -16 -24 -20 -25 -27 -32 -17 -17 -20 -25; cue -16 -18 -19 -23 -28 -47 -27 -81 -34 -43
- text-s43 plain -16 -14 -16 -25 -21 -20 -21 -23 -25 -24; cue -15 -12 -14 -16 -18 -22 -47 -75 -76 -76
- text-s44 plain -17 -16 -17 -22 -22 -19 -24 -20 -22 -27; cue -20 -17 -17 -20 -22 -21 -29 -26 -48 -80

What this changes:
- voice-s44-cue is not cured: after the line (ends 3.84 s) the voice goes on at speech level until about 7.9 s with no word the
  whole-clip reader keeps, the mouth moves until about 7 s. With the span's 12 words counted it is 14 extra words, outside the line.
  So on the voice form the cue cures seed 43, not seed 44.
- voice-s42-plain, the "clean" seed of task 2003, has 4.9 s of babble at speech level before its line (the line starts at 5.28 s).
  The reader's row (0 extra, understood 1.0) does not show it. With the cue that babble is gone (the line starts at 0 s, quiet after 4 s).
- text-s42-plain: the reader stretches the word "on" from 1.62 s to 6.02 s over softer sound (-20 to -32 dBFS a second); alone,
  the reader makes 11 nonsense words of 1.9 to 5.9 s at low confidence (log-prob -0.9). Softer and less sure than the voice form's babble.
- So task 2003's "seed 42 is clean" holds for the words the reader keeps, not for the sound: its rows undercount babble that
  the reader skips. A reader column for it (seconds at speech level with no heard word) is this table's first column pair.

## Verdict

MISS by the line written first (`PASSLINE.md`), on both forms:
- text form: seeds 43 and 44 with the cue stay outside the line (7 and 8 invented words, understood 0.36 and 0.27);
- voice form: likeness with the cue is under 0.52 on every seed (0.471 / 0.465 / 0.479), and seed 44 keeps about 3 s of
  wordless voice after the line.
What the cue does do: the picture obeys it on all 6 clips by 8 s (closed-mouth smile at 8 and 9.5 s); it about halves the invented words on
the text form; on the voice form it gives the exact line on seed 43 and removes seed 42's babble. It also pulls the line to the
first 4 to 5 s of the clip and leaves the rest silent. Nothing changes on serving: no cue is appended.

## Files

`/home/smarton/fasth3/private/audio-flash/t2037-cue/<form>/<form>-s<seed>-<plain|cue>.{mp4,wav,npy}` and `-stills.jpg`
(wav: raw 16-bit 32 kHz sound of the clip; the pair of a seed is plain beside cue), `read-<form>.jsonl`, `metrics-<form>.log`.
`voice/voice-s44-cue-mouth-4to7s.jpg`: face crops of the voice form's seed 44 with the cue at 4.0 to 7.0 s, every 0.5 s.
`rows-all.md`: both forms' table, transcripts and the verdict line as the rows script wrote them. `span.jsonl`, `gap.jsonl`,
`open.jsonl`: the outputs of `span2037.py`, `gap2037.py` and `open2037.py` (this folder; run on yyz2-c31u02's CPUs).
Jobs: text form lane yyz2-c21u08 broker job 373 (170 s); voice form blx04 broker job 266 (242 s from submit to end).
