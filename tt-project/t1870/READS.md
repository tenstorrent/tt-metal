# Reads on the five clips (Flash first + last pictures, hedgehog, seed 42, 10 s 1344x768)

Written 03:50 PST 12-14 by FastH3 task 1870. **Luma lines are read on raw clips; the serving host corrects them for users.**
Arms: v6 / v4 = reference voice at 6 / 4 forwards; t6 / t4 = twins without the voice; p6 = FastH3's own prompt-form
arm at 6 forwards (never the served case). One seed: nothing here is a spread.

Sources: `rows-video.json` (made by `kit/judge1870.py` with `h3_clip_measures` on the raw `frames.yuv` of each arm,
no encode; levels are stored Y, tv range; x 255/219 = full range), `snd/measures.jsonl` and `snd/voice.jsonl`
(Whisper words and ECAPA cosine, task 1735's measure), and a look at `clips/sheet-*`, `open-*`, `lips-*`, `look-*`.

## Answer

- Both pictures held at 6 and at 4 forwards: **yes** (rows and look agree).
- Reference voice held: **no**, at 6 and at 4 forwards (cosine 0.02 and 0.08 against the line 0.68).

## Picture rows

| arm | luma against the first picture, still pixels, f0 / f8 / f24 / f120 | detail share f0 / f8 / f24 / f120 | still pixels % | f0 PSNR RGB dB | last frame PSNR RGB / Y dB | last frame luma against the last picture | still flicker (full range) | median frame step |
|---|---|---|---|---|---|---|---|---|
| v6 | -1.287 / -4.835 / -5.552 / -6.837 | 0.922 / 0.994 / 1.022 / 1.114 | 85.7 | 32.886 | 31.557 / 33.458 | -2.854 | 1.3823 (1.6095) | 1.351 |
| t6 | -1.44 / -3.738 / -3.826 / -5.475 | 1.155 / 1.282 / 1.26 / 1.374 | 90.3 | 34.159 | 32.112 / 34.055 | -3.084 | 1.1862 (1.3812) | 1.183 |
| v4 | -1.401 / -4.78 / -5.366 / -6.998 | 0.944 / 0.955 / 1.05 / 0.979 | 47.7 | 32.529 | 31.552 / 33.546 | -2.707 | 1.9092 (2.223) | 2.166 |
| t4 | -1.824 / -4.973 / -5.122 / -5.596 | 1.182 / 1.276 / 1.249 / 1.327 | 87.1 | 33.478 | 31.784 / 33.617 | -3.504 | 1.1939 (1.3902) | 1.473 |
| p6 | -1.276 / -4.893 / -5.596 / -6.742 | 0.935 / 1.009 / 1.052 / 1.158 | 85.0 | 32.871 | 31.645 / 33.571 | -2.817 | 1.3585 (1.5818) | 1.272 |

Leaving the first picture (v6, PSNR Y dB): f0 35.4, f1 34.7, f2 25.8, f8 23.0, f24 22.2 (v4 falls to 16.4 at f24).
Reaching the last picture (v6, PSNR Y dB): f200 21.3, f232 21.8, f236 25.2, f240 28.3, f241 30.7, f242 33.5
(the other arms alike; t6 reads 32.2 at f240).
Largest frame steps at frames: v6 208, 110, 229; t6 214, 109, 113; v4 112, 113, 133; t4 122, 113, 214; p6 106, 210, 110.

## Still-area flicker: what the figure is

`h3_clip_measures.still_flicker` on the raw frames (no encode), **each clip on its own still pixels**. A ratio below is
one clip's figure over the other's, each on its own mask; it is not a figure on pixels still in both clips.

| pair | ratio | PSNR Y between the two clips, mean dB | like for like? |
|---|---|---|---|
| v6 / t6 | 1.165 | 22.62 | same framing, different motion |
| v4 / t4 | 1.599 | 18.89 | no: v4 has a camera push-in, its still share is 47.7 % against 87.1 % |
| p6 / v6 | 0.983 | 25.05 | same framing |

Console LightX2V: no figure on record for this case, so "at or under Console: yes / no" is not answered.

## Voice rows

| clip | ECAPA cosine against the reference voice, whole clip | rms dB | peak | clipped samples % |
|---|---|---|---|---|
| v6 | 0.0181 | -11.93 | 1.0 | 0.0193 |
| v4 | 0.0818 | -11.18 | 1.0 | 0.0545 |
| p6 | 0.0406 | -12.38 | 1.0 | 0.0309 |
| t6 (no voice) | -0.0565 | -19.82 | 0.9457 | 0.0 |
| t4 (no voice) | -0.0083 | -23.19 | 0.6716 | 0.0 |

Line: 0.68. Self-check of the measure: this case's reference file against set A's reference file reads 0.9982 (the same
voice file). Task 1842's reference jobs read 0.56 / 0.47 / 0.48 with the same measure. Whisper recognises 23 words in
each of the five clips, 21 to 23 of them words of the prompt's lines: speech is there, the speaker is not the reference.
The voice reference makes the sound louder and drives the peak to 1.0.

## The look (sheets, opening crops, lips crops, pair grids)

- Every arm shows the first picture at frame 0 and the last picture at the end; frames 235 and 240 already look like
  the last picture (the 25-28 dB there is a small residual, not a visible snap).
- No cut, flash, double exposure or seam. The largest frame steps are fast moves of the rabbit.
- v6, v4, p6: the hedgehog's eyes open at frame 2 (the PSNR drop from 34-35 dB to 25-28 dB). t4: the face changes at
  frame 1; t6 slightly.
- One-frame pose jumps in the twins: t6 at 214 -> 215, t4 at 122 -> 123. t4: the rabbit's face is smeared at 212-218.
- v4: a slow camera push-in from about frame 8, largest near frame 60, back by about frame 129.
- Lips: in every arm one character's mouth opens and closes in the speech spans (the hedgehog holds a fixed open smile
  in one quiet stretch, frames 196-202).
- Not judged by eye: the few-level darkening. Not on the sheets: the steps v6 229, t6 113, t4 214, p6 110, and most
  frames between 200 and 235.

## Not done

Seeds 43 and 44, 8 steps, VBench rows (no scoring host was up: `vb/` holds logs only).
