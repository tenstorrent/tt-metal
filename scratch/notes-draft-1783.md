# Drafts of the notes due 15:30 PST (hedgehog scene rows in hand at 14:43 PST; man-scene rows of job 3 to add)

ROWS (hedgehog ex4, first + last, 10 s 1344x768, seeds 44 / 42 / 43 for seconds, 42 / 43 / 44 for likeness; raw clips):
- seconds: B 2 + 2 plain 7.72 / 7.73 / 7.69 (7.71); A 2 + 2 voice 8.19 / 8.16 / 8.11 (8.15); C one pass 4 voice 9.78 / 9.81 / 9.77 (9.79)
- A - B +0.44 s (line 0.4 s: MISS by 0.04 s); A - C -1.63 s
- split A beside B: prompt 0.34 / 0.19, pictures + ref 0.02 / 0.27, forwards 5.31 / 5.04 (small 0.73 + 0.64 against 0.69 + 0.60,
  full 2.04 + 1.92 against 1.92 + 1.82; rows 78205 against 75658), upscale 0.30 / 0.29, between 0.54 / 0.28, decodes 1.55 / 1.56, rest 0.10 / 0.07
- likeness (line 0.68): B no voice 0.024 / 0.026 / 0.025; A 0.066 / 0.068 / 0.021; C 0.016 / 0.051 / 0.029: no arm takes the voice on this scene
- picture (line 3): holds; against C (one pass): text flicker 0.37-0.39 against 0.51-0.53, leaves 0.25-0.28 against 0.33-0.34,
  sharpness f8 0.99-1.05 against 0.88-0.93, last frame 28.4-28.6 dB against 27.5-27.6 dB, still camera on both (0.009-0.010 px a frame)
- VBench device read (line 4): subject A under B's range by 0.0010 (s43), 0.0003 (s44); background under by 0.0008, 0.0001, 0.0008; imaging inside
- sound (line 5): LUFS A -15.2, C -14.6 (holds); noise floor A -76.3 dB, C -63.3 dB (holds); clipped share A 0.00001, C 0 (by the letter a miss, 1 sample in 100,000);
  all 23 words on every clip; spectrogram look: speech bands whole, no hiss band, silences clean on A as on C (a judgement)
CARD (sv2): D0 one pass 6: 13.66 / 13.60 / 13.66 (13.64); D1 2 + 2: 8.05 / 8.07 / 7.96 (8.02); D2 3 + 2: 8.74 / 8.77 / 8.75 (8.75); D3 4 + 2: 9.58 / 9.71 / 9.60 (9.63)
- likeness D0 0.053 / 0.034 / 0.064; D1 0.055 / 0.066 / 0.009; D2 0.070 / 0.061 / 0.091; D3 0.078 / 0.063 / 0.028
- D1 against B (picture): text 0.35-0.36 against 0.36-0.39, leaves 0.22-0.24 against 0.24-0.26, luma offset about -4.5 against -6.0, last frame 29.3-29.4 dB against 28.3-28.6 dB
- sound forwards: A 2, D1 2, D2 3, D3 4, C 4, D0 6; more sound forwards did not lift likeness on this scene
PATHS: pairs /home/smarton/fasth3/private/split-voice/pair-em-sv1783-s{42,43,44}.mp4 (B left, A right), pair-em-svc1783-* (C left, A right), pair-em-svd1783-* (B left, D1 right);
 rule /home/smarton/fasth3/data/split-voice/RULE-1783.txt; wavs /home/smarton/fasth3/data/split-voice/out/{sv1,sv2,sv3}/<clip>.wav; tables data/split-voice/rows/{SECONDS,SOUND}.md,
 measures/{em-sv1783,em-svc1783,em-svd1783}/TABLE.md, measures/cpu/CPU.md, rows/LIKENESS-sv3.md; spectrograms data/split-voice/snd/spec-{sv1,sv2}-s{42,43,44}.png
SIZED: a small form for free reference pictures: about 15 code lines in _call_ref2va + about 60 test lines, identity risk (the reference rows at 2/3 size);
 a reference video needs a second low-size encode; one job of about 6 box-minutes to test.
BOX: sv1 started about 14:00 PST behind task 1786's job; the lane was held by Quad task 15894 from 14:19 PST; job 3 got it at 14:40 PST.
