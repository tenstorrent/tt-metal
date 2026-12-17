# Task 2037: pass line of the silence cue (written 18:55 PST 12-16, before any render or read)

Order: message id 6983. Clips: HyperFlow-Flash, 10 s (243 frames, 10.12 s), 1344x768, 6 forwards, the short 11-word line
"The quick delivery arrives on Tuesday morning before the market opens." Text form (t2va, prompt only, serving default)
and voice form (ref2va, picture + voice reference), seeds 42, 43, 44, each twice from the same start noise in one job:
- plain: the prompt exactly as task 2003 used it (/home/smarton/fasth3/data/flash-voice-authors/in/voice/prompt.txt)
- cue: the same prompt with one sentence put directly after the quoted line (the speaker is a man, so "he"):
  `After saying this he stops talking and stays silent, smiling, until the end.`

Per clip (task 2003's line, same reader: faster-whisper words with times, read2003b.py):
- inside the line = at most 3 extra words after the line AND at least 0.7 of the line understood
  (understood = 1 - min(word error against the 11-word line, 1), the reader's `words_understood`).

The cue PASSES only if all of these hold:
1. seeds 43 and 44 with the cue are inside the line on the text form and on the voice form (4 clips);
2. seed 42 with the cue is inside the line on both forms (2 clips);
3. voice form with the cue: likeness to the reference voice (task 2003's measure, ECAPA cosine of the span of the
   words against voice.wav, `likeness_span`) is 0.52 or more on each of seeds 42, 43, 44.
   Bar taken from task 2003's rows: no-cue likeness 0.529 / 0.584 / 0.570 on seeds 42 / 43 / 44 (final head),
   and its own bar of 0.52 on the long-line job.
Anything else is a MISS, reported with its numbers. This line is not rewritten after the read.

Also reported, not part of the line: clipped samples (>= 0.9999), loudness (LUFS), line words heard in order (of 11),
second the line ends, whether the plain clips of this job repeat task 2003's rows (43/44 outside the line, 42 inside),
and one line per clip on whether the picture follows the cue (mouth still after the line: stills at 6, 8 and 9.5 s).
If a plain clip of seed 43 or 44 is itself inside the line in this job, the cue has nothing to cure on that clip:
that is said in the rows, and the verdict is still read by the line above.
