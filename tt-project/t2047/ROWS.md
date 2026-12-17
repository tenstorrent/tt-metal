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
