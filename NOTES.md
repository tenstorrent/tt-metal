# Task 2073 notes (sound of the dense Flash first + last + voice hedgehog clip, blx04 job 432)

State 12:57 PST 12-17 (run 8445).

## Done
- Signal rows + spectrograms (tt-project/t2073/sig2073.py) for job 432 control, voice.wav, task 2003 voice form,
  packet v6 (12-14 same form), packet t6 (no-voice twin), authors' CPU clip (task 1841 arm A), our device clip of
  the same inputs (task 1808 a2). Output: /home/smarton/fasth3/private/t2073-flash-sound/ (rows-signal.json, spec-*.png).
- Reader (tt-project/t2073/read2073.py, run2073.sh on yyz2-c31u02, ledger #11486) finished rc 0:
  rows at yyz2-c31u02:/mnt/raid/smarton/fasth3-t1735/t2073/rows.jsonl (copy to the private folder).
- Voice route trace (subagent): we pad the voice with zeros to 604 hops by default; the authors encode at own length.
  Own-length on our device gave garbled words (task 2003). Limiter default scale = on in job 432. No export step in
  the tree (it is in serving). REFINE_SOUND has no effect on Flash (one pass). First+last+voice is our extension:
  the authors' cli refuses --reference with --image.
- Finding: job 432's control wav equals packet v6 s42 (12-14) up to the limiter's scale (peak before about 1.07).
  -9.2 LUFS; reference voice -18.0; no-voice twin -15.7; authors' CPU ref2va clip -12.8; Console clip -17.0.

## Baselines (independent)
- authors' Flash code on CPU, ref2va, first.png as a plain picture + voice.wav, seed 42 (task 1841 arm A):
  /home/smarton/fasth3/data/flash-voice-authors/snd-early/raw/authors-s42-final.wav sha256 9ada32dc963d...
- ours on device, same inputs (task 1808 a2): .../ours-a2-s42-dec.wav sha256 3722b2515063...

## Next
1. Copy rows.jsonl, write FIRST note (baseline block + rows a-f), due 13:45 PST; `ttp obligation receipt o1133 "<evidence>" --milestone sound-first-rows`.
2. Excerpts 4.20-8.65 s raw into the private folder with hashes; word-window spectrograms ("instantly", "carrots") looked at.
3. Rank causes; device job on blx04 broker (control, own-length arm, candidate), ROWS note; fix behind off key + CPU test; review; land.
