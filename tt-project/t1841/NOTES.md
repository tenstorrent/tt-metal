# Task 1841: Flash with a reference voice against the authors' code

State at 21:25 PST 12-13 (run 7188). Box: yyz2-d30u08 (moved from yyz2-d35u02 by the 21:10 PST update, order o913).
Arrangement = task 1808 arm a2: Flash ref2va, 243 frames, 1344x768, 6 forwards dense, references
[first.png as a plain picture reference, voice.wav], prompt.txt stripped, seed 42.

## Done
- wrapper: `ref1841.py` (made by `mkref1841.py` from t1517/ref1517.py): `--reference` (repeatable), workflow ref2va,
  component transformer_ref, per-forward state kept, `--noise-dir` with condition rows. Dry run passed on the project host.
- noise: `noise1841.py` (a2 rule of drive1808.py) -> /home/smarton/fasth3/data/flash-voice-authors/noise-voice-s42;
  the four sha20 equal task 1808's row (video 86f4a49f, audio 0373310f, sheet 38047242, anchor d53b5df4).
- inputs: /home/smarton/fasth3/data/flash-voice-authors/in/voice (sha256 equal to d30u08's /mnt/raid/smarton/fasth3-t1793/in/voice).
- text state: `text1841.sh` started detached 21:18 PST (log and rc in state/runs/7188/text1841.*), output
  /home/smarton/fasth3/data/flash-voice-authors/text-voice-s42/{text-state.pt,text-state.json,TEXT-DONE}.

## Rules from the updates (21:10, 21:15, 21:20 PST)
- d30u08: weights /mnt/raid/smarton/fasth3-t1793/flash/ref2va_bf16 and inputs are there, read freely; no weight copy.
- Render on CPUs 32-55, 24 threads, nice 19; drift task 1843 uses 8-31 and, for one short hooked run, 32-55: never two
  renders on the same CPUs (note sent to it; pause file `stop` in my folder).
- No direct device job on d30u08 / c21u08 and none queued behind tt-buddy's broker install: the dump job goes through
  `tt-device-mcp` on the box once it answers (at most 600 s, preemptable).
- CPU render: `ttp lock --cpu yyz2-d30u08`; if that waits over 5 min, start without the lock at nice 19 and note it.

## Next steps
1. Stage /home/smarton/fasth3/data/flash-voice-authors/stage/fasth3-t1841 (bin/job1841.sh, guard1841.sh, ref1841.py,
   lists; src-flash from t1792's stage; in/voice; noise-voice-s42; seed/voice text state; MANIFEST.sha256), ledger entry,
   `ttp copy -- rsync` to yyz2-d30u08:/mnt/raid/smarton/fasth3-t1841, start the render with `ttp detach --remote`.
2. Dump driver of our port (a2, 243 frames, per-forward) through the broker on d30u08 once it answers.
3. Compare with reference rows after forward 1 -> note `ROWS flash voice vs authors, forward 1: ...`.
4. Full run -> listen and look, likeness on yyz2-c21u08 (/mnt/raid/smarton/fasth3-t1735/measure1735.py) -> ROWS line,
   receipts o893 and o900 point 2. Progress notes and `ttp obligation progress` every 2 h (next 23:10 PST).
