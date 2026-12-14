# Task 1894 notes: vr7's served LightX2V voice clips, ECAPA likeness (no device job)

## State 07:27 PST 12-14 (run 7401)

Done:
- Measure found and used unchanged: `tt-project/t1886/rows1886.py ecapa`, environment
  `/home/smarton/fasth3/data/ecapa/{venv,dl-ecapa}` on the project host (CPU, nice 19, 4 threads, through
  `fasth3-cpu`).
- Four clips scored (`prep1894.py prep`, `rows1886.py ecapa`, `prep1894.py table`). Outputs only under
  `/home/smarton/fasth3/data/t1894/` (likeness1894.json, rows/ecapa.json, rows-x/ecapa.json, snd/).
- Stage table: section "State 07:25 PST 12-14: vr7's four served LightX2V voice clips ..." inserted into
  `/home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md` (lines 988-1049, before "## Twin check"); the tracked
  copy is `STAGE-SECTION-vr7.md` here.
- Records read for the authors'-code question: tasks 1841 and 1870 (their NOTES.md and `ttp task FastH3 show`).

Results (ECAPA cosine span / whole, line 0.68; all rows split on (worker 061), release 964b5b6884d4, tree
33060df8d39f):
- video_206, seed 41, female6: 0.458 / 0.467, no; generate 15.019 s.
- video_207, seed 42, male0: 0.692 / 0.684, yes; 12.452 s.
- video_208, seed 42, male0: 0.692 / 0.684, yes (mp4 byte-equal to video_207's); 12.517 s.
- video_209, seed 42, female0: 0.505 / 0.513, no; 12.595 s.
- Other speaker's cuts: -0.01 to 0.04 on every clip. vr7's 14 voice files are 2 speakers in 7 cuts each, and they
  are FastH3's own voices A and B of task 1735 (`same_speaker1894.py`: 0.998 and 0.857 / 0.830 span).

Answers for note 1ab00c174526ac44 (from the records):
1. Task 1841's arm A (the authors' Flash code as released, picture + voice, 6 forwards + decode, on yyz2-d26u08)
   ends in a decoded clip with sound; its likeness is read by `finish1841.sh`. Task 1870's constructed reference
   (first + last + voice) stops after forwards 1 and 2, no decode, no likeness.
2. Arrangement of the full run: the authors' native picture + voice route, no first / last (their CLI refuses
   first / last with references, `src/hyperflow_h3_flash/cli.py:208-209`). It is Flash, seed 42, not LightX2V.
3. Likeness of the authors' clip: about 19:15-20:30 PST 12-14. Constructed reference: forward 1 about 09:05 PST,
   forward 2 about 12:15-13:45 PST 12-14 (PCC rows only).

Next steps (in order):
1. `ttp note --reply 4c81e7fac9f0035d` with `reply-rows.txt`, `ttp note --reply 1ab00c174526ac44` with
   `reply-authors.txt` (each under 4,000 characters, ends `[Authored by AI]`); record the ids below.
2. `ttp note "ROWS served voice likeness: ..."`.
3. `tp-commit` these files, `tp-commit --check`, result.json (status done, cells, no_push).

Note ids (sent 07:33 PST 12-14):
- reply to 4c81e7fac9f0035d (rows, calls): 9d2f10d082657be3 (text: `reply-rows.txt`).
- reply to 1ab00c174526ac44 (the authors'-code run): 36d6e0cb43191245 (text: `reply-authors.txt`).
- `ROWS served voice likeness:` note written.

Left: nothing but the hand-off. If the serving project sends the folder of its rerun on a worker at
MINIMAX_H3_AUDIO_T_SHARD=0, score it with the three calls in `STAGE-SECTION-vr7.md` (new lines in prep1894.py's
CLIPS table) and add the rows under a new dated heading of the stage table.
