# Task 1973: the extra words in voice clips (rows only, no_push)

Order: message id 6609 (the owner's word via the owner's agent), part of o954. No serving change, nothing to sulphur.

## State at 07:07 PST 12-16 (run 7919)

Done
- 06:55 PST: first `ROWS extra words` note (6 hybrid clips from task 1964's records, both prompts).
- Kit: `words1973.py` (Whisper medium words with times, the line's span, each extra word's source, pauses, Silero
  detector, and the read after everything outside the line is faded out; seconds a clip of each read),
  `list1973.tsv` (36 tracks: 18 hybrid voice, 18 plain), `stage1973.sh` (copy to yyz2-c31u02, run, copy rows back),
  `table1973.py` (tables over the rows), `mouth1973.py` + `stagemouth1973.sh` (mouth motion per frame of the 18 hybrid
  voice clips).
- Pilot (2 clips, rows `data/t1973/rows/pilot.jsonl`): long f8 s43 line 0.0-5.16 s, 9 extra after; short f8 s43 line
  4.98-9.54 s, 6 extra before; fading out everything outside the line leaves 0 extra words and 11 of 11 in both.
  Whisper medium with word times 8.6-9.8 s a clip on 4 threads (host load about 30 of 64), detector 0.02 s.
- Records read: task 1966's `BLOCK-8fwd.txt` and `data/t1966/rows/a4/read.jsonl`: the card's file adds words too
  (8 forwards: long 2 of 3, short 2 of 3; 4 forwards: long 3 of 3 with 12-14 words, short 1 of 3). The hybrid's long
  clips at 4 forwards: 0 / 7 / 0 extra words (seed 46: 'thank you very much for your time').
- Plain twins on record (tasks 1949 / 1959; pictures shifted 16 px x n, the same scene and seeds): long 6 of 6 clips with
  4-12 extra words after the line, short at 4 forwards 2 of 3. The twin with pictures not shifted is task 1966's job P
  (not run yet: blx04 is held by a live stream). No device job of mine: both prompts have a 4-forward twin on record.

Running (detached, this run's folder `tt-project/state/runs/7919`)
- `words1973hv` and `words1973p`: the word read of the 18 hybrid and the 18 plain tracks on yyz2-c31u02 (4 threads
  each, nice 19, under the CPU lock). Rows come back to `/home/smarton/fasth3/data/t1973/rows/words-hv.jsonl` and
  `words-p.jsonl`. Started 07:03 PST, about 9 min each.
- `mouth1973`: rows to `data/t1973/rows/mouth.jsonl`.
- The first detached job (`words1973`, 07:01 PST) waited on blx04's stream hold (step test); stopped by me, restarted
  with `--step none` (its load is on yyz2-c31u02).

Next
1. `python3 tt-project/t1973/table1973.py data/t1973/rows/words-hv.jsonl data/t1973/rows/words-p.jsonl --clips --json tt-project/t1973/rows1973.jsonl`
2. Notes: second `ROWS extra words` (times and sources), plain twin, cause, stop options; obligation receipt o954.
3. result.json: cells transcripts, plain-twin, cause, stop-options; `message` is the chat answer; no_push.

## Writes outside the task folder
- blx04 `/home/smarton/fasth3/data/t1973` (ledger #11065; undo `rm -rf /home/smarton/fasth3/data/t1973`).
- yyz2-c31u02 `/mnt/raid/smarton/fasth3-t1735/t1973` (ledger #11068; undo `ssh yyz2-c31u02 rm -rf /mnt/raid/smarton/fasth3-t1735/t1973`).

## State 07:11 PST 12-16 (run 7919, after the 3rd compaction)
- Jobs (detached, yyz2-c31u02 host CPUs, CPU lock, `--step none`): `words1973hv` and `words1973p` running (9 and 8 of 18 rows at
  07:08 PST); `mouth1973` done rc 0, rows in `/home/smarton/fasth3/data/t1973/rows/mouth.jsonl` (18).
- New scripts: `mouthtable1973.py` (mouth motion per span kind: line / extra / quiet), `small1973.py` + `stagesmall1973.sh`
  (base and tiny Whisper against the medium rows: seconds a clip, edge distance, would a cut keep an extra word or clip the line).
  The small models are on yyz2-c31u02 in `$R/dl-whisper-base|tiny` (public Hugging Face repos Systran/faster-whisper-*, no token).
- Findings so far: see the first 'ROWS extra words' note (06:55 PST); the long prompt already says "silence after she finishes",
  "no other voice" and "After the last word she closes her lips ... until the clip ends" and still gets extras on 3 of 3 voice clips
  at 8 forwards; task 1966's length job is about prompt length (165 / 278 / 393 words), not clip length, and has no rows yet.
- Milestone (coordinator update 07:09 PST): o954 `extra-words-times-and-stop-options`, due 09:00 PST: the note with per-word times on
  the 36 clips, the plain twin read and the stop options with cost; then
  `ttp obligation receipt o954 "<evidence>" --milestone extra-words-times-and-stop-options`.
- Next: when both word jobs end: `python3 tt-project/t1973/table1973.py <rows>/words-hv.jsonl <rows>/words-p.jsonl --clips --json
  tt-project/t1973/rows1973.jsonl`; `python_env/bin/python tt-project/t1973/mouthtable1973.py <rows>/words-hv.jsonl <rows>/mouth.jsonl
  tt-project/t1973/mouth1973.jsonl`; start `stagesmall1973.sh` detached; post the notes; receipt; result.json.

## State at 07:17 PST 12-16 (run 7919, after the 4th compaction)

Done and in this folder: `table1973.txt` (36 clips, Whisper-word table and group table), `rows1973.jsonl` (slim rows),
`WORDS-times.txt` (every Whisper word with its times on the 36 tracks), `mouth1973.jsonl` (mouth-box rows of the 18
hybrid voice clips), `seg1973.py` + `stageseg1973.sh` (the stretch read), `segtable1973.py` (its table),
`small1973.py` + `stagesmall1973.sh` (Whisper base and tiny against medium).

Results so far:
- Whisper words: every one of the 36 clips says the full line (11 of 11). Extra words: voice long f8 3 of 3 (9 / 7 /
  10 words, after the line), long-nosound f8 3 of 3 (8 / 4 / 8), long f4 1 of 3 (7), short f8 2 of 3 (6 / 5, before
  the line), short f4 1 of 3 (8, before), short-sound f8 2 of 3 (8 before, 5 after); plain long f4 6 of 6 (9 / 5 / 4 /
  11 / 11 / 6), plain long f8 6 of 6 (12 / 5 / 6 / 11 / 12 / 2), plain short f4 3 of 6 (10 after; 6 and 7 before =
  the line begun once and restarted).
- Whisper undercounts: clips with 0 extra words still hold 2.7-3.9 s of voice-like sound outside the line (the Silero
  detector marks it as speech); Whisper's word times stretch the line's first words over it. The stretch read
  (`seg1973.py`) measures it and gives the cut a server would need (keep only the stretches that hold the line).
- Source of the 202 extra words: none of prompt / reference 146, stop words 44, line words 9, prompt 2, ref 1.
- Mouth: mouth-box change a frame during the line 3.75, during the extras 4.14, in quiet stretches 0.95 (medians).
- Seconds a clip, 4 CPU threads on yyz2-c31u02: Whisper medium with word times 8.7 s (beam 5), 8.2 s (beam 1);
  Silero detector 0.03 s; level frames and pause split 0.001-0.002 s.

Running (detached, under the CPU lock of yyz2-c31u02): `seg1973hv`, `seg1973p` (rows to
`/home/smarton/fasth3/data/t1973/rows/seg-hv.jsonl`, `seg-p.jsonl`, 18 each). `small1973` is done
(`rows/small.jsonl`, 72 rows).

Next: `python3 tt-project/t1973/segtable1973.py <rows>/seg-hv.jsonl <rows>/seg-p.jsonl --mouth <rows>/mouth.jsonl
--clips --json tt-project/t1973/seg1973.jsonl > tt-project/t1973/segtable1973.txt`; the small-model table; then the
notes ('ROWS extra words' second note, plain twin, cause, stop options), the o954 milestone receipt
(`extra-words-times-and-stop-options`, due 09:00 PST), result.json with cells transcripts, plain-twin, cause,
stop-options and the chat `message`.

## State at 07:24 PST 12-16 (run 7919, after the 5th compaction)

Done and in this folder: `smalltable1973.txt` (base and tiny Whisper: full line in 36 of 36, 2 or more extra words
in 36 of 36; base 1.01 s a clip, tiny 0.56 s, 4 threads), `segtable1973.txt` + `seg1973.jsonl` (stretch read: 35 of
36 clips hold 1.4-4.1 s of voice-like sound outside the line's stretch, the 36th says the line's start twice),
`note-voice.txt` / `note-plain.txt` (per-clip note lines; 5 rows hand-fixed, do not regenerate without redoing them),
`cut1973.py` + `stagecut1973.sh` (the cut a server could run, timed: pause split, base-model read of each stretch,
keep the run of stretches that holds the line, fade the rest).

Running: detached `cut1973base` on yyz2-c31u02 (rows to /home/smarton/fasth3/data/t1973/rows/cut-base.jsonl, 36 rows).
Check: `ttp detach --check $TTP_RUN_DIR/cut1973base.rc`.

Next: post 'ROWS extra words (2 of 3)' (voice, note-voice.txt), '(3 of 3)' (plain, note-plain.txt), the cause and
stop-option note; summarise cut-base.jsonl into `cuttable1973.txt`; milestone receipt
`ttp obligation receipt o954 "<evidence>" --milestone extra-words-times-and-stop-options` (due 09:00 PST), then the
o954 receipt; clean /home/smarton/fasth3/data/t1973/part; result.json with cells transcripts, plain-twin, cause,
stop-options and the chat `message`.

## State 07:32 PST 12-16 (after the 6th compaction)
- Posted on the task's record (progress.md): 06:54 first rows; 07:23 voice clips (2 of 3) and plain twins (3 of 3) (their text
  says 07:27 / 07:29 PST: written before the clock was read, 4-6 min ahead); 07:24 the cause (with the correction to note 3's
  header); 07:26 stop options with cost; 07:26 word times, voice and plain twins (tmp/note6.txt, tmp/note7.txt).
- Cut recipe (cut1973.py, Whisper base): 35 of 36 clips keep the full line and no other word (strict table 34 of 36),
  1.38 s a clip on 4 CPU threads; miss p-short-f4-s43 (no pause, nothing cut). Table: cuttable1973.txt.
- Running detached (both CPU only on yyz2-c31u02, rc files in the run folder):
  1. cut1973tiny: the same recipe with Whisper tiny -> /home/smarton/fasth3/data/t1973/rows/cut-tiny.jsonl;
     table: python3 cuttable1973.py <that file>.
  2. ref1973 (coordinator update 07:28 PST): words of the reference sample among the extra words under Whisper medium,
     base and tiny: task #1966's 12 voice clips at 4 forwards (card's file, hybrid), its 6 plain clips of job 051
     (chance level), the 12 voice clips at 8 forwards (card: t1966 stage/wav; hybrid: job 033) and my 18 near plain
     twins. Scripts refwords1973.py, listref1973.tsv, stageref1973.sh; rows -> data/t1973/rows/ref.jsonl;
     table: python3 reftable1973.py <rows> --words.
  Medium counts by task #1966: 4 forwards card 1 word in 1 of 6 clips, hybrid 0 of 6; 8 forwards card 7 words in 4 of 6
  (3 content words), hybrid 1 of 6; plain 4 forwards card 1 / 1 / 0, hybrid 0 / 0 / 0.
- Next: read both tables; post one note 'ROWS extra words: reference-sample words under base and tiny' with the one-line
  verdict (holds or counting effect); milestone receipt `ttp obligation receipt o954 "..." --milestone
  extra-words-times-and-stop-options` (due 09:00 PST); the o954 milestone card-file-plain-seeds-42-45-47 is task #1966's;
  result.json with cells transcripts, plain-twin, cause, stop-options and the chat message.
- Outside writes: blx04 /home/smarton/fasth3/data/t1973 (ledger #11065); yyz2-c31u02
  /mnt/raid/smarton/fasth3-t1735/t1973 (ledger #11068; now also copies of task #1966's 18 + 6 tracks under t1966/).

## State 07:35 PST (after the 7th compaction)
- Tiny-model cut read (`/home/smarton/fasth3/data/t1973/rows/cut-tiny.jsonl`, table `cuttable1973-tiny.txt`): same kept spans as base on all 36 clips;
  strict table voice 18 of 18, plain 16 of 18 (misses p-short-f4-s43, no pause; p-short-f4-s44 only by the detector threshold, 0.17 s);
  by words 35 of 36; 0.71 s a clip (0.52-1.41), host load about 54.
- Job `ref1973` (reference-sample words under medium, base, tiny; 48 tracks) runs detached: check
  `tt-project/harness/bin/ttp detach --check $TTP_RUN_DIR/ref1973.rc`; rows land in `/home/smarton/fasth3/data/t1973/rows/ref.jsonl`.
- Draft of the chat message: `tmp/message.txt` (needs the recount verdict and the tiny result).
- Next: read `python3 reftable1973.py /home/smarton/fasth3/data/t1973/rows/ref.jsonl --words > reftable1973.txt`, post the recount note,
  finish the message, obligation receipt for milestone extra-words-times-and-stop-options (due 09:00 PST), result.json.

## State 07:45 PST (run 7919, after the 07:37 PST update)

- Recount of reference-sample words: done. Job ref1973 ended rc 0 (144 rows, `/home/smarton/fasth3/data/t1973/rows/ref.jsonl`);
  table `reftable1973.txt`; note 'ROWS reference-sample words recount' posted 07:42 PST (its text carries 07:47 PST, a slip of my clock read; text: `tmp/note8.txt`).
  Result: 'nearly gone at 4 forwards' is in part a counting effect of Whisper medium. Content words of the sample in 6 voice
  clips, medium / base / tiny: card 0 / 2 / 1 at 4 forwards, 3 / 3 / 3 at 8; hybrid 0 / 1 / 2 at 4, 0 / 0 / 0 at 8; 0 in all 24
  plain clips under every model. Small words (a, by, in, with) are at chance. All 4-forward hits are on seed 46.
- 07:37 PST update: task #1966 renders the two untested candidates of stop option (c); this task sends no device job and its
  follow-up for that test is dropped. For task #1966's reads: the line is now a parameter of the readers (`LINE1973` in the
  environment; default the 11-word line; found = 7 of 11 scaled, full = all but one), and `readfolder1973.sh FOLDER NAME OUTDIR
  PROMPT.txt [threads] [base|tiny]` reads a folder of tracks in one command (words, stretches between pauses, cut recipe, the
  three tables). The command lines with what each prints: `tmp/commands.txt` (note 'COMMANDS readers').
  Check: the cut tables of the 36 clips come out unchanged from the changed scripts; test read `rf1973` of two tracks through
  the wrapper with LINE1973 set to the 11-word line (rows under `/home/smarton/fasth3/data/t1973/rows/rf-test/`).
- Hand-off: `python3 tt-project/t1973/tmp/result1973.py $TTP_RUN_DIR` (message `tmp/message.txt`, now with part 5 on the recount).

- 07:46 PST: wrapper test `rf1973` (readfolder1973.sh on 2 of my clips, tiny) ended rc 0; its words, seg and cut rows equal my earlier rows of hv-long-f4-s43 and hv-long-f8-s46 (output: /home/smarton/fasth3/data/t1973/rows/rf-test/). The scaled thresholds of a 22-word line are untested.
- Left: nothing but the hand-off (note 'COMMANDS readers', commit, obligation progress, result.json).
- 07:47 PST: note 'COMMANDS readers' posted (text: tmp/commands.txt, 3,940 chars).
