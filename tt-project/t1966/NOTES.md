# Task 1966 notes (run 7893, times PST)
Job 2 of the voice bug: card's ref2va file (10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix, 40.2 GB, task 1952 cache) on blx04,
voice B + first + last, one pass, 8 forwards, prompts long/short, seeds 43/46/44 (6 clips), settings of job 1 (#1964).
- Chain: t1966-chain (state /home/smarton/fasth3/data/t1966/cf.state, log chain.log), job 037 submitted 13:42 PST 12-16.
- Out: /home/smarton/fasth3/data/t1966/out/cf/voice8 (rows.jsonl, audio-*.npy, clip-*.mp4).
- Next: bash t1966/stage-measure1966.sh (detached under ttp lock --cpu yyz2-c31u02), then table1966.py, 'ROWS card file' note.
- Job 1 (hybrid) rows: t1964/rows1964.jsonl, whose1964.jsonl.

## 12-16 PST status (run 7898)
- Job 2 (card file, blx04 job 037) done and measured: ROWS-card-file.txt, rows1966.jsonl, table1966.py. Card file 3 of 3 voice B at 0.30 on both prompts; hybrid short 3 of 3, long 1 of 3. 'ROWS card file' note posted.
- Job 3 (length job): kit in len/ (run1966l.sh, drive1966l.py, chain1966l.sh, env1966l.yaml, prompts, stage-measure1966l.sh, measure1966l.sh, table1966l.py), prompts3/. Staged to /home/smarton/fasth3/data/t1966l/job. Chain `chain1966l` detached (label len, 12 cells, length-15 last), waits at the blx04 broker (another FastH3 job holds the one place; submit retried every 30 s).
- Next: when state/runs/7898/chain1966l.rc exists: bash len/stage-measure1966l.sh (detached under ttp lock --cpu yyz2-c31u02), python3 len/table1966l.py data/t1966l/rows/out/rows.jsonl t1964/whose1964.jsonl len/rows1966l.jsonl, post 'ROWS length job' (say 'one clip per cell'), box-hours, ledger, tp-commit --check, result.json.

## Pass line for the picture read (12-16 PST, run 7906; written before any clip was opened, not to be rewritten)
The card's file is not worse than the hybrid on any of these rows beyond the spread between seeds, and shows no visible artifact.
Rows: luma fit (frames 0, 8, 24, 120, last; raw clips), sharpness of frames 0-24 as share of the picture's, hair- and edge-scale detail in the subject window, still-pixel flicker, last frame against the last picture, background stability.

## 12-16 06:55 PST (run 7917)
- Job A4 = broker job 049 (blx04, ended 06:47 PST rc 0): 9 clips, out/a4/card-voice4 (6) and out/a4/hybrid-voice4 (long, 3). Hybrid short at 4 forwards = job 033 (t1964 pj/voice8).
- Reads detached from run 7917: a4read (stage-a4.sh: whose1959 + read1966 on yyz2-c31u02 -> data/t1966/rows/a4/{out,read.jsonl,read.log}) and pic4 (stage-pic1966.sh voice4 -> data/t1966/pic/voice4, sheet /home/smarton/fasth3/private/t1966-card-file/voice4).
- Job P: chain1966b.sh (still running) retries every 30 s at the blx04 submit check ('held by a live stream'); state data/t1966/p.state.
- Coordinator order 06:49 PST: 'ROWS card file 4 forwards' leads with (a) words of the reference sample per clip, card against hybrid, quoted with where they sit, count of clips with any; (b) loudness per clip (LUFS, card minus hybrid) and peaks, and what makes the card quieter on the short prompt; then extra words; say whether the 11-word line is spoken in full. 'ROWS card file plain' must say per clip whether the prompt holds the spoken line, and keep P's sound files and Whisper word lists.
- Next: tables from rows/a4/read.jsonl; pic4 rows; post notes by 07:30 PST.

## Run 7922 (12-16, 06:55-07:05 PST)
- Posted 06:59 PST: 'ROWS card file 4 forwards' (tt-project/t1966/ROWS-card-file-4fwd.txt) and 'ROWS card pictures 4 forwards' (ROWS-card-pictures-4fwd.txt); receipt o954 milestone card-file-4fwd-and-pictures recorded. Headings say 07:10/07:15 PST; corrected by a note (true time 06:59).
- Key: ref-sample words card 1/6 clips (4 fwd), hybrid 0/6; card 2.3-3.4 dB quieter on short prompt (loudest block 3-4 dB lower, peaks equal, speech share equal); extra words card 4/6, hybrid 2/6; line in full 24/24; voice B card 6/6, hybrid long 0/3 short 3/3; pictures: card holds luma 6/6, hybrid dips on long s43/s44.
- loud1966.py committed (tp-commit 35dcfc559c6e). Data: data/t1966/rows/a4/loud.jsonl.
- Job P: chain1966b (pid 303063) retries blx04 submit every 30 s (refused: live stream, try 21 at 06:58 PST). Next when it ends (chain-steps.log gets a 'p try' line): stage clips to yyz2-c31u02 (stage-a4.sh pattern), sound read (read1966.py, keep wav + whisper lists for #1973), picture reads, post 'ROWS card file plain' (say whether each plain prompt holds the spoken line), receipt milestone card-file-plain-first-last (deadline 08:00 PST; post an honest update if late), then 'FACTS card file hand-over', length job (len/ chain1966l), box-hours for job 049, ledger, tp-commit --check, result.json (no_push).
## Job P picture read (12-16 07:20 PST, written before any clip is opened)
Same pass line as above, on plain first + last (no voice), card against hybrid, long prompt, seeds 43/46/44, 4 forwards: the card file is not worse than the hybrid on any row beyond the spread between seeds and shows no visible artifact.

## 07:40 PST 12-16 (run 7927)
- 'ROWS card file plain' posted 07:27, 'FACTS card file hand-over' posted 07:35 (FACTS-card-file-handover.txt); receipt card-file-plain-first-last recorded. Job P sound files kept in data/t1966/keep/plain4/ (#1973 told).
- Length job: old chain1966l was stopped (rc 137) before it submitted; relaunched as `chain1966l2` (same cells, tries 2), waiting for blx04's one FastH3 place. Next: when state/runs/7927/chain1966l2.rc exists, bash len/stage-measure1966l.sh, table1966l.py, post 'ROWS length job' ('one clip per cell'), box-hours, tp-commit --check, result.json.
- Open: plain job on seeds 42, 45, 47 proposed (not started).

## 07:45 PST 12-16 (run 7932): jobs Q and R, written before any new clip is opened
- Chain `chain1966c` (data/t1966/job): job Q = plain first + last, no voice, 4 forwards one pass, seeds 42/45/47, card then hybrid; plus voice B + first + last on the card file, long and short prompt, same seeds (order 6623). Job R = served 3 small + 1 full Euler (quality 'fast', PROMPT_KEYFRAMES=1; the stream form with 0 is not run) plain first + last on seeds 46, 43, card then hybrid; then the hybrid's voice twins (long prompt, 42/45/47), which Q had no room for.
- Pass line (unchanged, never rewritten): "The card's file is not worse than the hybrid on any of these rows beyond the spread between seeds, and shows no visible artifact." Added by order 6623: any 'ghost: yes' on a card clip is a fail of the card file for that job kind. Counts are given over six plain seeds (43/46/44 and 42/45/47) and six voice seeds, apart.
- Luma lines are read on raw clips; the serving host corrects them for users. A miss is reported with numbers, not as a verdict on A.
- Recipe labels: 4-forward one pass = served for text streams/quality high and for reference + voice jobs, NOT what users get for pictures-only fast; 3+1 Euler = what users get for quality 'fast' with pictures (998618dae9).
- Staging: out/q/, out/r/ under data/t1966; stage scripts stage-q.sh, stage-r.sh (written next), rows in data/t1966/rows, sheet in private/t1966-card-file/plain4b/.

## 12-16 08:20 PST (run 7947)
- Job Q = broker job 063 (blx04, ended 08:06:34 rc 0): out/q/{card-plain4,hybrid-plain4,card-voice4} (3+3+6 clips). Job R = broker job 065 queued at 08:06 behind sulphur's 064 (chain1966c waits; r.state).
- Reads detached from run 7947: q-sound (stage-q.sh -> data/t1966/rows/q/{out,readp.jsonl,readv.jsonl}), pic-q-plain (pairs-plain4b.tsv -> data/t1966/pic/plain4b, sheet private/t1966-card-file/plain4b), pic-q-voice (pairs-voice4b.tsv: hybrid slot = the card's plain twin of the same seed, card slot = card voice clip; ghost/dip/luma read only, not a hybrid comparison -> data/t1966/pic/voice4b, sheet .../voice4b).
- Next: table1966.py-style tables from the rows, ghost yes/no per clip from frames 24/120/last on the sheets, sample-word counts (readfolder1973/reftable1973 per run 7919 COMMANDS note), post 'ROWS card file plain 2' and 'ROWS card file voice 2' by 09:00 PST; then job R reads (stage for r clips), then 'ROWS line length test' needs the len job (59 done? check chain1966l2).

## 12-16 08:35 PST (run 7954)
- Posted 'ROWS card file plain 2' (08:29) and 'ROWS card file voice 2' (real time about 08:33; its header says 08:45 by mistake), receipts for card-file-plain-seeds-42-45-47 and card-file-voice-seeds-42-45-47. Files: ROWS-card-file-plain2.txt, ROWS-card-file-voice2.txt. Content-word counts: refq read (listref-q.tsv, stageref-q.sh) merged with data/t1973/rows/ref.jsonl, reftable1973.py --words.
- Job R (broker job 065, rc 0) reads detached from run 7954: rsound (stage-r.sh: list-r.tsv, whose + read1966p -> data/t1966/rows/r/{out,read.jsonl,readv.jsonl}), rpic1 (stage-pic1966.sh plain31, pairs-plain31.tsv -> data/t1966/pic/plain31, sheet private/t1966-card-file/plain31), rpic2 (voicer, pairs-voicer.tsv: hybrid slot = hybrid voice twin, card slot = card voice long clip of job Q -> data/t1966/pic/voicer). Next: read them, label rows with recipe (3 small + 1 full Euler for plain31, 4 forwards one pass for voice), post 'ROWS 3+1 Euler rows of seeds 46 and 43 on both files' note. Content words of the hybrid voice twins: add to a listref file and run refwords1973.py like stageref-q.sh.
- Job C (line length): chain1966d.sh (detached as chain1966d) -> run1966d.sh (copy of run1966b.sh with tag + frames fields; T1966_FRAMES env in drive1966.py, 145 frames = 6 s, rung check off then). One broker job, two stages: hybrid/voice/4 short:43/46/44 at 145 frames (folder hybrid-voice4-c1), line25 prompt (prompts/line25.txt, 25 words) at 243 frames (hybrid-voice4-c2). Rows via seg1973.py, refwords, whose, picture last-frame. Note 'ROWS line length test' by 10:00 PST, milestone line-length-test. Check a MISS row's kept span before calling it a miss.

## 12-16 08:55 PST (run 7962)
- Job R voice read: read1966p.py now skips tracks absent from a label's folder (plain and voice tracks sit in separate folders); readv rerun detached as `rv` (data on box t1966r/readv.jsonl).
- Job C = broker job 070 (rc 0, 08:37): out/c/hybrid-voice4-c1 (11-word line, 145 frames) and c2 (25-word line, 10 s). Reads: stage-c.sh detached as `cread` (readfolder1973 per folder, whose1959) -> data/t1966/rows/c/{c1,c2,out}; pictures: pairs-c.tsv (first slot = hybrid short 10 s twin from job 033, second slot = the C clip) via stage-pic1966.sh label linec -> data/t1966/pic/linec.
- Pass line for C (written before any clip is opened): c1 or c2 counts as stopping the filler when the seconds of speech-like sound outside the line fall below 1 s on 3 of 3 seeds, with the line spoken in full; otherwise it does not stop it. Voice B kept = 0.30 on the span.

## 12-16 08:46 PST (run 7962) state
- Committed 3975fa564002 (stage-c.sh, pairs-c.tsv, read1966p.py, drive1966.py, NOTES). stage-rv.sh new (uncommitted): voice-twin sound read rerun `rv2` (first `rv` failed: box copy of read1966p.py was stale).
- Picture rows read (plain31, voicer sheets frames 24/120 opened, none shows a ghost face; luma drops of -18..-32 at f120/f24 are background repaints: plain31-s43 hybrid, voicer s45 hybrid, s47 hybrid and card).
- Running: rv2 (readv -> data/t1966/rows/r/readv.jsonl), cread (job C words/segments/cut + whose), cpic (job C pictures -> data/t1966/pic/linec, sheets private/t1966-card-file/linec).
- Next: when all three rc exist, post 'ROWS card file 3 + 1 Euler and hybrid voice twins' (R) and 'ROWS line length test' (C, by 10:00 PST, receipt o954 milestone line-length-test), commit stage-rv.sh, tp-commit --check, box-hours for jobs 063/065/070 if missing.

## 12-16 09:15 PST (run 7964) done
- Posted 'ROWS card file 3 + 1 Euler and hybrid voice twins' 08:55 (ROWS-card-file-r.txt) and 'ROWS line length test' 09:10 (ROWS-line-length-test.txt, receipt o954 milestone line-length-test recorded). Commits 194e9f5c56c0 and the one after it.
- Job C: c2 (25 words, 10 s) stops the filler (0 s outside, line in full 3 of 3) but voice B 0.276/0.160/0.241 (0 of 3); c1 (6 s) voice B 0.411/0.335/0.381 (3 of 3), the reader's 1.7-1.9 s outside is the line's own tail after a pause, 0 extra words.
- Gaps: hybrid short-prompt voice twins at seeds 42/45/47 not rendered (loudness gap on the short prompt stays open). Content-word counts under medium/base/tiny not run for the 3 hybrid twins. Sheet label 'card' in pic/linec = the job C clip on the hybrid file, 'hybrid' = the 10 s short twin of job 033.
- Dropped: nothing left to run. No serving change, no_push.
