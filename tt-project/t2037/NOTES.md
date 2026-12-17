# Task 2037: silence cue after the quoted line (Flash, text and voice forms, seeds 42-44)

State at 19:01 PST 12-16 (run 8241).

Done
- Pass line written first: PASSLINE.md (commit 83cbd6bb6142).
- Driver drive2037.py: task 2003's driver with a second arm `<base>_cue` (same noise, prompt with the cue
  "After saying this he stops talking and stays silent, smiling, until the end." after the quoted line).
- Lane (yyz2-c21u08) staged by stage2037.sh: tree-44077ab2fda3, t2037/{in,job,job.env}; runner run2037-box.sh.
- blx04 data folder /home/smarton/fasth3/data/t2037 (tree-44077ab2fda3, job/). Machine changes 11253, 11254.
- Text form: broker job 373 on yyz2-c21u08 sent 19:00 PST (tag text-1, detach name t2037-text, behind jobs 372, 368).
  Outputs on the lane: /mnt/raid/smarton/fasth3-c21u08/t2037/out/text/{at,at_cue}/s{42,43,44}/ and results.jsonl.

Next
1. Voice form on blx04 after 19:45 PST: job2037.sh (from task 2003's job2003.sh, form voice = ref2va, arm a2),
   own blx04-submit.sh copy, spec with the `# blx04 reason:` line, device-lint, FASTH3_BLX04_REASON.
2. Text job: `tt-project/harness/templates/broker-box/send.sh probe yyz2-c21u08 2037 text-1`; exit 7 = send again
   with tag text-2 (the driver goes on from its done files).
3. Per clip: wav, mp4, stills at 6, 8, 9.5 s; equal noise shas plain against cue; task 2003's readers
   (words after the line, line understood, likeness, clipped samples, LUFS) on a CPU host that is up.
4. ROWS.md here, wav pairs in /home/smarton/fasth3/private/audio-flash/t2037-cue/, `ttp note "ROWS cue: ..."`,
   note to sulphur, obligation o1112 receipt, result.json.

## State 19:10 PST 12-16 (run 8241)
- Text form DONE: broker job 373 on yyz2-c21u08 (tag text-1), rc 0, 170 s, 6 clips + 2 warm clips. Files:
  yyz2-c21u08:/mnt/raid/smarton/fasth3-c21u08/t2037/out/text/{at,at_cue}/s{42,43,44}/{audio.npy,audio.wav,frames.yuv,lat}.
  The lane encoded the new prompt (text encoder loaded from its device cache; plain 76 tokens, cue 92 tokens).
  Same noise checked: video/audio/cond_anchor shas equal per seed, hooked True, cue arm drawn_as at.
  Peaks: at 0.837 / 0.999 / 0.826, at_cue 0.846 / 1.0 / 0.673 (seed 43 with the cue reaches full scale).
- Voice form: detached chain t2037-voice (chain2037.sh voice 1797479100) submits on blx04 at/after 19:45 PST.
  Log: tt-project/state/runs/8241/t2037-voice.log, rc file t2037-voice.rc; box files /home/smarton/fasth3/data/t2037/out/voice.
- Reader host: yyz2-c31u02:/mnt/raid/smarton/fasth3-t1735 (venv, dl-whisper, dl-ecapa, t2003/read2003b.py). CPU only.
  Usage: T2003_LINE="The quick delivery arrives on Tuesday morning before the market opens." venv/bin/python -I
  t2003/read2003b.py <t1735 dir> <voice.wav> <out.jsonl> <label>=<npy> ...
- Next: collect2037.sh (copy audio of the clips to yyz2-c31u02:/mnt/raid/smarton/fasth3-t1735/t2037/in, read,
  metrics, mp4 + stills at 6/8/9.5 s), rows2037.py (table and verdict by PASSLINE.md), ROWS notes, wav pairs to
  /home/smarton/fasth3/private/audio-flash/t2037-cue, note to sulphur, obligation o1112 receipt (due 21:00 PST).

## State 19:22 PST 12-16 (run 8241 handed off `waiting`)

Done:
- Text form rendered (lane job 373), collected, read, judged: MISS (s43 cue 7 extra / 0.36, s44 cue 8 extra / 0.27; s42 cue
  1 extra / 0.91). Table, transcripts, picture lines: `ROWS.md` (commit 497a61f2caba). `ROWS cue: text form` note posted.
  Since condition 1 of PASSLINE.md fails on the text form, the cue is a MISS whatever the voice form gives.
- Machine change entries: 11253 (blx04 folders), 11254 (lane folders), 11259 (yyz2-c31u02 folder).
- Obligation o1112: progress recorded 19:16 PST. The receipt is still owed (after the voice rows).

Running detached (both write into run folder /home/smarton/fasth3/tt-metal/tt-project/state/runs/8241):
- `t2037-voice` = `chain2037.sh voice 1797479100`: submits the voice job through blx04's broker at 19:45 PST (up to 3 tries),
  reports each try with `ttp progress report`. Box files: /home/smarton/fasth3/data/t2037/{chain.log,chain-steps.log,out/voice}.
- `t2037-voicecollect` = `collect-voice2037.sh <run 8241>`: waits for the chain's rc, checks the noise shas of each pair, makes
  mp4 / wav / npy / stills in /home/smarton/fasth3/private/audio-flash/t2037-cue/voice, reads them on yyz2-c31u02
  (read2037.sh voice), metrics on blx04, then writes /home/smarton/fasth3/private/audio-flash/t2037-cue/rows-all.md
  (rows2037.py, both forms, with VERDICT and ROWSJSON lines).

Next step (the wake), in order:
1. `cut -c1-400 /home/smarton/fasth3/tt-metal/tt-project/state/runs/8241/t2037-voicecollect.log` : the `COLLECT noise` lines
   must say `same True hooked True/True drawn_as a2` for 42, 43, 44; `COLLECT clips done 6 of 6`; the `| voice` rows; VERDICT.
   If the job failed: last 20 lines of t2037-voice.log and of the broker job's log, first error line, then one more try only
   if it was the box (users first), else name voice-s42..44 in `cells_unrunnable`.
2. Blx04 job id and seconds: /home/smarton/fasth3/data/t2037/chain-steps.log; check `tt-project/harness/bin/fasth3-box-hours
   report | grep 2037` has the blx04 line (else `fasth3-box-hours add blx04 t2037 <seconds> "Flash voice form, cue pair, 6 clips"`).
3. Picture lines: view the six `voice/voice-s4N-<plain|cue>-stills.jpg` strips (2 / 6 / 8 / 9.5 s): mouth still after the line?
4. Fill the voice section of `ROWS.md` (table rows from rows-all.md, transcripts, picture lines, likeness against 0.52,
   task 2003's voice rows: s42 0 extra / 1.0 / 0.529, s43 ~28 extra / 0.0 / 0.584, s44 26 extra / 0.0 / 0.570), final verdict;
   tp-commit. `ttp note "ROWS cue: voice form ..."`.
5. `ttp note --to sulphur "... [Authored by AI]"` under 4,000 chars: verdict MISS by the line written first, per-seed rows of
   both forms, nothing changes on serving (no cue to append); keep the note id.
6. `ttp obligation receipt o1112 "<ROWS.md commit, note id>"` (due 21:00 PST 12-16).
7. `tp-commit --check`; result.json: done, `message` for the chat (verdict, rows of both forms, PST, links, no AI tag),
   `cells` text-s42..44 and voice-s42..44, artifacts (ROWS.md, wav folder, lane job 373, blx04 job id, note id), `no_push`.

## State 19:35 PST 12-16 (run 8265, woken by the coordinator's ledger update; handed off `waiting` again)
- Update done: machine change 11265 (blx04 data folder /home/smarton/fasth3/data/t2037, undo `rm -rf`, ends 12-23 08:00 PST);
  /tmp/t2037-rows-text.md and .err removed. No other file of this task lies outside the task folder, the data folder,
  /home/smarton/fasth3/private/audio-flash/t2037-cue and the lane / reader folders of entries 11254 and 11259.
- metrics2037.py here is a copy of the metric script the collect step calls (/tmp/t2003x/m.py, task 2003's: clipped samples,
  LUFS), kept so the rows can be redone if /tmp is cleaned. If the collect step fails on a missing /tmp/t2003x/m.py, run
  metrics2037.py by hand the same way (see collect-voice2037.sh line with `$M`).
- Both detached jobs of run 8241 still run (pids 3663986 chain, 718955 collect); the chain submits at 19:45 PST.
  Expected: clips and rows-all.md about 20:00 PST, at the latest 20:25 PST (3 tries only after exit 7).
- Next step unchanged: the 7 steps of 'State 19:22 PST 12-16' above. Hand-off also: `tp-commit --check`, no /tmp scratch left.

## State 20:03 PST 12-16 (run 8275): finished, verdict MISS
- Voice form ran: blx04 broker job 266, exit 0, 242 s from submit to end (ended 19:49 PST); collect wrote rows-all.md.
- Verdict by PASSLINE.md: MISS on both forms. Text: seeds 43 and 44 with the cue outside the line (7 and 8 invented words,
  understood 0.36 / 0.27). Voice: likeness with the cue 0.471 / 0.465 / 0.479 (bar 0.52); words inside the line by the reader
  on all three seeds.
- Extra checks of this run (CPU on yyz2-c31u02, outputs in the wav folder): span2037.py (likeness at equal span length: the
  shorter span does not explain the drop, but 4 s windows inside one plain clip spread 0.47 to 0.59), gap2037.py and
  open2037.py (speech-level sound the whole-clip reader gives no word for: voice-s44-cue 3.1 s after the line, 12 words when
  read alone, so seed 44 is not cured; voice-s42-plain 4.9 s of babble before its line, so task 2003's clean seed 42 is clean
  only in the words the reader keeps).
- ROWS.md is complete (both forms, the unread-sound section, the verdict). Notes: `ROWS cue:` per form, the note to sulphur
  (nothing changes on serving), obligation o1112 receipt. Nothing of this task runs; no device job is open.
- Follow-up named in the hand-off: a reader column for speech-level seconds with no heard word, and task 2003's rows read again with it.
