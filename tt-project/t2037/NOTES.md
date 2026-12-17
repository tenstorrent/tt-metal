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
