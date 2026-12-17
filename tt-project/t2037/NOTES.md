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
