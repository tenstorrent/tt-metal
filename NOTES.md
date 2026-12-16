# t1942 NOTES (20:30 PST 12-15)
- Done: FIRST note, ROWS-0 to sulphur (reply note 0a4054e702602994: lowest commit b660986d6069, warm key d57307c1cdd5, tip c43101b15110; 54bc1bd94258 lacks both), box note 20:28.
- Box: blx04 only (guest builds differ from tip by 7 ttnn/tt_metal files, no ErosMax dit-cache leaves). Chain c1 (run 7743, pid 3525560, log state/runs/7743/chain1942.log) waits at `ttp occupancy --wait` (live stream since 20:01).
- Kit: tt-project/t1942 (copied to /home/smarton/fasth3/data/t1942/job). Arms: plain p83 (8+3, f302's cell), p32 (3+2); voice v1 (one pass), vs (3+2 split keys as h3.py sends, warm key set). No vs83 arm: with SPLIT_VOICE on serving sends the split recipe (2+2/3+2), not 8+3.
- Rows land in /home/smarton/fasth3/data/t1942/out/c1/{plain,voice}/rows.jsonl; steps log data/t1942/chain-steps.log.
- Next: when chain-steps.log shows the first job, note the box + start time; after each job `bin/fasth3-box-hours add blx04 1942 <s> <what>`; then fasth3_ab.py table --reconcile, quality reads (ECAPA voice match, sound, frames, brightness 8/24/120, flicker, background stability, accuracy parts 1-3), sheet under /home/smarton/fasth3/private/, ROWS notes, hand sulphur via ttp note --reply 6787fa22d24ca837, o951 progress every 2 h (last 20:28), receipt at the end.

## State 21:00 PST 12-15 (clock of the harness; box clock UTC = PST + 8 h)
- blx04 gate opened 20:51 PST (stream ended ~20:47, quiet window to 20:51); chain chain1942b (gate poll 30 s) sent job 947 (plain p83+p32) 20:51:45.
  Rows: /home/smarton/fasth3/data/t1942/out/c1/{plain,voice}/rows.jsonl; chain log tt-project/state/runs/7754/chain1942b.log.
- c21u08 fallback prepared: /mnt/raid/smarton/fasth3-c21u08/t1942 (stage-build.sh: copy of task 1936's kit, raw v1t hard-linked
  at /mnt/raid/smarton/fasth3-t1942/v1t.safetensors, kernel cache copy). Leaf build = `chain1942c.sh <name> build:bash,<QB>/bin/job1942c.sh,build,build,c21b.env:8:leaf`
  (c21/chain1942c.sh; state in data/t1942/c21/broker). Proof arms there still need run1942c.sh (not written): build a29b7b89691c lacks the
  two close-time fixes of 91b739f8f40b (pinned-memory cache, dispatch_s terminate); tree = tip c43101b15110.
- Send the c21u08 build jobs after 21:15 PST unless the blx04 chain is in its last job; tt-buddy line (note 00da0127ed5044f1) when c21u08's
  device is no longer needed; remove c21u08 weights (v1t link, leaf, t1942 folder) right after the rows, ROWS note with df before/after (219 G free before).
- Obligation o951: progress due by 22:28 PST.

## State 21:00 PST 12-16 (run 7754)
- blx04 job 947 (plain, 20:52:13-20:55:22 PST): p83 15.45/15.14 s (mean 15.3), p32 8.76/8.83 s (8.8), 0 warm misses; clips in /home/smarton/fasth3/data/t1942/out/plain/plain/. First-row ROWS note posted.
- Voice job (v1, vs) is next in chain1942b: the broker's post-job health gate held the submit for a few minutes; chain polls every 30 s. Check: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7754/chain1942b.rc`; rows in /home/smarton/fasth3/data/t1942/out/c1/voice/rows.jsonl (or out/voice/...).
- c21build starts 21:15 PST only if the voice step was not yet submitted on blx04.
- Next: read voice rows, quality reads, ROWS notes, sulphur hand-off, c21u08 cleanup (ledger #10902), o951 progress by 22:28 PST.

## State 21:20 PST 12-15 (run 7760)
- Jobs 947 (plain, 190 s) and 951 (voice male3, 290 s) done, box-hours recorded. Seconds: vs 8.80 = p32 8.80; v1 17.55; p83 15.3. ROWS-0..3 posted; hand-over to sulphur sent 21:18 (note 58dd7aeb972d728a, in reply to 6787fa22d24ca837).
- male3 voice is not heard in any arm (woman prompt): control level. Fair read = voice B job, chain1942v (run 7760, log chain.log in data/t1942), waits for a blx04 gap (live stream). Clips land under data/t1942/out/vb/ (check real path); then ECAPA with a RULE addendum for voice B (keeps: span >= ~0.32 and >= 0.20 above twin), rows1942.py prep/table, pic1942.py, ROWS note, box-hours.
- bg1942 (run 7760): bgstab pairs v1->vs and p83->p32 into data/t1942/rows/bg/bg.jsonl, waits on fasth3-cpu occupancy gate.
- Still to do: diff videos (t1923/diff1923.sh pattern), sheet under /home/smarton/fasth3/private/, reconcile + gap rows, o951 progress by 22:28 PST then receipt, result.json (no_push, cells plain-split, voice-1pass, voice-split).

## State 21:55 PST 12-15 (run 7765): DONE
- Voice B job 956 done: vs 8.85 s = p32 8.80 (+0.05), v1 17.63 s vs p83 15.3. Voice not followed in any arm (span 0.0-0.1, male3 same); C not worse than B. Picture rows, bgstab (C/B swim 0.73-0.89), diff videos, sheet done: /home/smarton/fasth3/private/erosmax-fast-voice-split/. ROWS-4 and sulphur update (1884be0e7a1171e5) posted; box-hours added.
- rows1942.py is voice-B capable (VOICE_NAME, VOICE_DIR, VOICE_WAV); pic/bgstab run with /home/smarton/fasth3/tt-metal/python_env/bin/python (has cv2, PIL, scipy).
