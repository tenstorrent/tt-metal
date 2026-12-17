# t2077 notes (CPU sound scores)
State at 13:25 PST 12-17 (run 8454).
- Done, rows in /home/smarton/fasth3/private/t2077-sound-scores/: rows-loud, rows-dnsmos, rows-nisqa (96 clips each); rows-spk (8 voice clips
  + anchors, with per-stretch cosines); rows-spk-floor (46 clips that were given no voice, cosine to voice.wav). FIRST note sent.
- Running: detached `t2077-sync` (run-sync.sh, inv-sync.tsv, 54 clips, about 80 s a clip, started 13:03 PST, expected end about 14:15 PST).
  Log tt-project/state/runs/8454/t2077-sync.log ends with "== finished all". Check:
  `tt-project/harness/bin/ttp detach --check tt-project/state/runs/8454/t2077-sync.rc`. Resume-safe: rerun run-sync.sh, done labels are skipped
  (remove a half-made sync-work/<label> folder first: sync_clip refuses an existing one).
- Merge: `cd /tmp && /home/smarton/fasth3/data/t2077/venv/bin/python -I tt-project/t2077/table2077.py` writes table.csv, table.json, table.txt,
  summary.json and SHA256SUMS (tested on partial sync rows). It reads tt-project/t2077/look.json if present (look notes, to write).
- Look, quality predictor (done; private pngs in /home/smarton/fasth3/data/t2077/look/): lowest scores overall are the coffee clips (no speech:
  outside what DNSMOS / NISQA were validated on). Among clips with 3 s of speech or more: DNSMOS OVRL lowest master-console-momo-s42 2.21
  (spectrogram: clean harmonics, dark pauses, a steady low band under 500 Hz, 3 s near silence at the end; no visible hiss), highest
  master-erosmax-web-mallow-s43 3.42 (visible haze in the 2.3-3.0 s pause); NISQA highest master-erosmax-fast-mallow-s42 4.59 (same scene,
  darker pauses). DNSMOS OVRL against NISQA MOS on speech clips: r 0.52. NISQA follows what is seen there; DNSMOS's order does not simply
  follow the visible noise floor.
- Look, lip sync (to do after the run): `fasth3-cpu venv/bin/python -I tt-project/t2077/looksync2077.py /home/smarton/fasth3/data/t2077/look/sync-crops.png`,
  read the sheet: which scenes S3FD tracked, human or cartoon. So far: 6 t2058 voice clips tracked (254 frames each, LSE-D 7.2-9.2, LSE-C 5.8-7.9);
  both extra clips (cartoon hedgehog) "no track".
- Speaker cosine to the given voice: t2058 dense 0.646 / 0.538 / 0.486, sparse 0.657 / 0.589 / 0.597; extra control 0.015, coarse 0.047 (every
  stretch at the level of clips given no voice). Anchors: reference half against half 0.765; other speakers 0.108 / 0.114 / 0.186; clips given
  no voice -0.17 to 0.17.
- Extra clips loudness: raw sound control -9.2, coarse -9.0 LUFS; FFmpeg R128 on the mp4s -9.3 / -9.1, console hedgehog s42 -17.1 (owner's
  agent read -9.2 / -9.1 / -17.0).
- Left: sync look; look.json; merge; `ttp note "ROWS: ..."`; `ttp note --to ltx-rt-mac`; `ttp obligation receipt o1134`; result.json with
  `message` (table, no AI tag, no verdict), `cells`, `no_push`. No words column (coordinator update 12:55 PST).
- Arm meanings: in table2077.py (ARMS, ARM_NOTES).
- Found 13:20 PST: on the momo and streamer clips Silero VAD marks only 1-6 s of the 10 s as speech and the rest reads -16 to -35 dBFS
  (flrq), far above the 10th-percentile floor (-50 to -75). So flrq is no hiss floor there. At the wake, once the sync run is over (one
  scoring process of mine at a time): print the VAD stretches and the 0.5 s level envelope of master-console-momo-s42 and set them beside
  look/spec-console-momo-s42.png, to say whether the VAD misses voice or the scene has other sound; put one line in look.json.
- look.json (quality-predictor and loudness-noise lines) is written; add "lip-sync" and "speaker-similarity" lines after the crop sheet.
- Chat reply rule: the message answers in its first sentence (replies over 800 characters are checked for it).
