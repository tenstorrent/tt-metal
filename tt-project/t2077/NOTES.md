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

## State at 13:24 PST (run 8454)

- The first lip-sync run (t2077-sync) ended at 14 rows: it skipped the 40 calibration rows, whose inventory lines had the mp4 in the audio
  column and "-" as video. inv-sync.tsv is fixed (video = the mp4) and now has 57 rows: 6 t2058 voice, 2 extra, 6 t2058 refpic (all done),
  then 43 calibration: momo 10, t2062 srv 3, hedgehog 10, mallow 10, coffee 10.
- Second run: `ttp detach t2077-sync2` (pid 2806924), log state/runs/8454/t2077-sync2.log, rc file state/runs/8454/t2077-sync2.rc,
  about 80 s a clip, expected end about 14:20 PST. Check: `ttp detach --check .../8454/t2077-sync2.rc`.
- Face-crop sheet of the 14 done rows read (look/sync-crops-14.png): the 12 t2058 clips track a human man, the 2 extras have no track.
  look.json has the lip-sync and speaker-similarity lines for these; add the calibration lines after the second run.
- At the wake: rows-sync.jsonl must have 57 rows (a failed clip: remove its sync-work/<label> folder, rerun run-sync.sh under the cap);
  `fasth3-cpu $V -I looksync2077.py look/sync-crops.png` and read it (which calibration scenes have a human face track); the VAD check on
  master-console-momo-s42; finish look.json; table2077.py; ROWS note; note to ltx-rt-mac; o1134 receipt; result.json (message, cells, no_push).

## State at 14:10 PST (run 8464)

- Second lip-sync run ended rc 0 with all 57 rows. Crop sheet look/sync-crops.png read: momo tracks on every model, coffee tracks on
  ErosMax web (no speech), Console coffee / hedgehog / mallow have no track. VAD check on master-console-momo-s42 done (in look.json).
- inv-sync.tsv now has 76 rows: 19 added (t2062 fast31a / e41 / e51 seeds 42-44, erosmax-fast momo 42-46, mystic momo 42-46).
  Third run: `ttp detach t2077-sync3` (pid 2450561), started 14:05:55 PST, log state/runs/8464/t2077-sync3.log, rc file
  state/runs/8464/t2077-sync3.rc, expected end about 14:30 PST. Check: `ttp detach --check .../8464/t2077-sync3.rc`.
- Left after it ends: rows-sync.jsonl has 76 rows; `fasth3-cpu $V -I looksync2077.py look/sync-crops.png` and read the 19 new crops; one
  look.json line for them; table2077.py; commit look.json and NOTES.md (tp-commit); `ttp note "ROWS: ..."`; `ttp note --to ltx-rt-mac`;
  `ttp obligation receipt o1134`; result.json (message = table, no AI tag, no verdict; cells; no_push). No words column.

## State at 14:16 PST (run 8464, after its 2nd compaction)
- Delivery scripts (new this run): `msg2077.py` (short table lines), `deliver2077.py` (writes message.txt, rows-note.txt and
  mac-note.txt to /home/smarton/fasth3/data/t2077/out; the ltx-rt-mac note stays under 4,000 characters) and `handoff2077.py <result.json> <mac note id> <sent|...>`
  (writes the hand-off; `@MACNOTE@` in message.txt is replaced by the note id). All run as
  `cd /tmp && /home/smarton/fasth3/data/t2077/venv/bin/python -I /home/smarton/fasth3/tt-metal/tt-project/t2077/<script>`.
- Order of the last steps once `t2077-sync3` has ended with 76 rows in rows-sync.jsonl: crop sheet (`looksync2077.py`) and one
  look.json lip-sync line for the 19 new rows; `table2077.py`; `deliver2077.py`; tp-commit; `ttp note "$(cat out/rows-note.txt)"`;
  `ttp note --to ltx-rt-mac "$(cat out/mac-note.txt)"`; `ttp obligation receipt o1134`; `handoff2077.py`.
- Coordinator update 14:13 PST (inv-sync.tsv and run-sync.sh uncommitted): both were already committed (0bb6b07036e6); acked.

## State at 14:25 PST (run 8464, after its 3rd compaction)

- `t2077-sync3` ended rc 0 at 14:18 PST: rows-sync.jsonl has 76 rows (49 with a face track). The 19 new rows all track; crop sheet
  `/home/smarton/fasth3/data/t2077/look/sync-crops.png` read; look.json has their line.
- Table rebuilt (`table2077.py`): /home/smarton/fasth3/private/t2077-sound-scores/ table.txt, table.csv, table.json, summary.json,
  SHA256SUMS (`sha256sum -c` all OK).
- Delivery texts rebuilt (`deliver2077.py`) in /home/smarton/fasth3/data/t2077/out/: message.txt (10073 chars, `@MACNOTE@` placeholder),
  rows-note.txt (6961), mac-note.txt (3345).
- Left, in order: `ttp note "$(cat out/rows-note.txt)"`; `ttp note --to ltx-rt-mac "$(cat out/mac-note.txt)"` (keep the id it prints);
  `ttp obligation receipt o1134 "<paths, sha256, note ids>"`; `handoff2077.py <run dir>/result.json <mac note id> sent`;
  `tp-commit --check`.

## Delivered at 14:32 PST (run 8464)

- ROWS note sent (`ttp note`, in run 8464's progress.md).
- Note to ltx-rt-mac filed as 6bceaaa905feaaa6 (`ttp note --to ltx-rt-mac@Steve-Martons-Mac`; plain `--to ltx-rt-mac` is refused as an
  unknown project on this machine). It waits for the Mac's daemon; `ttp note --status 6bceaaa905feaaa6` shows whether it was read.
- Receipt on obligation o1134 recorded.
- Hand-off written with `handoff2077.py <run dir>/result.json 6bceaaa905feaaa6 sent` (status done, the table as `message`, no_push).
- Nothing left for this task.
