# Task 1898: the serving project's split-off voice rerun vr9 scored with ECAPA beside vr7's split-on rows

no_push: scores and table rows only. Read only, CPU only, no device job.

## Inputs (the serving project's, read only)
- vr9 (split off, workers 070 and 078): /home/smarton/sulphur/ltx-server/tt-project/state/runs/34175/vr9/ (rows.jsonl, clips/)
- vr7 (split on, worker 061; scored by task 1894): .../runs/34134/vr7/clips
- vr6 (split on, the same ltx-rt tree, serving release 8497ddc90eac; rows read by task 1889): .../runs/34025/vr6/clips
- voices: .../runs/33347/vr/in/{female,male}[0-6].wav (two speakers, 7 cuts each)

## Outputs (ours)
- /home/smarton/fasth3/data/t1898/ (ledger entry 10463 on blx04, ends 2026-12-21 07:53 PST): jobs.json, vr7.json, ctl.json,
  snd/*.wav, rows/pair-*.json, rows/ecapa.json, likeness1898.json, tables.md
- tt-project/t1898/prep1898.py (prep, control, table), STAGE-SECTION-vr9.md (the section added to the stage table)

## Calls (project root; D=/home/smarton/fasth3/data/t1898, PY=/home/smarton/fasth3/data/ecapa/venv/bin/python,
## S=/home/smarton/sulphur/ltx-server/tt-project/state/runs; each under tt-project/harness/bin/fasth3-cpu)
- `$PY -I tt-project/t1898/prep1898.py prep $S/34175/vr9 $S/33347/vr/in $S/34134/vr7/clips $D`
- `$PY -I tt-project/t1898/prep1898.py control $S/34025/vr6/clips $S/34134/vr7/clips $S/34175/vr9 $S/33347/vr/in $D`
- `HF_HUB_OFFLINE=1 $PY -I tt-project/t1886/rows1886.py ecapa $D/rows /home/smarton/fasth3/data/ecapa/dl-ecapa`
- `$PY -I tt-project/t1898/prep1898.py table $D`

## State (times from the output files)
- 07:56 PST prep done (22 jobs, 15 with a voice, 14 voices, 6 vr7 comparisons).
- 07:58 PST control done: vr6 video_189 = vr7 video_206 byte-equal (female6, seed 41, both split on); vr6 video_193 and
  vr7 video_209 (female0, seed 42, both split on) are not byte-equal (sound correlation 0.37, picture PSNR 20.4 dB);
  every vr9 clip differs from its vr7 and vr6 twin (sound correlation 0.36 to 0.55, picture PSNR 20 to 23.6 dB).
- 08:01 PST ECAPA done (524 pairs, rows/ecapa.json) and the table step done (likeness1898.json, tables.md: 7 tables).
- 08:09 PST STAGE-SECTION-vr9.md assembled from tables.md (first draft; not yet in the stage table).

## Results (span / whole likeness against the clip's own voice; line 0.68)
- LightX2V, split off: 216 female6 s41 0.464 / 0.469 (vr7 on 0.458, +0.006); 217 = 218 male0 s42 0.675 / 0.666 (on 0.692,
  -0.017); 219 female0 s42 0.511 / 0.519 (on 0.505 vr7, 0.491 vr6; +0.006, +0.020); 220 = 221 male1 s43 0.690 / 0.686
  (vr6 on 0.640, +0.050; picture check failed: hard cut, as vr6's 194); 222 female1 s43 0.525 / 0.532; 223 = 224 male2
  s44 0.628 / 0.638; 225 female2 s44 0.501 / 0.506. Other speaker -0.05 to 0.06, plain twins -0.03 to 0.15.
- ErosMax, split off: 230 male3 s42 -0.084; 231 male4 s43 0.179; 232 male5 s44 0.084; 233 female3 s42 0.151; 234 female4
  s43 0.286: none follows (male no higher than the plain twin).
- No vr9 clip is byte-equal to its split-on twin; repeats inside vr9 are byte-equal to their new-voice clip. By the PERF
  lines' mp4_md5 two split-on runs also differ at male0 s42 (vr6 191 0dfc9edb, vr7 207 ed16afba, second job in both),
  and vr9's first job shows `h3_audio_enc ev=reload` (1.18 s) where vr7's and vr6's do not: the files cannot lay the
  difference on the split.
- Sound: 0 clipped samples in all 22 clips; LightX2V voice clips -18.8 to -18.3 dBFS RMS against -14.7 to -13.2 plain.
- Seconds (the serving project's own): LightX2V new voice 13.13-13.56 s, repeat 12.41-12.51 s, plain 12.15 / 12.53 s;
  vr7 split on new 12.45 / 12.60 s; ErosMax voice 17.99-18.04 s against 16.98-17.04 s plain.
- A plain twin exists (LightX2V s42-44, ErosMax s41-44); no second speaker of the same sex.

## Done after the results
- 08:12 PST the section is in /home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md before `## Twin check`, heading
  `#### State 08:14 PST 12-14: vr9's 15 served voice clips with the split off scored for voice likeness, beside vr7's
  split-on rows (task 1898; read only, no job of ours)`; its copy is STAGE-SECTION-vr9.md.
- 08:13 PST reply to the serving project sent: note 2b7451171ea1ba15 (text: reply-sulphur.txt).
- 08:14 PST the `ROWS served voice likeness split off:` note sent (text: rows-note.txt).
- Found at 08:10 PST: the serving project's `clips` folders of vr6, vr7 and vr9 were emptied at 08:06:23 PST, all in the
  same second, not by this task (its reads ended 08:01 PST; its only command at that second read rows.jsonl). The picture
  and byte comparisons cannot be redone from those folders; our extracted tracks are in /home/smarton/fasth3/data/t1898/snd.
- vr6's video_191 row: the request failed on the serving side (no clip saved); only its worker's mp4_md5 line exists.

- 08:16 PST result.json written in the run folder (run 7410): status done, cells rows-read, ecapa, control, sound, table,
  note-sulphur; no_push; two proposed follow-ups (split on against off from one worker start with the latents saved;
  ErosMax with a voice on a person scene against the no-person scene).

## Next
- Nothing: the task is handed off.
