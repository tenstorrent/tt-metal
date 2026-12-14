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

## State
- 07:56 PST prep done (22 jobs, 15 with a voice, 14 voices, 6 vr7 comparisons).
- 08:02 PST control done: vr6 video_189 = vr7 video_206 byte-equal (female6, seed 41, both split on); vr6 video_193 and
  vr7 video_209 (female0, seed 42, both split on) are not byte-equal (sound correlation 0.37, picture PSNR 20.4 dB);
  every vr9 clip differs from its vr7 and vr6 twin (sound correlation 0.36 to 0.55, picture PSNR 20 to 23.6 dB).
- 08:03 PST ECAPA started detached (524 pairs): run 7410 ecapa1898.log / .rc.

## Next
- table step, the section in /home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md, the reply to the serving
  project (`ttp note --reply fb5537598cb6a678`), the `ROWS served voice likeness split off:` note, result.json.
