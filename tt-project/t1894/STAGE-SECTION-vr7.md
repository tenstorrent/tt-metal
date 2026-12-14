#### State 07:25 PST 12-14: vr7's four served LightX2V voice clips scored for voice likeness (task 1894; read only, no job of ours)

The serving project's driver vr7 (its run 34134) on d35u02 (yyz2-d35u02): its release 964b5b6884d4, ltx-rt tree
33060df8d39f, LightX2V (h3-fast-r2v, 4 dense forwards) with a reference voice and first + last pictures, LTX case
ex1 (a cartoon owl mascot in front of a shop: no human face in the picture), 10 s 1344x768, cache warm. Its four
clips, read once from `.../ltx-server/tt-project/state/runs/34134/vr7/clips` (read only), the voices from its run
33347 (`vr/in`). Every row is **split on (worker 061)**: the worker's command line carried
MINIMAX_H3_AUDIO_T_SHARD=1 (the serving project's correction, note 852d7bfed4361236; the label "split off" in its
rows file is wrong). The seconds are the serving project's own measure (its PERF lines), not timed by us.

Measure: ECAPA speaker likeness (speechbrain spkrec-ecapa-voxceleb, 16 kHz mono, cosine against the reference
voice), the measure of tasks 1793, 1808 and 1886, unchanged: `tt-project/t1886/rows1886.py ecapa`. Line 0.68, not
moved. "span" is the loud span of the track (the figure the earlier tasks quote), "whole" the whole track. The
clips' sound is the mp4's AAC track (32 kHz stereo, 10.144 s), not a raw track.

| clip | leg | seed | voice | likeness, own voice (span / whole) | the same speaker's other cuts (span) | the other speaker's 7 cuts (span) | follows its voice (0.68) | generate s | request wall s | forwards s | split |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| video_206 | lx-warm-voice-s41 | 41 | female6 | 0.458 / 0.467 | 0.42 to 0.46 | 0.02 to 0.03 | no | 15.019 | 22.8 | 4.78 / 2.55 / 2.55 / 2.55 | split on (worker 061) |
| video_207 | lx-male-new-s42 | 42 | male0 | 0.692 / 0.684 | 0.67 to 0.70 | -0.01 to 0.04 | yes, just over the line | 12.452 | 13.3 | 2.87 / 2.55 / 2.55 / 2.56 | split on (worker 061) |
| video_208 | lx-male-rep-s42 | 42 | male0 | 0.692 / 0.684 | 0.67 to 0.70 | -0.01 to 0.04 | yes (the mp4 is byte-equal to video_207's) | 12.517 | 13.6 | 2.88 / 2.56 / 2.57 / 2.57 | split on (worker 061) |
| video_209 | lx-female-new-s42 | 42 | female0 | 0.505 / 0.513 | 0.49 to 0.50 | 0.00 to 0.01 | no | 12.595 | 13.6 | 2.87 / 2.56 / 2.57 / 2.57 | split on (worker 061) |

Sound quality per clip (rows1886.py's `sound_stats` on the AAC track; no transcript read, see below):

| clip | RMS dBFS | peak dBFS | clipped samples | noise floor dB | sound active (share of 20 ms windows) | active span s | line |
| --- | --- | --- | --- | --- | --- | --- | --- |
| video_206 | -18.48 | -1.99 | 0 | -68.7 | 77% | 0.75 to 9.85 | level as served, no clipping, clean floor, sound through the clip |
| video_207 = video_208 | -18.44 | -1.98 | 0 | -48.9 | 65% | 0.85 to 9.80 | level as served, no clipping; the floor is 20 dB higher than the female clips', as in its reference (male0's floor is -38.4 dB: a noisier recording) |
| video_209 | -18.37 | -1.98 | 0 | -64.5 | 73% | 0.75 to 9.90 | level as served, no clipping, clean floor, sound through the clip |

Reading:
- The male voice is followed (0.692 on both clips, which are one output: the repeated-voice leg gives the same
  bytes as the new-voice leg). The female voice is not at the 0.68 line (0.458 at seed 41, 0.505 at seed 42), but
  both female clips are clearly that speaker and not the other one: 0.46 to 0.51 against 0.00 to 0.03.
- The control "against the other voices" is weaker than its 14 files suggest: vr7's voices are **two speakers in 7
  cuts each** (each cut 0.3 s shorter). Voice against voice: female0 against female1-6 0.89 to 0.95, female6
  against female0-5 0.71 to 0.78, male0 against male1-6 0.98 to 1.00; across the two speakers -0.02 to 0.06. So a
  clip cannot be told from "another voice" of the same name group, and the only real control is the other speaker.
  Missing in vr7: a plain twin (no reference; vr7 stopped at video_210's failure) and a second speaker of the same
  sex.
- The two speakers are the two of FastH3's own voice set (task 1735, LibriSpeech speakers 61 and 121): voiceA-ref
  against male0 0.998, voiceB-ref against female0 0.857 (span; 0.982 whole), against female6 0.830. Task 1735's
  own LightX2V jobs with these voices (4 forwards, project host): male voice on a man's picture 0.71 to 0.75 (3 of
  3), female voice on a woman's picture 0.69 to 0.71 (3 of 3), female voice on the man's picture 0.56 / 0.65 / 0.04.
  The served rows fit that: the male voice holds, the female voice is weaker where the picture shows no woman.
- Split on or off: not expected to move the likeness (task 1891 found the voice latents bit-equal with the split
  on and off on yyz2-d30u08; the split is off in the 4x8 preset on ltx-rt since c1386094baad, 06:54 PST 12-14).
  This is an expectation, not a measurement: the serving project reruns the voice rows on a worker verified at =0.
- Not measured: a transcript and speech / lip sync (no Whisper in the ECAPA environment on the project host); the
  "speech present" reading rests on the activity share and on the speaker score itself. No LUFS figure (no
  loudness meter in that environment); the driver's own rows give peak -1.99 / -1.98 dBFS.

Calls (project root; `D=/home/smarton/fasth3/data/t1894`, `PY=/home/smarton/fasth3/data/ecapa/venv/bin/python`,
each under `tt-project/harness/bin/fasth3-cpu` with 4 threads):
- `$PY -I tt-project/t1894/prep1894.py prep <vr7/clips> <run 33347 vr/in> $D`
- `HF_HUB_OFFLINE=1 $PY -I tt-project/t1886/rows1886.py ecapa $D/rows /home/smarton/fasth3/data/ecapa/dl-ecapa`
- `$PY -I tt-project/t1894/prep1894.py table $D`

Files: `/home/smarton/fasth3/data/t1894/likeness1894.json` (sha256 d2e92231ad76...), `rows/ecapa.json` (98 pairs,
sha256 448c3fa23537...), `snd/video_20[6-9].wav` (the extracted tracks), `rows-x/ecapa.json` (the same-speaker check
against FastH3's set). Nothing was written into the serving project's folders; no device job ran.

