**FastH3 Preview v1 on one Galaxy: 8.87 s for a 10 s clip at best, against NVIDIA's 3.7 s (2.4x away). It does not beat what we serve: 10Eros-Max with Sol at 8.09 s (#793, job 811) stays our fastest.**

What ran: the release's 4-step adapter trained with dense attention (`dense-datafree`), merged into full H3. The adapter trained at 90% sparsity (`vsa-datafree`) does not load on TT: it needs FastVideo's VSA-H3 attention (tokens grouped in 4x4x4 cubes, top-k tiles, a gate branch with its own weights), which we don't have. So the sparse rows use our training-free Sol attention on all four forwards, and the trained 90% mask is not measured. The follow-up to build VSA-H3 is filed. Licence: both repos carry MiniMax's H3 terms.

**Speed.** blx04 (g15blx04), 1344x768, 4 forwards, text encode + denoise + VAE decode, no export, 5 seeds, medians, in seconds.

| arm | clip | whole clip | text encode | forward 1 with setup | later forward, each (x3) | VAE decode | audio and other | residue | job |
|---|---|---|---|---|---|---|---|---|---|
| FastH3 dense | 10 s | 11.268 | 0.201 | 2.329 | 2.245 | 1.943 | 0.106 | -0.047 | 789 |
| FastH3 + Sol | 10 s | 8.874 | 0.362 | 1.706 | 1.586 | 1.930 | 0.130 | -0.011 | 840 |
| 10Eros-Max dense | 10 s | 9.289 | 0.201 | 1.982 | 1.883 | 1.363 | 0.108 | -0.014 | 826 |
| FastH3 dense | 6 s | 6.739 | 0.199 | 1.291 | 1.192 | 1.584 | 0.088 | +0.002 | 782 |
| FastH3 + Sol | 6 s | 4.663 | 0.212 | 0.938 | 0.822 | 0.974 | 0.086 | -0.013 | 831 |
| 10Eros-Max dense | 6 s | 5.599 | 0.235 | 1.152 | 1.049 | 0.976 | 0.084 | +0.005 | 817 |

Whole clip = text encode + forward 1 + 3 x later forward + VAE decode + audio and other + residue. The residue exists because each column is its own median over the 5 seeds.

Before and after, FastH3 dense to FastH3 + Sol:
- 10 s: whole clip 11.27 to 8.87 s (-2.39 s); a later forward 2245 to 1586 ms (1.42x). Forward 1 -0.62 s, three later forwards -0.66 s each, together -2.60 s (denoise measured -2.58 s). Text encode +0.16 s (busy host during job 840, same code), VAE decode -0.01 s, other +0.02 s, residue +0.02 s.
- 6 s: whole clip 6.74 to 4.66 s (-2.08 s); a later forward 1192 to 822 ms (1.45x). Forward 1 -0.35 s, three later forwards -0.37 s each, together -1.46 s (denoise measured -1.47 s). VAE decode -0.61 s is host load in job 782 (scoring processes were on the box), not Sol. Text encode +0.01 s, residue -0.01 s. Sol's own gain is about 1.47 s.
- FastH3 dense against 10Eros-Max dense: +1.98 s at 10 s and +1.14 s at 6 s. On a quiet host the gap is the denoise part, about 1.4 s and 0.6 s. FastH3 is full H3 plus an adapter, like LightX2V (2233 ms a step at 10 s in #793), while 10Eros-Max is pruned and runs its attention matmuls at low fidelity. Low fidelity on FastH3 is not measured.

**Distance to the two lines.**
- 3.7 s for the 10 s clip: 8.87 s, 5.17 s over. By stage, largest first:
  1. Denoise 6.49 s (73%): forward 1 with its setup 1.71 s, then three forwards of 1.59 s. These four forwards alone are 2.79 s over the whole 3.7 s. The cross-chip matmuls sit inside the forwards; these rows do not split them out.
  2. VAE decode 1.93 s (22%); 1.37 s on the two seeds where the host was quiet.
  3. Host time 0.48 s (5%): text encode 0.36 s (0.20 s in the other jobs), audio decode 0.06 s, other 0.06 s.

  With VAE decode and text encode at their quiet values the clip is about 8.2 s. FastH3 dense is 11.27 s (3.0x away).
- 1.55x per sparse step: 1.42x at 10 s, 1.45x at 6 s. Not reached on this checkpoint.
- The trained 90% mask would not close the gap: plan #775 estimates about 0.6 s on this clip (not measured), so about 8.3 s. With attention free, four forwards would still cost about 4.4 s.

**Quality.** 5 seeds, VBench means. Sheet: `/home/smarton/fasth3/private/fasth3-preview-sheet/index.html` on blx04 (dense beside Sol on the same seeds, playable, with the audio measures).

| arm | subject | background | motion | imaging |
|---|---|---|---|---|
| FastH3 dense, 6 s | 0.959 | 0.951 | 0.979 | 0.668 |
| FastH3 + Sol, 6 s | 0.952 | 0.950 | 0.977 | 0.666 |
| 10Eros-Max dense, 6 s | 0.960 | 0.967 | 0.992 | 0.683 |
| FastH3 dense, 10 s | 0.950 | 0.946 | 0.979 | 0.678 |
| 10Eros-Max dense, 10 s | 0.952 | 0.962 | 0.992 | 0.683 |

Verdict per arm:
- FastH3 + Sol against FastH3 dense, 6 s: a narrow VBench miss, clean to look at. Background and imaging are level. Subject consistency (-0.007) and motion smoothness (-0.002) are lower on all five seeds, by less than the spread between seeds. Side by side (8 frames per clip, the middle frame at full size and its centre crop; I compared stills and did not watch the clips in motion): no tile seams, smearing or broken frames. Sol changes the composition, which is a content difference, not damage. This is Sol's harshest setting (all four forwards sparse); the setting with a dense first forward was not run here. Reported, not dropped.
- FastH3 dense against 10Eros-Max dense: clean clips, but lower on VBench at both lengths. Motion smoothness 0.979 against 0.992 on every seed, background 0.951 against 0.967 (6 s) and 0.946 against 0.962 (10 s), imaging 0.668 against 0.683 and 0.678 against 0.683, subject level. FastH3 is sharper and more saturated and reads as a rendered illustration; 10Eros-Max reads as footage.
- FastH3 + Sol at 10 s: speed only. Sol's 10 s fix (ltx-rt aedc35557784) was not in this tree, so its quality is not scored or judged.
- Audio, by its own quality (measured, not listened to): nothing fails in any arm. No clipping (0% clipped samples, highest true peak -3.1 dBTP) and the noise floor is in the same range for all (-41 to -61 dBFS). FastH3 is louder (median -27.9 LUFS dense, -31.1 with Sol at 6 s) than 10Eros-Max (-32.7 at 6 s; -38.9 at 10 s, with two clips near -48). Silent stretches: 12% of one FastH3 dense clip and about 10% of two Sol clips. The prompt asks for no speech, so speech and sync are not measured.

Bottom line: as it runs on TT today, FastH3 Preview v1 is slower than 10Eros-Max and scores lower, so there is no reason to serve it instead. It becomes a like-for-like match for NVIDIA's number only with the VSA-H3 backend.

**Ready for review:** the loader for the FastVideo 4-step bundle, commits 53f09ef0e83c and 349d4a3f814b on `ttp/t790-nvidia-s-sparse-trained-4-step-h3-checkp` (138 added lines; 54 CPU tests pass, 1 skipped; not pushed). It acts only when a FastVideo bundle is given, so nothing served changes.

**Left open:** the VSA-H3 backend (filed), and one small follow-up: FastH3 + Sol at 10 s with the landed fix (quality, and with a dense first forward), and low-fidelity attention matmuls on FastH3.

Clips: `/home/smarton/fasth3/data/t790/out/<arm>/seed0-4.mp4`. Jobs: blx04 782, 789, 817, 826, 831, 840 (774 filled the cache); scoring ran on exabox CPUs, Slurm 241567 and 241626.
