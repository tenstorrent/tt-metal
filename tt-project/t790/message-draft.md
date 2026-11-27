**FastH3 Preview v1 on one Galaxy: 8.87 s for a 10 s clip at best, against NVIDIA's 3.7 s (2.4x away). It does not beat what we serve: 10Eros-Max with Sol at 8.09 s (#793, job 811) stays our fastest.**

What ran: the release's 4-step adapter trained with dense attention (`dense-datafree`), merged into full H3. The adapter trained at 90% sparsity (`vsa-datafree`) does not load on TT: it needs FastVideo's VSA-H3 attention (tokens grouped in 4x4x4 cubes, top-k tiles, a gate branch with its own weights), which we don't have. So the sparse rows use our training-free Sol attention, and the trained 90% mask is not measured. The follow-up to build VSA-H3 is filed. Licence: both repos carry MiniMax's H3 terms.

Rows: blx04 (g15blx04), 1344x768, 4 forwards, text encode + denoise + VAE decode, no export, 5 seeds, medians.

| arm | clip | whole clip | forward 1 | later forwards, each | text encode | VAE decode | job |
|---|---|---|---|---|---|---|---|
| FastH3 dense | 10 s | 11.27 s | 2329 ms | 2245 ms | 0.20 s | 1.94 s | 789 |
| FastH3 + Sol | 10 s | 8.87 s | 1706 ms | 1586 ms | 0.36 s | 1.93 s | 840 |
| 10Eros-Max dense | 10 s | 9.29 s | 1982 ms | 1883 ms | 0.20 s | 1.36 s | 826 |
| FastH3 dense | 6 s | 6.74 s | 1291 ms | 1192 ms | 0.20 s | 1.58 s | 782 |
| FastH3 + Sol | 6 s | 4.66 s | 938 ms | 822 ms | 0.21 s | 0.97 s | 831 |
| 10Eros-Max dense | 6 s | 5.60 s | 1152 ms | 1049 ms | 0.24 s | 0.98 s | 817 |

Sol here makes all four forwards sparse. For reference, 10Eros-Max + Sol with all four sparse: 8.09 s at 10 s, 1426 ms per later forward (#793, blx04 job 811).

Where the time went:
- 10 s, FastH3 dense to Sol: whole clip -2.39 s. Forward 1 -0.62 s, three later forwards -0.66 s each (-1.98 s), together -2.60 s (denoise measured -2.58 s). Text encode +0.16 s (busy host during job 840, same code), VAE decode -0.01 s, other +0.02 s. Residue +0.02 s.
- 6 s, FastH3 dense to Sol: whole clip -2.08 s. Forward 1 -0.35 s, three later forwards -0.37 s each (-1.11 s), together -1.46 s (denoise measured -1.47 s). VAE decode -0.61 s is host load in job 782 (about 20 scoring processes were on the box), not Sol. Text encode +0.01 s. Residue -0.01 s. Sol's own gain is about 1.47 s.
- FastH3 dense against 10Eros-Max dense: +1.98 s at 10 s = forward 1 +0.35 s, later forwards +0.36 s x 3, VAE decode +0.58 s (host load in job 789), residue -0.03 s. +1.14 s at 6 s = denoise +0.58 s, VAE decode +0.61 s (host load), text encode -0.04 s, residue -0.01 s. On a quiet host the gap is the denoise part: about 1.4 s and 0.6 s.

Distance to the two lines:
- 3.7 s for the 10 s clip: FastH3 + Sol 8.87 s, 2.4x away (8.37 s on the two quiet-host seeds); its four forwards alone take 6.49 s. FastH3 dense 11.27 s, 3.0x.
- 1.55x per sparse step: 1.42x at 10 s (2245 to 1586 ms), 1.45x at 6 s (1192 to 822 ms). Not reached.
- The trained 90% mask would not close the gap: plan #775 estimates about 0.6 s on this clip (not measured), so about 8.3 s. With attention free, four forwards would still cost about 4.4 s.

Why FastH3's step is slower than 10Eros-Max's: it is full H3 plus an adapter, like LightX2V (same step cost, 2233 ms at 10 s in #793), while 10Eros-Max is pruned and runs its attention matmuls at low fidelity. Low fidelity on FastH3 is not measured.

Quality, 5 seeds:
@VB@
- Look (8 frames per clip plus the middle frame at full size; not watched in motion): no tile seams or broken frames in FastH3 dense at 6 s and 10 s or in FastH3 + Sol at 6 s. FastH3 is sharper and more saturated than 10Eros-Max and reads as a rendered illustration; 10Eros-Max reads as footage, softer. Sol changes the composition against dense but keeps style and sharpness.
- FastH3 + Sol at 10 s is speed only: Sol's pre-pass has a race at this length (#794, fix landing in #811), so its quality is not judged.
- Audio: levels only, not listened to. FastH3 is louder (mean -24 to -33 dB, peaks -3 to -18 dB) than 10Eros-Max (mean -35 to -51 dB, peaks -17 to -28 dB).
- Verdict: @VERDICT@

Sheets: `/home/smarton/fasth3/private/fasth3-preview-sheet/` on blx04 (README.txt lists them). Clips: `/home/smarton/fasth3/data/t790/out/<arm>/seed0-4.mp4`.

Ready for review: the loader for the FastVideo 4-step bundle, commits 53f09ef0e83c and 349d4a3f814b on `ttp/t790-nvidia-s-sparse-trained-4-step-h3-checkp` (54 CPU tests pass, 1 skipped; not pushed; nothing served changes).

Left open: the VSA-H3 backend (filed), and one small follow-up: low-fidelity attention matmuls on FastH3, and Sol's 10 s quality once #811's fix is in.
