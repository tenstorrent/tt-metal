CORRECTION 01:14 PST 12-16 (task #1948, fix round after review run 7805): the gaps against the plain twin p32 in this table (encoder split on +0.13 s, "under" the 0.5 s line; off +0.63 s; every `minus p32` line) are not like for like and are withdrawn. The driver gave serving's 2048-row padding ladder and an untraced sound decode only to the voice processes (drive1942.py at 784ed2cc2d97, lines 309-313): the plain twin padded 77722 -> 82688 rows (small stage 36282 -> 38912), the voice arms 78241 / 78269 -> 79872 (small stage 36801 / 36829 -> 36864) (`packed sequence ... -> bucket ...` in `/home/smarton/fasth3/data/t1942/out/time3-j962/*/run-*.log`), and the sound decode ran 0.40 s on the voice arms against 0.06 s on the plain twin. What stands: encoder split on against off, two voice processes on the same ladder, 9.57 s against 10.06 s a clip (0.49 s saved), reference encode 0.43 s against 0.99 s, clips byte-identical, 0 misses. Task #1949 measures the arms on equal padding. The columns `small steps` and `full steps` include each stage's set-up: the fasth3_ab lines give the split.

box g15blx04, job folder time3-j962
load plain p32: encoder time split False (key 0), load 46.3 s, warm None s, AICLK [1350, 1350], load1 27.54
load voice vs8: encoder time split True (key 1), load 30.8 s, warm 88.6 s, AICLK [1250, 1350], load1 32.66
load voice vs: encoder time split False (key 0), load 33.3 s, warm 34.2 s, AICLK [1212, 1350], load1 24.93

| arm | clip | inputs | wall | text encode | picture/voice encode | small steps | upscale | full steps | denoise other | decode | sound decode | other | export | reference encode | small / full ms a forward | load1 | free GB | misses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p32 | s42 | w (not timed) | 34.44 | 8.27 | 3.12 | 5.38 | 1.51 | 5.09 | 0.01 | 2.39 | 8.60 | 0.07 | 0.36 | - | 774 / 2116 | 27.54 | 412.3 | 638 |
| p32 | s43 | w (not timed) | 9.28 | 0.45 | 0.04 | 2.59 | 0.29 | 4.56 | 0.01 | 1.23 | 0.06 | 0.05 | 0.25 | - | 783 / 2143 | 23.55 | 414.0 | 0 |
| p32 | s44 | a | 9.43 | 0.36 | 0.30 | 2.59 | 0.31 | 4.53 | 0.00 | 1.21 | 0.07 | 0.05 | 0.23 | - | 782 / 2135 | 22.85 | 413.4 | 0 |
| p32 | s45 | a | 9.44 | 0.35 | 0.30 | 2.57 | 0.30 | 4.58 | 0.01 | 1.22 | 0.06 | 0.05 | 0.21 | - | 778 / 2137 | 22.82 | 413.8 | 0 |
| p32 | s46 | a | 9.43 | 0.35 | 0.29 | 2.58 | 0.29 | 4.57 | 0.01 | 1.24 | 0.06 | 0.04 | 0.21 | - | 784 / 2141 | 23.84 | 414.1 | 0 |
| vs8 | s42 | w (not timed) | 9.86 | 0.41 | 0.33 | 2.64 | 0.31 | 4.45 | 0.02 | 1.24 | 0.37 | 0.10 | 0.29 | 0.32 | 744 / 1949 | 32.66 | 411.4 | 0 |
| vs8 | s43 | w (not timed) | 9.16 | 0.49 | 0.01 | 2.46 | 0.29 | 4.21 | 0.00 | 1.22 | 0.39 | 0.09 | 0.25 | 0.01 | 724 / 1938 | 37.12 | 412.1 | 0 |
| vs8 | s44 | a | 9.54 | 0.37 | 0.43 | 2.45 | 0.30 | 4.29 | 0.01 | 1.22 | 0.38 | 0.09 | 0.27 | 0.43 | 710 / 1942 | 43.51 | 411.9 | 0 |
| vs8 | s45 | a | 9.62 | 0.36 | 0.43 | 2.55 | 0.31 | 4.28 | 0.00 | 1.21 | 0.40 | 0.07 | 0.22 | 0.43 | 733 / 1937 | 49.29 | 411.7 | 0 |
| vs8 | s46 | a | 9.55 | 0.44 | 0.41 | 2.44 | 0.31 | 4.23 | 0.00 | 1.21 | 0.43 | 0.08 | 0.23 | 0.42 | 710 / 1931 | 45.79 | 411.3 | 0 |
| vs8 | s47 | b | 9.42 | 0.40 | 0.30 | 2.47 | 0.30 | 4.27 | 0.01 | 1.22 | 0.39 | 0.07 | 0.22 | 0.30 | 716 / 1940 | 41.45 | 411.7 | 0 |
| vs | s42 | w (not timed) | 10.27 | 0.40 | 0.89 | 2.58 | 0.30 | 4.36 | 0.01 | 1.23 | 0.40 | 0.10 | 0.25 | 0.89 | 729 / 1931 | 24.93 | 412.6 | 0 |
| vs | s43 | w (not timed) | 9.24 | 0.49 | 0.01 | 2.49 | 0.32 | 4.23 | 0.00 | 1.21 | 0.39 | 0.10 | 0.24 | 0.01 | 720 / 1943 | 24.97 | 412.2 | 0 |
| vs | s44 | a | 10.08 | 0.36 | 0.99 | 2.50 | 0.29 | 4.20 | 0.00 | 1.21 | 0.41 | 0.11 | 0.61 | 0.99 | 722 / 1941 | 23.8 | 412.7 | 0 |
| vs | s45 | a | 10.11 | 0.36 | 0.99 | 2.46 | 0.30 | 4.30 | 0.01 | 1.22 | 0.38 | 0.09 | 0.25 | 0.99 | 716 / 1941 | 23.06 | 411.5 | 0 |
| vs | s46 | a | 10.00 | 0.34 | 1.00 | 2.43 | 0.29 | 4.23 | 0.00 | 1.21 | 0.40 | 0.09 | 0.23 | 1.00 | 715 / 1928 | 25.39 | 410.8 | 0 |
| vs | s47 | b | 9.24 | 0.36 | 0.32 | 2.41 | 0.30 | 4.19 | 0.00 | 1.20 | 0.40 | 0.07 | 0.24 | 0.32 | 713 / 1930 | 28.77 | 410.6 | 0 |

## a: new pictures, new voice a clip (the API allows it)
p32: 3 clips, wall 9.43 s (9.43, 9.44, 9.43)
vs: 3 clips, wall 10.06 s (10.08, 10.11, 10.00)
vs: reference encode 0.99 s (0.99, 0.99, 1.00)
vs8: 3 clips, wall 9.57 s (9.54, 9.62, 9.55)
vs8: reference encode 0.43 s (0.43, 0.43, 0.42)
| arm | clips | encoder s | vae_encode s | audio s | set-up s | forwards s | denoise other s | decode device s | decode joining s | decode other s | other s | clip s | ms per forward | load | free GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p32 | 3 | 0.36 | 0.30 | 0.06 | 0.83 (0.81-0.85) | 6.62 | 0.01 | 0.58 | 0.01 (0.01-0.01) | 0.64 | 0.05 | 9.43 | 778 / 2137 | 23-24 | 413-414 |
| vs8 | 3 | 0.39 | 0.42 | 0.40 | 1.03 (0.98-1.07) | 6.03 | 0.01 | 0.54 | 0.01 (0.01-0.01) | 0.66 | 0.08 | 9.57 | 721 / 1937 | 44-49 | 411-412 |
| vs | 3 | 0.35 | 1.00 | 0.40 | 0.97 (0.94-1.03) | 6.03 | 0.00 | 0.53 | 0.01 (0.01-0.01) | 0.67 | 0.10 | 10.06 | 715 / 1941 | 23-25 | 411-413 |
vs minus p32: wall +0.63, text encode -0.01, picture/voice encode +0.70, small steps -0.12, upscale -0.01, full steps -0.32, denoise other -0.00, decode -0.01, sound decode +0.34, other +0.05, export +0.15
vs: the voice has the bytes of an earlier clip's in 0 of 3 clips
reconcile p32 -> vs over encoder,vae_encode,audio,set-up,forwards: within 0.1 s (exit 0)
vs8 minus p32: wall +0.13, text encode +0.03, picture/voice encode +0.13, small steps -0.10, upscale +0.01, full steps -0.29, denoise other -0.00, decode -0.01, sound decode +0.34, other +0.04, export +0.02
vs8: the voice has the bytes of an earlier clip's in 0 of 3 clips
reconcile p32 -> vs8 over encoder,vae_encode,audio,set-up,forwards: within 0.1 s (exit 0)

## b: new pictures, same voice from a new file (a stream as the reference client sends it)
vs: 1 clips, wall 9.24 s (9.24)
vs: reference encode 0.32 s (0.32)
vs8: 1 clips, wall 9.42 s (9.42)
vs8: reference encode 0.30 s (0.30)
p32: its a clips (new pictures) stand in, wall 9.43 s
| arm | clips | encoder s | vae_encode s | audio s | set-up s | forwards s | denoise other s | decode device s | decode joining s | decode other s | other s | clip s | ms per forward | load | free GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p32 | 3 | 0.36 | 0.30 | 0.06 | 0.83 (0.81-0.85) | 6.62 | 0.01 | 0.58 | 0.01 (0.01-0.01) | 0.64 | 0.05 | 9.43 | 778 / 2137 | 23-24 | 413-414 |
| vs8 | 1 | 0.40 | 0.30 | 0.39 | 1.01 (1.01-1.01) | 6.03 | 0.01 | 0.56 | 0.01 (0.01-0.01) | 0.65 | 0.07 | 9.42 | 716 / 1940 | 41-41 | 412-412 |
| vs | 1 | 0.36 | 0.32 | 0.40 | 0.90 (0.90-0.90) | 6.00 | 0.00 | 0.51 | 0.01 (0.01-0.01) | 0.68 | 0.07 | 9.24 | 713 / 1930 | 29-29 | 411-411 |
vs minus p32: wall -0.19, text encode -0.00, picture/voice encode +0.02, small steps -0.17, upscale +0.00, full steps -0.37, denoise other -0.01, decode -0.02, sound decode +0.33, other +0.03, export +0.02
vs: the voice has the bytes of an earlier clip's in 1 of 1 clips
reconcile p32 -> vs over encoder,vae_encode,audio,set-up,forwards: within 0.1 s (exit 0)
vs8 minus p32: wall -0.02, text encode +0.04, picture/voice encode +0.00, small steps -0.11, upscale -0.00, full steps -0.29, denoise other +0.00, decode -0.00, sound decode +0.32, other +0.03, export +0.00
vs8: the voice has the bytes of an earlier clip's in 1 of 1 clips
reconcile p32 -> vs8 over encoder,vae_encode,audio,set-up,forwards: within 0.1 s (exit 0)

## r: same inputs again
no steady timed clip

reference encode of a new voice with new pictures: encoder split off 0.99 s, voice alone 0.67 s (minus 0.32 s with the voice kept); encoder split on 0.43 s, voice alone 0.13 s (minus 0.30 s with the voice kept)
new voice against the 0.5 s line: encoder split off +0.63 s (over); encoder split on +0.13 s (under)
