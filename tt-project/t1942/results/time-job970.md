CORRECTION 01:14 PST 12-16 (task #1948, fix round after review run 7805): the gaps against the plain twin p32 in this table (encoder split on +0.12 s, "under" the 0.5 s line; off +0.74 s; every `minus p32` line) are not like for like and are withdrawn. The driver gave serving's 2048-row padding ladder and an untraced sound decode only to the voice processes (drive1942.py at 784ed2cc2d97, lines 309-313): the plain twin padded 77722 -> 82688 rows (small stage 36282 -> 38912), the voice arms 78241 / 78269 -> 79872 (small stage 36801 / 36829 -> 36864) (`packed sequence ... -> bucket ...` in `/home/smarton/fasth3/data/t1942/out/time4-j970/*/run-*.log`), and the sound decode ran 0.40 s on the voice arms against 0.06 s on the plain twin. What stands: encoder split on against off, two voice processes on the same ladder, 9.50 s against 10.12 s a clip (0.62 s saved), reference encode 0.42 s against 0.99 s, clips byte-identical, 0 misses. Task #1949 measures the arms on equal padding. The columns `small steps` and `full steps` include each stage's set-up: the fasth3_ab lines give the split.

box g15blx04, job folder time4-j970
load plain p32: encoder time split False (key 0), load 36.8 s, warm None s, AICLK [1350, 1350], load1 34.56
load voice vs8: encoder time split True (key 1), load 34.5 s, warm 36.8 s, AICLK [1287, 1350], load1 29.72
load voice vs: encoder time split False (key 0), load 33.6 s, warm 35.1 s, AICLK [1237, 1350], load1 34.67

| arm | clip | inputs | wall | text encode | picture/voice encode | small steps | upscale | full steps | denoise other | decode | sound decode | other | export | reference encode | small / full ms a forward | load1 | free GB | misses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p32 | s42 | w (not timed) | 35.32 | 7.17 | 2.75 | 5.56 | 1.53 | 5.19 | 0.01 | 3.61 | 9.42 | 0.07 | 0.37 | - | 785 / 2135 | 34.56 | 430.9 | 638 |
| p32 | s43 | w (not timed) | 9.17 | 0.44 | 0.04 | 2.54 | 0.29 | 4.52 | 0.00 | 1.22 | 0.06 | 0.05 | 0.26 | - | 770 / 2136 | 34.62 | 433.7 | 0 |
| p32 | s44 | a | 9.42 | 0.37 | 0.29 | 2.59 | 0.29 | 4.56 | 0.00 | 1.21 | 0.06 | 0.05 | 0.24 | - | 800 / 2146 | 33.44 | 431.1 | 0 |
| p32 | s45 | a | 9.45 | 0.37 | 0.30 | 2.58 | 0.32 | 4.53 | 0.00 | 1.22 | 0.08 | 0.05 | 0.20 | - | 775 / 2134 | 32.49 | 431.1 | 0 |
| p32 | s46 | a | 9.28 | 0.36 | 0.29 | 2.50 | 0.31 | 4.50 | 0.00 | 1.21 | 0.06 | 0.05 | 0.23 | - | 766 / 2133 | 30.94 | 430.2 | 0 |
| vs8 | s42 | w (not timed) | 9.54 | 0.38 | 0.33 | 2.55 | 0.29 | 4.30 | 0.01 | 1.21 | 0.38 | 0.09 | 0.26 | 0.33 | 724 / 1931 | 29.72 | 433.0 | 0 |
| vs8 | s43 | w (not timed) | 9.19 | 0.53 | 0.01 | 2.44 | 0.29 | 4.22 | 0.00 | 1.21 | 0.40 | 0.08 | 0.22 | 0.01 | 715 / 1944 | 28.71 | 432.5 | 0 |
| vs8 | s44 | a | 9.57 | 0.38 | 0.43 | 2.52 | 0.29 | 4.28 | 0.00 | 1.22 | 0.39 | 0.07 | 0.23 | 0.43 | 722 / 1934 | 28.31 | 433.1 | 0 |
| vs8 | s45 | a | 9.50 | 0.35 | 0.42 | 2.51 | 0.30 | 4.22 | 0.00 | 1.21 | 0.39 | 0.08 | 0.25 | 0.42 | 724 / 1930 | 26.5 | 432.5 | 0 |
| vs8 | s46 | a | 9.43 | 0.37 | 0.42 | 2.49 | 0.29 | 4.17 | 0.00 | 1.21 | 0.39 | 0.09 | 0.24 | 0.42 | 718 / 1933 | 25.87 | 431.7 | 0 |
| vs8 | s47 | b | 9.47 | 0.38 | 0.30 | 2.52 | 0.29 | 4.30 | 0.00 | 1.21 | 0.39 | 0.09 | 0.23 | 0.30 | 728 / 1952 | 27.26 | 432.1 | 0 |
| vs | s42 | w (not timed) | 10.23 | 0.38 | 0.90 | 2.56 | 0.30 | 4.38 | 0.02 | 1.21 | 0.37 | 0.10 | 0.25 | 0.90 | 713 / 1941 | 34.67 | 427.8 | 0 |
| vs | s43 | w (not timed) | 9.18 | 0.47 | 0.01 | 2.50 | 0.31 | 4.19 | 0.00 | 1.21 | 0.40 | 0.08 | 0.23 | 0.01 | 718 / 1928 | 33.24 | 427.5 | 0 |
| vs | s44 | a | 10.15 | 0.38 | 1.00 | 2.53 | 0.29 | 4.24 | 0.00 | 1.23 | 0.40 | 0.08 | 0.24 | 1.00 | 730 / 1933 | 31.98 | 427.0 | 0 |
| vs | s45 | a | 10.14 | 0.39 | 0.98 | 2.50 | 0.32 | 4.22 | 0.00 | 1.21 | 0.40 | 0.12 | 0.25 | 0.98 | 724 / 1937 | 30.6 | 426.4 | 0 |
| vs | s46 | a | 10.08 | 0.40 | 0.98 | 2.49 | 0.29 | 4.24 | 0.00 | 1.21 | 0.38 | 0.09 | 0.26 | 0.98 | 721 / 1933 | 28.96 | 426.4 | 0 |
| vs | s47 | b | 9.33 | 0.38 | 0.31 | 2.41 | 0.31 | 4.20 | 0.00 | 1.21 | 0.41 | 0.10 | 0.23 | 0.31 | 711 / 1923 | 29.2 | 424.9 | 0 |

## a: new pictures, new voice a clip (the API allows it)
p32: 3 clips, wall 9.38 s (9.42, 9.45, 9.28)
vs: 3 clips, wall 10.12 s (10.15, 10.14, 10.08)
vs: reference encode 0.99 s (1.00, 0.98, 0.98)
vs8: 3 clips, wall 9.50 s (9.57, 9.50, 9.43)
vs8: reference encode 0.42 s (0.43, 0.42, 0.42)
| arm | clips | encoder s | vae_encode s | audio s | set-up s | forwards s | denoise other s | decode device s | decode joining s | decode other s | other s | clip s | ms per forward | load | free GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p32 | 3 | 0.37 | 0.29 | 0.06 | 0.77 (0.74-0.83) | 6.62 | 0.00 | 0.57 | 0.01 (0.01-0.01) | 0.63 | 0.05 | 9.38 | 777 / 2134 | 31-33 | 430-431 |
| vs8 | 3 | 0.37 | 0.42 | 0.39 | 1.00 (0.93-1.05) | 6.03 | 0.00 | 0.52 | 0.01 (0.01-0.01) | 0.68 | 0.08 | 9.50 | 722 / 1933 | 26-28 | 432-433 |
| vs | 3 | 0.39 | 0.99 | 0.39 | 1.00 (0.99-1.01) | 6.04 | 0.00 | 0.54 | 0.01 (0.01-0.02) | 0.66 | 0.09 | 10.12 | 721 / 1933 | 29-32 | 426-427 |
vs minus p32: wall +0.74, text encode +0.02, picture/voice encode +0.69, small steps -0.05, upscale -0.00, full steps -0.29, denoise other -0.00, decode +0.00, sound decode +0.33, other +0.05, export +0.03
vs: the voice has the bytes of an earlier clip's in 0 of 3 clips
reconcile p32 -> vs over encoder,vae_encode,audio,set-up,forwards: within 0.1 s (exit 0)
vs8 minus p32: wall +0.12, text encode -0.00, picture/voice encode +0.13, small steps -0.05, upscale -0.01, full steps -0.31, denoise other -0.00, decode +0.00, sound decode +0.33, other +0.03, export +0.02
vs8: the voice has the bytes of an earlier clip's in 0 of 3 clips
reconcile p32 -> vs8 over encoder,vae_encode,audio,set-up,forwards: within 0.1 s (exit 0)

## b: new pictures, same voice from a new file (a stream as the reference client sends it)
vs: 1 clips, wall 9.33 s (9.33)
vs: reference encode 0.31 s (0.31)
vs8: 1 clips, wall 9.47 s (9.47)
vs8: reference encode 0.30 s (0.30)
p32: its a clips (new pictures) stand in, wall 9.38 s
| arm | clips | encoder s | vae_encode s | audio s | set-up s | forwards s | denoise other s | decode device s | decode joining s | decode other s | other s | clip s | ms per forward | load | free GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p32 | 3 | 0.37 | 0.29 | 0.06 | 0.77 (0.74-0.83) | 6.62 | 0.00 | 0.57 | 0.01 (0.01-0.01) | 0.63 | 0.05 | 9.38 | 777 / 2134 | 31-33 | 430-431 |
| vs8 | 1 | 0.38 | 0.30 | 0.39 | 1.01 (1.01-1.01) | 6.09 | 0.00 | 0.54 | 0.01 (0.01-0.01) | 0.66 | 0.09 | 9.47 | 728 / 1952 | 27-27 | 432-432 |
| vs | 1 | 0.38 | 0.31 | 0.41 | 0.94 (0.94-0.94) | 5.98 | 0.00 | 0.57 | 0.01 (0.01-0.01) | 0.63 | 0.10 | 9.33 | 711 / 1923 | 29-29 | 425-425 |
vs minus p32: wall -0.05, text encode +0.01, picture/voice encode +0.01, small steps -0.15, upscale +0.01, full steps -0.33, denoise other -0.00, decode -0.00, sound decode +0.35, other +0.05, export +0.01
vs: the voice has the bytes of an earlier clip's in 1 of 1 clips
reconcile p32 -> vs over encoder,vae_encode,audio,set-up,forwards: within 0.1 s (exit 0)
vs8 minus p32: wall +0.09, text encode +0.01, picture/voice encode +0.01, small steps -0.04, upscale -0.01, full steps -0.23, denoise other -0.00, decode -0.01, sound decode +0.32, other +0.04, export +0.01
vs8: the voice has the bytes of an earlier clip's in 1 of 1 clips
reconcile p32 -> vs8 over encoder,vae_encode,audio,set-up,forwards: within 0.1 s (exit 0)

## r: same inputs again
no steady timed clip

reference encode of a new voice with new pictures: encoder split off 0.99 s, voice alone 0.68 s (minus 0.31 s with the voice kept); encoder split on 0.42 s, voice alone 0.12 s (minus 0.30 s with the voice kept)
new voice against the 0.5 s line: encoder split off +0.74 s (over); encoder split on +0.12 s (under)
