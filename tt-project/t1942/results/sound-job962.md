CORRECTION 01:14 PST 12-16 (task #1948, fix round after review run 7805): the last line's "holds" is withdrawn. The clips are byte-identical with the encoder split on and off, but neither arm follows the sent voice (mean span cosine 0.06 against the 0.68 keep line), so the check cannot show that the split keeps the voice. snd1942t.py now needs both arms at or over the keep line and reads "does NOT hold" on these rows. Added 01:24 PST 12-16: Task #1947's read (about 01:11 PST 12-16, blx04 job 987, relayed by the coordinator at 01:16 PST): task 1942's clips read near 0 at one pass too, because of their scene (one picture as both first and last, a prompt that describes another voice); on the woman scene the split follows the voice as well as one pass does. So the 0.06 here says nothing about the split, for or against; task #1947 owns that answer.

| seed | clip | arm | voice span / whole | level dB | peak | clipped | noise floor dB | speech share | on against off, span / whole |
|---|---|---|---|---|---|---|---|---|---|
| 42 | untimed, the job's voice | split off | 0.10 / 0.10 | -20.81 | 0.7986 | 0 | -73.95 | 0.613 |  |
| 42 | untimed, the job's voice | split on | 0.10 / 0.10 | -20.81 | 0.7986 | 0 | -73.95 | 0.613 | 0.97 / 1.00 |
| 43 | untimed, the job's voice | split off | 0.03 / 0.01 | -20.85 | 0.7588 | 0 | -77.1 | 0.636 |  |
| 43 | untimed, the job's voice | split on | 0.03 / 0.01 | -20.85 | 0.7588 | 0 | -77.1 | 0.636 | 0.98 / 1.00 |
| 44 | new voice | split off | 0.10 / 0.07 | -21.09 | 0.9192 | 0 | -90.01 | 0.83 |  |
| 44 | new voice | split on | 0.10 / 0.07 | -21.09 | 0.9192 | 0 | -90.01 | 0.83 | 0.97 / 1.00 |
| 45 | new voice | split off | 0.02 / -0.00 | -17.96 | 1.0 | 2 | -70.38 | 0.64 |  |
| 45 | new voice | split on | 0.02 / -0.00 | -17.96 | 1.0 | 2 | -70.38 | 0.64 | 0.98 / 1.00 |
| 46 | new voice | split off | 0.04 / 0.02 | -21.38 | 0.8222 | 0 | -72.38 | 0.589 |  |
| 46 | new voice | split on | 0.04 / 0.02 | -21.38 | 0.8222 | 0 | -72.38 | 0.589 | 0.96 / 1.00 |
| 47 | the job's voice, new file | split off | 0.05 / 0.03 | -20.98 | 1.0 | 1 | -81.71 | 0.755 |  |
| 47 | the job's voice, new file | split on | 0.05 / 0.03 | -20.98 | 1.0 | 1 | -81.71 | 0.755 | 0.94 / 1.00 |

sound check, encoder split on against off, 6 seeds: mean span cosine against the voice off 0.06, on 0.06 (drop 0.00; 0.68 keeps the voice, task 1946's bug when both are low); largest level gap 0.0 dB, noise floor gap 0.0 dB, clipped samples added 0: holds
