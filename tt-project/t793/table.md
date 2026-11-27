| model | clip | request | arm | forwards | gen wall s (reps) | first rep s | text encode | first-frame VAE encode | preamble | first step | later steps ms | denoise tail | VAE decode | audio decode | other | job | node | from |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| eros4 | 10 s (243 f) | t2v | dense | 4 | 10.05 (10.43, 9.68) | 10.21 | 0.33 | - | 0.14 | 1.88 | 1886 | 0.02 | 1.95 (2.25, 1.65) | 0.06 | 0.03 | 730 | blx04 | #793 |
| eros4 | 10 s (243 f) | t2v | sol | 4 | 9.68 (10.46, 8.90) | 10.36 | 0.25 | - | 0.13 | 1.87 | 1428 | 0.03 | 3.00 (3.76, 2.24) | 0.07 | 0.05 | 736 | blx04 | #793 |
| eros4 | 6 s (158 f) | fl2v | dense | 4 | 6.40 (6.40) | 6.29 | to end of step 1: 1.83 |  |  |  | 1136 | after the last step: 1.16 |  |  |  | 720 | blx04 | #772 |
| eros4 | 6 s (158 f) | fl2v | hf1 | 4 | 5.57 (5.57) | 5.66 | to end of step 1: 1.94 |  |  |  | 890 | after the last step: 0.96 |  |  |  | 723 | blx04 | #772 |
| eros4 | 6 s (158 f) | t2v | dense | 4 | 5.80 (5.80) | 6.02 | to end of step 1: 1.38 |  |  |  | 1048 | after the last step: 1.27 |  |  |  | 720 | blx04 | #772 |
| eros4 | 6 s (158 f) | t2v | hf1 | 4 | 5.53 (5.53) | 5.81 | to end of step 1: 1.44 |  |  |  | 765 | after the last step: 1.79 |  |  |  | 723 | blx04 | #772 |

- eros4 10 s t2v sol: later steps 1886 -> 1428 ms, 1.32x over dense (line: 1.55x = 1217 ms; 211 ms per step still to cut)
- eros4 6 s fl2v hf1: later steps 1136 -> 890 ms, 1.28x over dense (line: 1.55x = 733 ms; 157 ms per step still to cut)
- eros4 6 s t2v hf1: later steps 1048 -> 765 ms, 1.37x over dense (line: 1.55x = 676 ms; 89 ms per step still to cut)
- eros4 10 s t2v dense: gen wall 10.05 s; text encode + denoise + VAE decode 9.97 s; NVIDIA 3.73 s (8 B300): 2.70x their time, +6.32 s; program-cache misses in timed reps: 0
- eros4 10 s t2v sol: gen wall 9.68 s; text encode + denoise + VAE decode 9.57 s; NVIDIA 3.73 s (8 B300): 2.60x their time, +5.95 s; program-cache misses in timed reps: 0
