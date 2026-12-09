# Task 1577: inside the blocks, from the dumps (video rows; audio in the JSON)

Device arm O with the CPU prompt rows (blx04 job 350) against the authors' float32 CPU forward 0. Relative L2.

## Norm kernels: the device's norm against the authors' formula on the device's own input

| device block (authors') | norm1 own | norm1 carried in | norm1 total | norm2 own | norm2 carried in | norm2 total | formula check n1 / n2 |
|---|---|---|---|---|---|---|---|
| 00 (00) | 0.56 % | 0.34 % | 0.65 % | 0.83 % | 1.34 % | 1.58 % | 6.4e-08 / 9.3e-08 |
| 20 (23) | 0.34 % | 3.90 % | 3.92 % | 0.36 % | 4.03 % | 4.04 % | 7.2e-08 / 7.4e-08 |
| 24 (27) | 0.29 % | 4.86 % | 4.87 % | 0.33 % | 5.90 % | 5.91 % | 7.1e-08 / 7.9e-08 |
| 27 (30) | 0.30 % | 9.30 % | 9.32 % | 0.31 % | 11.19 % | 11.19 % | 7.3e-08 / 8.1e-08 |
| 30 (33) | 0.32 % | 19.28 % | 19.30 % | 0.28 % | 21.64 % | 21.64 % | 7.2e-08 / 7.8e-08 |
| 34 (37) | 0.32 % | 32.33 % | 32.36 % | 0.31 % | 31.64 % | 31.65 % | 7.2e-08 / 7.7e-08 |
| 38 (41) | 0.33 % | 46.79 % | 46.83 % | 0.30 % | 46.72 % | 46.72 % | 7.2e-08 / 7.5e-08 |
| 46 (49) | 0.33 % | 27.95 % | 27.97 % | 0.31 % | 26.58 % | 26.58 % | 7.1e-08 / 7.3e-08 |

Formula found on the CPU dump: rms norm eps 1e-5, times (1 + AdaLN row 1), plus AdaLN row 0 for norm1; rows 4 and 3 for norm2.

## Error each half adds (share of the CPU's stream after the half), the half's update, the floor from bf16 storage

| device block (authors') | in | attention half adds | its update | bf16 floor | after attention | feed-forward half adds | its update | bf16 floor | out |
|---|---|---|---|---|---|---|---|---|---|
| 00 (00) | 0.58 % | 1.77 % | 93.33 % | 0.18 % | 1.79 % | 1.18 % | 88.20 % | 0.24 % | 2.14 % |
| 20 (23) | 2.80 % | 0.90 % | 20.35 % | 0.21 % | 2.96 % | 0.61 % | 17.74 % | 0.19 % | 3.14 % |
| 24 (27) | 4.01 % | 1.61 % | 44.28 % | 0.18 % | 3.29 % | 3.20 % | 50.10 % | 0.23 % | 5.09 % |
| 27 (30) | 7.33 % | 4.17 % | 50.13 % | 0.19 % | 6.17 % | 7.87 % | 70.21 % | 0.25 % | 10.21 % |
| 30 (33) | 17.08 % | 9.11 % | 63.37 % | 0.21 % | 13.05 % | 16.40 % | 89.96 % | 0.29 % | 20.74 % |
| 34 (37) | 25.31 % | 13.28 % | 51.50 % | 0.18 % | 20.83 % | 18.50 % | 70.98 % | 0.28 % | 27.59 % |
| 38 (41) | 37.85 % | 17.61 % | 48.08 % | 0.20 % | 32.93 % | 28.78 % | 60.18 % | 0.25 % | 39.24 % |
| 46 (49) | 25.66 % | 13.93 % | 56.82 % | 0.21 % | 23.77 % | 5.36 % | 47.05 % | 0.22 % | 20.06 % |

## Output error by latent frame (video rows by position id) and in the 1 % strongest channels

- block 00: frames 1.0 2.6 2.8 2.8 2.8 2.3 2.7 2.8 2.8 2.9 2.3 2.6 2.7 2.9 3.0 2.4 2.7 2.9 2.9 2.9 2.4 2.7 2.8 2.9 3.0 2.4 2.7 2.9 2.9 2.9 2.4 2.8 %; the 1 % strongest channels hold 65 % of the signal and 64 % of the error; stream rms 2.20
- block 20: frames 2.5 3.2 3.7 2.6 2.2 2.0 2.5 3.6 3.3 3.3 2.8 4.7 3.0 3.2 2.9 2.8 2.7 4.2 3.1 3.6 4.2 2.7 3.7 3.5 2.7 2.8 3.2 2.5 3.1 2.4 2.8 3.2 %; the 1 % strongest channels hold 61 % of the signal and 68 % of the error; stream rms 349.84
- block 24: frames 4.2 5.0 7.6 4.7 3.9 4.1 4.7 5.5 5.0 4.5 5.2 7.0 4.5 4.4 4.8 5.3 4.7 7.1 5.8 4.7 5.8 4.6 4.8 5.3 4.4 5.0 5.2 4.5 4.6 4.1 4.9 5.5 %; the 1 % strongest channels hold 49 % of the signal and 42 % of the error; stream rms 346.30
- block 27: frames 6.7 9.7 10.7 10.1 8.6 9.2 10.3 10.7 9.9 9.5 11.7 10.9 10.7 9.3 10.3 11.5 10.3 14.6 11.9 11.1 11.3 11.5 9.7 10.9 8.7 10.4 10.4 10.1 9.3 8.9 10.7 9.6 %; the 1 % strongest channels hold 38 % of the signal and 15 % of the error; stream rms 562.27
- block 30: frames 12.0 19.2 19.5 21.9 20.4 19.0 23.8 21.9 21.2 20.5 20.7 23.4 21.8 20.6 21.4 21.7 21.4 24.7 23.5 24.7 21.6 23.3 20.4 22.6 19.7 19.2 22.4 21.8 20.2 20.0 20.7 16.5 %; the 1 % strongest channels hold 28 % of the signal and 6 % of the error; stream rms 850.37
- block 34: frames 15.6 25.9 16.0 31.8 19.1 16.8 33.5 33.8 33.3 20.5 30.8 35.2 35.4 19.8 35.6 33.7 21.9 25.9 37.9 39.2 19.9 36.2 19.7 36.8 35.1 31.4 36.0 23.2 45.7 34.9 35.3 28.5 %; the 1 % strongest channels hold 51 % of the signal and 16 % of the error; stream rms 1076.98
- block 38: frames 21.5 33.0 26.7 41.4 30.7 28.0 43.1 44.1 43.4 33.6 41.1 45.4 46.4 33.7 47.8 45.3 35.2 39.7 49.4 51.2 33.4 48.0 32.2 49.1 48.0 44.1 47.3 37.4 48.8 47.1 47.1 40.9 %; the 1 % strongest channels hold 42 % of the signal and 9 % of the error; stream rms 1275.14
- block 46: frames 11.8 19.8 15.7 16.4 16.7 16.3 16.9 17.2 17.2 17.3 16.6 16.9 18.1 19.3 20.4 20.9 20.5 21.3 21.7 22.2 22.6 21.9 22.7 23.1 23.2 24.1 22.6 23.0 23.2 23.7 24.9 23.0 %; the 1 % strongest channels hold 28 % of the signal and 2 % of the error; stream rms 4847.16
