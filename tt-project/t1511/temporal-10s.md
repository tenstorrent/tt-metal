# t1511: frame-to-frame change of the dense SDPA output error (CPU emulation, bf16, fast exp)

dump: /home/smarton/fasth3/data/t1511/dump; devices [3], Q chunks 8..16; all values relative to the rms of the float64 output.

### f1_b00, device 3, global rows 31232..33280 (2080 frame pairs x dims, 520 still; float64 output moves 29.2 % between frames at the median, under 12.8 % for the still quarter)

| variant | gain | error | frame-to-frame change of the error | same, still quarter | change / uncorrelated | moved chunk grid | x exact (all) | x exact (still) |
|---|---|---|---|---|---|---|---|---|
| exact | 1.0046 | 2.13 % | 2.90 % | 2.38 % | 0.96 | 0 (row by row) | 1.00 | 1.00 |
| lazy as built | 1.0046 | 2.15 % | 2.92 % | 2.37 % | 0.96 | 0.093 % | 1.01 | 1.00 |
| lazy f32 acc | 1.0010 | 1.60 % | 2.24 % | 0.26 % | 0.99 | 0.081 % | 0.77 | 0.11 |
| lazy f32 slots, bf16 reads | 1.0009 | 1.62 % | 2.27 % | 0.46 % | 0.99 | 0.085 % | 0.78 | 0.19 |
| lazy, in-place add truncates | 0.8655 | 15.71 % | 8.09 % | 3.19 % | 0.36 | 0.150 % | 2.79 | 1.34 |
| lazy row accept | 1.0044 | 2.14 % | 2.92 % | 2.37 % | 0.96 | 0 (row by row) | 1.00 | 1.00 |
| lazy octave max | 1.0048 | 2.14 % | 2.91 % | 2.38 % | 0.96 | 0.057 % | 1.00 | 1.00 |
| lazy octave + f32 | 1.0011 | 1.58 % | 2.22 % | 0.26 % | 0.99 | 0.042 % | 0.76 | 0.11 |
| exact octave max | 1.0048 | 2.14 % | 2.90 % | 2.36 % | 0.96 | 0 (row by row) | 1.00 | 0.99 |
| exact, math exp | 1.0046 | 2.08 % | 2.82 % | 2.38 % | 0.96 | 0 (row by row) | 0.97 | 1.00 |
| lazy, math exp | 1.0046 | 2.08 % | 2.82 % | 2.38 % | 0.96 | 0.064 % | 0.97 | 1.00 |
- lazy as built: redo 8/2416 steps; reference max below the row's true max at the end: mean 1.28, max 11.7 octaves
- lazy f32 acc: redo 8/2416 steps; reference max below the row's true max at the end: mean 1.28, max 11.7 octaves
- lazy f32 slots, bf16 reads: redo 8/2416 steps; reference max below the row's true max at the end: mean 1.28, max 11.7 octaves
- lazy, in-place add truncates: redo 8/2416 steps; reference max below the row's true max at the end: mean 1.28, max 11.7 octaves
- lazy row accept: redo 17/2416 steps; reference max below the row's true max at the end: mean 4.30, max 16.0 octaves
- lazy octave max: redo 8/2416 steps; reference max below the row's true max at the end: mean 1.26, max 11.9 octaves
- lazy octave + f32: redo 8/2416 steps; reference max below the row's true max at the end: mean 1.26, max 11.9 octaves
- lazy, math exp: redo 8/2416 steps; reference max below the row's true max at the end: mean 1.28, max 11.7 octaves

### f1_b23, device 3, global rows 31232..33280 (2080 frame pairs x dims, 520 still; float64 output moves 49.0 % between frames at the median, under 35.6 % for the still quarter)

| variant | gain | error | frame-to-frame change of the error | same, still quarter | change / uncorrelated | moved chunk grid | x exact (all) | x exact (still) |
|---|---|---|---|---|---|---|---|---|
| exact | 0.9978 | 1.82 % | 2.28 % | 2.21 % | 0.89 | 0 (row by row) | 1.00 | 1.00 |
| lazy as built | 0.9990 | 1.83 % | 2.30 % | 2.23 % | 0.89 | 0.000 % | 1.01 | 1.01 |
| lazy f32 acc | 0.9999 | 1.06 % | 1.47 % | 1.47 % | 0.98 | 0.000 % | 0.65 | 0.67 |
| lazy f32 slots, bf16 reads | 0.9999 | 1.10 % | 1.53 % | 1.55 % | 0.99 | 0.000 % | 0.67 | 0.70 |
| lazy, in-place add truncates | 0.8471 | 16.67 % | 11.60 % | 7.04 % | 0.49 | 0.000 % | 5.09 | 3.18 |
| lazy row accept | 0.9990 | 1.83 % | 2.30 % | 2.23 % | 0.89 | 0 (row by row) | 1.01 | 1.01 |
| lazy octave max | 0.9990 | 1.83 % | 2.28 % | 2.20 % | 0.88 | 0.000 % | 1.00 | 1.00 |
| lazy octave + f32 | 1.0000 | 1.04 % | 1.45 % | 1.45 % | 0.99 | 0.000 % | 0.63 | 0.66 |
| exact octave max | 0.9991 | 1.83 % | 2.29 % | 2.20 % | 0.89 | 0 (row by row) | 1.00 | 0.99 |
| exact, math exp | 0.9991 | 1.80 % | 2.23 % | 2.16 % | 0.88 | 0 (row by row) | 0.98 | 0.97 |
| lazy, math exp | 0.9987 | 1.80 % | 2.24 % | 2.15 % | 0.88 | 0.000 % | 0.98 | 0.97 |
- lazy as built: redo 0/2416 steps; reference max below the row's true max at the end: mean 3.84, max 13.1 octaves
- lazy f32 acc: redo 0/2416 steps; reference max below the row's true max at the end: mean 3.84, max 13.1 octaves
- lazy f32 slots, bf16 reads: redo 0/2416 steps; reference max below the row's true max at the end: mean 3.84, max 13.1 octaves
- lazy, in-place add truncates: redo 0/2416 steps; reference max below the row's true max at the end: mean 3.84, max 13.1 octaves
- lazy row accept: redo 0/2416 steps; reference max below the row's true max at the end: mean 3.84, max 13.1 octaves
- lazy octave max: redo 0/2416 steps; reference max below the row's true max at the end: mean 3.82, max 13.0 octaves
- lazy octave + f32: redo 0/2416 steps; reference max below the row's true max at the end: mean 3.82, max 13.0 octaves
- lazy, math exp: redo 0/2416 steps; reference max below the row's true max at the end: mean 3.84, max 13.1 octaves

### f1_b46, device 3, global rows 31232..33280 (2080 frame pairs x dims, 520 still; float64 output moves 16.4 % between frames at the median, under 5.9 % for the still quarter)

| variant | gain | error | frame-to-frame change of the error | same, still quarter | change / uncorrelated | moved chunk grid | x exact (all) | x exact (still) |
|---|---|---|---|---|---|---|---|---|
| exact | 0.9989 | 2.38 % | 3.14 % | 1.38 % | 0.93 | 0 (row by row) | 1.00 | 1.00 |
| lazy as built | 0.9995 | 2.38 % | 3.16 % | 1.37 % | 0.94 | 0.144 % | 1.00 | 0.99 |
| lazy f32 acc | 0.9994 | 2.05 % | 2.90 % | 0.55 % | 1.00 | 0.094 % | 0.92 | 0.40 |
| lazy f32 slots, bf16 reads | 0.9995 | 2.07 % | 2.93 % | 0.61 % | 1.00 | 0.120 % | 0.93 | 0.44 |
| lazy, in-place add truncates | 0.8878 | 13.16 % | 8.41 % | 1.64 % | 0.45 | 0.202 % | 2.67 | 1.19 |
| lazy row accept | 0.9995 | 2.37 % | 3.14 % | 1.37 % | 0.94 | 0 (row by row) | 1.00 | 0.99 |
| lazy octave max | 0.9998 | 2.38 % | 3.15 % | 1.37 % | 0.94 | 0.105 % | 1.00 | 0.99 |
| lazy octave + f32 | 0.9997 | 2.05 % | 2.90 % | 0.54 % | 1.00 | 0.057 % | 0.92 | 0.39 |
| exact octave max | 1.0003 | 2.37 % | 3.14 % | 1.38 % | 0.94 | 0 (row by row) | 1.00 | 1.00 |
| exact, math exp | 0.9998 | 2.35 % | 3.11 % | 1.39 % | 0.94 | 0 (row by row) | 0.99 | 1.00 |
| lazy, math exp | 1.0000 | 2.34 % | 3.10 % | 1.36 % | 0.93 | 0.111 % | 0.99 | 0.98 |
- lazy as built: redo 10/2416 steps; reference max below the row's true max at the end: mean 5.04, max 15.8 octaves
- lazy f32 acc: redo 10/2416 steps; reference max below the row's true max at the end: mean 5.04, max 15.8 octaves
- lazy f32 slots, bf16 reads: redo 10/2416 steps; reference max below the row's true max at the end: mean 5.04, max 15.8 octaves
- lazy, in-place add truncates: redo 10/2416 steps; reference max below the row's true max at the end: mean 5.04, max 15.8 octaves
- lazy row accept: redo 50/2416 steps; reference max below the row's true max at the end: mean 7.04, max 15.8 octaves
- lazy octave max: redo 11/2416 steps; reference max below the row's true max at the end: mean 4.98, max 15.8 octaves
- lazy octave + f32: redo 11/2416 steps; reference max below the row's true max at the end: mean 4.98, max 15.8 octaves
- lazy, math exp: redo 10/2416 steps; reference max below the row's true max at the end: mean 5.04, max 15.8 octaves

### f4_b00, device 3, global rows 31232..33280 (2080 frame pairs x dims, 520 still; float64 output moves 13.6 % between frames at the median, under 4.8 % for the still quarter)

| variant | gain | error | frame-to-frame change of the error | same, still quarter | change / uncorrelated | moved chunk grid | x exact (all) | x exact (still) |
|---|---|---|---|---|---|---|---|---|
| exact | 1.0046 | 1.45 % | 1.75 % | 2.08 % | 0.85 | 0 (row by row) | 1.00 | 1.00 |
| lazy as built | 1.0047 | 1.46 % | 1.76 % | 2.06 % | 0.85 | 0.120 % | 1.01 | 0.99 |
| lazy f32 acc | 1.0010 | 0.50 % | 0.68 % | 0.20 % | 0.96 | 0.072 % | 0.39 | 0.10 |
| lazy f32 slots, bf16 reads | 1.0009 | 0.58 % | 0.80 % | 0.39 % | 0.97 | 0.097 % | 0.46 | 0.19 |
| lazy, in-place add truncates | 0.9122 | 12.83 % | 3.99 % | 2.51 % | 0.22 | 0.147 % | 2.28 | 1.21 |
| lazy row accept | 1.0046 | 1.46 % | 1.76 % | 2.06 % | 0.85 | 0 (row by row) | 1.01 | 0.99 |
| lazy octave max | 1.0049 | 1.46 % | 1.76 % | 2.06 % | 0.85 | 0.121 % | 1.00 | 0.99 |
| lazy octave + f32 | 1.0007 | 0.51 % | 0.70 % | 0.20 % | 0.97 | 0.082 % | 0.40 | 0.10 |
| exact octave max | 1.0054 | 1.46 % | 1.75 % | 2.05 % | 0.85 | 0 (row by row) | 1.00 | 0.99 |
| exact, math exp | 1.0045 | 1.45 % | 1.74 % | 2.08 % | 0.85 | 0 (row by row) | 1.00 | 1.00 |
| lazy, math exp | 1.0045 | 1.44 % | 1.75 % | 2.08 % | 0.86 | 0.120 % | 1.00 | 1.00 |
- lazy as built: redo 6/2416 steps; reference max below the row's true max at the end: mean 2.53, max 14.8 octaves
- lazy f32 acc: redo 6/2416 steps; reference max below the row's true max at the end: mean 2.53, max 14.8 octaves
- lazy f32 slots, bf16 reads: redo 6/2416 steps; reference max below the row's true max at the end: mean 2.53, max 14.8 octaves
- lazy, in-place add truncates: redo 6/2416 steps; reference max below the row's true max at the end: mean 2.53, max 14.8 octaves
- lazy row accept: redo 9/2416 steps; reference max below the row's true max at the end: mean 4.16, max 16.0 octaves
- lazy octave max: redo 6/2416 steps; reference max below the row's true max at the end: mean 2.67, max 15.0 octaves
- lazy octave + f32: redo 6/2416 steps; reference max below the row's true max at the end: mean 2.67, max 15.0 octaves
- lazy, math exp: redo 6/2416 steps; reference max below the row's true max at the end: mean 2.53, max 14.8 octaves

### f4_b23, device 3, global rows 31232..33280 (2080 frame pairs x dims, 520 still; float64 output moves 53.8 % between frames at the median, under 37.5 % for the still quarter)

| variant | gain | error | frame-to-frame change of the error | same, still quarter | change / uncorrelated | moved chunk grid | x exact (all) | x exact (still) |
|---|---|---|---|---|---|---|---|---|
| exact | 0.9959 | 1.81 % | 2.32 % | 2.28 % | 0.90 | 0 (row by row) | 1.00 | 1.00 |
| lazy as built | 0.9963 | 1.83 % | 2.32 % | 2.30 % | 0.90 | 0.241 % | 1.00 | 1.01 |
| lazy f32 acc | 0.9996 | 1.02 % | 1.43 % | 1.53 % | 0.99 | 0.097 % | 0.62 | 0.67 |
| lazy f32 slots, bf16 reads | 0.9995 | 1.07 % | 1.49 % | 1.59 % | 0.99 | 0.123 % | 0.64 | 0.70 |
| lazy, in-place add truncates | 0.8456 | 16.57 % | 12.40 % | 7.24 % | 0.53 | 0.453 % | 5.35 | 3.17 |
| lazy row accept | 0.9965 | 1.82 % | 2.31 % | 2.31 % | 0.90 | 0 (row by row) | 1.00 | 1.01 |
| lazy octave max | 0.9967 | 1.81 % | 2.31 % | 2.29 % | 0.90 | 0.180 % | 1.00 | 1.00 |
| lazy octave + f32 | 0.9998 | 1.01 % | 1.43 % | 1.56 % | 1.00 | 0.058 % | 0.62 | 0.68 |
| exact octave max | 0.9974 | 1.80 % | 2.31 % | 2.30 % | 0.91 | 0 (row by row) | 1.00 | 1.01 |
| exact, math exp | 0.9971 | 1.78 % | 2.26 % | 2.24 % | 0.90 | 0 (row by row) | 0.97 | 0.98 |
| lazy, math exp | 0.9964 | 1.79 % | 2.26 % | 2.24 % | 0.89 | 0.233 % | 0.98 | 0.98 |
- lazy as built: redo 6/2416 steps; reference max below the row's true max at the end: mean 4.37, max 15.9 octaves
- lazy f32 acc: redo 6/2416 steps; reference max below the row's true max at the end: mean 4.37, max 15.9 octaves
- lazy f32 slots, bf16 reads: redo 6/2416 steps; reference max below the row's true max at the end: mean 4.37, max 15.9 octaves
- lazy, in-place add truncates: redo 6/2416 steps; reference max below the row's true max at the end: mean 4.37, max 15.9 octaves
- lazy row accept: redo 11/2416 steps; reference max below the row's true max at the end: mean 6.08, max 15.9 octaves
- lazy octave max: redo 7/2416 steps; reference max below the row's true max at the end: mean 4.03, max 15.9 octaves
- lazy octave + f32: redo 7/2416 steps; reference max below the row's true max at the end: mean 4.03, max 15.9 octaves
- lazy, math exp: redo 6/2416 steps; reference max below the row's true max at the end: mean 4.37, max 15.9 octaves

### f4_b46, device 3, global rows 31232..33280 (2080 frame pairs x dims, 520 still; float64 output moves 9.9 % between frames at the median, under 4.8 % for the still quarter)

| variant | gain | error | frame-to-frame change of the error | same, still quarter | change / uncorrelated | moved chunk grid | x exact (all) | x exact (still) |
|---|---|---|---|---|---|---|---|---|
| exact | 0.9969 | 2.22 % | 3.04 % | 1.47 % | 0.97 | 0 (row by row) | 1.00 | 1.00 |
| lazy as built | 0.9970 | 2.24 % | 3.05 % | 1.47 % | 0.97 | 0.232 % | 1.00 | 1.00 |
| lazy f32 acc | 0.9995 | 1.96 % | 2.74 % | 0.32 % | 0.99 | 0.180 % | 0.90 | 0.22 |
| lazy f32 slots, bf16 reads | 0.9995 | 1.98 % | 2.78 % | 0.44 % | 0.99 | 0.214 % | 0.91 | 0.30 |
| lazy, in-place add truncates | 0.8794 | 13.75 % | 8.77 % | 1.75 % | 0.45 | 0.332 % | 2.88 | 1.19 |
| lazy row accept | 0.9972 | 2.22 % | 3.03 % | 1.47 % | 0.96 | 0 (row by row) | 1.00 | 1.00 |
| lazy octave max | 0.9972 | 2.23 % | 3.04 % | 1.45 % | 0.97 | 0.090 % | 1.00 | 0.99 |
| lazy octave + f32 | 0.9996 | 1.95 % | 2.73 % | 0.32 % | 0.99 | 0.035 % | 0.90 | 0.22 |
| exact octave max | 0.9979 | 2.22 % | 3.04 % | 1.44 % | 0.97 | 0 (row by row) | 1.00 | 0.98 |
| exact, math exp | 0.9971 | 2.21 % | 3.01 % | 1.48 % | 0.97 | 0 (row by row) | 0.99 | 1.01 |
| lazy, math exp | 0.9977 | 2.18 % | 3.00 % | 1.47 % | 0.97 | 0.162 % | 0.99 | 1.00 |
- lazy as built: redo 12/2416 steps; reference max below the row's true max at the end: mean 3.42, max 14.5 octaves
- lazy f32 acc: redo 12/2416 steps; reference max below the row's true max at the end: mean 3.42, max 14.5 octaves
- lazy f32 slots, bf16 reads: redo 12/2416 steps; reference max below the row's true max at the end: mean 3.42, max 14.5 octaves
- lazy, in-place add truncates: redo 12/2416 steps; reference max below the row's true max at the end: mean 3.42, max 14.5 octaves
- lazy row accept: redo 90/2416 steps; reference max below the row's true max at the end: mean 4.41, max 15.8 octaves
- lazy octave max: redo 11/2416 steps; reference max below the row's true max at the end: mean 3.62, max 13.8 octaves
- lazy octave + f32: redo 11/2416 steps; reference max below the row's true max at the end: mean 3.62, max 13.8 octaves
- lazy, math exp: redo 12/2416 steps; reference max below the row's true max at the end: mean 3.42, max 14.5 octaves
