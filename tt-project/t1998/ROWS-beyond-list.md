ROWS beyond-list arms (task 1998)

luma lines are read on raw clips; the serving host corrects them for users

Clip: ErosMax web default, first + last pictures, 10 s 1344x768, two-pass 8 small + 3 full LCM, device LCM step on, seeds 42-44, the same start noise on both sides, both sides in one job.
Rendered 12-16 PST on yyz2-c21u08 (the ErosMax lane, through the box's broker), tree ltx-rt 4f60c90b109a. The seconds are that lane's: never set beside a blx04 row.
VBench: device backend (wide sweeps and first reads); the two lines within 0.002 of their bars are rescored on CPU.
Rule (written 12-16 11:52 PST, before any clip was opened): arm minus as served against the spread of as served over its seeds; background ratio outside 0.613-1.250 on any seed = the background swims.
Nothing here lands or is set on serving.

## sol3: Sol sparse attention on the 3 full forwards (tau 1.13, the card's 13% SLA; by a patch of the driver's own process: the tree has no switch for it)
forwards: small 1-8 dense, full 1-3 sparse (Sol tau 1.13, the card's 13% SLA); no dense end (as served: small 1-8 dense, full 1-3 dense); broker job 336
seconds: as served 13.456 -> sol3 12.162, saved 1.29 s a clip (8 small forwards 0.017, 3 full forwards 1.277, other sections 0.000) | still background, grey levels a frame, seeds 42 43 44: as served 0.159 0.121 0.111, sol3 0.167 0.139 0.121, ratio 1.054 1.147 1.091 (pass) | still-quarter flicker: as served 0.204 0.186 0.190, sol3 0.303 0.286 0.304, diff +0.099 +0.100 +0.114 against bar 0.009 (MISS s42,s43,s44)
as served: 13.456 s (sd 0.020, n=6) = encoder 0.341 + picture encode 0.295 + denoising 11.546 + audio 0.057 + decode 1.196 + residue 0.022 | denoising = 8 small 5.350 + 3 full 6.180 (2.355 1.921 1.904) + residue 0.016 | steady small 0.657, full 1.913 | 1-minute load 5.8-9.4, chip clock 1350 MHz, trace misses 0
sol3: 12.162 s (sd 0.013, n=6) = encoder 0.339 + picture encode 0.295 + denoising 10.250 + audio 0.062 + decode 1.196 + residue 0.021 | denoising = 8 small 5.333 + 3 full 4.903 (1.940 1.489 1.474) + residue 0.014 | steady small 0.655, full 1.482 | 1-minute load 5.1-7.7, chip clock 1350 MHz, trace misses 0
misses (3 lines; value per missed seed, bar, miss over bar):
  VB motion_smoothness srv mean 0.9936 sd 0.0003 | sol3 mean 0.9932 | bar 0.9933 | MISS NEAR (within 0.002 of its bar: CPU rescore) [device]
  flick1923 still quarter: s42 +0.099, s43 +0.100, s44 +0.114 against bar 0.009 (11.0x, 11.1x, 12.7x)
  |luma - picture| f0: s42 +0.29, s43 +0.22, s44 +0.24 against bar 0.04 (7.2x, 5.5x, 6.0x)
VB subject_consistency srv mean 0.9697 sd 0.0042 | sol3 mean 0.9695 | bar 0.9655 | pass [device]
VB background_consistency srv mean 0.9761 sd 0.0019 | sol3 mean 0.9760 | bar 0.9741 | pass NEAR (within 0.002 of its bar: CPU rescore) [device]
VB motion_smoothness srv mean 0.9936 sd 0.0003 | sol3 mean 0.9932 | bar 0.9933 | MISS NEAR (within 0.002 of its bar: CPU rescore) [device]
VB dynamic_degree srv mean 1.0000 sd 0.0000 | sol3 mean 1.0000 | bar 1.0000 | pass [device]
VB imaging_quality srv mean 0.7359 sd 0.0224 | sol3 mean 0.7358 | bar 0.7135 | pass [device]
CPU background_consistency: as served 0.9755 0.9745 0.9784 (mean 0.9761, sd 0.0021) | sol3 0.9764 0.9774 0.9745 (mean 0.9761) | bar 0.9741 | pass
CPU motion_smoothness: as served 0.9932 0.9938 0.9938 (mean 0.9936, sd 0.0003) | sol3 0.9929 0.9934 0.9934 (mean 0.9932) | bar 0.9933 | MISS
first pass: PSNR 36.60 / 37.07 / 36.90 (worst frame 116 / 67 / 112) | PCC 0.9976 / 0.9980 / 0.9976 | audio cosine 0.94 / 0.93 / 0.97

## qkv: to_qkv matmul at lofi (MINIMAX_H3_QKV_MM_FIDELITY=lofi at load; served hifi2)
forwards: small 1-8 dense, full 1-3 dense (as served: small 1-8 dense, full 1-3 dense); broker job 338
seconds: as served 13.438 -> qkv 13.258, saved 0.18 s a clip (8 small forwards 0.114, 3 full forwards 0.088, other sections -0.022) | still background, grey levels a frame, seeds 42 43 44: as served 0.159 0.121 0.111, qkv 0.169 0.139 0.121, ratio 1.068 1.154 1.088 (pass) | still-quarter flicker: as served 0.204 0.186 0.190, qkv 0.206 0.191 0.182, diff +0.002 +0.005 -0.008 against bar 0.009 (pass)
as served: 13.438 s (sd 0.029, n=3) = encoder 0.335 + picture encode 0.298 + denoising 11.536 + audio 0.057 + decode 1.191 + residue 0.021 | denoising = 8 small 5.340 + 3 full 6.181 (2.356 1.919 1.906) + residue 0.015 | steady small 0.657, full 1.913 | 1-minute load 4.4-7.1, chip clock 1350 MHz, trace misses 0
qkv: 13.258 s (sd 0.010, n=3) = encoder 0.347 + picture encode 0.293 + denoising 11.335 + audio 0.057 + decode 1.204 + residue 0.022 | denoising = 8 small 5.226 + 3 full 6.093 (2.331 1.886 1.876) + residue 0.016 | steady small 0.641, full 1.881 | 1-minute load 4.6-5.5, chip clock 1350 MHz, trace misses 0
misses (8 lines; value per missed seed, bar, miss over bar):
  lap f0: s44 -1.1 against bar 1.0 (1.1x)
  hair share f0: s44 -0.016 against bar 0.007 (2.3x)
  |luma - picture| f0: s42 +0.27, s43 +0.25, s44 +0.15 against bar 0.04 (6.8x, 6.2x, 3.8x)
  lap f8: s44 -2.2 against bar 1.0 (2.2x)
  hair share f8: s44 -0.025 against bar 0.009 (2.8x)
  |luma - picture| f8: s42 +0.45, s43 +0.32, s44 +0.27 against bar 0.26 (1.7x, 1.2x, 1.0x)
  lap f120: s43 -7.5 against bar 5.6 (1.3x)
  last frame PSNR: s42 -0.51 against bar 0.50 (1.0x)
VB subject_consistency srv mean 0.9697 sd 0.0042 | qkv mean 0.9709 | bar 0.9655 | pass [device]
VB background_consistency srv mean 0.9761 sd 0.0019 | qkv mean 0.9756 | bar 0.9741 | pass NEAR (within 0.002 of its bar: CPU rescore) [device]
VB motion_smoothness srv mean 0.9936 sd 0.0003 | qkv mean 0.9936 | bar 0.9933 | pass NEAR (within 0.002 of its bar: CPU rescore) [device]
VB dynamic_degree srv mean 1.0000 sd 0.0000 | qkv mean 1.0000 | bar 1.0000 | pass [device]
VB imaging_quality srv mean 0.7359 sd 0.0224 | qkv mean 0.7369 | bar 0.7135 | pass [device]
CPU background_consistency: as served 0.9755 0.9745 0.9784 (mean 0.9761, sd 0.0021) | qkv 0.9760 0.9745 0.9776 (mean 0.9760) | bar 0.9741 | pass
CPU motion_smoothness: as served 0.9932 0.9938 0.9938 (mean 0.9936, sd 0.0003) | qkv 0.9933 0.9936 0.9938 (mean 0.9936) | bar 0.9933 | pass
first pass: PSNR 31.76 / 33.40 / 31.57 (worst frame 161 / 125 / 62) | PCC 0.9879 / 0.9929 / 0.9885 | audio cosine 0.46 / 0.45 / 0.53

## sol3qkv: Sol on the 3 full forwards + to_qkv lofi
forwards: small 1-8 dense, full 1-3 sparse (Sol tau 1.13, the card's 13% SLA); no dense end (as served: small 1-8 dense, full 1-3 dense); broker job 338
seconds: as served 13.438 -> sol3qkv 12.012, saved 1.43 s a clip (8 small forwards 0.121, 3 full forwards 1.301, other sections 0.004) | still background, grey levels a frame, seeds 42 43 44: as served 0.159 0.121 0.111, sol3qkv 0.184 0.157 0.130, ratio 1.160 1.300 1.168 (MISS s43) | still-quarter flicker: as served 0.204 0.186 0.190, sol3qkv 0.307 0.292 0.296, diff +0.103 +0.106 +0.107 against bar 0.009 (MISS s42,s43,s44)
as served: 13.438 s (sd 0.029, n=3) = encoder 0.335 + picture encode 0.298 + denoising 11.536 + audio 0.057 + decode 1.191 + residue 0.021 | denoising = 8 small 5.340 + 3 full 6.181 (2.356 1.919 1.906) + residue 0.015 | steady small 0.657, full 1.913 | 1-minute load 4.4-7.1, chip clock 1350 MHz, trace misses 0
sol3qkv: 12.012 s (sd 0.023, n=3) = encoder 0.335 + picture encode 0.297 + denoising 10.113 + audio 0.057 + decode 1.197 + residue 0.013 | denoising = 8 small 5.219 + 3 full 4.880 (1.941 1.475 1.464) + residue 0.014 | steady small 0.641, full 1.470 | 1-minute load 4.3-4.7, chip clock 1350 MHz, trace misses 0
misses (6 lines; value per missed seed, bar, miss over bar):
  VB motion_smoothness srv mean 0.9936 sd 0.0003 | sol3qkv mean 0.9932 | bar 0.9933 | MISS NEAR (within 0.002 of its bar: CPU rescore) [device]
  background ratio: s43 1.300 against the limit 1.250
  flick1923 still quarter: s42 +0.103, s43 +0.106, s44 +0.107 against bar 0.009 (11.4x, 11.8x, 11.9x)
  |luma - picture| f0: s42 +0.56, s43 +0.41, s44 +0.49 against bar 0.04 (14.0x, 10.2x, 12.2x)
  |luma - picture| f8: s42 +0.40 against bar 0.26 (1.5x)
  |luma - picture| f120: s42 +1.33 against bar 1.17 (1.1x)
VB subject_consistency srv mean 0.9697 sd 0.0042 | sol3qkv mean 0.9706 | bar 0.9655 | pass [device]
VB background_consistency srv mean 0.9761 sd 0.0019 | sol3qkv mean 0.9759 | bar 0.9741 | pass NEAR (within 0.002 of its bar: CPU rescore) [device]
VB motion_smoothness srv mean 0.9936 sd 0.0003 | sol3qkv mean 0.9932 | bar 0.9933 | MISS NEAR (within 0.002 of its bar: CPU rescore) [device]
VB dynamic_degree srv mean 1.0000 sd 0.0000 | sol3qkv mean 1.0000 | bar 1.0000 | pass [device]
VB imaging_quality srv mean 0.7359 sd 0.0224 | sol3qkv mean 0.7373 | bar 0.7135 | pass [device]
CPU background_consistency: as served 0.9755 0.9745 0.9784 (mean 0.9761, sd 0.0021) | sol3qkv 0.9759 0.9738 0.9780 (mean 0.9759) | bar 0.9741 | pass
CPU motion_smoothness: as served 0.9932 0.9938 0.9938 (mean 0.9936, sd 0.0003) | sol3qkv 0.9930 0.9932 0.9935 (mean 0.9932) | bar 0.9933 | MISS
first pass: PSNR 31.15 / 32.60 / 31.05 (worst frame 161 / 125 / 62) | PCC 0.9873 / 0.9922 / 0.9879 | audio cosine 0.48 / 0.49 / 0.51

## small05: half-size first pass 672x384 (MINIMAX_H3_LOWRES_SCALE=1/2; served 2/3), the stand-in for the card's 0.3 MP first pass, which cannot be set
forwards: small 1-8 dense, full 1-3 dense (as served: small 1-8 dense, full 1-3 dense); broker job 342
seconds: as served 13.461 -> small05 11.095, saved 2.37 s a clip (8 small forwards 2.370, 3 full forwards 0.003, other sections -0.007) | still background, grey levels a frame, seeds 42 43 44: as served 0.159 0.121 0.111, small05 0.153 0.105 0.101, ratio 0.963 0.869 0.913 (pass) | still-quarter flicker: as served 0.204 0.186 0.190, small05 0.184 0.178 0.216, diff -0.020 -0.008 +0.026 against bar 0.009 (MISS s44)
as served: 13.461 s (sd 0.044, n=3) = encoder 0.344 + picture encode 0.295 + denoising 11.549 + audio 0.061 + decode 1.197 + residue 0.016 | denoising = 8 small 5.354 + 3 full 6.179 (2.352 1.919 1.908) + residue 0.016 | steady small 0.659, full 1.914 | 1-minute load 5.8-7.1, chip clock 1350 MHz, trace misses 0
small05: 11.095 s (sd 0.016, n=3) = encoder 0.359 + picture encode 0.286 + denoising 9.174 + audio 0.060 + decode 1.198 + residue 0.018 | denoising = 8 small 2.984 + 3 full 6.176 (2.352 1.919 1.905) + residue 0.014 | steady small 0.360, full 1.912 | 1-minute load 7.2-9.2, chip clock 1350 MHz, trace misses 0
misses (12 lines; value per missed seed, bar, miss over bar):
  VB dynamic_degree srv mean 1.0000 sd 0.0000 | small05 mean 0.6667 | bar 1.0000 | MISS [device]
  flick1923 still quarter: s44 +0.026 against bar 0.009 (2.9x)
  lap f0: s42 -1.7, s43 -2.8, s44 -3.8 against bar 1.0 (1.7x, 2.8x, 3.8x)
  hair share f0: s42 -0.016, s43 -0.031, s44 -0.036 against bar 0.007 (2.3x, 4.4x, 5.1x)
  lap f8: s42 -4.7, s43 -6.7, s44 -5.0 against bar 1.0 (4.7x, 6.7x, 5.0x)
  hair share f8: s42 -0.049, s43 -0.067, s44 -0.041 against bar 0.009 (5.4x, 7.4x, 4.6x)
  lap f24: s42 -20.3, s43 -17.3 against bar 2.5 (8.1x, 6.9x)
  hair share f24: s42 -0.180, s43 -0.149 against bar 0.055 (3.3x, 2.7x)
  |luma - picture| f24: s43 +3.49 against bar 1.77 (2.0x)
  lap f120: s42 -9.6, s43 -17.3 against bar 5.6 (1.7x, 3.1x)
  hair share f120: s43 -0.163 against bar 0.080 (2.0x)
  loudness LUFS: s44 +1.85 against bar 1.00 (1.9x)
VB subject_consistency srv mean 0.9697 sd 0.0042 | small05 mean 0.9716 | bar 0.9655 | pass [device]
VB background_consistency srv mean 0.9761 sd 0.0019 | small05 mean 0.9756 | bar 0.9741 | pass NEAR (within 0.002 of its bar: CPU rescore) [device]
VB motion_smoothness srv mean 0.9936 sd 0.0003 | small05 mean 0.9936 | bar 0.9933 | pass NEAR (within 0.002 of its bar: CPU rescore) [device]
VB dynamic_degree srv mean 1.0000 sd 0.0000 | small05 mean 0.6667 | bar 1.0000 | MISS [device]
VB imaging_quality srv mean 0.7359 sd 0.0224 | small05 mean 0.7280 | bar 0.7135 | pass [device]
CPU background_consistency: as served 0.9755 0.9745 0.9784 (mean 0.9761, sd 0.0021) | small05 0.9752 0.9740 0.9782 (mean 0.9758) | bar 0.9741 | pass
CPU motion_smoothness: as served 0.9932 0.9938 0.9938 (mean 0.9936, sd 0.0003) | small05 0.9937 0.9934 0.9937 (mean 0.9936) | bar 0.9933 | pass
first pass: PSNR 22.98 / 21.87 / 21.91 (worst frame 137 / 67 / 52) | PCC 0.9175 / 0.8960 / 0.8782 | audio cosine -0.00 / 0.03 / 0.02

## Cells that could not run
bf8 linears: no switch in the tree (only the constructor argument ff1_output_dtype). Needs an env switch, a dtype per Linear with its fidelity entry and a bf8 weight cache of the served file, then a same-noise job.
small03, the card's first pass (0.3 MP, 736x416, 1.83x): MINIMAX_H3_LOWRES_SCALE is one fraction for both axes (46/84 is not 26/48). Needs a low-res size per axis with the pictures' low-res rows and a denoise shape of its own; the learned upscaler takes any low size.
