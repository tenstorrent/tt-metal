- **Flash all 6, first+last: does NOT pass.** Flicker and pulse: flick text level at equal encode (worse at one crf-17 encode each), flick leaves worse at equal encode (worse at one crf-17 encode each), pulse still worse at equal encode (worse at one crf-17 encode each). Other lines: B1 worse, B2 better, B3 worse, D better, E level.
- **Flash first dense, first+last: does NOT pass.** Flicker and pulse: flick text better at equal encode (worse at one crf-17 encode each), flick leaves worse at equal encode (worse at one crf-17 encode each), pulse still worse at equal encode (worse at one crf-17 encode each). Other lines: B1 worse, B2 better, B3 worse, D better, E level.
- **Flash first dense, text: does NOT pass.** Flicker and pulse: flick still better at equal encode (better at one crf-17 encode each), pulse whole level at equal encode (level at one crf-17 encode each). Other lines: C worse, D better, E level.

| row | line | figure | arm (mean; seeds 44, 42, 43) | Console (mean; seeds 44, 42, 43) | encode of the two columns | reading |
|---|---|---|---|---|---|---|
| Flash all 6, first+last | A | flick text | 0.198 (0.198, 0.186, 0.210) | 0.235 (0.257, 0.230, 0.219) | ours at Console's bit rate, Console as delivered | level |
| Flash all 6, first+last | A | flick text | 0.330 (0.328, 0.310, 0.351) | 0.212 (0.232, 0.208, 0.196) | one crf-17 encode on both sides | worse |
| Flash all 6, first+last | A | flick leaves | 0.234 (0.222, 0.231, 0.250) | 0.222 (0.225, 0.217, 0.225) | ours at Console's bit rate, Console as delivered | worse |
| Flash all 6, first+last | A | flick leaves | 0.336 (0.318, 0.332, 0.357) | 0.206 (0.208, 0.202, 0.208) | one crf-17 encode on both sides | worse |
| Flash all 6, first+last | flicker and pulse | pulse still | 0.030 (0.048, 0.028, 0.014) | 0.008 (0.003, 0.002, 0.018) | ours at Console's bit rate, Console as delivered | worse |
| Flash all 6, first+last | flicker and pulse | pulse still | 0.128 (0.141, 0.120, 0.122) | 0.008 (0.001, 0.002, 0.019) | one crf-17 encode on both sides | worse |
| Flash all 6, first+last | B1 | B1 offset | 3.8 (3.7, 3.8, 3.9) | 0.8 (0.7, 0.7, 0.8) | one crf-17 encode on both sides | worse |
| Flash all 6, first+last | B1 | B1 ends | 4.3 (4.2, 4.7, 4.2) | 0.3 (0.3, 0.2, 0.3) | one crf-17 encode on both sides | worse |
| Flash all 6, first+last | B2 | B2 soft f8 | 1.29 (1.28, 1.30, 1.29) | 1.25 (1.26, 1.26, 1.23) | one crf-17 encode on both sides | better |
| Flash all 6, first+last | B2 | B2 soft f24 | 1.28 (1.30, 1.28, 1.27) | 1.20 (1.23, 1.19, 1.18) | one crf-17 encode on both sides | better |
| Flash all 6, first+last | B3 | B3 last offset | 2.8 (2.5, 2.8, 3.0) | 0.4 (0.1, 0.4, 0.5) | one crf-17 encode on both sides | worse |
| Flash all 6, first+last | B2 | B2 soft f8 | 1.26 (1.26, 1.25, 1.26) | 1.27 (1.26, 1.30, 1.25) | ours at Console's bit rate, Console as delivered | level |
| Flash all 6, first+last | B2 | B2 soft f24 | 1.24 (1.24, 1.23, 1.26) | 1.22 (1.25, 1.21, 1.20) | ours at Console's bit rate, Console as delivered | level |
| Flash all 6, first+last | D | D subject | 0.974 (0.973, 0.974, 0.975) | 0.967 (0.965, 0.969, 0.967) | one crf-17 encode on both sides | better |
| Flash all 6, first+last | D | D background | 0.984 (0.982, 0.985, 0.984) | 0.983 (0.984, 0.982, 0.982) | one crf-17 encode on both sides | level |
| Flash all 6, first+last | D | D imaging | 0.784 (0.783, 0.784, 0.785) | 0.785 (0.785, 0.786, 0.783) | one crf-17 encode on both sides | level |
| Flash all 6, first+last | E | stills at frames 0, 8, 24, 120, last (seed 44) | nothing named | nothing named | one crf-17 encode on both sides | level |
| Flash first dense, first+last | A | flick text | 0.192 (0.191, 0.180, 0.205) | 0.235 (0.257, 0.230, 0.219) | ours at Console's bit rate, Console as delivered | better |
| Flash first dense, first+last | A | flick text | 0.326 (0.322, 0.303, 0.353) | 0.212 (0.232, 0.208, 0.196) | one crf-17 encode on both sides | worse |
| Flash first dense, first+last | A | flick leaves | 0.235 (0.226, 0.221, 0.259) | 0.222 (0.225, 0.217, 0.225) | ours at Console's bit rate, Console as delivered | worse |
| Flash first dense, first+last | A | flick leaves | 0.336 (0.326, 0.320, 0.362) | 0.206 (0.208, 0.202, 0.208) | one crf-17 encode on both sides | worse |
| Flash first dense, first+last | flicker and pulse | pulse still | 0.055 (0.057, 0.058, 0.050) | 0.008 (0.003, 0.002, 0.018) | ours at Console's bit rate, Console as delivered | worse |
| Flash first dense, first+last | flicker and pulse | pulse still | 0.138 (0.138, 0.143, 0.133) | 0.008 (0.001, 0.002, 0.019) | one crf-17 encode on both sides | worse |
| Flash first dense, first+last | B1 | B1 offset | 3.5 (3.4, 3.6, 3.5) | 0.8 (0.7, 0.7, 0.8) | one crf-17 encode on both sides | worse |
| Flash first dense, first+last | B1 | B1 ends | 3.6 (3.4, 4.1, 3.4) | 0.3 (0.3, 0.2, 0.3) | one crf-17 encode on both sides | worse |
| Flash first dense, first+last | B2 | B2 soft f8 | 1.27 (1.26, 1.28, 1.28) | 1.25 (1.26, 1.26, 1.23) | one crf-17 encode on both sides | level |
| Flash first dense, first+last | B2 | B2 soft f24 | 1.27 (1.28, 1.27, 1.27) | 1.20 (1.23, 1.19, 1.18) | one crf-17 encode on both sides | better |
| Flash first dense, first+last | B3 | B3 last offset | 2.8 (2.6, 2.9, 2.8) | 0.4 (0.1, 0.4, 0.5) | one crf-17 encode on both sides | worse |
| Flash first dense, first+last | B2 | B2 soft f8 | 1.25 (1.25, 1.24, 1.25) | 1.27 (1.26, 1.30, 1.25) | ours at Console's bit rate, Console as delivered | level |
| Flash first dense, first+last | B2 | B2 soft f24 | 1.22 (1.22, 1.20, 1.23) | 1.22 (1.25, 1.21, 1.20) | ours at Console's bit rate, Console as delivered | level |
| Flash first dense, first+last | D | D subject | 0.974 (0.974, 0.973, 0.975) | 0.967 (0.965, 0.969, 0.967) | one crf-17 encode on both sides | better |
| Flash first dense, first+last | D | D background | 0.984 (0.983, 0.986, 0.984) | 0.983 (0.984, 0.982, 0.982) | one crf-17 encode on both sides | level |
| Flash first dense, first+last | D | D imaging | 0.784 (0.783, 0.785, 0.784) | 0.785 (0.785, 0.786, 0.783) | one crf-17 encode on both sides | level |
| Flash first dense, first+last | E | stills at frames 0, 8, 24, 120, last (seed 44) | nothing named | nothing named | one crf-17 encode on both sides | level |
| Flash first dense, text | flicker and pulse | flick still | 6.185 (10.646, 4.916, 2.993) | 7.926 (10.701, 8.485, 4.592) | ours at Console's bit rate, Console as delivered | better |
| Flash first dense, text | flicker and pulse | flick still | 6.381 (10.811, 5.128, 3.204) | 7.835 (10.621, 8.389, 4.494) | one crf-17 encode on both sides | better |
| Flash first dense, text | flicker and pulse | pulse whole | 0.302 (0.093, 0.425, 0.387) | 0.261 (0.196, 0.271, 0.315) | ours at Console's bit rate, Console as delivered | level |
| Flash first dense, text | flicker and pulse | pulse whole | 0.346 (0.124, 0.456, 0.458) | 0.251 (0.190, 0.262, 0.300) | one crf-17 encode on both sides | level |
| Flash first dense, text | C | bgstab ratio_own over Console's clip of the same seed | ratio_own mean 1.15 (s44 1.91 (camera 19.2 / 16.6 px a frame), s42 0.95 (camera 19.5 / 15.7 px a frame), s43 0.59 (camera 8.4 / 13.1 px a frame)); static_frac 0.37 against Console's 0.13 | reference | one crf-17 encode on both sides | worse |
| Flash first dense, text | C | context, not a reading of the arm: the stock twin (fl1736-stock, text, same job) over Console's clip | ratio_own mean 0.94 (s44 not made, s42 0.94 (camera 19.4 / 15.7 px a frame), s43 not made); static_frac 0.28 against Console's 0.08; 1 of 3 seeds read | reference | one crf-17 encode on both sides | stock twin: level |
| Flash first dense, text | D | D subject | 0.866 (0.830, 0.851, 0.919) | 0.885 (0.897, 0.865, 0.893) | one crf-17 encode on both sides | level (cap used: Console's spread 0.0316 comes from seed 42) |
| Flash first dense, text | D | D background | 0.916 (0.924, 0.936, 0.889) | 0.902 (0.916, 0.908, 0.883) | one crf-17 encode on both sides | level (cap used: Console's spread 0.0327 comes from seed 43) |
| Flash first dense, text | D | D imaging | 0.675 (0.668, 0.634, 0.723) | 0.655 (0.653, 0.651, 0.661) | one crf-17 encode on both sides | better |
| Flash first dense, text | E | stills at frames 0, 8, 24, 120, last (seed 44) | shop sign text garbled ("Rat Tagarl" at frame 120; lettering above the shop window unreadable at frames 0 to 24) | shop sign text garbled in every frame ("YGTLIES", "Puian Per Ititi", "GUNE & MOPHES") | one crf-17 encode on both sides | level |
