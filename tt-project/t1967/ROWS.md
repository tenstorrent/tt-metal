# Task 1967 rows: the large condition buffer allocated late (blx04 broker job 039, 05:56-05:59 PST 12-16)

One process, 4x8, ltx-rt a4828ebf596f (contains 7e0d7e11c5af), ErosMax fast (v1t) as served, 10 s 1344x768,
4 forwards. Host load 19-30 during the job: the seconds are for the split, not a speed row.

## Answer
- alloc-late: the allocation SUCCEEDS. After two warm clips and three short-reference clips the first long reference
  (voice + first + last + seven more 1344x768 pictures, 9072 condition rows) bound the 149632-row buffer; no error.
- memory (the mesh allocator's view, which the tree's report prints as device 0; every mesh buffer has the same
  address on all 32 chips; my per-chip read failed: MeshDevice has no get_devices):
  before: allocated 20.959 GB of 33.508 GB, free 12.549 GB (37.5 %), largest free block 1497.4 MB a bank of 4188.5 MB (35.8 %)
  after:  allocated 21.007 GB (+0.048 GB a chip), free 12.501 GB (37.3 %), largest free block 1497.1 MB a bank (35.7 %)
  Not tight (the mark was under about 10 % free).
- long-seconds: first long call 50.83 s, second long call 14.40 s; 36.4 s is paid once per process:
  21.7 s in the prompt + reference token encode (51 programs compiled), 14.7 s in the denoise set-up (30 programs
  compiled for the longer sequence, the new sequence length's tables and the allocation). The allocation is inside
  the denoise preamble (10.4 s first call, 0.3 s second); this job cannot split those 10.1 s further.
  first: 22.76 encode + 1.49 picture encode + [15.04 set-up + 4 x 2.540 + 0.02] + 0.08 audio + 1.22 decode + 0.07 residue = 50.83
  second: 1.03 encode + 1.50 picture encode + [0.31 set-up + 4 x 2.547 + 0.02] + 0.07 audio + 1.22 decode + 0.07 residue = 14.40
  residue = time of the call outside the five timed stages (reference prepare and bookkeeping).
- short-after: the first short request again, after the long one: 9.70 s, video and audio byte-equal to its first
  render (sha 367cdba1513033f5 / audio 0667fedf21ac4a24 both times).
- Limit of the test: the process had one cell warm and five clips behind it, not a server with every cell warm
  for hours. The margin is what carries it: the long reference took 0.048 GB a chip of 12.5 GB free.

## Table (table1967.py /home/smarton/fasth3/data/t1967/out/run1)
```
load 45.7 s box g15blx04 mesh [4, 8] short_rows 8192 key None trace_denoise False trace_audio True buffers {'large': None, 'short': None} pid 2305047
00-w-s40       short    wall  39.825  stages  39.727  residue  0.098
    sections {"encoder": 6.653, "vae_encode": 8.798, "denoising": 13.047, "audio": 8.808, "vae": 2.421}
    denoise 13.047 = set-up 5.348 + 4 x 1.915 (7.660) + 0.039 after the last step
    cond rows [2016, 8192, 149632] seq [78574, 79872] misses {'encoder': 70, 'vae_encode': 288, 'denoising': 79, 'audio': 207, 'vae': 82} buffers {'large': None, 'short': None} -> {'large': None, 'short': [1, 1, 8192, 96]}
    sha 11c4a490a18c2457 audio_sha 731ae08a50743a48 load1 22.5
01-w-s41       short    wall   9.684  stages   9.619  residue  0.065
    sections {"encoder": 0.52, "vae_encode": 0.006, "denoising": 7.81, "audio": 0.07, "vae": 1.213}
    denoise 7.810 = set-up 0.104 + 4 x 1.923 (7.692) + 0.014 after the last step
    cond rows [2016, 8192, 149632] seq [78574, 79872] misses {'encoder': 0, 'vae_encode': 0, 'denoising': 0, 'audio': 0, 'vae': 0} buffers {'large': None, 'short': [1, 1, 8192, 96]} -> {'large': None, 'short': [1, 1, 8192, 96]}
    sha 0e741fcaaff6c90e audio_sha 2c681fb855a600da load1 25.73
02-a-s42       short    wall   9.937  stages   9.876  residue  0.061
    sections {"encoder": 0.4, "vae_encode": 0.355, "denoising": 7.843, "audio": 0.069, "vae": 1.209}
    denoise 7.843 = set-up 0.116 + 4 x 1.927 (7.708) + 0.019 after the last step
    cond rows [2016, 8192, 149632] seq [78574, 79872] misses {'encoder': 0, 'vae_encode': 0, 'denoising': 0, 'audio': 0, 'vae': 0} buffers {'large': None, 'short': [1, 1, 8192, 96]} -> {'large': None, 'short': [1, 1, 8192, 96]}
    sha 367cdba1513033f5 audio_sha 0667fedf21ac4a24 load1 28.2
03-a-s43       short    wall   9.959  stages   9.898  residue  0.061
    sections {"encoder": 0.403, "vae_encode": 0.365, "denoising": 7.846, "audio": 0.066, "vae": 1.218}
    denoise 7.846 = set-up 0.113 + 4 x 1.929 (7.716) + 0.017 after the last step
    cond rows [2016, 8192, 149632] seq [78574, 79872] misses {'encoder': 0, 'vae_encode': 0, 'denoising': 0, 'audio': 0, 'vae': 0} buffers {'large': None, 'short': [1, 1, 8192, 96]} -> {'large': None, 'short': [1, 1, 8192, 96]}
    sha 1d1bbafc81a87068 audio_sha cb141b67c3a811b7 load1 29.97
04-a-s44       short    wall   9.956  stages   9.896  residue  0.060
    sections {"encoder": 0.401, "vae_encode": 0.37, "denoising": 7.843, "audio": 0.072, "vae": 1.21}
    denoise 7.843 = set-up 0.104 + 4 x 1.929 (7.716) + 0.023 after the last step
    cond rows [2016, 8192, 149632] seq [78574, 79872] misses {'encoder': 0, 'vae_encode': 0, 'denoising': 0, 'audio': 0, 'vae': 0} buffers {'large': None, 'short': [1, 1, 8192, 96]} -> {'large': None, 'short': [1, 1, 8192, 96]}
    sha 21bd0e8eac52fb7e audio_sha 92e9d4bf95cccb82 load1 27.51
memory [before the long reference] programs 770 rungs 1 buffers {'large': None, 'short': [1, 1, 8192, 96]} probe 0.18 s
    DRAM     banks   8  bank    3994.4 MB  allocated    2498.5 MB  free    1496.0 MB ( 37.5%)  largest free    1428.1 MB ( 35.8%)
    L1       banks 120  bank       1.4 MB  allocated       0.0 MB  free       1.3 MB ( 98.8%)  largest free       1.3 MB ( 98.8%)
    L1_SMALL banks 120  bank       0.0 MB  allocated       0.0 MB  free       0.0 MB ( 98.8%)  largest free       0.0 MB ( 98.8%)
    TRACE    banks   8  bank      80.0 MB  allocated       3.1 MB  free      76.9 MB ( 96.2%)  largest free      76.9 MB ( 96.2%)
06-L-s45       pictures wall  50.831  stages  50.763  residue  0.068
    sections {"encoder": 22.764, "vae_encode": 1.485, "denoising": 25.217, "audio": 0.082, "vae": 1.215}
    denoise 25.217 = set-up 15.039 + 4 x 2.540 (10.160) + 0.018 after the last step
    cond rows [9072, 149632, 149632] seq [92742, 94208] misses {'encoder': 51, 'vae_encode': 0, 'denoising': 30, 'audio': 0, 'vae': 0} buffers {'large': None, 'short': [1, 1, 8192, 96]} -> {'large': [1, 1, 149632, 96], 'short': [1, 1, 8192, 96]}
    alloc_ok True
    sha 8e398cdf887568e6 audio_sha 13f31554b3f9dde5 load1 25.45
memory [after the long reference] programs 851 rungs 2 buffers {'large': [1, 1, 149632, 96], 'short': [1, 1, 8192, 96]} probe 0.179 s
    DRAM     banks   8  bank    3994.4 MB  allocated    2504.2 MB  free    1490.2 MB ( 37.3%)  largest free    1427.8 MB ( 35.7%)
    L1       banks 120  bank       1.4 MB  allocated       0.0 MB  free       1.3 MB ( 98.8%)  largest free       1.3 MB ( 98.8%)
    L1_SMALL banks 120  bank       0.0 MB  allocated       0.0 MB  free       0.0 MB ( 98.8%)  largest free       0.0 MB ( 98.8%)
    TRACE    banks   8  bank      80.0 MB  allocated       3.1 MB  free      76.9 MB ( 96.2%)  largest free      76.9 MB ( 96.2%)
08-e-s42       short    wall   9.698  stages   9.660  residue  0.038
    sections {"encoder": 0.514, "vae_encode": 0.006, "denoising": 7.85, "audio": 0.07, "vae": 1.22}
    denoise 7.850 = set-up 0.105 + 4 x 1.932 (7.728) + 0.017 after the last step
    cond rows [2016, 8192, 149632] seq [78574, 79872] misses {'encoder': 0, 'vae_encode': 0, 'denoising': 0, 'audio': 0, 'vae': 0} buffers {'large': [1, 1, 149632, 96], 'short': [1, 1, 8192, 96]} -> {'large': [1, 1, 149632, 96], 'short': [1, 1, 8192, 96]}
    sha 367cdba1513033f5 audio_sha 0667fedf21ac4a24 load1 19.73
{"at": "2026-12-16T13:59:24Z", "pid": 2305047, "kind": "pair", "video_equal": true, "audio_equal": true, "sha": ["367cdba1513033f5", "367cdba1513033f5"], "audio_sha": ["0667fedf21ac4a24", "0667fedf21ac4a24"]}
09-L2-s46      pictures wall  14.397  stages  14.332  residue  0.065
    sections {"encoder": 1.026, "vae_encode": 1.499, "denoising": 10.514, "audio": 0.071, "vae": 1.222}
    denoise 10.514 = set-up 0.308 + 4 x 2.547 (10.188) + 0.018 after the last step
    cond rows [9072, 149632, 149632] seq [92742, 94208] misses {'encoder': 0, 'vae_encode': 0, 'denoising': 0, 'audio': 0, 'vae': 0} buffers {'large': [1, 1, 149632, 96], 'short': [1, 1, 8192, 96]} -> {'large': [1, 1, 149632, 96], 'short': [1, 1, 8192, 96]}
    alloc_ok True
    sha c2ae0968750df3c5 audio_sha 902d90eef1fe0069 load1 19.01
memory [end] programs 851 rungs 2 buffers {'large': [1, 1, 149632, 96], 'short': [1, 1, 8192, 96]} probe 0.18 s
    DRAM     banks   8  bank    3994.4 MB  allocated    2504.2 MB  free    1490.2 MB ( 37.3%)  largest free    1427.8 MB ( 35.7%)
    L1       banks 120  bank       1.4 MB  allocated       0.0 MB  free       1.3 MB ( 98.8%)  largest free       1.3 MB ( 98.8%)
    L1_SMALL banks 120  bank       0.0 MB  allocated       0.0 MB  free       0.0 MB ( 98.8%)  largest free       0.0 MB ( 98.8%)
    TRACE    banks   8  bank      80.0 MB  allocated       3.1 MB  free      76.9 MB ( 96.2%)  largest free      76.9 MB ( 96.2%)
    chips {"error": "get_devices: AttributeError: 'MeshDevice' object has no attribute 'get_devices'"}
{"at": "2026-12-16T13:59:39Z", "pid": 2305047, "kind": "done", "total_s": 204.4, "long_ok": true, "form": "pictures", "pair": {"video_equal": true, "audio_equal": true, "sha": ["367cdba1513033f5", "367cdba1513033f5"], "audio_sha": ["0667fedf21ac4a24", "0667fedf21ac4a24"]}, "oom": false}
```
