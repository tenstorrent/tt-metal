# Task 1451: exabox against blx04, 2026-12-10 01:20 PST
run stage-b03u08-1210T085607

## srv-ex4fl-10-f4-eu-s44
srv-ex4fl-10-f4-eu-s44 | crc32 equal | latent_sha256 equal | noise_sha256 equal | request equal
  exabox crc32 ae80a7e9 latent aaceb484c11d1c71 | blx04 crc32 ae80a7e9 latent aaceb484c11d1c71
frames 243: all equal, byte for byte (PSNR inf, largest difference 0)
srv-ex4fl-10-f4-eu-s44: fur window 100,330,320,240 against the start picture; sign text and leaves: flicker of still pixels
| box | fur detail (frame:x) | fur luma (frame:grey levels) | fur flicker | sign-text flicker | leaves flicker |
|---|---|---|---|---|---|
| exabox | 0:0.91 8:0.93 24:1.26 120:1.23 | 0:-6.4 8:-7.8 24:-8.1 120:-7.3 | 1.06 | 0.55 | 0.40 |
| blx04 | 0:0.91 8:0.93 24:1.26 120:1.23 | 0:-6.4 8:-7.8 24:-8.1 120:-7.3 | 1.06 | 0.55 | 0.40 |
/home/smarton/fasth3/data/t1516/match/crop-fur-srv-ex4fl-10-f4-eu-s44.jpg
/home/smarton/fasth3/data/t1516/match/crop-sign-srv-ex4fl-10-f4-eu-s44.jpg

## srv-ex4fl-10-f3r1-2e-s44
srv-ex4fl-10-f3r1-2e-s44 | crc32 equal | latent_sha256 equal | noise_sha256 equal | request equal
  exabox crc32 2b59dc90 latent 05ff5d6955c95367 | blx04 crc32 2b59dc90 latent 05ff5d6955c95367
frames 243: all equal, byte for byte (PSNR inf, largest difference 0)
srv-ex4fl-10-f3r1-2e-s44: fur window 100,330,320,240 against the start picture; sign text and leaves: flicker of still pixels
| box | fur detail (frame:x) | fur luma (frame:grey levels) | fur flicker | sign-text flicker | leaves flicker |
|---|---|---|---|---|---|
| exabox | 0:0.86 8:1.04 24:1.73 120:1.75 | 0:-6.2 8:-6.8 24:-7.2 120:-5.6 | 1.17 | 0.46 | 0.39 |
| blx04 | 0:0.86 8:1.04 24:1.73 120:1.75 | 0:-6.2 8:-6.8 24:-7.2 120:-5.6 | 1.17 | 0.46 | 0.39 |
/home/smarton/fasth3/data/t1516/match/crop-fur-srv-ex4fl-10-f3r1-2e-s44.jpg
/home/smarton/fasth3/data/t1516/match/crop-sign-srv-ex4fl-10-f3r1-2e-s44.jpg

## Added by run 6542 (task 1557, 12-10 04:30 EST): sha256 of the decoded frames, checked by hand
Node bh-glx-120-b03u08, partition bh_wan_machines. Pre-check: Slurm job 269549 (03:54:51-03:55:06 EST 12-10, COMPLETED).
Staging batch with both clips: Slurm job 269553 (03:56:19-04:12:47 EST 12-10, COMPLETED, limit 30 min).
Each .yuv is 376,233,984 bytes = 243 frames of 1344x768 4:2:0. Exabox sums: parts/clips.sha256 of the run (made on the node);
blx04 sums: `fasth3-cpu sha256sum /home/smarton/fasth3/data/t1422/out/srv/<clip>.yuv` at 04:25 EST 12-10.
| cell | clip | frames | sha256 exabox | sha256 blx04 twin | equal |
|---|---|---|---|---|---|
| match-1pass4 | srv-ex4fl-10-f4-eu-s44 (one pass, 4 forwards) | 243 | 01dc79d6e15911a19bac80098672e56e0ca8a3e86263a6c9fe0a5404e94fa988 | 01dc79d6e15911a19bac80098672e56e0ca8a3e86263a6c9fe0a5404e94fa988 | yes |
| match-fast | srv-ex4fl-10-f3r1-2e-s44 (fast recipe) | 243 | 6dc2bc1f4069cd2a2c1401b98cea5540d7d2b5cbd0ba0ca45425d0f09ccd788c | 6dc2bc1f4069cd2a2c1401b98cea5540d7d2b5cbd0ba0ca45425d0f09ccd788c | yes |
