# t1849: disk relief on yyz2-d35u02 (/mnt/raid), 12-13 22:11-22:31 PST

Asked by tt-buddy note 4d7e9ce83d38a5a6. Answer filed as note ba8b6b7670308dd7 (22:30 PST).

## df /mnt/raid (880 G)
- before: 41 G free, 96 % (22:11 PST; 41359 MiB at 22:13 PST)
- after: 215863 MiB free (210.8 GiB, 226 GB), 77 % (22:29 PST)

## GROWS
No FastH3 folder grew. At 22:11 PST the disk lost about 0.1 GB a minute in ttp-bench-optb
(another project's rsync, `--bwlimit=2000`). The faster loss before (78 -> 56 -> 41.8 GB) was not
attributed. 22:25 -> 22:29 PST: 106 MiB lost.

## Table (MiB; lane = /mnt/raid/smarton/fasth3-d35u02)
| entry | MiB | state | why |
|---|---|---|---|
| lane/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln | 39543 | removed 22:13 | ErosMax converted weights, rebuilt by the next job that needs them |
| lane/cache/dit/minimax-h3/text_encoder | 48018 | removed 22:14 | converted weights, rebuilt by the next device job that encodes a prompt |
| /mnt/raid/smarton/fasth3-t1831 | 24337 | removed 22:17 | task 1831's chain runs on yyz2-d30u08; no process of it on the box; its links pointed only into our lane cache |
| lane/cache/dit/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 | 63578 | removed 22:24 | LightX2V fl2v converted weights (not the reference transformer), rebuilt by the next LightX2V job |
| lane/cache: Flash entry transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9 | 36706 | kept | Flash on the newest tree (spec) |
| lane/cache: vae_decoder, vision_tower, audio encoder and decoder, vae_encoder, jit caches | 12608 | kept | small parts Flash jobs need |
| lane/models | 309409 | kept | CPU renders of tasks 1825 and 1792 map 5 files; 4 files hard-linked by the serving project; goal reached without it |
| lane/out, t1736, t1735, t1812 | 29923 | kept | 26884 MiB of them not on blx04; copy runs at 0.64 MiB/s |
| lane/venv, tree-*, build-*, uv-cache, hf-home, bin, in, jobs, tasks, tmp | about 7000 | kept | spec; the serving project copies the venv |
| /mnt/raid/smarton/fasth3-t1792, fasth3-t1825fold | 2652 | kept | renders running |

Removed: 175476 MiB (171.4 GiB).

## Checks before each removal (rmcheck1849.sh)
Only smarton-owned files, no special files, one device id, no mount point, no hard link over 1,
no symlink out of the folder (fasth3-t1831: 6 links into our own lane cache, removed as links),
no process with a cwd, exe, map or fd in it, lsof 0 names.
Not readable: fd tables of processes of other users (root about 980, mostly kernel threads;
ltx-host 4, ltx-edge-vm 1, uids 65532, 65535, nobody).

## Ledger
- 10186 (fasth3-t1831) closed.
- 9791 (lane) text now names the removed cache entries; stays open.
- 9806, 9809, 9826, 9827, 9868: what they name (v1tm025, t1736, transformer_ref, t1735) is still there; untouched.

## Left for a follow-up
out, t1736, t1735, t1812 (29.2 GiB): copy what blx04 lacks, check sha256, then remove.
- copied and sha256-checked: list-small-copied.txt (323 files, 61.7 MB) in /home/smarton/fasth3/data/d35u02-out/
- list-mid.txt: 405 .npy and .mp4 files, 5.3 GB (about 2.2 h)
- list-yuv.txt: 60 raw .yuv files of task 1736's arms, 21.5 GB (about 9 h)
Paths in the lists are relative to the lane folder.
