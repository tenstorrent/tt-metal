# task 1937: FastH3's data on the data disk of yyz2-c21u08 (/mnt/raid/smarton), 12-15

Order of message id 6345 (13:31 PST): remove FastH3's own stale data until /mnt/raid has 200 G free.
Sizes are GiB from `du` at 13:52 PST (sizing/du-*.txt); free space is from `df` (1 G = 1,024 MiB).

## Free space
| when (PST) | free | what |
|---|---|---|
| 13:31 | 33 G | the order |
| 14:10 | 82.8 G (84,823 MiB) | before this task's first removal; others freed the 50 G (not this task) |
| 14:10 | 94.2 G (96,448 MiB) | after class A |
| 14:22 | 165.3 G (169,248 MiB) | others freed about 71 G more (not this task; who is not established) |
| 14:25 | 188.5 G (193,009 MiB) | after class B; task 1936's download had started at 14:23 |
| 14:27 | 242.8 G (248,577 MiB) | after class C: goal met, removals stopped |
| 14:32 | 225.2 G (230,612 MiB) | task 1936's download (fasth3-t1936/v1t.safetensors.part, 36.8 G then) is the writer |
| 14:40 | 237.2 G (242,920 MiB) | task 1936's raw file complete (37.5 GiB, sha256 equal at 14:34); others freed about 12 G more |
| 14:42 | 236.2 G (241,819 MiB) | the scorer's build is back (see Mistake) |
| 15:03 | 232.6 G (238,166 MiB) | before task 1936's leaf |
| 15:17 | 191.7 G (196,342 MiB) | task 1936's leaf written (39,543 MiB); before step E |
| 15:18 | 196.0 G (200,718 MiB) | after step E (the coordinator's decision of 15:00 PST: options 3 and 4) |
| 15:20 | 195.5 G (200,171 MiB) | last read of this task; task 1936's raw file (37.5 G) and its leaf (38.6 G) both on the disk |

This task removed 102.6 G (105,039 MiB): A 11.4 G, B 25.7 G, C 61.2 G, step E 4.3 G. Without it the disk would stand
at about 93 G free. 200 G (204,800 MiB) is 4.5 G away at 15:20 PST and is passed once task 1936 removes its raw file
(37.5 G, its own file by the coordinator's decision): then about 233 G.

## Removed (L = /mnt/raid/smarton/fasth3-c21u08)
| folder | size | class | proof it was stale |
|---|---|---|---|
| L/build-ee42344e8464, marker L/DONE-build-ee42344e8464, L/tmp/stagebuild-ee42344e8464 | 2.0 G | A | build of tree ee42344e8464 for task 1686 (done); no KEEP.txt, open task folder, harness tool or process names it |
| L/t1686/cache/jit-ee42344e8464 | 2.4 G | A | kernel cache of that tree |
| L/cache/jit_prof1637 | 3.0 G | A | kernel cache of task 1637's profile runs (done) |
| L/t1758/cache | 2.9 G | A | kernel cache of the VBench scorer's device backend; the next device scoring job makes it again |
| L/t1758/build | 1.0 G | A, WRONG, put back | see "Mistake" below |
| L/t1686/out, 90 files | 9.78 G | B | each file equal in size and sha256 to its copy on blx04 (sizing/B/proven.tsv); task done |
| L/t1712/pack 27 files, L/t1712/out 36, L/t1712/tree-2714361fe8e8 2 | 4.86 G | B | same |
| L/t1693/out, 48 files | 2.37 G | B | same |
| L/t1700/out, 58 files | 2.27 G | B | same |
| L/cpu1917, 253 files | 1.96 G | B | same (task 1917's CPU reference run, done) |
| L/out/t924v 2 files, L/t924/ref 25 | 1.75 G | B | same |
| L/out/flashon-f1c, -f1c-r2, flashoff-f1a, -f1a-r2, flashld-f1d, 64 files | 1.31 G | B | same |
| L/out/t1617fl, t1617flb, 72 files | 0.84 G | B | same |
| L/out/t1612-flash 22, t1713-* 45, t1742-h1 6, pe1637 3, pt1637 1 | 0.5 G | B | same |
| L/models/minimax-h3/transformer_ref, 16 files | 61.7 G | C | raw ref2va transformer of base H3: 14 weight files equal in sha256 and size to public MiniMaxAI/MiniMax-H3 at 12253298adb8 (sizing/C), a copy on blx04; no open task loads it on the box, no KEEP.txt names it, no leaf of it on the box, no process had it open. Refetch about 5 min (65 s + 3 min check, L/t1707/fetch-ref.log), no device job |
| fasth3-t1735 whole (venv 1,568 MiB, dl-whisper 1,458, dl-ecapa 85, set 21, proof-t1806 2, scripts, hf-home) | 3.1 G | E | the copy task 1806 made of the voice-likeness measure for one night (12-14); tasks 1735, 1806, 1932 done; no open task folder, harness tool, KEEP.txt or process names it; only ours, no mount, no open file, links only inside it and to /usr/bin/python3.10 (sizing/E/chk.txt); venv = pip packages, dl-* = public HF downloads; the 59 small files (26 MB) copied to blx04 /home/smarton/fasth3/data/t1937/t1735-small first, sha256 equal (sizing/E/small-*.sha); original at yyz2-c31u02:/mnt/raid/smarton/fasth3-t1735, remake by tt-project/t1806/copy1806.sh |
| L/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors | 1.3 G | E | task 1757 done; no leaf of v1.2 on the box, no open task or kit script names it; sha256 c3d4a2cf618e equal to blx04's copy (/home/smarton/models/lightx2v-h3-turbo) and its SHA256SUMS; public on huggingface.co/lightx2v/Minimax-h3-Turbo |

Class D (leaves of unused models): not needed, and there is none: every leaf in L/cache/dit belongs to LightX2V,
HyperFlow, Flash or the base (text encoder, VAE, vision tower).

## Mistake, repaired in this run
Class A removed L/t1758/build (1.0 G, mostly hard links to the lane's build-f1d42f712847) and L/t1758/cache as the
build and kernel cache of done task 1758. harness bin/fasth3-score-device (the scorer's device route, task 1855)
still reads L/t1758 through drv/box1758.sh; my check looked at open tasks and KEEP.txt, not at the harness tools.
No scoring job ran in between (last job folder 12-13). Repair: restore1758.sh runs box1758.sh's own `asm` mode,
which makes the build again from the lane's build and the staged archives with every file checked by sha256
(restore1758.log). The kernel cache is made again by the next device scoring job, which pays the compile once.
Result 14:41:42 PST: `ASM_OK build files=28352 + 119 left-out run-time files, sha256 all equal; weights 6 files sha256
equal`, `RESTORE_END rc=0 build=yes marker=yes`.

## Kept
| folder | size | why |
|---|---|---|
| L/cache/dit (LightX2V 62.1 G, HyperFlow 62.1 G, text encoder 46.9 G, Flash 35.8 G, VAE 4.6 G, vision tower 1.3 G) | 213.6 G | one leaf of each model a standing route runs here; task 1936's KEEP.txt names parts |
| L/models/minimax-h3 without transformer_ref | 134.2 G | the one raw copy of the H3 base; KEEP.txt |
| L/models/flash 25.6 G, L/models/lightx2v-h3-turbo 5.2 G, L/models/upscaler 0.4 G | 31.2 G | raw weights of Flash and LightX2V |
| L/cache/jit | 19.6 G | kernel cache of the lane's trees; KEEP.txt |
| L/build-f1d42f712847, L/tree-ba296b215de6 | 2.0 G + tree | task 1936's KEEP.txt |
| L/build-a29b7b89691c, L/tree-a29b7b89691c, L/venv, L/home, L/hf-home, L/in, L/bin, L/tasks | | the lane's own kit |
| L/t1895 5.4 G, fasth3-t1895 1.1 G, fasth3-t1792/venv and src-flash | | task 1895's author render (runs until 18:00-19:15 PST) |
| fasth3-t1936 | 37 G and growing | task 1936 (open) |
| L/t1847 3.5 G, fasth3-t1841 1.5 G | | left to tasks 1865 and 1933 |
| fasth3-checks 4.0 G, fasth3-score 2.8 G, L/t1758 (scorer, vbcache 0.8 G) | | standing routes |
| results with no copy on blx04: L/t1757/out 5.1 G, fasth3-t1792/dev-out 4.6 G, rest of L/t1686/out 3.1 G, L/t1712/pack 2.85 G, L/t1712/out 2.7 G, L/t1700/out 2.0 G, L/cpu1917 1.7 G, L/out/t1612-flash 0.67 G, L/t1693/out 0.4 G, L/out/u1637 0.27 G, L/out/flashon-t1630-sc1 and flashoff-t1630-sc1 0.24 G each, latents of L/out/t1713-* | about 24 G | keep rule 5 |
| L/cpu1917/text-lxr-fl-bf16/embeds.pt (47 MB), L/cpu1917/ref-lxr-fl-s44-bf16/block-ckpt.pt (1.67 GB) | 1.6 G | sha256 differs from the blx04 copy |

## FastH3's, not proven stale (kept)
| folder | size | what a proof needs |
|---|---|---|
| L/t924/weights (Sol-H3-VAE, study stopped) | 6.2 G | a second copy with equal sha256 |
| L/uv-cache 3.3 G, fasth3-t1792/uv-cache 1.1 G | 4.4 G, of which only 0.3 G would come free | almost all files are hard-linked into venvs: files with link count 1 are 284 MiB (L) and 38 MiB (t1792) (sizing/E/box-check.txt) |
| 15 old trees on the lane: L/tree-{0d5718737a0f, 29a433ebbce3, 4d95a9387816, 606bbb2b9876, 6922546cce57, 77a54c85f2b5, b3c81d4fdda5, e6b750851e27, ba296b215de6h1}, L/t1686/tree-{9fba0aeb7d9e, d9649bb06011, ee42344e8464}, L/t1693/tree-d9649bb06011, L/t1700/tree-d9649bb06011, L/t1757/tree-3dba04a274bc | 3.9 G on disk, 2.8 G in files with link count 1 (15:20 PST) | per tree: that no open task, job env or harness tool names it and that no result lies inside (follow-up) |

## Not FastH3's (not touched)
/mnt/raid/smarton/cache (102.4 G: tt-metal-cache 90.4 G, tray-test-kcache 11.9 G) is Quad's moved ~/.cache (ledger
8171, by Quad); no FastH3 record names a subfolder. ttp-bench-gsplat, ttp-bench-optb, home-moved-*: not touched.

## Ledger
Ended, undo not run: 8828. Texts rewritten to say what is gone: 9660, 8515, 8827, 8987, 9086, 9699, 9777
8507, 9949, 10678, 10727 (ledger-edit2.py, ledger-edit3.py). The texts before: sizing/ledger-list-1355.txt.
Step E (ledger-edit4.py; the texts before: sizing/E/ledger-list-1520.txt): ended, undo not run: 10112 (folder
fasth3-t1735 is gone). Rewritten: 9936 (the v1.2 adapter file is gone; L/t1757 stays), 10678 (dl-lx's weight file is
among the 253 files; the link cpu1917/weights-lxr.safetensors dangles). 10727 already says what went there.

## After task 1936's leaf (the coordinator's reading of the target, update of 14:36 PST)
Task 1936's converted leaf of about 41 G is still to be written: 236.2 G less 38-41 G leaves about 195-198 G, so
2-5 G under 200 G (and the scorer's kernel cache takes about 3 G again at its next device job).
Class D proper has no candidate (no leaf of an unused model). Options, none taken without the coordinator's word:
| option | frees | cost to remake |
|---|---|---|
| fasth3-t1936/v1t.safetensors, once task 1936's leaf is built and checked | 37.5 G | public file, sha256 on record (fasth3-t1936/SHA256SUMS); refetch 11 min (14:23-14:34 PST) |
| L/t924/weights (Sol-H3-VAE; study stopped) | 6.2 G | no second copy on record: a copy elsewhere first, or the files are lost |
| fasth3-t1735 (venv, whisper download; task done) | 3.1 G | DONE 15:18 PST (step E) |
| turbo v1.2 adapter | 1.3 G | DONE 15:18 PST (step E). L/cpu1917/dl-lx gave nothing: its one 1.3 G file had gone in class B at 14:24 PST (sizing/B/proven.tsv line 613), this table counted it twice at 14:41 PST |
| one standing leaf: Flash 35.8 G, LightX2V 62.1 G, HyperFlow 62.1 G, text encoder 46.9 G | 36-62 G | one conversion job on the box each, and the route is down meanwhile (keep rule 6) |

## Step E, 15:02-15:20 PST (the coordinator's decision of 15:00 PST)
Options 3 and 4 taken: fasth3-t1735 whole and the turbo v1.2 adapter, 4.3 G by df (4,449 MiB; removed-E.log).
Option 2 (L/t924/weights) not taken: no second copy. Option 1 (the raw low-step file) is task 1936's to remove.
Left: 4.5 G to 200 G until that file goes; then about 233 G. Later gains: task 1939 (fasth3-t1792, up to 8 G after
task 1895), task 1933 (fasth3-t1841, 1.5 G at 21:30 PST). The scorer's kernel cache takes about 3 G at its next job.
