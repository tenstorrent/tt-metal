# Task 2056 notes (decode tile overlap 32 on Flash voice + picture, LightX2V h3-fast, HyperFlow)

## State 2026-12-16 23:57 PST (run 8338)
Done: PASSLINE.md (before any clip, commit a2e13c5176e7). Flash kit for blx04 written: drive2056.py (one process,
both arms, key set in os.environ per clip, kept prompt and keyframe encodes forgotten before EVERY clip, seeds 42-44
alternated, 2 warm rounds per overlap on seed 41, resumes per seed), job2056.sh (exit 0 done / 6 failed / 7 cut),
chain2056.sh (chain_job on blx04, up to 3 sends), blx04-submit.sh (template, names only), env2056.yaml, fasth3_ab.py.
Staged on blx04 (not in git): /home/smarton/fasth3/data/t2056/{tree-0f426385c2fe (git archive of the ltx-rt tip,
COMMIT file), job, cwd, tmp, out/flash, in/flash (2052's voice inputs)}; build 91b739f8f40b.
No job sent yet, no device seconds used.

Coordinator update 23:51 PST: forget the kept encodes before every timed clip in both arms (done in the driver);
judge by decode-stage seconds, whole-clip saving only with each arm's encode rows; stop device scoring after a
deciding miss; a reader that cannot read a clip is an error row; no CPU work on yyz2-c31u02 from 01:00 PST 12-17;
yyz2-d26u08 cpu lock: wait at most 5 min, then nice 19 with a note.

Launch: `ttp detach flash2056 --idle-ok "waits on the blx04 broker" -- bash tt-project/t2056/chain2056.sh`
Result files: /home/smarton/fasth3/data/t2056/out/flash/{rows.jsonl, clip-<arm>-s<seed>.mp4, complete|failed},
chain log /home/smarton/fasth3/data/t2056/chain-steps.log.
Lane plan (lx, hf): tree-d6bd9cd803a3 on yyz2-c21u08 (2054's head; its diff to the tip touches no tile overlap code)
with MINIMAX_H3_LOWRES_STEPS=0; files run2056-box.sh, stage2056-box.sh, chain2056-box.sh to write from 2054's.

Facts read (read only):
- ltx-rt tip 0f426385c2fe: `policy.vae_tile_overlap` returns int(H3_VAE_TILE_OVERLAP) for every job when the key is
  set; unset, 32 only for first+last jobs on listed ErosMax files, else None (the VAE's 64). A job with references
  passes weights None (Flash voice runs 64 unless the key is set). Denoise traces are released only when the key is
  UNSET and a listed 32 job is built first time: neither arm here does that (confirm from the log).
- Lowest ltx-rt commit with the key: 86f0e94e2667 (11-27). Later: a40c38868afc, db64696263a9, a55b182e028f,
  91179de6a19a (12-05, listed 32 for ErosMax).
- Serving (ltx-server head 0bb90e63eec): `h3.py:273 EROS_V1_VAE_ENV = {"H3_VAE_TILE_OVERLAP": "32"}`, applied in
  `config.py:2488` only for ErosMax V1 files; nothing pins the key off for other modes; `hotswap.py:437,520-530`
  sets it on the live VAE at a swap and `worker.py:8072-8090` unsets it on a switch away. A hand-over names both.
- Tile borders at 1344x768: 32: columns 208-256, 416-464, 640-672, 864-896, 1088-1120; 64: columns 176-256, 352-432,
  528-608, 704-784, 896-960, 1088-1152; rows shared 160-256, 336-416, 512-592 (tt-project/t1066/seamcols.py).
- Task 2054 (ErosMax web default, lane job 408): decode 1.397 s at 64, 1.198 s at 32 (0.199 s); match 43.3-43.6 dB.

Boxes: Flash voice needs `flash/ref2va_bf16` and cache `t2003/dit_cache_ref`, only on blx04 -> blx04's broker.
blx04 reason: a model whose weights and warm caches are staged only on blx04 runs there, since no weights are copied
to the lane; one FastH3 job at a time, users first. LightX2V and HyperFlow: yyz2-c21u08's broker (adapters and
leaves staged under /mnt/raid/smarton/fasth3-c21u08).

Kits to copy from (never edit there): tt-project/worktrees/t2054/tt-project/t2054 (driver, lane scripts, readers),
tt-project/worktrees/t2052/tt-project/t2052 (blx04 Flash voice job), tt-project/t2010 (HyperFlow on the lane),
tt-project/t2055 (10 at once).

Next step: post the `scale:` note, launch the Flash chain, then write and stage the lane kit and the readers.
