# What FastH3 has staged on exabox (`/data/smarton/fasth3/`)

> **2026-12-17, task 2071: most of what this file lists is no longer on exabox.** `/data` was 96% full
> (ttproject's note 12c73cc4f8828be1). Removed from `/data/smarton/fasth3/`: `dit_cache/`, `models/`, `t1451/`
> (Flash weights, caches, packed trees), `trees/`, `jit/`, `cpm-cache/`, `uv-cache/`, `python_env/`, `ccache/`,
> `t48/`, `t1424/in/`, `vbench_env/`, `vbench_cache/`, and the result folders `runs/`, `score/`, `t789/`, `t832/`,
> `t1029/` (their files are on blx04: fetched run folders, or `/home/smarton/fasth3/data/exabox-keep/` for what
> was only there; lists in `tt-project/t2071/`). Kept: `bin/` (toolkit), `nodes/` (pre-check files), `uv-python/`
> and the small task folders. Before the next exabox job every weight, cache, tree and environment must be staged
> again from blx04 with the scripts named below; for scoring: `tt-project/exabox/score-stage.sh cache`, then
> `env` (until then `fasth3-score` skips its exabox route by itself). The tables below are the record of 12-09.

Written by task 1585. Read of the login node at **00:12 EST 12-09** (05:12:33 UTC), one ssh over the shared
connection; raw output: `tt-project/t1585/exabox-read2.txt` (script: `tt-project/t1585/read2.remote.sh`).
Node states read again at **00:23 EST 12-09** (`exabox-read3.txt`, `exabox-read4.txt` there).
blx04 sums come from blx04's own records (`SHA256SUMS` files) or were computed there by this task.
`/data` is NFS, 80 T, 8.1 T free at the read.

## Nodes of bh_wan_machines at 00:23 EST 12-09 (the other seven rows as at 00:12 EST, unchanged)

| node | state | who / why | FastH3 can use it tonight |
| --- | --- | --- | --- |
| bh-glx-120-b02u02 | drained | diim-913-bus-bar | no |
| bh-glx-120-b02u08 | drained, not responding | diim-963-bus-bar | no |
| bh-glx-120-b03u02 | drained | 82:00.0 reset soak | no |
| bh-glx-120-b03u08 | drained, not responding | system-lid-closing-hritwik | no |
| bh-glx-120-b04u02 | allocated | cglagovich job 261394 `cg_glx_hold`, 5 d 10 h left | no (held) |
| bh-glx-120-b04u08 | allocated | amorrison job 266786, 6 h limit, ends by about 05:58 EST | not before that job ends; then it needs our pre-check and a staging batch (no `.ok` there) |
| bh-glx-120-b05u02 | drained | diim-1207-smarton-bus-bar | no |
| bh-glx-120-b05u08 | idle | pre-checks 266829 and 266833 passed at 00:10 and 00:11 EST; task 1557's stage job 266835 ran 00:12:26-00:13:53 EST and FAILED, exit 77: `device open failed (Query mappings failed on device 0 (0000:01:00.0): No such device)`; in all three jobs no chip answered a clock or firmware read. The toolkit marked the node bad at 00:21:59 EST (`nodes/bh-glx-120-b05u08.bad`); it has no `.ok` | **no**: its chips do not open; the guard admits only a new pre-check there. Needs the cluster's admins (never reset by us) |

So no node tonight: the one node that is not drained or held (b05u08) cannot open its chips.
Pending in the partition at the read: nwoodall's jobs and smarton jobs 266823, 266813 and 265994 (another project's,
not FastH3's).

## Weights

| what | exabox path | files, size | sha256 | equal to blx04 |
| --- | --- | --- | --- | --- |
| HyperFlow Flash (fl2va, bf16) | `t1451/flash/fl2va_bf16/` | config.json 5,350 B; 6 shards 5,365,163,944 + 5,068,974,528 + 5,341,047,744 + 5,344,351,120 + 5,302,498,352 + 1,011,854,376 B; index json 72,345 B (27.4 GB) | below | 9 of 9 (`/home/smarton/fasth3/data/flash/SHA256SUMS.fl2va_bf16`: these 8 and the author's script, see below) |
| H3 base (`minimax-h3`) | `models/minimax-h3/` | 60 files: transformer 16 files 66.28 GB, text_encoder 23 files 66.73 GB, vae 5 files 10.42 GB, audio_vae 2 files 0.61 GB, processor, tokenizer, scheduler, audio_scheduler, model_index.json | each file has a `.ok` record | 60 of 60 (`/home/smarton/models/minimax-h3/SHA256SUMS`), sizes equal |
| H3 LightX2V adapter (4 steps) | `models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors` | 1,383,677,808 B | 97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b | yes |
| HyperFlow adapter (8 steps) | `models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors` | 2,795,328,008 B | 9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447 | yes |
| Text encoder | `models/minimax-h3/text_encoder/` | 23 files, 66.73 GB | part of the base's 60 | yes |
| VAE (video, audio) | `models/minimax-h3/vae/`, `audio_vae/` | 5 files 10.42 GB, 2 files 0.61 GB | part of the base's 60 | yes |
| Latent upscaler (two-pass recipe) | `t1451/upscaler/upscaler.safetensors` | 364,309,088 B | e45171c819d6e80b288ec10b164160632a0da661833174d5d4d1818e3defe4e9 | yes (blx04 `/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors`: e45171c819d6e80b288ec10b164160632a0da661833174d5d4d1818e3defe4e9) |
| ErosMax v1.0 low-step | `models/10eros-max/10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors` | 40,222,982,712 B | 204b9a5d…476b (`.sha256ok` beside it) | recorded by task 1451 |
| ErosMax beta7 | `models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors` | 40,265,608,072 B | 8a670bf9…6a29 (`.sha256ok` beside it) | recorded by task 764 |

Flash sums (exabox `t1451/bin/flash.sha256`, each equal to blx04's):

```
c2bf235def9d93533087ed8decebe6664bcb26fc98c5a944fd0e5338cb67f968  config.json
2ecbdc09128a86d2764478e1aeea4551bb97b418370cfdc58fd61273d814ba9b  diffusion_pytorch_model-00001-of-00006.safetensors
5eab76f555488d4cd0a61f32a3bcfce34c7a777a739a641e97ca52e02f190350  diffusion_pytorch_model-00002-of-00006.safetensors
1f7e46fbefdd9fbc6fcbdb54f36c9776d4642220107ffb3c6e3cd387fb0e163e  diffusion_pytorch_model-00003-of-00006.safetensors
f3084fd43a292377243e0bf14e606af7ec243935083f98c7cfb8a46bdf3f8495  diffusion_pytorch_model-00004-of-00006.safetensors
e94b4b44531fff80440eb728dd5e800961cbea2a82d389b6dc688ac82261658c  diffusion_pytorch_model-00005-of-00006.safetensors
ead01b7b1c4785caa7cd1bd10d329afa8bab0c6ca0ee3dd8f55d47f7c6f5e7e8  diffusion_pytorch_model-00006-of-00006.safetensors
43e7e17c9c303087297b8bcaf027fa66ca86da94ec91c9ecaa038600a76d8ef4  diffusion_pytorch_model.safetensors.index.json
```

The author's script `fl2va_bf16/hyperflow_h3_flash_transformer.py` (19,169 B, sha256
e03d07005cacd8d662625678aeadd85746ed301b5354ca92b40d0d7aa9e7d8d8, equal to blx04's) was copied by task 1585 at
00:27 EST 12-09 (ledger entry #8456). Only the CPU test `test_flash_minimax_h3.py` names it.

Not on exabox:

- Flash for reference pictures (`ref2va_bf16`, blx04 `/home/smarton/fasth3/data/flash/ref2va_bf16`) and the base's
  `transformer_ref` (16 files, 62 G on blx04). Only reference-picture jobs need them.
- The converted Flash transformer (the `TT_DIT_CACHE_DIR` leaf). The first Flash job on exabox converts it from the
  shards; blx04's leaf is too big for the tunnel (about 2 MB/s).

## Converted-weight caches

- `t1451/dit_cache/minimax-h3/`: `audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3`,
  `comfy_pruned_v1t_40222982712_resident_adaln` (ErosMax v1.0), `text_encoder`, `vae_decoder_t7_h16_w16_pxdenorm`,
  `vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc`, `vision_tower`. No Flash transformer leaf yet.
- `dit_cache/all/minimax-h3/` (190,940 MB, of 11-27): the base transformer, base + LightX2V and base + HyperFlow as
  resident leaves, 63,647 MB each.
- `dit_cache/eros/` (107,650 MB): ErosMax beta7.

## Built trees (`trees/<name>`, each with all 40 libraries)

| tree | commit | exabox build key | size |
| --- | --- | --- | --- |
| t1451 | 9ef37adb150f (ltx-rt of 12-07) | 4fdc728bdeb9… | 708 MB |
| t764tip | f5a3c0431f34 | bb82109aee38… | 3,517 MB |
| t767 | d149eaae9a9c | 94edc1c0… | 3,617 MB |
| t769 | 74c28b7e4a20 | a99e1d62… | 3,418 MB |
| t772 | 25085da5ae65 | bb82109aee38… | 3,419 MB |
| t847 | e993d7b0178a | bb82109aee38… | 1,448 MB |
| t871 | 5911b3c5ec63 | f8599578… | 3,420 MB |

The ltx-rt tip **ba296b215de653fbed0076d0a75e3e1915e176db** has exabox build key
**8dbf2bb0fb0881e50c0a3ea60dee997cb89d4640** (`fh_build_key` of `remote/fh-lib.sh`, computed on blx04 from the
commit's file list). 632e733c626 has the same key, so every tree from 632e733c626 to the tip shares one build.
Against t1451's build it differs in 6 C++ files (kernel prewarm, `tt_metal.cpp`, `distributed.cpp`, the ttnn device
binding). **Not built yet**: a build is a Slurm job on a node and no node can take one
(read of 00:23 EST 12-09). The command is in `tt-project/t1585/NOTES.md`. Without the shared build, the first job
submitted from a worktree at the tip builds the tree itself (a build job of up to 30 min before the device job);
later trees with the same key copy that build with `--share-build`.

## A Flash job on exabox

Job script header (the toolkit's `fh_h3_env` sets the ErosMax defaults of `run764.sh`; a Flash job undoes those two
and points at the Flash files):

```bash
. $FH_BIN/fh-h3-env.sh; fh_h3_env $FH_TREE_DIR
unset H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT
export MINIMAX_H3_MODEL_PATH=/data/smarton/fasth3/models/minimax-h3
export MINIMAX_H3_FLASH_PATH=/data/smarton/fasth3/t1451/flash
export TT_DIT_CACHE_DIR=/data/smarton/fasth3/t1451/dit_cache
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 HF_HUB_OFFLINE=1
# adapters, where the script wants them:
#   /data/smarton/fasth3/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
#   /data/smarton/fasth3/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
```

Submit line (from the project root; the job script ends by `FH_DEADLINE`, exits 75 when out of time with its
progress kept, and writes under `FH_OUT`):

```bash
ttp detach <name> --idle-ok "waits on the exabox broker" -- tt-project/exabox/submit.sh \
  <your worktree at 632e733c626..ba296b215de6> <your job script> \
  --node <a node the table above calls usable> --time 30 --repeat 3 --share-build --wait-node 120 \
  --name <name> --purpose "t<N> <what>"
```

`--share-build` takes the tip's shared build (a copy on the login node, about a minute, no build job on the node).
The first Flash job converts the Flash transformer into the cache, hence `--repeat`. Never `--time 20`.
One FastH3 job at a time on the node; the guard refuses a submit that cannot start at once, and `--wait-node` makes
the run's driver try again every 2 min.

## Other boxes on FastH3's machine list (`machines.allowed`), 00:13 EST 12-09

| box | state | usable for a FastH3 device job tonight |
| --- | --- | --- |
| blx04 | the project host; serves users | only what can run nowhere else, one job at a time |
| exabox | above | none tonight (b05u08's chips do not open; the rest drained or held) |
| yyz2-d30u08 | not ours since 12-15 (user msg 6293: handed to another company) | none: no job, check, copy or login there |
| yyz2-c21u08 | Quad offers it; it waits for the user's machine list | (left to the coordinator) |
| yyz2-c31u02 | Quad's row: no device, tray 4 PCIe fault until the data centre's repair (DIIM-916); CPU-only for us until 12-15 (checks spill) | no; host CPUs only |
| yyz2-d26u08 | Quad's row: no device, tray 1 ASIC 5 (05:00.0) NOC data error until the data centre's repair (DIIM-915) | no |

Source: `ttp machines list`, `ttp config FastH3 machines.allowed`, Quad's
`/home/smarton/quad/results/yyz2-803/box-status.tsv` (updated 00:13 EST 12-09),
`tt-project/harness/bin/fasth3-boxes-cpu-only.txt` and `fasth3-boxes-withdrawn.txt`.

In the registry but not FastH3's to use: blx06 (lent out, held), cs04, f101, f102 (serving), f201, f202, quad1-4,
cirrascale, g05blx02, g13blx02, g15blx05 (no device broker), the sjc3 boxes (vision-models team), rel-a0* (drained
for REL), the om-* x86 hosts (CPU spill only), and the yyz2 boxes Quad's owner took back (b20u08, b20u20, c21u02,
c28u02, c28u08, c31u08, d26u02, d27u08, d30u20, d35u08; d35u02 is not ours since 12-15, user msg 6293: no job, check, copy or login there).
