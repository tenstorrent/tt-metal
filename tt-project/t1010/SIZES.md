# t1010: /home/smarton/fasth3/data on blx04, sizes and what was freed

Measured with `du -x` (a hard-linked file counts once), the same way the submit check
(`tt-project/harness/bin/fasth3-blx04-disk`) measures it: it refuses FastH3 device jobs over 800 G.

## Before (21:16 PST 2026-11-28): 795.67 G

The 25 largest folders (full listing: `du-before.txt`; task states: `task-states.txt`):

| folder | G | task status | largest parts | task |
|---|---|---|---|---|
| t990 | 70.9 | done (protected by the spec) | dit_cache 62.1 G, jit 7.6 G | Background stability of the low-res and Sol defaults against dense on  |
| ltx25 | 66.2 | no task | diffusion_models 39.1 G, text_encoders 24.5 G | model files |
| t772 | 65.4 | failed | dit_cache 62.2 G, out 2.1 G | Sol on H3 as served (user #971/#975): dense-step and layer schedule, q |
| t972 | 62.5 | done | dit_cache 62.1 G | continue: LightX2V reference cells (h3-fast-r2v) dense against Sol d2  |
| t932 | 47.3 | done (protected by the spec) | dit_cache 38.6 G, jit 7.5 G | Step cache on 10Eros-Max Non-Turbo (50 steps, sulphur's 'Full steps'): |
| t940 | 44.8 | done (protected by the spec) | dit_cache 38.6 G, jit 4.3 G | Step cache on Mystic Full once sulphur adds it: speed, quality verdict |
| t807 | 39.6 | done | dit_cache 38.6 G, out 1.0 G | 10Eros-Max: the model card's sparsity arms (card13, card10, wf10) besi |
| t648 | 39.0 | done | dit_cache 38.6 G | Redesign FastH3's H3 AdaLN table speed-up for current ltx-rt, device-t |
| t789 | 28.1 | done | jit 27.8 G | Low-res first steps on H3 alone (o93, plan #775 task E; continues #780 |
| t773 | 27.9 | done | jit 27.8 G | Sol mask reuse across calls and steps, or fixed per-model masks, on H3 |
| t498 | 24.5 | done | text_encoders 24.5 G | LTX-2.5: switch to the Aug-17 Gemma-4 text encoder (HF rev 1b92891ced+ |
| gemma-3-12b-it | 22.7 | no task |  | model files |
| t1003 | 22.5 | queued (protected by the spec) | jit 21.1 G, out 0.7 G | LightX2V image jobs: LoFi ring attention matmuls on by default (image  |
| t916 | 22.2 | done | jit 20.7 G, out 0.6 G | LightX2V (full H3) at 10 s: LoFi ring attention matmuls with Sol - spe |
| t974 | 20.8 | done (protected by the spec) | jit 19.7 G, out 0.5 G | LightX2V image jobs under realtime: one dense Sol step and the pre-ste |
| t914 | 16.9 | done | out 16.2 G | H3 VAE decode: tile overlap 32 and LoFi decoder matmuls - quality verd |
| t1006 | 13.0 | queued (protected by the spec) | jit 12.2 G | Sol on the full-resolution step after the low-res steps: 10Eros-Max v1 |
| t1001 | 12.4 | done | jit 12.2 G | Low-res first 3 of 4 steps on by default for 10Eros-Max v1.0 Turbo 10  |
| t985 | 12.4 | done | jit 12.1 G | 10Eros-Max 10 s at 4 forwards: first 2 forwards low-res on by default  |
| t977 | 12.4 | done | jit 11.9 G | continue: 10Eros-Max 10 s text cell runs Sol at tau 1.97 with the pool |
| t962 | 10.8 | done | jit 7.5 G, dit_cache 1.4 G | H3 warm-up covers the default-on low-res first-step cells, so their fi |
| t979 | 9.8 | done (protected by the spec) | jit 7.3 G, out 0.9 G | Sol on Mystic and 10Eros-Max reference jobs: quality verdict per cell, |
| t764 | 8.7 | done | masks 8.5 G | SOL gap on 10Eros (user #971): why sparse ring attention gives 0.99x a |
| t960 | 8.2 | done | jit 7.2 G | Land Mystic's Sol preset and the 10 s Sol default on ltx-rt after the  |
| t707 | 6.9 | done | vbench_env 6.3 G, vbench_cache 0.5 G | 10Eros H3 LoFi ring matmuls: VBench on 5 seeds, an audio check, then t |

`du` counts a hard-linked file in the first folder it reaches, so after the links below a folder's own
figure depends on the order (t789 shows 0.7 G, t773 27.9 G: they now share one copy).

## Step 2, hard links (lossless): 84.4 G freed, 303,333 paths

While this task ran, tonight's jobs took the folder from 795.67 G to 806 G (gate reading at 21:28 PST:
"holds 806 G (limit 800)"). After the links: **720.80 G** (738099 M, `du-after-links.txt`, 21:33 PST);
`fasth3-blx04-disk` exits 0 again.

Tool: `dedupe.py` (plan, then apply). It reads only folders of finished tasks (done, cancelled, failed,
superseded per `task-states.txt`), never the spec's protected folders (t927, t932, t940, t974, t979, t990,
t997, t1003, t1006, t1007, t1008) or folders of open tasks, and replaces a copy only in a folder of a done
or cancelled task. Files are compared by size and sha256 (read with O_DIRECT, 4 threads, cores 16-23
through `fasth3-cpu`), must have the same owner, mode and ACL, and a group that gives no right others lack.
A copy is linked to a temporary name beside it and renamed over it, after its inode, size and mtime are
checked again and no running process has it open (`/proc/*/fd`, `/proc/*/maps`). Files written in the
last hour are left alone.

- Converted weights (`dit_cache`, files of 1 MiB and more): 202.5 G hashed, 24 identical paths, 0.1 G.
  The big transformers in t772, t972, t648 and t807 are different models of the same size, not copies.
- Kernel caches (`jit*`, files of 4 KiB and more): 147.1 G hashed. Pass 1 (same group): 100,127 paths,
  38.0 G. Pass 2 (group differs, mode 0644 or 0666, so no right changes; t789's files were group 999,
  t773's 3014): 203,182 paths, 46.3 G.
- Linked file types: `.elf`, `.o`, `.dephash`, `.gch`. The kernel build (ltx-rt `tt_metal/jit_build`) writes each
  to a private name and renames it into place, so a later build never changes a linked file under another
  folder; `.elf.xip.elf` is rewritten at load, with the same bytes (it is derived from the `.elf` beside it).
- Left unlinked on purpose: about 216,000 identical text files (`.h`, `.d`, `.log` and the like; about
  0.5 G) that a build rewrites in place.
- Check after: all 303,333 linked paths sit on the kept file's inode; 324 sampled files read back with the
  sha256 recorded before the link; no temporary name left.
- Ledgers (not in git, 150 MB): `jit/linked.jsonl`, `jit2/linked.jsonl`, `dit/linked.jsonl` (copy, kept
  file, size, sha256, old and new inode), `jit/hashes.tsv`.

| what | copy replaced in | linked to the file in | paths | G freed |
|---|---|---|---|---|
| kernel cache | t789 | t773 | 72834 | 27.2 |
| kernel cache | t977 | t916 | 28268 | 11.3 |
| kernel cache | t985 | t916 | 23124 | 9.0 |
| kernel cache | t1001 | t916 | 23124 | 9.0 |
| kernel cache | t1001 | t962 | 18792 | 7.4 |
| kernel cache | t960 | t916 | 13964 | 5.8 |
| kernel cache | t946 | t916 | 10708 | 4.1 |
| kernel cache | t1001 | t985 | 6692 | 2.8 |
| kernel cache | t1001 | t889 | 5878 | 2.6 |
| kernel cache | t959 | t916 | 5872 | 2.4 |
| kernel cache | t1001 | t960 | 2968 | 1.2 |
| kernel cache | t1001 | t959 | 1990 | 0.9 |
| kernel cache | t977 | t946 | 6 | 0.2 |
| kernel cache | t960 | t959 | 1990 | 0.2 |
| kernel cache | t977 | t959 | 1990 | 0.2 |
| kernel cache | t985 | t959 | 1990 | 0.2 |
| kernel cache | t962 | t772 | 24 | 0.1 |
| both | 15 more pairs under 0.05 G each | | 83119 | 0.0 |
| total | | | 303333 | 84.4 |

## Step 3, deletes: none

The folder is under 760 G after the links, so nothing was deleted. Not deleted, listed for the next time
room is needed (all of done tasks, no open task's script or symlink points at them; checked 21:25 PST):

| cache | G | task | rebuilt by |
|---|---|---|---|
| `t972/dit_cache/minimax-h3/transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0` | 61.7 | #972 done | `tt-project/t972/prep972.sh` (reflink copy of sulphur's entry), or the job converts it from the adapter in `~/models/lightx2v-h3-turbo/` |
| `t773/jit` and `t789/jit` (one shared copy now: both must go) | 27.8 | #773, #789 done | the job's first run |
| `t916/jit` and its linked copies in t977, t985, t1001, t960, t946, t959 | about 21 | #916 done; t1003's and t1006's scripts name t916/jit and t1001/jit as the source of their copies | the job's first run |

## What large data is left (21:33 PST), with its owner

| folder | G | owner task | what it holds |
|---|---|---|---|
| t990 | 70.9 | #990 done, protected | converted weights 62.1 G (v1t, v1tm and reference transformers), kernel cache 7.6 G |
| t772 | 70.0 | #772 failed | converted weights 66.8 G that open tasks' folders link to (t828, t932, t940, t974, t999, t1003): must stay; grew 4.6 G tonight |
| ltx25 | 66.2 | none (LTX model files) | diffusion_models 39.1 G, text_encoders 24.5 G; LTX work is stopped (user #978): untouched |
| t972 | 62.5 | #972 done | converted ref2v-turbo weights 61.7 G (first candidate above), clips |
| t932 | 47.3 | #932 done, protected until 12-05 | converted weights 38.6 G, kernel cache 7.5 G |
| t940 | 44.8 | #940 done, protected until 12-05 | converted weights 38.6 G, kernel cache 4.3 G |
| t807 | 39.6 | #807 done | converted weights 38.6 G; 530 symlinks of t990 point into it: stays while t990 does |
| t648 | 39.0 | #648 done | converted 10Eros weights 38.6 G; t828's links (used by open tasks) point into it: must stay |
| t773 (+ t789) | 27.9 | #773, #789 done | kernel cache 27.8 G, one copy shared by both (second candidate above) |
| t498 | 24.5 | #498 done | LTX text encoders (te0817 shares the inode); may equal ltx25/text_encoders, not checked: LTX stop |
| gemma-3-12b-it | 22.7 | none (model files) | Gemma encoder weights |
| t1003 | 22.7 | #1003 queued, protected | kernel cache 21.1 G (reflink copy of t916's), clips |
| t916 (+ t977, t985, t1001, t960, t946, t959) | 22.2 | #916 done | kernel cache 20.7 G, one copy shared by seven folders |
| t974 | 20.8 | #974, protected | kernel cache 19.7 G, clips |
| t914 | 16.9 | #914 done | clips and decode outputs 16.2 G (results: not for this task) |
| t1006 | 13.0 | #1006 queued, protected | kernel cache 12.2 G (reflink copy of t1001's), clips |
| t979 | 10.4 | #979, protected | kernel cache 7.7 G, clips |
| t764 | 8.7 | #764 done | mask dumps 8.5 G (results) |
| t707 | 6.9 | #707 done | the VBench environment 6.3 G that scoring uses |
| t915 | 6.6 | #915 queued | sol-h3-vae 6.0 G |
| t962, t792, t828, t927, t924, t900 | 4.3 to 6.0 each | #962, #792, #828 done; #927 protected; #924 queued; #900 done | kernel caches, clips (t792 out 5.3 G), converted VAE weights open tasks link to (t828), reference clips (t924) |

Why the folder grows: each landing task makes a reflink copy of an earlier task's kernel cache (7 to 21 G),
and `du` counts a reflink copy in full although the disk holds it once. The protected folders alone hold
about 80 G of such copies (t1003, t974, t1006, t979, t990, t932, t940); once those tasks close, the same
`dedupe.py` pass links them without loss.
