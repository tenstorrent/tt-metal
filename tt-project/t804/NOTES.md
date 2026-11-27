# t804: free unused FastH3 cache space on blx04 (11-27 PST)

Data folder `/home/smarton/fasth3/data` before: 716,438 M (700 G) in one `du -x` pass at 03:17 PST; `/home` had 2,096 G free.

How readers were checked (11-27, 03:20 to 03:45 PST):
- open tasks from `ttp status FastH3`: #767 #768 #769 #772 #774 #789 #790 #792 #793 #794 #797 #798 #800 #803 #805 #806;
- every non-log file in `tt-project/t764` to `t800` and `tt-project/exabox` searched for the folder names;
- every symlink in the data folder mapped to its target (1,742 links; `ltx25` not walked);
- hard links: one `du` pass with every kept folder first, so "frees" is what only the listed folder holds;
- last access: newest file atime (`/home` is mounted relatime); a hard-linked file shares its atime with its other
  names, so for each folder the files with one link read in the last 3 days were counted: 0 in every folder below;
- processes: `ps` showed broker job 794, t790's VBench runs (t707's venv) and t789's log `tee`; none names a folder below.

## Delete list (written before any delete)

| path under data/ | size alone | frees | last access (PST) | who reads it | why safe |
|---|---|---|---|---|---|
| t634/jit | 20.3 G | 20.3 G | 11-13 06:03 | nobody; #634 done | kernel cache of a tree no open task builds |
| t636/jit | 14.1 G | 0 | 11-27 01:01 (shared inodes only) | nobody by this path; #636 done | every file is also hard-linked in kept folders, which keep the data |
| t645/jit | 10.5 G | 10.5 G | 11-13 18:03 | nobody; #645 done | kernel cache, as above |
| t647/jit | 20.4 G | 10.8 G | 11-27 01:01 (shared inodes only) | nobody by this path; #647 done | kernel cache; the shared half stays through t648/jit and t764 |
| t650/jit | 46.2 G | 15.5 G | 11-13 19:33 | only t650's own scripts; #650 done | kernel cache of #650's debug trees |
| t659/jit | 30.2 G | 5.4 G | 11-27 01:01 (shared inodes only) | nobody by this path; #659 done | kernel cache, as above |
| t503/jit | 6.0 G | 6.0 G | 11-13 03:35 | t554/run503.sh (#503, #554 done) | kernel cache of a 10-27 tree |
| t511/jit | 6.0 G | 6.0 G | 11-12 15:18 | t554/run511.sh (#511 cancelled) | kernel cache of a 10-27 tree |
| t647/dit_cache | 114.2 G | 0 by itself | 11-27 01:53 (the Turbo transformer, shared) | nobody by this path | a full hard-link copy of t648/dit_cache/turbo (every file has 3 links: t647, t648, t659) |
| t659/dit_cache | 204.8 G | 0 by itself | same | nobody by this path | a full hard-link copy of t648/dit_cache (eros and turbo) |
| t648/dit_cache/turbo/minimax-h3/text_encoder | 46.9 G | 52.0 G for these three, once the two copies above are gone | 11-13 22:06 | nobody: t772 and t774 link the text encoder from `eros` | converted weights no script and no symlink names |
| t648/dit_cache/turbo/minimax-h3/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 | 0.5 G | (in the 52.0 G) | 11-13 22:06 | nobody: linked from `eros` | as above |
| t648/dit_cache/turbo/minimax-h3/vae_decoder_t7_h16_w16_pxdenorm | 4.6 G | (in the 52.0 G) | 11-13 22:08 | nobody: linked from `eros` | as above |
| t650/dit-cache | 142.5 G | 142.5 G | 11-13 19:31 | only t650's own scripts (run650.sh, chain650.sh, 5 job specs); #650 done | converted LTX-2.5 weights (Gemma-4 encoder 50 G, 22b transformer 92 G, audio VAE, upscaler) made by #650's submesh debug runs; no later task used them, also not in the 13 days LTX work still ran; any run with `TT_DIT_CACHE_DIR` set writes them again from the weights in `ltx25`, which stay |

Expected: about 269 G freed, data folder near 431 G.

## Kept, and why

- `t648/dit_cache/eros` (95 G): `TT_DIT_CACHE_DIR` of t764, t769, t773, t789, t791, t792, t794; 9 symlinks from t772 and t774.
- `t648/dit_cache/turbo/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step...` (62 G) and
  `.../vae_encoder_t1_h256_w256...` (0.1 G): symlinked from `t772/dit_cache/all` and `t774/dit_cache/all`
  (#772 queued, #774 running); the transformer was read at 01:53 PST today.
- `t648/jit`: named by t764/chain764.sh; frees nothing (all hard-linked into t764 and later tasks).
- `ltx25` (66 G): the spec says leave it. `t498/text_encoders` (24 G), `t511/vae` (1.4 G), `t503/cache` (2.2 G):
  LTX weights and a small LTX cache that t554's run scripts name; left with LTX stopped.
- `gemma-3-12b-it` (23 G): model weights, read at 01:15 PST today.
- `t707` (6.9 G): the VBench venv and cache of t769, t789, t790 (running now).
- `t764` (15 G: masks, jit_before, jit_after), `t773` (33 G: jit, dump), `t775`, `t778`: done since 11-26, but their
  follow-ups are open (t789 copies t764/jit_after; #791 and #806 continue #773's line): left, in doubt.
- every open task's own folder (t767, t769, t772, t774, t789 to t794) and `exabox`.

## Result (11-27 03:29 to 03:35 PST)

All 14 directories on the list were deleted with `free804.sh`; before each one no symlink in the data folder
resolved into it and `lsof +D` showed no open file. Log:

```
11-27 03:29:18 PST DELETED t511/jit rm=0 lsof=clean free_before=2144527M free_after=2150658M
11-27 03:29:35 PST DELETED t503/jit rm=0 lsof=clean free_before=2150658M free_after=2156766M
11-27 03:30:52 PST DELETED t645/jit rm=0 lsof=clean free_before=2156766M free_after=2156673M
11-27 03:31:07 PST DELETED t634/jit rm=0 lsof=clean free_before=2156673M free_after=2156640M
11-27 03:31:38 PST DELETED t636/jit rm=0 lsof=clean free_before=2156640M free_after=2156576M
11-27 03:32:14 PST DELETED t647/jit rm=0 lsof=clean free_before=2156576M free_after=2167509M
11-27 03:32:46 PST DELETED t659/jit rm=0 lsof=clean free_before=2167509M free_after=2173150M
11-27 03:34:25 PST DELETED t650/jit rm=0 lsof=clean free_before=2173099M free_after=2219780M
11-27 03:34:27 PST DELETED t647/dit_cache rm=0 lsof=clean free_before=2219775M free_after=2219773M
11-27 03:34:45 PST DELETED t659/dit_cache rm=0 lsof=clean free_before=2219719M free_after=2219726M
11-27 03:34:47 PST DELETED t648/dit_cache/turbo/minimax-h3/text_encoder rm=0 lsof=clean free_before=2219726M free_after=2267737M
11-27 03:34:49 PST DELETED t648/dit_cache/turbo/minimax-h3/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 rm=0 lsof=clean free_before=2267737M free_after=2268272M
11-27 03:34:50 PST DELETED t648/dit_cache/turbo/minimax-h3/vae_decoder_t7_h16_w16_pxdenorm rm=0 lsof=clean free_before=2268246M free_after=2272919M
11-27 03:35:08 PST DELETED t650/dit-cache rm=0 lsof=clean free_before=2272919M free_after=2418907M
```

- Data folder after: 441,373 M (431 G), from 716,438 M (700 G): 275,065 M (269 G) removed.
- `/home` after: 2,363 G free, 84% used (2,096 G free at 03:17 PST).
- After the deletes: the 18 symlinks of `t772/dit_cache/all` and `t774/dit_cache/all` still resolve, and
  `bin/fasth3-blx04-disk` passes in 10 s (its `du` took 36 s before).
- The 431 G left: `t648/dit_cache` 157 G (eros 95 G, the Turbo transformer 62 G, both read by open tasks), `ltx25` 66 G,
  t772 34 G, t773 33 G, t792 30 G, `t498/text_encoders` 24 G, `gemma-3-12b-it` 23 G, t764 15 G, the other open tasks'
  folders and `exabox`.
- For a later pass, once their follow-ups close: `t773/jit` (28 G), `t773/dump` (5 G), `t764/masks` (8.5 G).
