# t1722 audio ref cut 4: the encode of a new soundtrack

Run 6742 started 18:12 PST 12-12. Head at start 2e1ce1686eb7 (= ltx-rt minus one unrelated commit; tip 7521c0d87053).

## Step 1: stage split from existing logs (no device job needed for this part)

Source: blx04 pair job 603 (t1709, 17:36-17:38 PST 12-12), `/home/smarton/fasth3/data/t1709/out/j1212-173214/`,
cut-1 tree 941156b2a75e, env MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1, load1 about 32.

| clip | total s | encode_references | ref_encode:audio | note |
|---|---|---|---|---|
| a8-s42 (new 8 s soundtrack, warm) | 13.977 | 0.748 | 0.741 | twin anc-s42 13.147: +0.83 s |
| a5-s42-r2 (repeat) | 13.089 | 0.005 | - | kept rows (cut 2) |
| anc-s42 (twin, no audio) | 13.147 | - | - | |

- The 0.748 s = 0.741 s `MiniMaxH3AudioEncoder.forward` + 0.007 s host (key hash, pad, normalize). `_prepare_audio_encoder` 0.000 s with cut 1.
- Other stages, a8 minus twin: denoise +0.06, export +0.02, draw latents +0.016, prompt 0, decode 0.
- Program cache misses 0: every soundtrack is padded to 604 hops (483200 samples), one program for all lengths.
- No log splits the 0.741 s further: the first device job takes the inner split.
- Base tree (no cut 1) reloads the encoder per new soundtrack: +2.1 s (`_load_resident:MiniMaxH3AudioEncoder`). Cut 1 (task 1709, 941156b2a75e) is NOT on ltx-rt.
- Bytes of job 603 (for the step 5 byte match): a5 frames 8f51c38b2981 / audio 65973b7642bb; a8 12b036e1026d / fb32480ebd2e; anc b8872b87d7b1 / 56a8797e1572.

## Code facts

- Encoder: `models/tt_dit/models/audio_vae/minimax_h3/encoder_minimax_h3_audio.py`. No traced path. Unsharded on 4x8 (stereo = batch 2 over mesh rows, replicated over 8 columns), fp32.
- The audio decoder's vocoder is traced (`@traced_function` on `_forward_device`, vocoder_ltx.py): "~70 % host-bound".
  `trace_audio` is True on the 4x8 preset under MINIMAX_H3_DYNAMIC_LENGTH=0; `_decode_audio` replays it.
- drive1707 jobs open the mesh with MESH_4X8_RING (no trace_region_size) and still capture the decoder trace (25.7 MB per device).
- T-shard option (`MINIMAX_H3_AUDIO_T_SHARD=1`, factor 8 on axis 1): not bit-equal (test asserts PSNR >= 40 dB only).
- The pipeline takes only `[0]` (mean) of the encoder: `logs_proj` conv and its readback are unused work.

## Plan

1. Job 1 (encoder only, about 2 min on blx04): `tt-project/t1722/split1722.py`: staged timers with sync, dispatch vs device wait,
   arms served / nologs / traced / tshard8, row hashes.
2. Stop condition: device forward alone > 0.5 s and not parallelizable: proposal only.
3. Smallest change by the split. Test, checks, device before/after, land.

## Coordinator updates 18:24 PST (win over the spec)

- Job 613 (t1716, ltx-rt 2e1ce1686eb7): new 8 s soundtrack +2.85 s over twin before cut 1 (2.08 s encoder reload, 0.68 s forward). Rows: /home/smarton/fasth3/data/t1716/DEVICE-ROWS-1716.tsv.
- Before any proposal: say what the 0.68 s is made of (host prep, transfers, device time); size both routes (beside prompt/picture encode; a shorter program).
- Guest boxes down: device jobs on blx04 in its turn, about 300 s each, a row per clip as it ends.
- Audio refs are served on full H3 and 10eros-max via -r2v twins; LightX2V + audio ref has no served run.
- o674 (msg 5068): run open device work in parallel on idle boxes. Acked: none idle for us, so blx04.

## State (18:30 PST, after compaction 4)

- Done: step 1 table, FIRST note, data folder /home/smarton/fasth3/data/t1722/{job,out,tmp,cwd,stage} (ledger entry still to add).
- Written: `tt-project/t1722/split1722.py` (encoder-only split: served, staged, dispatch, nologs, short332/320/212/200, tshard8, traced).
- Next: `run1722.sh` (copy of /home/smarton/fasth3/data/t1709/job/run1709b.sh structure; W=/home/smarton/fasth3/data/t1709/stage/tree-2e1ce1686eb7,
  B=/home/smarton/fasth3/data/builds/a29b7b89691c), `blx04-submit.sh` (template copy), spec (TIMEOUT=300), `chain1722.sh` (chain_job, CHAIN_BOX=blx04),
  copy all to /home/smarton/fasth3/data/t1722/job/, collect-only check, `ttp detach chain1722 --idle-ok ...`.
- Then by the split: stop condition (device forward > 0.5 s and not parallel: proposal) or the smallest change.

## Jobs

(none yet)
