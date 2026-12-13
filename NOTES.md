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

## State (18:42 PST, after compaction 6)

- Done: step 1 table, FIRST note, data folder /home/smarton/fasth3/data/t1722/{job,out,tmp,cwd,stage,in} (ledger #9740).
- Split drivers committed (1a1f28c228b9), copies in /home/smarton/fasth3/data/t1722/job/: `split1722.py`, `run1722.sh`, `rows1722.py`,
  `blx04-submit.sh`, `job-split.spec` (TIMEOUT=300), `chain1722.sh`. CPU collect-only check passed; a5 = 200 hops, a8 = 320 hops.
- Chain launched 18:31 PST: `ttp detach chain1722` (rc file `tt-project/state/runs/6742/chain1722.rc`, log /home/smarton/fasth3/data/t1722/chain-split.log).
  No job id yet at 18:40 PST: submits refused 5 times (t1717's job first; a broker update; then sulphur's test hold
  /home/smarton/sulphur/ltx-server/tt-project/state/holds/blx04.test-hold: no FastH3 job until it lifts). It retries every 2 min, 60 tries.
- When it ends: rows in /home/smarton/fasth3/data/t1722/rows-split-1722.md (the chain sends the ROWS note), raw in out/last/results.jsonl.
- Next: read the split, write the stage table, then stop condition (device forward > 0.5 s and not parallel: proposal) or the smallest change.

## Step 5 prep (device pair), written before the change exists

- One arm a job (about 170 s of a 300 s job): `tt-project/t1722/run1722b.sh <budget> <label> <tree> <run id> [check]`, rows by `rows1722b.py`.
  Clip driver: a copy of task 1717's, /home/smarton/fasth3/data/t1722/job/drive1717.py (sha256 e1341300b565d82a), arms anc, a5, a8, a65.
- Plan `wa65-s42,a5-s42,a8-s42,a5-s42,anc-s42`: warm-up with a 6.5 s soundtrack (/home/smarton/fasth3/data/t1722/in/ref-a65.wav, the last
  6.5 s of ref-a8.wav, sha256 bcba8e4af4252ab8) pays the capture and the encoder program; then new 5 s, new 8 s, the 5 s again, the twin.
- Arms: base = /home/smarton/fasth3/data/t1709/stage/tree-2e1ce1686eb7; cut = my head staged the same way at
  /home/smarton/fasth3/data/t1722/stage/tree-<sha> (COMMIT, conftest.py, models, pytest.ini, tests, tt_py_test_utils_common);
  a third arm, cut 1 (941156b2a75e) plus my commit, for the line "within 0.5 s of its twin with cut 1 in".
- Build a29b7b89691c for all arms (what job 603 used, so bytes can match). The ltx-rt tip 7521c0d87053 differs from 2e1ce1686eb7 by one
  C++ file (the profiler's terminate path) and has no build: the pair runs on 2e1ce1686eb7 +- my change, and the push is rebased on the tip.
- 'cross-job, same box': each arm judged by its own clip minus twin.

## Route sizing from logs and code (before the split job)

- Job 603 conditioning of a8-s42: encode_prompt 0.365 s (twin 0.363), encode_references 0.748 s, draw latents 0.052 (twin 0.036). The only
  other conditioning stage is the prompt encode, 0.36 s: running the soundtrack encode beside it can hide at most 0.36 s, and only if
  one of the two leaves the chips idle (host-bound). The split job's dispatch arm says how much of the 0.68-0.74 s is host.
- Shorter program: time is about linear in hops. 604 hops now. A 10 s clip takes at most 400 hops; 8 s = 320, 5 s = 200. With a 12-hop
  margin: 8 s about 0.55x (0.38-0.41 s), 5 s about 0.35x (0.24-0.26 s). Each new length needs its own compile (seconds, to be measured in
  the short arms' first_s) unless bucketed.
- T-shard on the 8 columns: `audio_t_shard` is a preset flag read only by `_build_audio_encoder` (pipeline_minimax_h3.py:2523); True on the
  4x32 preset, off on 4x8. `MINIMAX_H3_AUDIO_T_SHARD=1` turns it on. The decoder's shard is a different setting (`audio_t_factor`).
  A flip is a one-line preset change; whether rows stay equal is in the tshard8 arm.
- Unused work: `logs_proj` and its readback (pipeline takes only the mean).

## Jobs

(none yet)
