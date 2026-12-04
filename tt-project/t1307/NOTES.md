# Task 1307 notes (the one notes file of this task)

Question: is the difference in the 2020 picture rows of the H3 text conditioning between the device and the
authors' code (LightX2V reference clip: base H3, ex4 with two reference pictures, seed 44, 158 frames, 1344x768)
bf16 precision alone or a device fault? CPU only, no device job, no fix, nothing pushed (`no_push`).

## State (2026-12-04, about 10:00 PST)

- Rule first: `/home/smarton/fasth3/private/lx-ref-dark/decoder/RULE-DECODER.txt` (88 lines, sha256 starts
  `81537825361d6351`, read-only). Its header says "written 09:15 PST"; the file's own time is 09:13 PST. It was not
  rewritten. No arm output existed when it was written.
- Scripts here: `dec1307.py` (the host decoder, layer by layer), `post1307.py` (the read by the rule),
  `chain1307.sh` (the three passes, each followed by the read).
- Smoke run (layer 1 of C0, HB, HBs) passed: 2288 rows, 2016 picture-pad rows, the authors' position ids equal the
  device's, the device's text input rows equal the embedding table and are bf16-exact, all finite.
- The full chain runs detached: `ttp detach dec1307 --cores 2 --mem-gb 16 -- tt-project/t1307/chain1307.sh`.
  - log: `tt-project/state/runs/4752/dec1307.log`; rc: `tt-project/state/runs/4752/dec1307.rc`
  - done check: `tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/4752/dec1307.rc`
  - passes in order: `C0,HB` (control and verdict arm), `M1,M2` (mixed arms), `HBs,HB2` (beside arms)
  - outputs: `/home/smarton/fasth3/data/t1307/<arm>/L01..L50.npy`, `progress.jsonl`, `post.json`,
    `post-after-<pass>.log` (blx04 change ledger entry 7276 covers that folder)
  - a rerun of `chain1307.sh` resumes each arm after its last kept layer.
- The memory check uses MemAvailable of /proc/meminfo (at least 200 GB before each pass; it read 348-359 GB).
- auto1296 of task 1296 shares CPUs 16-23: not touched. No time figure is read or written anywhere here.

## Arms (what each is)

| arm | dtype | decoder input | attention path |
| --- | --- | --- | --- |
| C0 | fp32 | the authors' fp32 tower output (task 1305's cpu-tower saves) | sdpa |
| HB | bf16 | the device's saved decoder inputs (st-merge-out, st-merge-deep0..2) | eager: softmax in fp32 |
| HBs | bf16 | the device's saved decoder inputs | sdpa: torch's bf16 softmax |
| M1 | fp32 | the device's saved decoder inputs | sdpa |
| M2 | bf16 | the authors' fp32 tower output rounded to bf16 | eager |
| HB2 | bf16 | the authors' tower run in bf16 on the host | eager |

Decision on the attention path: the rule's limits line says "norms, softmax and positions in fp32 as the authors'
code does", so the verdict arm HB runs the authors' eager path (softmax in fp32). A loaded model's default path is
sdpa (softmax in the input dtype), so HBs is run beside it and read by the same lines. If HB and HBs fall in
different classes of the rule, both are said; the rule is not rewritten.

## Code run (sources)

- The authors' decoder: transformers 5.17.0, `models/qwen3_vl/modeling_qwen3_vl.py` (sha256 starts
  `e96511fa034bd734`): `Qwen3VLTextDecoderLayer`, `Qwen3VLTextRotaryEmbedding`, `Qwen3VLModel.get_rope_index`,
  `Qwen3VLTextModel._deepstack_process`, `masking_utils.create_causal_mask`. A PyPI release; no commit recorded.
- The pipeline that picks layer 50: diffusers 0.40.0, `modular_pipelines/minimax_h3/encoders.py` (sha256 starts
  `fea751a889752ba58f15`). A PyPI release; no commit recorded.
- Weights: `/home/smarton/models/minimax-h3/text_encoder/` (14 safetensors shards, bf16 as shipped), read with
  safetensors only, Python run with `-I`.
- Host arithmetic: torch 2.14.0+cpu of `/home/smarton/fasth3/data/t1124/venv-ref`.
- The clip (quoted from task 1296's FEASIBILITY.txt, not redone): "Clip: base H3 (transformer_ref, fp32) + LightX2V
  reference adapter v1.0 768p at strength 1, 4 forwards, ex4 with two reference pictures, 1344x768."

## Device code read for the fix candidate (tree 51a4e808fa4c, no number behind it yet)

`models/tt_dit/encoders/qwen3vl/model_qwen3vl.py`:
- `Qwen3VlAttention.forward` (:693-750) takes `_ring_attention` (:803-849) when the encoder is built with
  sequence parallelism, which the pipeline does when `sp_factor > 1` (`pipeline_minimax_h3.py` :1157-1162).
- `_ring_compute_kernel_config` (:777-796): on Blackhole it returns `_sdpa_compute_kernel_config` (HiFi4,
  `fp32_dest_acc_en=True`); its docstring says the fp32 path of the ring attention is "Only tested for wormhole".
- `Qwen3VlDecoderLayer.forward` (:527-546): residual adds in bf16. The attention mask is typecast to `bfloat4_b` (:1081).
- `Qwen3VlTextEncoder.__init__` `high_fidelity_linears` (:168, :210-222): H3's loader sets it True with no switch
  (`loader_minimax_h3.py` :163).
- The tree's own note `models/tt_dit/models/MiniMaxH3.md` "## Precision" records a fused conditioner PCC of 85.82 %
  against the reference at HiFi4 (70.89 % at HiFi2), on the fl2va conditioner, "the gain is all in the 50-layer decoder".

## Exact next step

1. When the done check passes: `tail -n 8 tt-project/state/runs/4752/dec1307.log`, then read
   `/home/smarton/fasth3/data/t1307/post-after-HBs-HB2.log` (one json line: `arms_run`, `rule`, `layer_first`).
2. Read by the rule: control (C0) first; the verdict on HB; HBs beside; HB2's line (it can move 'precision alone'
   to a miss); M1 and M2; the layer read against C0; DEV against HB.
3. Write `/home/smarton/fasth3/private/lx-ref-dark/decoder/TABLE-DECODER.txt` (figures beside each rule line, the
   attention path of each arm, sources, the saves one blx04 job would need, the fix candidate with its smallest
   check, limits, `[Authored by AI]`).
4. Write result.json: message starting DC-R / DC-F / DC-X; cells rule-decoder, host-bf16, mixed-arms, layer-read.

The saves one blx04 job would need (none submitted; the coordinator's call): the device decoder's hidden state
after each of the 50 layers, 2288 rows x 5120, on arm twin of task 1305 (same tree, switches, noise and inputs),
to set beside `HB/L01..L50.npy`.
