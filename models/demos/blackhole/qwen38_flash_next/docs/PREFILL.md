# Prefill

The server prefills a prompt on the same device state the decode traces use. In every form the last prompt token is
teacher-forced through the decode traces, so decode, the MTP hand-off and the prompt-end snapshot all start from the
same state: the fp32 GDN recurrent state and conv history, the QSA KV and compressed caches, the staging tile and
raw-key ring, the PLE history and the device position.

## Forms

| form | flag | what runs |
|---|---|---|
| chunked (default) | `--prefill-mode chunked` | 128-row chunks where the prompt allows, then 32-row chunks and a padded tail; fewer than 16 rows after the alignment steps are teacher-forced |
| teacher-forced | `--prefill-mode teacher_forced` | every prompt token through the decode step |
| slab | `--prefill-slab ROWS` | slabs of ROWS rows (a multiple of 256 up to 2048; at 2048 also slabs of 8192 where the plan wants them) ahead of the 128-row chunks |

`--long-chunks` is accepted for compatibility: the 128-row chunks are the default. `--prefill-slab` implies it and
combines with `--mtp`.

## The slab

Inside a slab every layer runs all ROWS rows in one pass. The projections are ttnn matmuls over the rows (`minimal_matmul` for
those over the hidden columns) and the all-gathers ttnn ops; the work between them runs as whole-slab programs of the model:

| package (`ttnn/fused/`) | what it computes for the slab |
|---|---|
| `slab_gr` | the gated residual's read in three programs over sliced cores: `load` (the residual into L1 and its statistics), `down` (branch norms, projection to the low rank), `up` (low-rank sum, projection back, sigmoid gate); the normalized rows never leave L1 |
| `slab_scatter` | its write: each device's part of a block's output goes straight to the devices that own the columns, which add the four parts and update the residual as they land |
| `slab_gdn` | the GDN's decay and write gates and its FIR history (the recurrence is `ttnn.transformer.chunk_gated_delta_rule`) |
| `slab_qsa` | the QSA's KV writes, block selection and sparse attention, 2048 query rows per program |
| `slab_moe` | the routing rows and masks, the shared expert's SiLU product, a short slab's weighted reduce with the gated shared partial |
| `slab_experts` | a short slab's (token, expert) rows: each expert's BFP4 weights stream from DRAM once and pass along a chain of cores |
| `slab_routed` | both for an 8192-row slab, whose (token, expert) rows are ten times its hidden rows: they are summed in L1 and never written out. It untilizes the MoE's input itself and reads every expert's weights about once |
| `slab_ple` | the PLE's group norms, gate and dilated convolution |

`moe_compute` runs the experts of the 1-, 32- and 128-row forms only. A chain with 2048-row slabs and an unpaged cache of at
least 8192 rows also captures 8192-row slabs, with and without `--mtp`: an expert's weights are then read once for four times the
rows. A server with lanes also captures 256-row slabs, for short prompts and the
few rows of a conversation's next turn. The driver's cost plan (`PASS_COST_MS`) covers a prompt with the cheapest passes; the last one may be padded, and its pad rows
change no state.

With `--mtp` the MTP layer's rows run at the end of the slab body, all in one pass. A later token reads three things of that
layer: its KV rows, its compressed index blocks and the last kept rows. All three come from the layer's input, so the slab
computes and writes them and stops there: the layer's own attention, experts and output rows, which nothing reads during a
prefill, are not computed (`layer.write_slab_caches`). The 128- and 32-row forms still run the whole layer.

What the devices exchange takes the links' time for its bytes, so some of it travels as bfp8: the attention's gathered input rows,
the low-rank partials of the gated residual, the devices' parts of the attention's output and an 8192-row slab's expert sums. Weights, residual, caches and states keep their
formats. The MoE's input rows stay bf16: in bfp8, near ties of the router pick other experts, and the divergence from the
reference over the corpus's long items grew from about 0.011 to 0.014 (mean over several builds; one build varies by 0.003).
The fabric's packets carry 8 KB for this (`contracts.FABRIC_PAYLOAD_BYTES`); the decode programs keep to 4352 bytes.

The slab's resident dense-weight copies are allocated after the decode weights and the experts, and refused with the
numbers when the free DRAM would not also hold the context state, the slab's working set and a margin. A build without a
slab allocates no copies.

`/health` reports `prefill_slab_rows`.

## The first token

A greedy text request without `--mtp` prefills its whole prompt in passes. Every pass leaves the residual of one selected
row in a persistent buffer (`last_row`); after the last pass a small trace runs the final mixer, the LM head and the greedy
resolve on it, so the first token needs no decode step. The hand-off to the decode state and the prompt snapshot run
behind that trace. The snapshot includes the row: a repeat of the same prompt starts from it. Sampled, image and MTP requests
keep the last prompt token for a decode step.

The host work before the first pass is short on purpose: the reset is a trace, the prompt is tokenized in pieces on
several threads, the PLE rows are gathered straight into the upload's memory, and the text RoPE rows are built once. A slab's
trace has two parts, so that the first slab's layer 0 already runs while the PLE rows are looked up.

## Numerics

The slab is tolerance class against the chunk bodies: its matmuls accumulate K in another block order than the
per-tile DRAM-sharded programs, so each linear's output can differ by one bf16 ULP of its scale. The acceptance
records are shorter than a slab except the slab record `document`; longer prompts (the reference corpus's long items)
exercise the slab body. The 128-row and 32-row chunk bodies are not bitwise alike on every tt-metal; compare their
streams on the build in use. See [NUMERICS.md](NUMERICS.md).

## Running it

```bash
models/demos/blackhole/qwen38_flash_next/tools/run_qwen38_chat_server.sh --profile <profile> \
    --checkpoint <DIR> --cache-root <DIR> --prefill-slab 2048 [--acceptance --require-json-96]
```

The first start compiles the slab bodies' programs in the warm pass and captures their traces after the 128-row chunk
trace, then the traces around a request (reset, hand-off, snapshot, first token).
