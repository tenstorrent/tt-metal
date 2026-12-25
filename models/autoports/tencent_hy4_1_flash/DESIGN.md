# Decode design: one resident program per chip, embed to sampled token

Status: design. Numbers marked (m) are measured on this host, the rest are computed or taken from the kit's hardware
notes and are to be replaced by probe results.

## Floors (tools/roofline.py, 512 GB/s per chip, TP4, dense bfp8, experts bfp4)
| Layer | Floor | Largest parts |
|---|---|---|
| SWA + MoE (30) | ~116 us | gate 26, o_proj 26, experts 31, MoE static 13 |
| DSA + MoE (11) | ~84 us | experts 31, gate 13, o_proj 13, MoE static 13 |
| DSA + dense (layer 0) | ~106 us | MLP 66 |

The spec's target is utilization 0.5 at batch 1, 32K. The measured read rate reaches the nominal one (below).
Replicated matrices are not counted in the floor.

## Matmul cost (m): cycles per 32x32 weight tile, weights in L1, one core (tools/bench/mm_bench.py)
| Rows | bfp4 LoFi | bfp4 HiFi2 | bfp8 LoFi | bfp8 HiFi2 | bfp8 HiFi4 |
|---|---|---|---|---|---|
| 1 | 18.8 (custom_mm 10.5) | 23.5 | 18.5 (custom_mm 10.9) | 23.7 | 47.6 |
| 16 | 19.0 | not measured | 18.9 | 26.1 | not measured |

At 510 GB/s over 32 cores and 1.35 GHz a core receives a bfp4 tile every ~49 cycles and a bfp8 tile every ~92.
So 32 weight cores stay DRAM-bound at HiFi2, and for bfp8 at HiFi4; custom_mm (LoFi only) is not needed.
Relative error against torch on random data (m): bfp8 LoFi 1.8e-2, HiFi2 4e-3, HiFi4 3e-4; bfp4 4e-3 at LoFi and HiFi2.

Expert down projection: a bank holds 48 of the 384 intermediates, so its weight tiles are 16x32. The LLK rejects a
1x16 activation tile with them (wrong values), 16x16 is supported and correct (m): 40 cycles per half tile at HiFi2.
One expert on one core: ~9.1k cycles of matmul against ~10.6k of reads. DRAM-bound, with little margin.

## DRAM and NoC (m, tools/probes, device clock, all four chips)
- 32 readers, per bank 3 on NoC0 and 1 on NoC1: 510 GB/s, data checked. 2+2: ~495. 4 on NoC0: 467. 4 on NoC1: 252.
  24 readers as 2+1: 510. The split of readers over the NoCs matters more than their number.
- Multicast of 6 KB from one core to the full 11x10 grid: 0.39 us; as 20 row runs that hit only the reader cores:
  2.1 us. So activations go to an address reserved on every core, and the whole grid receives them.
- Barrier over 110 cores as a row tree: 0.55 us; flat over 50 cores 0.78 us. Gather of 31 pieces of 256 B: 0.65 us.

## Roles
- **W, 32 cores, 4 per DRAM bank (3 read on NoC0, 1 on NoC1).** One data-movement RISC streams weights in a fixed order into an L1 ring, ahead of the stage that
  uses them; TRISC multiplies in place; the other RISC moves activations. Expert weights are the only ones that wait for data
  (the router's top-16).
- **Owners.** Hold the four residual streams in fp32 L1. One reduce and one broadcast cover post-norm, stream update,
  the next hyper-connection mix and the next input norm.
- **K cores.** Attention on the KV: scores split by tokens, output split by latent columns.
- **Root.** Router top-16, scalar math of the norms and mixes, sampling.
A per-layer argument table drives a loop over the 42 layers, so there is no program launch inside a step.

## Sharding over the 4 chips
- Heads, expert and MLP intermediates, and the vocabulary are split. q_a and kv_a are replicated at first (+~0.3 ms of
  reads per step); splitting them costs an extra exchange, to be decided by the measured exchange time.
- Input-expanding matrices are split by output, contracting ones (o_proj, down) by input on the same cores, so nothing
  is gathered between them; partial sums are reduced at the owners in a fixed chip order, so replicas stay identical.
- Experts: 384 of the 1536 intermediate per chip, each expert striped over the 8 banks; the 4 readers of a bank take
  different experts; outputs are summed per core and reduced once.
- DSA latents and pooled index keys are split by sequence (group g on chip g % 4). SWA latents are a ring per user,
  held whole on each chip.

## Activations
Tile height is the batch bucket (1 or 16), one row per user: a 1-row tile costs no more than an 8-row one (m).

## Open until measured
Exchange time over Ethernet; the read rate while other cores use the NoC (the probe had it to itself); time of one
reduce/broadcast round; precision table from the fp32 reference (bfp4 experts are an assumption until then).
