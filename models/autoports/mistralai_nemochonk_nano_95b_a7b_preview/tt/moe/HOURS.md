# MoE stage hours (agent-hours, estimated vs actual)

| item | est h | actual h | notes |
|---|---|---|---|
| study (ARCH/DESIGN, deepseek b1 streaming experts, custom_mm, gemma4/qwen generic_op patterns, prefill survey) | 0.5 | 0.6 | |
| expert layout + host bfp packer + converter (28 blocks) | 0.7 | 0.5 | conversion wall time ~1 h in 2 background processes |
| expert decode stage kernel + test | 1.0 | 0.5 | correct on first device run |
| router stage kernel + test | 0.7 | 0.3 | |
| combine stage kernel + test | 0.5 | 0.3 | |
| U>1 workers, pattern-B timing, act-rounding variant | 0.3 | 0.2 | |
| prefill v1 (host plan, expert generic_op, combine/up/shared in ttnn) + test | 1.5 | 0.6 | |
| prefill v2 (device router + bucketing, expert kernel over token lists, no host plan) | 1.5 | 1.0 | host routing alone cost ~30 ms at T=8192 |
| offline kernel compile checker (kcheck.py) | 0.3 | 0.3 | saves board resets on compile errors |
| decode gap analysis (wall-clock ticks per worker, ne slope, router scan unroll, opt level) | 0.5 | 0.4 | |
| device queue waits (not agent work) | - | ~1.5 | jobs wait 20-40 min for the lock |
| prefill v2 first device runs, API fixes, merged core ranges, gate/down column split | 0.5 | 0.4 | correct on the first run that reached the device |
| prefill profiling (stage marks, reader phase ticks), slot-sum kernel, shared-expert precision study | 1.0 | 0.8 | slot sum 12.8 -> 0.8 ms at T=8192 |
| prefill experts reader: chunk list pages, W2 double buffer, batched bucket reads, W1 two in flight | 0.7 | 0.5 | |
| prefill router rows split over both DM cores; packer L1 accumulation in gate/latent/up/shared linears | 0.4 | 0.4 | shared 3.29 -> 1.73 ms, moe_prefill 13.47 -> 11.87 ms at T=8192 |
| LoFi/HiFi gate+down precision emulation on captured real u (28 blocks) | 0.4 | 0.4 | basis of the framework's HiFi2 / bf16 gate choice |
| fused-block decode roles (router / expert / combine / red kernels, role.py, standalone role test) | 3.0 | 3.0 | correct on the first device run |
| decode role speedups (bbox multicasts, route relay, one-pass SFPU, host-expanded consts, cheap weight-tile fill, 24 combine cores, optional HiFi2) | 1.5 | 1.2 | B=16 956 -> 516 us, B=1 108 -> 73 us (TP=2) |
| decode experts: 4 workers per bank option, changed-rows weight fill, HiFi2 measurement, TP=4 runs | 0.5 | 0.5 | B=16 expert phase 466 -> 427 us (92% of DRAM floor), B=1 33.8 us (96%) |
| prefill floors per part at 8192 (README), whole-model gap diagnosis (sync stage marks, reader ticks, real-u dumps, host routing stats) | 0.8 | 1.0 | cause: routing skew (max-core 61 chunks vs mean 6) |
| prefill experts load-balanced plan (core 0 LPT over items, in-kernel) + block matmuls | 1.0 | 1.0 | experts 17.7 -> 7.3 ms (real u); whole model MoE 0.616 -> 0.318 s |
| list prefetch, early W1 issue, LoFi + rounded activations option, timing ablations | 1.0 | 1.0 | no measurable gain; LoFi less accurate than predicted (open) |
| compute-tick bug (wrong L1 store) found, removed, re-measured | - | 0.5 | slowed later ttnn ops in the process (shared 1.7 -> 3.0 ms) |
| L1 contract: experts CBs 1.28 -> 1.03 MB (W2 2-wide, list window, budget checks, test under reserve_decode_l1) | 0.6 | 0.7 | experts +0.23 ms, moe_prefill unchanged |
| shared-expert bias: host emulation (bfp8 conversion, bf16 chain, polynomial tanh), device stage diag, accurate-tanh act pass | 0.5 | 0.6 | cause: bf16 ttnn tanh polynomial (+0.16%) |
| prefill matmul configs pinned under the decode L1 reservation (bench_moe_mm), fused gate|down linear + split kernel | 0.6 | 0.7 | moe_prefill 11.35 -> 11.09 ms at T=8192 (gate+down 0.937 -> 0.790 ms; on at T >= 4096) |
| decode moe_ffn critical path in the whole step (diag_moe_step marks dump, per-role milestones, 28 programs x 4 chips) | 1.0 | 1.0 | head 26.5 / experts 46.3 / tail 22.8 us at B=1 |
| decode MoE landings as program landings + entry handshake (red ANNOUNCE / ENTRY / SIGNAL ops), test fallbacks | 1.0 | 0.8 | -102 KB of residents at B=16; accuracy unchanged |
| moe_ffn layout: expert workers per bank parameter, streamer fallback placement, host layout mock | 0.5 | 0.6 | EPB=4: experts -3.3 us but head +3 us (gate streamers off the bank rows): kept at 2 |
| router K-split (4 sub-routers per token at B=1), red/combine init hoists, direct route multicast | 1.5 | 0.9 | in-step moe_ffn 96.1 -> 93.0 us (head 26.5 -> 23.4) |
| SFPU passes over occupied rows only (opt-in), bfp4 expert emulation (rejected: 25% of values change) | 0.5 | 0.4 | pending device check |
| relaunch after session loss: requeue moe_rows (flag A/B in one job) | 0.2 | 0.3 | |
| prefill bucket padding: compile-per-routing check (generic_op hash: rt-arg counts only), n_valid (no experts for pad rows, slot sum zeroes them), test --pad | 0.5 | 0.4 | opt-in NEMO_MOE_PAD_SKIP; pending moe_padskip |
| tail as one all-gather at B=1 (ViewsCB [8,32]/[1,32] views, local stats) | 1.5 | 1.0 | opt-in NEMO_MOE_TAIL_AG; pending moe_tailag |
| SFPU rows R=1 fix (lane geometry), whole-step A/B, default flips | 0.3 | 0.3 | B=1 5.469 -> 5.309 ms/step; B=16 unchanged |
| MoEResident mode="routes" (fused-block request: B=16 route dump under the L1 contract) | 0.1 | 0.1 | |
| in-step phase trace with the new defaults (moe_step3), weight ring depth knob + A/B | 0.3 | 0.3 | B=1 -4.0 us/program at ring 3 |
| ring 3 under decode buckets 1,16 (moe_wringbk failed on the framework's B=16 shadow defect, rerun after 81856b3 as moe_wringbk3) | 0.1 | 0.2 | B=1 -0.114, B=16 -0.126 ms/step; KL identical |
| B=16 in-step trace, touch/expert value record, compute vs DRAM floors at real routes, ring 4 L1 on paper + runs | 0.5 | 0.8 | EPB=4 bound -2.24 ms/step vs head merge <= 0.56 |
| B=16 EPB=4 layout (streamers around the hub, router rectangle first, moe_fixed_cores), host layout probe (stub ttnn), moe_epb16 | 1.5 | 1.2 | in-step MoE 404.9 -> 372.9 us/program, step -1.086 ms; bit-identical |
| relaunch after the 08:14Z session loss: B=1 gap by part re-read from moe_b1head / moe_pk traces (per-core mark differences, value records), packer W2 prologue explained as W1 wait | - | 0.9 | no device time |
| router finalize, NEMO_MOE_FINAL2 (tournament merge, two-phase route record at B=1), host merge check, offline kernel compiles | 1.0 | 0.6 | expected -1.9 us/program at B=1 (-0.05 ms/step); measured: bit-identical, router -1.6 us, readers -1.4 us, but program +0.7 us (TRISC start gated by the weights wait); fix queued as moe_final3 |
| B=1 tail options bounded (chain hops vs floors, MoE->GDP prefetch bound and L1 blocker) | 0.3 | 0.3 | README table "Tail options at B=1"; prefetch (B) not done: ~6-8 h + shared resident arena |
| A.5 NEMO_MOE_RED2 (kt=24 row-sum matmul, rs in the norm passes, J tiles by NoC doubling copies), A.2 NEMO_MOE_NC1 knob, offline compiles | 1.5 | 0.5 | expected -0.8..-1.5 (RED2), -0.3 (NC1) us/program; moe_tail1 queued |
| moe_final2 readout (pk2 confirms the prologue = W1 wait; W2UP_STAGE -0.053 ms/step), expert BRISC fix (start on ids) | 0.3 | 0.3 | moe_final3 queued |
| A.1 NEMO_MOE_UPUSH (per-unit transaction ids and pushes, W1 per unit), offline compiles B=1/16; A.6 re-bounded from the moe_final2 trace (rn send 0.5-0.8 us after the TRISC's rn, half of it overlappable) | 0.5 | 0.4 | A.1 expected -0.3..-0.5 us/program, moe_upush queued; A.6 -0.2 us/program (-0.006 ms/step): not built |
| moe_tail1 readout (RED2 bit-identical -0.96 us/program, -0.019 ms/step; NC1 12/8 slower, rejected) | 0.2 | 0.2 | RED2 default flip proposed to the lead (B=1 only) |
| RED2 default flip (lead approved; =0 restores); A.6 closed as not done at its -0.006 ms/step bound | 0.1 | 0.1 | - |
| moe_final3 readout (FINAL2 fixed: experts start -1.5 us, but reads done +0.5, whole step +0.005 ms: no gain, not flipped) | 0.2 | 0.2 | experts phase paced by ring + compute, not its start |
| moe_upush readout (A.1: -0.65 us stage, -0.010 ms/step, bit-identical); moe_w2up16 readout (B=16 +0.057 ms one pair, 1M build PASS, repeat queued) | 0.2 | 0.2 | UPUSH default flip proposed |
| moe_w2up16b readout (B=16 W2UP_STAGE 17.655 vs 17.770 ms mean of 2 pairs, sha equal); default flips NCF_W2UP_STAGE + NEMO_MOE_UPUSH (lead approved) | 0.1 | 0.1 | all-flips re-measure next |
| moe_allf readout: all flips on vs off (B=1 -0.088 ms/step, sha equal; 1M bucket-16 build PASS, margin 30.6 KB), by-part table, remaining options recorded as not done with bounds | 0.3 | 0.3 | none above 0.1 ms/step buildable; B prefetch blocked by L1 |
