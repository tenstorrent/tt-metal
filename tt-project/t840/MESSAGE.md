Corrected 16:25 PST 11-27 (review #868): section 2's main column is main without the row-max cut (ce7d111b5cdd): total 11.78 ms, not 11.61; rest 0.47, not 0.30; profiler 0.27 ms, not 0.45. The cut head (11.61 ms) was not profiled. A step has 50 sparse calls, not 48 (400 a clip, not 384): the step and clip columns are redone. No recommendation changes. Added: option (b)'s sizes at 6 s (section 3) and the note on Sol on all 8 forwards (section 5).

Sparse ring attention call at about 21% kept: final breakdown and the two options sized (task #840, your message of 08:10 PST)

**Short answer.** The ring's K/V traffic is not the floor: with the real 21.8% mask the attention cores wait 0.002 to 0.011 ms a call for K/V from other chips. The half that does not shrink is the waits between cores and chips (2.9 ms), the mask pass (2.3 ms) and a per-step part of the compute (about 2.2 ms). So a sparse ring saves about 0 ms a call (0.55 ms at the very most), and a head-parallel layout makes the call 1.0 to 3.8 ms slower. Neither reaches the 2 ms a call bar, so I recommend neither. Nothing is dropped: you decide. One more finding: your 11.7 ms is main's op. The op that serves on ltx-rt takes 13.2 ms, because ltx-rt lacks one change main has (1.43 ms a call, 0.57 s on the 10 s clip). Section 4 lists that and the other cuts with their sizes.

**1. Reproduced without the profiler** (exabox bh-glx-120-a06u08, one 4x8 Galaxy, 10 s shape, 243 frames 1344x768, ms a call)

| code | sparse, Sol mask step 5 layer 24, 21.8% kept | dense |
|---|---|---|
| expected | 11.7 | 23.5 |
| main (ce7d111b5cdd) | 11.78 (+0.7%) | 23.19 (-1.3%) |
| main with the row-max cut (d149eaae9a9c; 43c58ec30684 only adds comments) | 11.61 (-0.8%) | 23.30 (-0.9%) |
| ltx-rt tip f5a3c0431f34 (what serves) | 13.21 (+12.9%: not reproduced) | 23.17 (-1.4%) |

I profiled main without the cut (ce7d111b5cdd, 11.78 ms) and ltx-rt (the one that serves). The cut head (11.61 ms) was not profiled; its 0.17 ms saving sits in compute (about 5.95 ms there, an estimate).

**2. Breakdown, ms a call** (device profile on exabox, mean over the 32 chips, each column scaled to its call without the profiler)

| bucket | main (ce7d111b5cdd, without the cut) | ltx-rt | fixed part | per kept share | what is in it (main) |
|---|---|---|---|---|---|
| 1 compute on kept tiles | 6.12 | 7.56 | 4.27 | 18.06 | about 360 steps a core; the first stage of each step is 1.81 ms of it (3.16 on ltx-rt) |
| 2 ring K/V transfer | 0.011 | 0.002 | 0.02 | 0 (-0.02) | attention cores waiting for a slice from another chip |
| 3 mask pass | 2.28 | 2.34 | 1.62 | 0 (-0.05) | pre-pass on the balance core 1.13, mask read and step plan 0.39, member tables 0.77 |
| 4 sync waits | 2.90 | 2.92 | 1.53 | 0 (-0.05) | wait for K/Q 0.97, popping K/V pieces 0.25, a chip's last core after its mean core 1.05, slowest chip after the mean chip 0.63 |
| 5 rest | 0.47 | 0.39 | 0.29 | 0.47 | launch and finish 0.26, loop code 0.21 |
| total = call without the profiler | 11.78 | 13.21 | 7.73 | 18.41 | |
| with the profiler | 12.05 | 13.53 | | | |

- Scaling: the profiler adds 0.27 ms (main) and 0.31 ms (ltx-rt) a call. I took that out of the loop code, where its clock reads sit, and left the other buckets as measured. Only at 100% kept is the profiler cost larger than the loop code; there the other buckets are scaled down in proportion (compute 22.51 to 22.16).
- Fixed and per-kept parts are a line through random masks at 10.9%, 40.6% and 100% kept on ltx-rt (9.16, 16.04 and 25.85 ms a call). Main was profiled at 21.8%, 40.6% and the almost empty mask only.
- Which bucket holds the half that does not shrink: of main's 11.78 ms about 3.9 ms follows the kept share. The other 7.9 ms is sync waits 2.90, mask pass 2.28, a fixed part of compute of about 2.2 (my estimate for main: mostly the first stage of each step, 1.81 ms, which a step pays whatever it keeps; a core runs about 360 steps at anything from 10% to 22% kept), rest 0.47 and ring 0.01.
- Compute alone is 0.26x of dense on main and 0.33x on ltx-rt: main is inside your 0.21-0.3x.
- The real mask costs 1.48 ms more than the line through the random masks gives at its kept share (ltx-rt: 13.21 against 11.73): mask pass +0.73, waits +1.40, compute -0.64. Likely cause: its rows are uneven, so the balance core swaps row blocks between chips before compute starts (not isolated: test D in section 4).
- Dense: 23.2 ms as its own op, no mask pass. The sparse op with everything kept takes 25.85 ms (compute 22.16). Gather alone as its own op: 3.90 ms.
- Chips: the Galaxy ring is closed, so there is no first chip. The 32 chips are 8 ring positions x 4 rows, and positions differ little (ltx-rt): compute 7.38-7.71 ms, mean core ends at 11.5-11.9 ms, last core at 12.3-13.3 ms, ring wait 0.001-0.007 ms. One position has a 0.44 ms pre-pass (others 1.2) and waits 1.72 ms for K/Q instead.
- Ring traffic a call (one row of 8 chips): each chip sends its K+V slice (36.6 MB) 4 hops one way and 3 the other; each chip receives 256 MB; 2,047 MB cross links in total, 146 MB over the busiest link direction. The gather has every slice delivered 3.7 ms into the call (measured on main; its writers stay alive longer, 1.6 ms on average and the last one to 10.9 ms, likely for the swapped row blocks and outputs: not isolated). The attention's reader is held back by its own compute cores (it waits 5.6 ms a call for them), so the slices are there before it asks.
- Almost empty mask (0.08% kept): the call still takes 7.2 ms (7.35 on ltx-rt). Every core pops all 600 K/V pieces whatever the mask (3.2 ms), and only there does the ring wait show (1.25 ms).

**3. The two options, sized on 10 real masks** (10Eros-Max at 10 s, layers 0/12/24/36/48 at forwards 2 and 6, 22-25% kept of real tokens; step 5 layer 24 is 22.7% there and 21.8% of the padded grid the op counts; no HyperFlow mask is on disk)

| option | saving a call | a sparse step (50 calls) | 10 s clip (400 sparse calls) | fits | effort to a first device test | recommend |
|---|---|---|---|---|---|---|
| (a) sparse ring | 0.0003 to 0.0015 ms; at most 0.55 ms | under 0.1 ms; at most 28 ms | under 1 ms; at most 0.22 s | yes: no L1 change on the attention cores; a 2,100-byte need list a chip | about 5 agent-days (my estimate) | no: under 2 ms a call |
| (b) head-parallel (Ulysses-style) | 1.0 to 3.8 ms slower | 50 to 190 ms slower | 0.4 to 1.5 s slower | DRAM yes (about 120 MB a chip); L1 as today: still 2 K/V passes, about 22 units a core needed against 20 today (my estimate), room for 11-12 | about 12 agent-days (my estimate) | no: slower |

(a) Sparse ring. A block no query on any later chip keeps need not be sent: that is 13.9% of the ring's link bytes at 64-token blocks (10-20% by layer), 9.2% at 256-token pieces, 0% at whole shards or whole heads; a 32-token tile row gives the same as a block if the Sol mask is per 64 tokens (assumption). 4.3% of what is sent is padding. Only 3.8% of link crossings are pure pass-through. Saving = share left out x ring time on the critical path = 0.14 x 0.002 to 0.011 ms. The upper figure assumes the whole 3.9 ms gather were on the critical path. Changes: the gather's writer and reader kernels (skip list per slice), `sparse_ring_balance.cpp` (emit the need list), `sparse_ring_reader.cpp`, `sparse_ring_sdpa_program_factory.cpp`. Top risk: the need list is ready only 0.4-1.1 ms into the call, so the gather would start later than today.

(b) Head-parallel. Each chip would hold the full sequence for 1.75 heads (14 heads a row over 8 chips: 6 chips with 2 heads, 2 with 1). The exchange can leave nothing out: only 0.09% of a head's K blocks are kept by no query. It removes the ring wait (0.002-0.011 ms) and adds two exchanges, 1,686 MB of link bytes a row against the ring's 2,047 MB, but before and after the attention instead of beside it: about 1.9 ms in and 0.9 ms out at the gather's measured link rate (assumption), and chips with 2 heads get 14% more query blocks a core (about 1.0 ms). The 1.0 ms figure counts only those extra query blocks, as if both exchanges were free; 3.8 ms adds both in full. Skipping is already local today: each core skips the pieces its queries do not keep. NVIDIA needs Ulysses because Sol's kernel returns no log-sum-exp to merge ring partials (HyperFlow README); our kernel merges while it streams, so the ring does not block sparsity here. Changes: two `all_to_all_async_generic` calls in the attention layer (neither exchange op splits 14 heads over 8 chips: pad to 16), a no-ring path in `sparse_ring_sdpa_program_factory.cpp` (none today) and `sparse_ring_reader.cpp`. Top risk: 55 or more cores a head in lockstep instead of 8. At 6 s every size is 0.64x: 1,079 MB of link bytes a row against the ring's 1,310 MB, each chip sending 39.7 MB in and 19.3 MB out, about 77 MB of DRAM a chip (`/home/smarton/fasth3/data/t840/size/size_tau1.json`, bytes_6s; the DRAM figure is scaled from the 10 s one).

HyperFlow with NVIDIA's recipe (6 sparse forwards, layers 0 and 1 dense: 288 sparse calls a clip): (a) at most 0.16 s, (b) 0.3 to 1.1 s slower.

**4. Where to cut instead** (A and A2 are measured; B to F are the measured size of the bucket, a ceiling, with no design yet)

| cut | a call | a sparse step (50 calls) | 10 s clip (400 calls) | what it changes | first test |
|---|---|---|---|---|---|
| A. main's "Faster pooled-entry bias" (#66705, 72f1222b6c4) on ltx-rt | 1.43 ms: the measured gap between ltx-rt's op and main's (13.21 to 11.78); their kernels differ only by this change | 72 ms | 0.57 s | cherry-pick: 4 kernel and factory files plus its test; the PR says output is unchanged. In the profile it is the first stage of each step: 3.16 to 1.81 ms | the op's sparse nightly test, then this run's unprofiled row on exabox (expect 11.8 ms), then one 10 s clip |
| A2. row-max cut (d149eaae9a9c, on this task's branch) | 0.17 ms measured (11.78 to 11.61) | 9 ms | 0.07 s | `sparse_ring_streaming.hpp`: no stored-max copy on steps that do not rescale | a case whose row max grows past the threshold mid-stream, output against the op without the cut |
| B. even out cores and chips | up to 1.67 ms | up to 84 ms | up to 0.67 s | the call ends with the last core of the slowest chip: 1.05 ms after a chip's mean core, plus 0.63 ms chip to chip. The balance cost counts kept blocks plus 24 a unit (`sparse_ring_balance_plan.hpp`), not steps, and each step has a fixed cost | CPU: replay the 10 masks through the plan with measured per-step and per-block costs, compare the predicted end-time spread with the profile's |
| C. member tables | up to 0.77 ms | up to 39 ms | up to 0.31 s | every compute core rebuilds them on every step from the reader's plan (`sparse_ring_streaming.hpp`, `step_pieces`); build once or in the reader | count distinct tables against builds on the 10 masks (CPU) |
| D. the real mask's extra pre-pass and K/Q wait | up to 1.40 ms | up to 70 ms | up to 0.56 s | pre-pass 1.13 ms against 0.44 on a random mask, K/Q wait 0.97 against 0.25: compute waits while row blocks move between chips (`sparse_ring_balance.cpp`); start on resident rows meanwhile | one profiled arm with the cross-chip swap off: shows what the swap costs and what it buys |
| E. first stage of each step | up to 1.81 ms after A | up to 91 ms | up to 0.72 s | fewer, larger steps; today L1 holds 11-12 units a core where 20 are needed (#837), and the one-pass design (#820) is shelved | none proposed: blocked on L1 |
| F. pop only kept pieces | 0.25 ms | 12 ms | 0.10 s | matters only for sparser masks (3.2 ms at 0.08% kept) | none proposed |

- I recommend A now and A2 with it. B to E need a design before they have a size; B and D overlap (the swap in D is what balances), so their ceilings do not add.
- Against the 1.55x a sparse step target: the step must drop from 1414 to 1217 ms (dense step 1886 ms), 3.9 ms a call. A and A2 give 1.60 ms (step about 1334 ms, 1.41x against 1.33x today). The other 2.3 ms would have to come out of B to E.
- Reconcile, 10 s clip with Sol on ltx-rt (#764, blx04): 13.15 s = preamble 0.1 + first step 1.4 + 7 steps x 1.414 + VAE decode 1.35 + other 0.35, residue 0.05 s. A step: 1414 ms = 50 x 14.2 ms (attention with its host pre-pass) + 50 x 14.0 ms (the rest of a layer), residue 4 ms (#764's notes); the call alone measures 13.21 ms here, so about 1.0 ms a call (50 ms a step) is the host pre-pass and what sits between calls, and is not profiled. The target is NVIDIA's 3.7 s: we are at 13.15 s, 3.6x away; A and A2 bring about 12.5 s.

**5. Settings beside the model cards**

- 10Eros-Max card (https://huggingface.co/TenStrip/10Eros-Max): "LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2", "First pass MP resolution around 0.4-0.6", an upscale pass "is still optimal". It names no Sol setting. We run 8 steps at 1344x768 (1.03 MP) in one pass with no upscaler, Sol tau 1.0 on all 8 forwards and all 50 layers. Differences: Sol instead of VSA/SLA (your order is about Sol; the 10.9% kept arm covers the card's sparsity level); one 1.03 MP pass instead of 0.4-0.6 MP plus upscale (the target clip is NVIDIA's 10 s 1344x768). Sol on all 8 forwards beside the card's "start at 0.2" (my reading: dense for the first 20% of the schedule, about 2 of 8 forwards): no reason is on record. The hookup was built sparse on every forward and layer (`tt-project/t764/NOTES.md:144`), and neither #764's nor #840's notes hold an arm with dense first forwards. With 2 dense forwards, 300 of the 400 calls would be sparse.
- HyperFlow (https://github.com/Video-Rebirth/hyperflow, section "Sol-Attn"; card https://huggingface.co/VideoRebirthAI/hyperflow): Sol optional and off by default; `dense_steps=2`, `dense_layers=(0, 1)`, `tau=1.0`, `thresh_type="diag"`, 8 forwards; "Works on one GPU and under Ulysses context parallel ... Ring attention is not supported (the kernel returns no log-sum-exp)". No HyperFlow arm here: no mask on disk; the op and shape are the same.
- Other sources: `sol_attn.py` (https://raw.githubusercontent.com/Video-Rebirth/hyperflow/main/src/hyperflow_h3/sol_attn.py: `ring_degree > 1` raises); NVlabs Sana, branch sol-engine (https://github.com/NVlabs/Sana/tree/sol-engine: "Exactness is applied at 64-token KV-block granularity"); DeepSpeed-Ulysses (https://arxiv.org/abs/2309.14509, sections 3.1 and 3.2: two all-to-alls, "communication volume per link of 4Nh/P").

**Files.** Profile output: `/home/smarton/fasth3/data/exabox/t840-prof-1127T171601/` (`out_mprofg/table.txt` main, `out_rtprof/table.txt` ltx-rt, unprofiled rows in `out_cut/`, `out_base/` and `out_rt/results.jsonl`). Sizing: `/home/smarton/fasth3/data/t840/size/size_tau1.json`. Scripts: `tt-project/t840/` (`exa840.sh`, `reduce840.py`, `table840.py`, `size840.py`). Exabox jobs: 241681 (09:42-10:09 PST) and 241760 (10:50-11:05 PST), both on bh-glx-120-a06u08.
