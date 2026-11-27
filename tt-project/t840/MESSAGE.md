Sparse ring attention call at about 21% kept: where the time goes, and the two options sized (task #840, your message of 08:10 PST)

**Short answer.** The ring's K/V traffic is not the floor. With the real 21.8% mask the attention cores wait 0.002 ms a call for K/V from other chips (worst chip 0.007 ms). What does not shrink is the mask pass (2.3 ms), waits between cores and chips (2.9 ms), loop and launch (0.7 ms) and a per-step part of the compute itself. So a sparse ring saves about 0 ms a call (0.55 ms at the very most), and a head-parallel layout makes the call 1.0 to 3.8 ms slower. Neither reaches the 2 ms a call bar, so I recommend neither for implementation. Nothing is dropped: you decide. Where I would cut instead is in section 4.

**1. Reproduced without the profiler** (exabox bh-glx-120-a06u08, one 4x8 Galaxy, 10 s shape, 243 frames 1344x768, ms a call)

| code | sparse, Sol mask step 5 layer 24, 21.8% kept | dense |
|---|---|---|
| expected | 11.7 | 23.5 |
| main with the row-max cut (d149eaae9a9c; 43c58ec30684 only adds comments) | 11.61 (-0.8%) | 23.30 (-0.9%) |
| ltx-rt tip f5a3c0431f34 (what serves) | @@RT_SOL@@ | 23.17 (-1.4%) |

@@RT_LINE@@

**2. Breakdown, ms a call** (device profile on exabox, job 241681, the op as on ltx-rt; mean over the 32 chips)

| bucket | real mask, 21.8% kept | fixed part | per kept share | what is in it at 21.8% |
|---|---|---|---|---|
| 1 compute on kept tiles | 7.56 | 4.17 | 18.48 | about 363 steps a core; 3.16 of it is the first stage of each step |
| 2 ring K/V transfer | 0.002 | 0.02 | 0 | attention cores waiting for a slice from another chip |
| 3 mask pass | 2.34 | 1.61 | 0 | pre-pass on the balance core 1.13, mask read and step plan 0.42, member tables 0.79 |
| 4 sync waits | 2.92 | 1.53 | 0 | wait for K/Q 1.03, popping K/V pieces 0.25, a chip's last core after its mean core 1.06, slowest chip after the mean chip 0.57 |
| 5 rest | 0.70 | 0.67 | 0.78 | loop code and profiler clock reads 0.49, launch and finish 0.22 |
| total with the profiler | 13.53 | 8.00 | 19.20 | |
| total without the profiler | @@RT_UNPROF@@ | | | @@SCALE_LINE@@ |

- Fixed and per-kept parts are a line through random masks at 10.9%, 40.6% and 100% kept (5.89, 12.09, 22.51 ms compute; totals 9.47, 16.71, 26.89). The real mask sits 1.35 ms above that line: its pre-pass costs 0.7 ms more and its waits 1.4 ms more than a random mask's, its compute 0.6 ms less.
- Compute is 0.33x of dense on ltx-rt and 0.26x on main (6.11 ms): inside your 0.21-0.3x. Its fixed part is real: a core runs about 360 steps a call at anything from 10% to 22% kept, and each step pays its first stage whatever it keeps.
- The same call on main with the row-max cut (the 11.7 ms one): @@MAIN_SPLIT@@
- Dense: 23.2 ms, no mask pass. Gather alone as its own op: 3.90 ms.
- Chips: the Galaxy ring is closed, so every chip is mid-ring and there is no first chip. They differ little: a chip's mean core ends at 11.5-11.9 ms, its last core at 12.3-13.3 ms; ring wait 0.001-0.007 ms on every chip.
- Ring traffic a call (one row of 8 chips): each chip sends its K+V slice (36.6 MB) 4 hops one way and 3 the other; each chip receives 256 MB; 2,047 MB cross links in total, 146 MB over the busiest link direction. @@GATHER_LINE@@
- Almost empty mask (0.08% kept): the call still takes 7.2 ms. Every core fetches and pops all 600 K/V pieces whatever the mask (3.3 ms) and there the ring wait does show (1.25 ms). So the call cannot go under about 7 ms as built, and the 5.9 ms bound (0.25x of dense) needs mask-aware K/V delivery on the chip itself, not on the ring.

**3. The two options, sized on 10 real masks** (10Eros-Max at 10 s, layers 0/12/24/36/48 at forwards 2 and 6, 22-25% kept; no HyperFlow mask is on disk)

| option | saving a call | a sparse step (48 calls) | 10 s clip (384 sparse calls) | fits | effort to a first device test | recommend |
|---|---|---|---|---|---|---|
| (a) sparse ring | 0.0003 ms; at most 0.55 ms | 0.01 ms; at most 26 ms | 0.1 ms; at most 0.21 s | yes: no L1 change on the attention cores; a 2,100-byte need list a chip | about 5 agent-days (my estimate) | no: under 2 ms a call |
| (b) head-parallel (Ulysses-style) | 1.0 to 3.8 ms slower | 48 to 182 ms slower | 0.4 to 1.5 s slower | DRAM yes (about 120 MB a chip); L1 as today: still 2 K/V passes, about 22 units a core needed against 20 today (my estimate), room for 11-12 | about 12 agent-days (my estimate) | no: slower |

(a) Sparse ring. A block no query on any later chip keeps need not be sent: that is 13.9% of the ring's link bytes at 64-token blocks (10-20% by layer), 9.2% at 256-token pieces, 0% at whole shards or whole heads; a 32-token tile row gives the same as a block if the Sol mask is per 64 tokens (assumption). 4.3% of what is sent is padding. Only 3.8% of link crossings are pure pass-through. Saving = share left out x ring time on the critical path = 0.14 x 0.002 ms. The upper figure assumes the whole 3.9 ms gather were on the critical path. Changes: the gather's writer and reader kernels (skip list per slice), `sparse_ring_balance.cpp` (emit the need list), `sparse_ring_reader.cpp`, `sparse_ring_sdpa_program_factory.cpp`. Top risk: the need list is ready only 0.4-1.1 ms into the call, so the gather would start later than today.

(b) Head-parallel. Each chip would hold the full sequence for 1.75 heads (14 heads a row over 8 chips: 6 chips with 2 heads, 2 with 1). The exchange can leave nothing out: only 0.09% of a head's K blocks are kept by no query. It removes the ring wait (0.002 ms) and adds two exchanges, 1,686 MB of link bytes a row against the ring's 2,047 MB, but before and after the attention instead of beside it: about 1.9 ms in and 0.9 ms out at the gather's measured link rate (assumption), and chips with 2 heads get 14% more query blocks a core (about 1.0 ms). Skipping is already local today: each core skips the pieces its queries do not keep. NVIDIA needs Ulysses because Sol's kernel returns no log-sum-exp to merge ring partials (HyperFlow README); our kernel merges while it streams, so the ring does not block sparsity here. Changes: two `all_to_all_async_generic` calls in the attention layer (neither exchange op splits 14 heads over 8 chips: pad to 16), a no-ring path in `sparse_ring_sdpa_program_factory.cpp` (none today) and `sparse_ring_reader.cpp`. Top risk: 55 or more cores a head in lockstep instead of 8.

HyperFlow with NVIDIA's recipe (6 sparse forwards, layers 0 and 1 dense: 276 sparse calls a clip, the layer count is my assumption): (a) at most 0.15 s, (b) 0.3 to 1.0 s slower.

**4. Where the time is instead**

- ltx-rt lacks main's "Faster pooled-entry bias" (#66705, merged 11-25). In the profile the first stage of each step costs 3.16 ms a call on ltx-rt against 1.80 ms on main, every other stage equal within 0.08 ms. That is 1.35 ms a call, 65 ms a sparse step, about 0.5 s on the 10 s clip. @@RT_CONFIRM@@ Follow-up filed to land it on ltx-rt.
- Mask pass 2.3 ms plus waits 2.9 ms are flat per call: 250 ms of the 1414 ms sparse step. Not sized here.
- Reconcile, 10 s clip with Sol on ltx-rt (#764, blx04): 13.15 s = preamble 0.1 + first step 1.4 + 7 steps x 1.414 + VAE decode 1.35 + other 0.35, residue 0.05 s. A step: 1414 ms = 758 ms outside attention + 48 x 13.7 ms; @@RECONCILE_CALL@@ The target is NVIDIA's 3.7 s: we are at 13.15 s, 3.6x away.

**5. Settings beside the model cards**

- 10Eros-Max card (https://huggingface.co/TenStrip/10Eros-Max): "LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2", "First pass MP resolution around 0.4-0.6", an upscale pass "is still optimal". It names no Sol setting. We run 8 steps at 1344x768 (1.03 MP) in one pass with no upscaler, Sol tau 1.0 on all 8 forwards and all 48 layers. Differences: Sol instead of VSA/SLA (your order is about Sol; the 10.9% kept arm covers the card's sparsity level); one 1.03 MP pass instead of 0.4-0.6 MP plus upscale (the target clip is NVIDIA's 10 s 1344x768).
- HyperFlow (https://github.com/Video-Rebirth/hyperflow, section "Sol-Attn"; card https://huggingface.co/VideoRebirthAI/hyperflow): Sol optional and off by default; `dense_steps=2`, `dense_layers=(0, 1)`, `tau=1.0`, `thresh_type="diag"`, 8 forwards; "Works on one GPU and under Ulysses context parallel ... Ring attention is not supported (the kernel returns no log-sum-exp)". No HyperFlow arm here: no mask on disk; the op and shape are the same.
- Other sources: `sol_attn.py` (https://raw.githubusercontent.com/Video-Rebirth/hyperflow/main/src/hyperflow_h3/sol_attn.py: `ring_degree > 1` raises); NVlabs Sana, branch sol-engine (https://github.com/NVlabs/Sana/tree/sol-engine: "Exactness is applied at 64-token KV-block granularity"); DeepSpeed-Ulysses (https://arxiv.org/abs/2309.14509, sections 3.1 and 3.2: two all-to-alls, "communication volume per link of 4Nh/P").

**Files.** Profile output: `/home/smarton/fasth3/data/exabox/t840-prof-1127T171601/` (`out_rtprof/table.txt`, `out_cut/results.jsonl`@@MORE_FILES@@). Sizing: `/home/smarton/fasth3/data/t840/size/size_tau1.json`. Scripts: `tt-project/t840/` (`exa840.sh`, `reduce840.py`, `table840.py`, `size840.py`). Exabox jobs: 241681 (09:42-10:09 PST)@@JOB2@@, both on bh-glx-120-a06u08.
