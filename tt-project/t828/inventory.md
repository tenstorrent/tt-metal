# t828 inventory: the 16 cells of the dense-against-Sol sheet (state 09:30 PST 11-27: all 16 in)

A cell is (model, length, job type, seed); seeds 0 and 1; 1344x768, 8 forwards, blx04. Dense and Sol of one cell come
from one source. `python -I t828/cells828.py` prints the live state.

| Cells (x 2 seeds) | Source | blx04 broker jobs | Tree | Sol arms | Reused |
| --- | --- | --- | --- | --- | --- |
| 10Eros-Max 6 s text | task 807 | 803, 805 (c@1.97: 807) | 57a5048bffc1 | card13, c@1.97 | yes, clips and VBench (task 807 scores them) |
| 10Eros-Max 6 s image | this task | 839 (dense, card13 and c@1.97 in one job) | 57a5048bffc1 | card13, c@1.97 | no clips existed |
| 10Eros-Max 10 s text | this task | 828 (dense and card13 in one job); c@1.97: 844, against the dense clips of 828 (same box and build) | 57a5048bffc1 | card13, c@1.97 | no (task 807's job 809 pair gave the same PSNR, PCC and audio cosine for seed 0) |
| 10Eros-Max 10 s image | this task | 841 (dense and card13 in one job); c@1.97: 844, against the dense clips of 841 (same box and build) | 57a5048bffc1 | card13, c@1.97 | no clips existed |
| HyperFlow 6 s text | task 772 | dense 715, hf 716, back to back (d2: 794/799) | 60a701ca | hf, d2 | yes |
| HyperFlow 6 s image | task 772 | dense 715, hf 716 (d2: 794/799) | 60a701ca | hf, d2 | yes |
| HyperFlow 10 s text | this task | 842 (dense and hf in one job) | 57a5048bffc1 (has the Sol race fix of task 794) | hf | no: task 772's Sol clip predates the race fix |
| HyperFlow 10 s image | this task | 842 (dense and hf in one job) | 57a5048bffc1 (has the Sol race fix of task 794) | hf | no, same |

Arms: hf = (2 dense steps, 2 dense layers, tau 1.0, no sinks), NVIDIA's shipped recipe as HyperFlow's repo sets it
(src/hyperflow_h3/sol_attn.py, SolAttnRecipe); d2 = hf with sink tokens; card13 = (2, 0, tau 1.13, sinks), the
10Eros-Max card's 13% on all blocks from 0.2; c@1.97 = card13's schedule at tau 1.97 (10% of key blocks kept), the
fastest arm task 807 measured.
