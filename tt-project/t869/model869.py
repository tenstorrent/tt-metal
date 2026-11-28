# model869.py (task #869): the arithmetic behind TABLE.md, on task #840's measured rows and on this task's own
# (exabox job 242165); no device.
# python3 -I model869.py [out.json]
import json
import sys

# #840, exabox bh-glx-120-a06u08, 10 s shape (9,600 rows a device), unprofiled ms a call: (kept share, cut, rt).
# cut = main base with the row-max cut (d149eaae9a9c); rt = the ltx-rt op (f5a3c0431f34).
M = {
    "diag": (0.0008, 7.187, 7.348),  # kept-only, almost empty mask: the K/V delivery floor
    "solt100": (0.0322, 8.297, 10.054),  # Sol's forced set only (dense prefix rows, band, block 0)
    "rand01": (0.1085, 8.078, 9.159),
    "sol": (0.2176, 11.608, 13.212),  # the real Sol mask, as served
    "rand04": (0.4060, 14.374, 16.041),
    "dense": (1.0, 23.297, 23.168),  # the dense op
}
CALLS, BETWEEN, OUTSIDE, DENSE_STEP = 48, 0.45, 758.0, 1886.0  # #764: 1414 ms = 758 + 48 x (13.21 + 0.45)
VSA_SHARE = 0.1208  # stats869.py, vsa10:sol: fixed k = 10% of the cubes + prefix sinks + neighbours
ASSUME = {  # assumptions, not measured
    "kept_only_saving_cut": (0.2, 0.0, 0.85),  # no pooled term, main's kernels (bound: solt100 - diag - share)
    "selection_fixed_k": (0.3, 0.2, 0.4),  # count-and-correct pass on Sol's route kernel
    "gate_path": (1.5, 1.0, 2.0),  # coarse softmax output + to_gate_compress linear + gated add (trained VSA)
}


def step(op):
    return OUTSIDE + CALLS * (op + BETWEEN)


def row(name, op, lo, hi, kind):
    served = M["sol"][2]
    r = {"row": name, "kind": kind, "ms_call": round(op, 2), "ms_call_range": [round(lo, 2), round(hi, 2)]}
    r["x_dense_call"] = round(M["dense"][2] / op, 2)
    r["step_ms"] = round(step(op))
    r["x_dense_step"] = round(DENSE_STEP / step(op), 3)
    r["x_dense_step_range"] = [round(DENSE_STEP / step(hi), 3), round(DENSE_STEP / step(lo), 3)]
    r["ms_saved_step_vs_served"] = round(CALLS * (served - op))
    r["ms_saved_step_range"] = [round(CALLS * (served - hi)), round(CALLS * (served - lo))]
    for fwd, sparse in ((8, 6), (8, 8), (4, 3), (4, 4)):  # card: first 2 of 8 dense; NVIDIA's engine: 1 of 4
        r[f"s_saved_clip_{fwd}fwd_{sparse}sparse"] = round(CALLS * sparse * (served - op) / 1000, 2)
    return r


def model(col):
    g = lambda k: M[k][col]
    share = lambda k: M[k][0]
    chord = (g("sol") - g("solt100")) / (share("sol") - share("solt100"))  # masks with dense prefix rows
    local = (g("rand04") - g("rand01")) / (share("rand04") - share("rand01"))  # random masks
    sol_at = lambda s: [g("sol") - (share("sol") - s) * k for k in (0.5 * (chord + local), local, chord)]
    return chord, local, sol_at


out = {"inputs": M, "assume": ASSUME, "rows": []}
c_chord, c_local, c_sol = model(1)
r_chord, r_local, r_sol = model(2)
ko, sel, gate = ASSUME["kept_only_saving_cut"], ASSUME["selection_fixed_k"], ASSUME["gate_path"]
# VSA fine stage, kept-only, on main's kernels: a Sol-shaped mask at the same share, less the pooled term, plus the
# fixed-k selection. Low: the delivery floor. High: the dense-prefix line with the pooled term on.
v_mid = c_sol(VSA_SHARE)[0] - ko[0] + sel[0]
v_lo = M["diag"][1] + sel[1]
v_hi = M["solt100"][1] + (VSA_SHARE - M["solt100"][0]) * c_chord + sel[2]
d_floor = M["diag"][2] - M["diag"][1]  # kept-only on ltx-rt = on main + this (measured on the diagonal mask only)
rt_hi = M["solt100"][2] + (VSA_SHARE - M["solt100"][0]) * r_chord + sel[2]
# Measured 11-27 16:25-16:31 PST: exabox job 242165, bh-glx-120-a06u08, run t869-vsa-1128T000707 (unprofiled, median
# of 6, the 6 within 0.1 ms of each other): (kept share, cut, rt). vsa = cube order, fixed k (vsa869.py); kept = no pooled term.
R = {
    "sol": (0.2176, 11.650, 13.169),  # control: #840 read 11.608 / 13.212
    "solsub10": (0.1001, 9.139, 10.889),  # the real Sol mask thinned to 10%, pooled term on
    "solsub10_kept": (0.1001, 8.291, None),
    "vsa10_kept": (0.1208, 9.105, 9.289),  # selection like Sol's scores
    "vsa10_kept_rand": (0.1219, 8.473, 8.692),
    "vsa10_kept_near": (0.1206, 9.110, None),
    "vsa10_pooled": (0.1208, 9.960, 11.538),
    "vsa20_kept": (0.2179, 14.666, None),
    "vsa_floor": (0.0008, 7.297, None),  # almost empty mask in the cube layout (9,664 rows a device)
}
out["measured_t869"] = R
m1 = lambda name, v, kind="measured": row(name, v, v, v, kind)
va, vb = R["vsa10_kept"][1], R["vsa10_kept"][2]
out["rows"] = [
    row("Sol as served, 21.8% kept, ltx-rt", M["sol"][2], M["sol"][2], M["sol"][2], "measured"),
    row("Sol 21.8% kept, main's kernels", M["sol"][1], M["sol"][1], M["sol"][1], "call measured, step modelled"),
    m1("Sol 10% kept, ltx-rt", R["solsub10"][2]),
    m1("Sol 10% kept, main's kernels", R["solsub10"][1]),
    m1("Sol 10% kept, no pooled term, main's kernels", R["solsub10_kept"][1]),
    row("VSA 10% fixed-k (12.1% of blocks), fine stage only, main's kernels", va + sel[0], va + sel[1], va + sel[2], "call measured + selection assumed"),
    row("VSA 10% fixed-k, fine stage only, ltx-rt", vb + sel[0], vb + sel[1], vb + sel[2], "call measured + selection assumed"),
    m1("VSA 10%, random cubes, fine stage only, main's kernels (no selection cost)", R["vsa10_kept_rand"][1]),
    m1("VSA 10% with the pooled term, main's kernels (no selection cost)", R["vsa10_pooled"][1]),
    row("VSA 90% trained, with gates, main's kernels", va + sel[0] + gate[0], va + sel[1] + gate[1], va + sel[2] + gate[2], "call measured + gate path assumed"),
    m1("VSA 20% fixed-k (21.8% of blocks), fine stage only, main's kernels (no selection cost)", R["vsa20_kept"][1]),
    row("floor: almost empty mask, main's kernels", M["diag"][1], M["diag"][1], M["diag"][1], "measured"),
]
# the model's forecast (written before the job ran) against the measured call
out["forecast_vs_measured"] = {
    "sol10_cut": [round(c_sol(0.10)[0], 2), R["solsub10"][1]],
    "sol10_rt": [round(r_sol(0.10)[0], 2), R["solsub10"][2]],
    "vsa10_kept_cut_no_selection": [round(v_mid - sel[0], 2), va],
    "pooled_term_cut": [ko[0], round(R["solsub10"][1] - R["solsub10_kept"][1], 3), round(R["vsa10_pooled"][1] - va, 3)],
    "pooled_term_rt": round(R["vsa10_pooled"][2] - vb, 3),
}
# the same term (no pooled term) and the same share: Sol's line from 10.0% to the VSA mask's share
eq = [R["solsub10_kept"][1] + (R["vsa10_kept"][0] - R["solsub10_kept"][0]) * k for k in (c_chord, c_local)]
out["vsa_minus_sol_same_share_kept_only_cut_ms"] = [round(va - e, 2) for e in eq][::-1]
out["vsa_rand_minus_sol_same_share_kept_only_cut_ms"] = [
    round(R["vsa10_kept_rand"][1] - (R["solsub10_kept"][1] + (R["vsa10_kept_rand"][0] - R["solsub10_kept"][0]) * k), 2) for k in (c_local, c_chord)
]
out["vsa20_kept_minus_sol_pooled_cut_ms"] = round(R["vsa20_kept"][1] - R["sol"][1], 2)
out["vsa_slope_10_to_20_ms_per_unit_share"] = round((R["vsa20_kept"][1] - va) / (R["vsa20_kept"][0] - R["vsa10_kept"][0]), 1)
out["slopes_ms_per_unit_share"] = {"cut_chord": c_chord, "cut_local": c_local, "rt_chord": r_chord, "rt_local": r_local}
out["op_for_1.55x_step"] = round((DENSE_STEP / 1.55 - OUTSIDE) / CALLS - BETWEEN, 2)
out["vsa_minus_sol10_cut_ms"] = round(va + sel[0] - R["solsub10"][1], 2)  # as each would run: VSA without, Sol with the pooled term
out["vsa_minus_sol10_rt_ms"] = round(vb + sel[0] - R["solsub10"][2], 2)
for r in out["rows"]:
    print(
        f"| {r['row']} | {r['ms_call']} ({r['ms_call_range'][0]}-{r['ms_call_range'][1]}) | {r['x_dense_call']}x | {r['step_ms']} | "
        f"{r['x_dense_step']}x ({r['x_dense_step_range'][0]}-{r['x_dense_step_range'][1]}) | {r['ms_saved_step_vs_served']} "
        f"({r['ms_saved_step_range'][0]} to {r['ms_saved_step_range'][1]}) | {r['s_saved_clip_8fwd_6sparse']} [{r['s_saved_clip_8fwd_8sparse']}] | "
        f"{r['s_saved_clip_4fwd_3sparse']} [{r['s_saved_clip_4fwd_4sparse']}] | {r['kind']} |"
    )
print(json.dumps({k: v for k, v in out.items() if k not in ("inputs", "rows", "assume", "measured_t869")}, indent=1))
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1)
