"""t1138: print wcheck.jsonl as one compact line per weight. Usage: wsum.py wcheck.jsonl"""
import json
import sys

SHORT = {"lightx2v_fl2v_4step_v1.3": "lx13", "lightx2v_fl2v_4step_v1.2": "lx12", "lightx2v_fl2v_4step_v1.0": "lx10",
         "lightx2v_ref2v_4step_v1.0": "lxr4", "lightx2v_ref2v_8step_v1.0": "lxr8", "hyperflow_8step_v1.0": "hf",
         "fasth3_dense_4step_v1": "fhd", "fasth3_vsa_4step_v1": "fhv"}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if "target" not in r:
        print({k: v for k, v in r.items() if not isinstance(v, (list, dict))} or r)
        continue
    n, s = r["norm"], r["spectrum_D"]
    print(f"{r['target']} {r['shape']} base {n['base']:.1f} D {n['D=T-N']:.2f} E {n['E=N-base']:.2f} F {n['F=T-base']:.2f}"
          f" cosDE {r['cos(D,E)']:.3f} | D top1 {s['top1']:.3f} top128 {s['top128']:.3f} top256 {s['top256']:.3f}"
          f" rank90 {s['rank90']} rank99 {s['rank99']} | R2 {r['joint_fit']['R2']:.4f}")
    for name, a in r["adapters"].items():
        print(f"   {SHORT.get(name, name):5s} rank {a['rank']} |delta| {a['norm']:.4f} cosD {a['cos(D,delta)']:+.4f}"
              f" cosE {a['cos(E,delta)']:+.4f} cosF {a['cos(F,delta)']:+.4f} coefD {a['coef_in_D']:+.3f}"
              f" Drow {a['D_energy_in_rowspace']:.3f}/{a['chance_rowspace']:.3f}"
              f" Dcol {a['D_energy_in_colspace']:.3f}/{a['chance_colspace']:.3f}")
