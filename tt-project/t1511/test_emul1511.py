#!/usr/bin/env python3
"""t1511: synthetic test of emul1511.py. Plain script (no pytest, no device):
  fasth3-cpu python tt-project/t1511/test_emul1511.py
Builds tiny fake dumps (file names and meta keys of drive_flash1511.py) under a temp dir and checks:
- the bf16 rounding helper against torch's own float32 -> bfloat16 cast; the ring K order;
- "normal" dump: lazy == exact == float64 within bf16 tolerance, no redo step;
- "forced" dump (the K a Q device sees later has much larger logits): every step is a redo, lazy == exact bit for
  bit (the 2^-28 factor cancels). Against float64 the bound is loose there: Q@K^T is held as bf16, and a raw logit
  of 840 has a bf16 step of 4 raw = 0.5 in the exponent, for exact and lazy alike;
- "mixed" dump (one jump over the threshold, small growth elsewhere): one redo step, the others lazy,
  lazy == exact == float64 within bf16 tolerance;
- --exp fast, --round trunc, --mm-acc chunk run and stay close to float64.
"""
import contextlib
import io
import json
import math
import os
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True  # no __pycache__ entry beside the scripts
import emul1511 as E  # noqa: E402

RING, ROWS, DIM, HEADS = 4, 128, 64, 2
QC, KC = 64, 64
LOGICAL_N = RING * ROWS - 40  # the last K chunk is cut inside a tile
SCALE = 1.0 / math.sqrt(DIM)


def bf(x):
    return x.to(torch.bfloat16)


def make_dump(root, key, kind, seed):
    g = torch.Generator().manual_seed(seed)
    n = RING * ROWS
    u = torch.randn(DIM, generator=g)
    u = u / u.norm()
    v = torch.randn(HEADS, n, DIM, generator=g)
    if kind == "normal":
        q = torch.randn(HEADS, n, DIM, generator=g) * 1.5
        k = torch.randn(HEADS, n, DIM, generator=g) * 1.5
    else:
        # Q rows near 4 u; K row = (level / 4) u + noise: the raw logit of a K chunk is near its level. Levels follow
        # the order Q device 0 sees the K chunks. thr = 16 ln2 / scale = 88.7 raw (88.5 as bf16 bits).
        if kind == "forced":
            levels = [120.0 * i for i in range(8)]  # every step grows by 120 raw: redo every step
        else:
            levels = [-50.0, -40.0, -30.0, -20.0, 50.0, 55.0, 60.0, 63.0]  # one redo (step 4), the others lazy
        q = 4.0 * u + 0.05 * torch.randn(HEADS, n, DIM, generator=g)
        k = 0.05 * torch.randn(HEADS, n, DIM, generator=g)
        pos = 0
        for dev in E.ring_order(0, RING):
            for a in range(0, ROWS, KC):
                k[:, dev * ROWS + a : dev * ROWS + a + KC] += levels[pos] / 4.0 * u
                pos += 1
    q, k, v = bf(q), bf(k), bf(v)
    sc = (q.double() @ k.double()[:, :LOGICAL_N].transpose(-1, -2)) * E.f32(SCALE)
    out = bf((torch.softmax(sc, -1) @ v.double()[:, :LOGICAL_N]).float())
    folder = os.path.join(root, key)
    os.makedirs(folder)
    tensors = {}
    for tag, x in (("q", q), ("k", k), ("v", v), ("out", out)):
        files = []
        for j in range(RING):
            name = f"{tag}_r0c{j}.pt"
            torch.save(x[:, j * ROWS : (j + 1) * ROWS].unsqueeze(0).contiguous(), os.path.join(folder, name))
            files.append({"file": name, "mesh_coord": [0, j], "sp_index": j, "tp_index": 0, "device_list_index": j})
        tensors[tag] = {
            "saved_shape": [1, HEADS, ROWS, DIM],
            "saved_dtype": "torch.bfloat16",
            "files": files,
        }
    meta = {
        "task": "t1511",
        "clip": f"synthetic-{kind}",
        "key": key,
        "op": "ttnn.transformer.ring_joint_scaled_dot_product_attention",
        "mesh_shape": [1, RING],
        "sp_mesh_axis": 1,
        "tp_mesh_axis": 0,
        "per_device_rows": ROWS,
        "padded_n": n,
        "logical_n": LOGICAL_N,
        "scale": "not passed to the op",
        "attention_module": {"n_local_heads": HEADS, "head_dim": DIM, "sdpa_scale": SCALE},
        "program_config": {"type": "SDPAProgramConfig", "q_chunk_size": QC, "k_chunk_size": KC},
        "compute_kernel_config": {"fp32_dest_acc_en": False},
        "kwargs": {"topology": "Topology.Ring", "cluster_axis": 1},
        "tensors": tensors,
    }
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


def run(root, *extra):
    out = os.path.join(root, "t_" + "_".join(x.strip("-") for x in extra) + ".md")
    with contextlib.redirect_stdout(io.StringIO()) as log:
        rc = E.main([root, "--qchunks", "0", "--out", out, *extra])
    if rc != 0:
        print(log.getvalue())
        raise SystemExit("emul1511.py failed: " + " ".join(extra))
    with open(os.path.splitext(out)[0] + ".json") as f:
        return json.load(f)


FAILS = []


def check(cond, what):
    print(("  ok    " if cond else "  FAIL  ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def main():
    torch.set_num_threads(4)
    # helpers
    x = torch.cat([torch.randn(200000) * 10.0 ** torch.randint(-20, 20, (200000,)), torch.tensor([0.0, -0.0, 1.0])])
    check(torch.equal(E.bf16_nearest(x), x.to(torch.bfloat16).float()), "bf16_nearest == torch float32->bfloat16 cast")
    check(E.ring_order(0, 8) == [0, 1, 7, 2, 6, 3, 5, 4], f"ring order of device 0 of 8: {E.ring_order(0, 8)}")
    check(E.ring_order(3, 8) == [3, 4, 2, 5, 1, 6, 0, 7], f"ring order of device 3 of 8: {E.ring_order(3, 8)}")
    check(sorted(E.ring_order(1, 8, "linear")) == list(range(8)), f"linear order: {E.ring_order(1, 8, 'linear')}")
    check(abs(E.f32_upper16(16 * E.LN2 / (1 / math.sqrt(128))) - 125.0) < 1e-6, "thr bits at scale 1/sqrt(128): 125.0")

    with tempfile.TemporaryDirectory(prefix="emul1511_") as root:
        make_dump(root, "f1_b00", "normal", 1)
        make_dump(root, "f1_b23", "forced", 2)
        make_dump(root, "f1_b46", "mixed", 3)
        res = run(root, "--devices", "0,2")
        for key, kind in (("f1_b00", "normal"), ("f1_b23", "forced"), ("f1_b46", "mixed")):
            f = res["folders"][key]
            p, rd = f["pairs"], f["redo"]
            print(
                f"{kind}: redo {rd['redo_steps']}/{rd['steps_after_first']}, rows over thr "
                f"{rd['single_rows_over_thr_share']:.3f}; lazy vs exact max {p['lazy vs exact']['max_abs']:.3g} "
                f"rel mean {p['lazy vs exact']['rel_mean']:.3g}; exact vs f64 rel mean "
                f"{p['exact vs float64']['rel_mean']:.3g} max {p['exact vs float64']['rel_max']:.3g}; lazy vs f64 "
                f"rel mean {p['lazy vs float64']['rel_mean']:.3g}; exact vs device rel mean "
                f"{p['exact vs device out']['rel_mean']:.3g}"
            )
            for name in ("lazy vs exact", "exact vs float64", "lazy vs float64", "exact vs device out"):
                loose = kind == "forced" and name != "lazy vs exact"
                lim, pcc = (0.15, 0.98) if loose else (0.03, 0.999)
                check(
                    p[name]["rel_mean"] < lim and p[name]["pcc"] > pcc,
                    f"{kind}: {name}: mean error / mean abs ref {p[name]['rel_mean']:.3g} < {lim}, PCC "
                    f"{p[name]['pcc']:.5f} > {pcc}",
                )
            # 8 Q chunks x 2 heads (2 devices), 8 K chunks each (the last one cut by logical_n): 7 steps after the first
            check(rd["steps_after_first"] == 2 * 2 * 2 * 7, f"{kind}: step count {rd['steps_after_first']}")
        rd = res["folders"]["f1_b00"]["redo"]
        check(rd["redo_steps"] == 0, "normal: no redo step")
        f = res["folders"]["f1_b23"]
        # device 0 sees K in the order it was built for: every step grows by 120 raw > thr
        res0 = run(root, "--devices", "0", "--folders", "f1_b23")
        f0 = res0["folders"]["f1_b23"]
        check(f["redo"]["redo_steps"] > 0, "forced: redo count > 0")
        check(f0["redo"]["redo_share"] == 1.0, "forced, Q device 0: every step is a redo")
        check(f0["pairs"]["lazy vs exact"]["max_abs"] == 0.0, "forced, Q device 0: lazy == exact bit for bit")
        rd = res["folders"]["f1_b46"]["redo"]
        check(0 < rd["redo_steps"] < rd["steps_after_first"], "mixed: some redo steps, some lazy steps")
        for extra in (("--exp", "fast"), ("--round", "trunc"), ("--mm-acc", "chunk")):
            r = run(root, "--devices", "0,2", *extra)["overall"]["pairs"]
            print(
                f"{' '.join(extra)}: lazy vs exact rel mean {r['lazy vs exact']['rel_mean']:.3g}, exact vs f64 rel "
                f"mean {r['exact vs float64']['rel_mean']:.3g}, lazy vs f64 rel mean "
                f"{r['lazy vs float64']['rel_mean']:.3g}"
            )
            check(
                all(r[n]["pcc"] > 0.99 and r[n]["rel_mean"] < 0.1 for n in ("exact vs float64", "lazy vs float64")),
                f"{' '.join(extra)}: exact and lazy close to float64",
            )
    print("FAILED: " + "; ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
