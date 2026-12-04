# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GDN decode stage (tt/mk/gdn_stage.py) standalone vs the torch fp32 oracle (tt/mk/gdn_ref.py), real layer weights.

Run only through the board lock:
  tools/devjob.sh gdn_test 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_gdn.py [--B 1 4 32]
      [--steps 16] [--chip 1] [--layer 0] [--time] [--max-cores N] [--fp32-in] [--split 1|2|4]
Per B: 16 consecutive steps with the state and conv ring carried on device and in the oracle independently; per step
the output's max abs error, PCC and least-squares gain vs the oracle; at the end the state and the conv state. With
--time: per-step µs (stage looped in one program) vs the stage's DRAM floor.
"""

import argparse
import sys

import torch

from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import gdn_ref as R


def metrics(dev, ref):
    dev, ref = dev.double().flatten(), ref.double().flatten()
    err = (dev - ref).abs().max().item()
    pcc = torch.corrcoef(torch.stack([dev, ref]))[0, 1].item()
    gain = (dev @ ref / (ref @ ref)).item()
    return err, pcc, gain, ref.abs().max().item()


def make_inputs(B, gen):
    x = torch.randn(B, R.WIDTH, generator=gen)
    x[:, : R.CONV_CH] *= 2.0  # q | k | v
    x[:, R.A0 :] *= 2.0  # a | b
    return x.bfloat16().float()


def run(args):
    import ttnn
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_stage import GdnStage, floor_us

    ck = Checkpoint()
    layer = {
        n: ck.text(f"layers.{args.layer}.linear_attn.{n}") for n in ("conv1d.weight", "A_log", "dt_bias", "norm.weight")
    }
    params = R.chip_slice(layer, args.chip)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1))
    ok = True
    try:
        g = mesh.compute_with_storage_grid_size()
        print(f"grid {g.x}x{g.y}")
        stage = GdnStage(mesh, params, in_fp32=args.fp32_in, in_perm=args.perm)
        for B in args.B:
            gen = torch.Generator().manual_seed(1000 + B)
            conv = torch.randn(B, R.CONV_CH, 3, generator=gen).bfloat16().float() * 2.0
            S = torch.randn(B, R.NV, 128, 128, generator=gen) * 0.02
            rec_t, s_t = stage.make_state(conv, S)
            out = stage.output(B)
            conv_r, S_r = conv.clone(), S.clone()
            worst = dict(err=0.0, pcc=1.0, gain_dev=0.0)
            for t in range(args.steps):
                x = make_inputs(B, gen)
                xt = ttnn.from_torch(dev_x(x, args), dtype=ttnn.float32 if args.fp32_in or args.perm else ttnn.bfloat16,
                                     layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG)  # fmt: skip
                stage(xt, rec_t, s_t, out, B=B, max_cores=args.max_cores, split=args.split)
                o_dev = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float().reshape(B, -1)
                o_ref, conv_r, S_r, ex = R.gdn_decode_ref(x, conv_r, S_r, **params)
                err, pcc, gain, mx = metrics(o_dev, o_ref)
                worst["err"] = max(worst["err"], err)
                worst["pcc"] = min(worst["pcc"], pcc)
                worst["gain_dev"] = max(worst["gain_dev"], abs(gain - 1))
                if t in (0, 1, args.steps - 1) or pcc < 0.999:
                    print(
                        f"B={B} step {t:2d}: out max|err| {err:.4g} (max|ref| {mx:.3g}) pcc {pcc:.6f} gain {gain:.5f}"
                    )
                ttnn.deallocate(xt)
            conv_d, S_d = stage.read_state(rec_t, s_t, B)
            se, spcc, sgain, smx = metrics(S_d, S_r)
            ce = (conv_d - conv_r).abs().max().item()
            print(f"B={B} after {args.steps} steps: state max|err| {se:.3g} (max {smx:.3g}) pcc {spcc:.8f} gain "
                  f"{sgain:.6f}; conv state max|err| {ce:.3g}")  # fmt: skip
            print(f"B={B} worst over steps: out max|err| {worst['err']:.4g} pcc {worst['pcc']:.6f} "
                  f"|gain-1| {worst['gain_dev']:.2e}")  # fmt: skip
            good = worst["pcc"] > 0.9995 and worst["gain_dev"] < 2e-3 and spcc > 0.99999 and ce == 0.0
            print(f"B={B} split {stage.split(B, args.max_cores, args.split)}: {'PASS' if good else 'FAIL'}")
            ok &= good
            if args.time:
                us = stage.time_us(xt_keep(ttnn, mesh, B, args), rec_t, s_t, out, B=B, reps=args.reps,
                                   max_cores=args.max_cores, split=args.split)  # fmt: skip
                fl = floor_us(B)
                n = stage.n_cores(B, args.max_cores, args.split)
                print(f"TIME B={B}: {us:.2f} us/step on {n} cores; DRAM floor {fl['dram_us']:.2f} us "
                      f"({fl['bytes'] / 1e6:.2f} MB r+w) -> {fl['dram_us'] / us:.2f} of floor")  # fmt: skip
            ttnn.deallocate(rec_t)
            ttnn.deallocate(s_t)
            ttnn.deallocate(out)
    finally:
        ttnn.close_mesh_device(mesh)
    return ok


def dev_x(x, args):
    """the device input [1, 1, B, WIDTH]: --perm permutes the columns as in_proj_perm (the in_proj weight would)"""
    if args.perm:
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_layout import in_proj_perm

        x = x[:, in_proj_perm()]
    return x.reshape(1, 1, x.shape[0], R.WIDTH)


def xt_keep(ttnn, mesh, B, args):
    x = make_inputs(B, torch.Generator().manual_seed(7))
    return ttnn.from_torch(dev_x(x, args), dtype=ttnn.float32 if args.fp32_in or args.perm else ttnn.bfloat16,
                           layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG)  # fmt: skip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, nargs="+", default=[1, 4, 32])
    p.add_argument("--perm", action="store_true")  # in_perm: fp32 input, columns permuted (scatter-free reader)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--chip", type=int, default=1)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--time", action="store_true")
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--max-cores", type=int, default=None)
    p.add_argument("--fp32-in", action="store_true")
    p.add_argument("--split", type=int, default=None, help="cores per item (1, 2, 4); default by B")
    args = p.parse_args()
    ok = run(args)
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


def test_mk_gdn():
    class A:
        B, steps, chip, layer, time, reps, max_cores, fp32_in, split = (
            [1, 4, 32],
            16,
            1,
            0,
            False,
            50,
            None,
            False,
            None,
        )

    assert run(A)


if __name__ == "__main__":
    main()
