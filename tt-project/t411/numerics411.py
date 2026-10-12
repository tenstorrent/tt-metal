"""#411: AdaLN host-table vs emulated device numerics at the Turbo v1.0 4-step point (CPU only).

Arms, per layer and per step, against a float64 reference of the same bf16-stored weights:
  host        adaln_precompute.py as is: fp32 temb, fp32 silu -> bf16, CPU bf16 linear, bf16 out, +1 in bf16
  dev         device path emulated: tf32 time_embedder, bf16 silu, HiFi2 drops the activation's
              last mantissa bit (srcB 7b), fp32 accumulate, bf16 RNE pack, +1 in bf16
  dev_wlsb    as dev, but the weight loses its last bit instead (operand-order sensitivity)
  dev_trunc   as dev, but the pack truncates instead of rounding
  dev_noisy   as dev, plus N(0, 2e-3) on temb (max ~8e-3, the measured device temb error)
"""

import json
import sys
import time

import torch

sys.path.insert(0, "/var/tmp/fasth3/t400/b")
from models.tt_dit.pipelines.minimax_h3.adaln_precompute import (  # noqa: E402
    _activate_and_project,
    request_step_levels,
    time_embedding,
    timestep_frequency_embedding,
)
from models.tt_dit.pipelines.minimax_h3.scheduler import MiniMaxH3Scheduler  # noqa: E402

CKPT = "/var/tmp/fasth3/models/MiniMax-H3/transformer"
HIDDEN, PARAMS, MOD = 5376, 6, 3
SCALES = (1, 4)  # shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
NAMES = ("shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp")
torch.set_num_threads(16)


def mask_mantissa(x, keep):
    """Truncate fp32 mantissa to `keep` explicit bits."""
    i = x.float().contiguous().view(torch.int32)
    return (i & ~((1 << (23 - keep)) - 1)).view(torch.float32)


def bf16_trunc(x):
    return mask_mantissa(x, 7)


def bf16(x):
    return x.float().to(torch.bfloat16).float()


def open_ckpt():
    from safetensors import safe_open

    idx = json.load(open(f"{CKPT}/diffusion_pytorch_model.safetensors.index.json"))["weight_map"]
    handles = {}

    def get(k):
        f = idx[k]
        if f not in handles:
            handles[f] = safe_open(f"{CKPT}/{f}", "pt")
        return handles[f].get_tensor(k)

    return idx, get


def temb_ref(t, w):
    w = [x.double() for x in w]
    h = torch.nn.functional.linear(timestep_frequency_embedding(t).double(), w[0], w[1])
    return torch.nn.functional.linear(torch.nn.functional.silu(h), w[2], w[3])


def temb_dev(t, w):
    tf = lambda x: mask_mantissa(x, 10)  # noqa: E731  fp32 operands unpack to 19-bit (10b mantissa)
    h = torch.nn.functional.linear(tf(timestep_frequency_embedding(t)), tf(w[0]), w[1].float())
    h = torch.nn.functional.silu(h)
    return torch.nn.functional.linear(tf(h), tf(w[2]), w[3].float())


def dev_project(temb, W, b, act_lsb=True, w_lsb=False, trunc_pack=False):
    a = bf16(torch.nn.functional.silu(temb.float()))
    if act_lsb:
        a = mask_mantissa(a, 6)
    Wf = W.float()
    if w_lsb:
        Wf = mask_mantissa(Wf, 6)
    out = torch.nn.functional.linear(a, Wf, b.float())
    return bf16_trunc(out) if trunc_pack else bf16(out)


def plus_one(y, scale_cols, exact=False):
    y = y.clone()
    y[..., scale_cols] = y[..., scale_cols] + 1.0
    return y if exact else bf16(y)


def metrics(arm, ref):
    d = (arm.double() - ref).abs()
    ulp = torch.ldexp(torch.ones_like(ref), torch.frexp(ref.abs().clamp_min(1e-30))[1] - 8)  # bf16 ulp
    return {
        "max": d.max().item(),
        "rms": d.pow(2).mean().sqrt().item(),
        "rel_rms": (d.pow(2).mean() / ref.pow(2).mean()).sqrt().item(),
        "gt_1ulp": (d > ulp * 1.0001).double().mean().item(),
    }


def main():
    vs, au = MiniMaxH3Scheduler(shift=6.0), MiniMaxH3Scheduler(shift=3.0)
    vs.set_timesteps(5)
    au.set_timesteps(5)
    steps = request_step_levels(vs.sigmas, au.sigmas, 0.999)
    print("video sigmas", vs.sigmas.tolist(), "audio sigmas", au.sigmas.tolist())
    print("levels per step", [s[:, 0].tolist() for s in steps], flush=True)

    idx, get = open_ckpt()
    tk = [
        k
        for k in (
            "time_embedder.linear_1.weight",
            "time_embedder.linear_1.bias",
            "time_embedder.linear_2.weight",
            "time_embedder.linear_2.bias",
        )
    ]
    if tk[0] not in idx:
        tk = [k.replace("linear_1", "proj_in").replace("linear_2", "proj_out") for k in tk]
    tw = [get(k).float() for k in tk]
    print("time_embedder dtype in checkpoint", get(tk[0]).dtype, flush=True)

    g = torch.Generator().manual_seed(0)
    T = {"ref": [], "host": [], "dev": [], "noisy": []}
    for s in steps:
        t = s[:, 0]
        T["ref"].append(temb_ref(t, tw))
        T["host"].append(time_embedding(t, *tw))
        d = temb_dev(t, tw)
        T["dev"].append(d)
        T["noisy"].append(T["ref"][-1].float() + 2e-3 * torch.randn(d.shape, generator=g))
    temb_err = {
        a: [((T[a][i].double() - T["ref"][i]).abs().max().item()) for i in range(len(steps))]
        for a in ("host", "dev", "noisy")
    }
    print("temb |max| per step", [T["ref"][i].abs().max().item() for i in range(len(steps))])
    print("temb max abs err vs f64", temb_err, flush=True)

    layers = [f"transformer_blocks.{i}.adaln_proj.linear" for i in range(50)] + ["norm_out.linear"]
    if layers[0] + ".weight" not in idx:
        layers = [f"blocks.{i}.adaln_proj.linear" for i in range(50)] + ["final_layer.adaln_proj.linear"]
    if len(sys.argv) > 1:
        layers = layers[: int(sys.argv[1])] + layers[-1:]
    arms = ("host", "dev", "dev_wlsb", "dev_trunc", "dev_noisy")
    out = {"levels": [s.tolist() for s in steps], "temb_err": temb_err, "rows": []}
    t0 = time.time()
    for li, name in enumerate(layers):
        W, b = get(name + ".weight"), get(name + ".bias")
        final = li == len(layers) - 1
        n_par = 2 if final else PARAMS
        scale_par = (1,) if final else SCALES
        W64, b64 = W.double(), b.double()
        for si in range(len(steps)):
            ref = torch.nn.functional.linear(torch.nn.functional.silu(T["ref"][si]), W64, b64)
            y = {
                "host": _activate_and_project(T["host"][si], W, b).float(),
                "dev": dev_project(T["dev"][si], W, b),
                "dev_wlsb": dev_project(T["dev"][si], W, b, act_lsb=False, w_lsb=True),
                "dev_trunc": dev_project(T["dev"][si], W, b, trunc_pack=True),
                "dev_noisy": dev_project(T["noisy"][si], W, b),
            }
            # [rows, (MOD,) n_par, HIDDEN]; scale columns get the +1
            shape = (-1, n_par, HIDDEN)
            ref = ref.view(shape)
            ref = plus_one(ref, list(scale_par), exact=True)
            y = {a: plus_one(v.view(shape), list(scale_par)) for a, v in y.items()}
            row = {"layer": li, "step": si}
            for a in arms:
                row[a] = metrics(y[a], ref)
                row[a + "_per_param"] = [metrics(y[a][:, p], ref[:, p])["rms"] for p in range(n_par)]
            diff = y["host"] != y["dev"]
            row["host_ne_dev_frac"] = diff.double().mean().item()
            dh, dd = (y["host"].double() - ref).abs(), (y["dev"].double() - ref).abs()
            row["host_closer_frac"] = (dh < dd).double().mean().item()
            row["dev_closer_frac"] = (dd < dh).double().mean().item()
            out["rows"].append(row)
        r = out["rows"][-1]
        print(
            f"L{li:02d} {time.time()-t0:6.0f}s step{si} rms host {r['host']['rms']:.3e} dev {r['dev']['rms']:.3e} "
            f"max host {r['host']['max']:.3e} dev {r['dev']['max']:.3e} host!=dev {r['host_ne_dev_frac']:.3f} "
            f"host closer {r['host_closer_frac']:.3f} dev closer {r['dev_closer_frac']:.3f}",
            flush=True,
        )
        del W, b, W64, b64
    json.dump(out, open("/var/tmp/fasth3/t411/numerics411.json", "w"))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
