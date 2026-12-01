"""t1104 prep (host CPU, offline): the only Python of this task that reads the downloaded upscaler file and node code.

Run with `python -I` from a directory that is not the download's, through tt-project/harness/bin/fasth3-cpu:
  python -I prep1104.py --node tt-project/t1094/upscale1094.py --weights <download>.safetensors \
      --p1 <dir of #1094's first-pass and host-upscaled latents> --out /home/smarton/fasth3/data/t1104/ref

It loads the node's own model (through #1094's loader), checks that the file holds only what the device port covers,
checks the torch re-write (rewrite1104.py) against the node's model, and writes derived data the device jobs read:
  upscaler.safetensors      a checked copy of the 262 tensors (finite, shapes as the model's): the port loads this
  spike-weights.safetensors one block and one conv over frames per size, folded as the device runs them
  x_lo/rb_lo/tc_lo/x_hi/rb_hi/tc_hi.npy  spike inputs (fp16, [72, H, W, 640]) and the node's outputs on them
  up-unchunked-<case>.safetensors  the whole net in one 72-frame pass (what the device port computes), and its
                                   difference from #1094's chunked host output
  prep.json                 every check with its number; spike-refs.ok and prep.ok mark the two stages
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

T0 = time.time()


def by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def say(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def thwc16(x):  # [T, C, H, W] -> fp16 [T, H, W, C]
    return x.permute(0, 2, 3, 1).contiguous().half()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--p1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-spike", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    here = os.path.dirname(os.path.abspath(__file__))
    rw = by_path("rewrite1104", os.path.join(here, "rewrite1104.py"))
    up = by_path("upscale1094", a.node)
    os.makedirs(a.out, exist_ok=True)
    rec = {"weights": a.weights, "sha256": hashlib.sha256(open(a.weights, "rb").read()).hexdigest()}

    def dump():
        tmp = os.path.join(a.out, "prep.json.tmp")
        json.dump(rec, open(tmp, "w"), indent=1)
        os.replace(tmp, os.path.join(a.out, "prep.json"))

    model, cfg = up.load_model(a.weights)
    r = model.resizer
    sd = {k: v.float() for k, v in model.state_dict().items()}
    raw = load_file(a.weights)
    raw = {k[len("upscaler."):] if k.startswith("upscaler.") else k: v for k, v in raw.items()}
    # the file holds exactly the model's tensors, and the model only the parts the port covers
    assert set(raw) == set(sd) and len(sd) == 262, (len(raw), len(sd), sorted(set(raw) ^ set(sd))[:5])
    assert all(tuple(raw[k].shape) == tuple(sd[k].shape) and torch.isfinite(raw[k].float()).all() for k in sd)
    assert not r.use_coord and not r.post_up and r.learned_up is None and r.use_dual_scale, "coord/post_up/learned_up"
    blocks = list(r.in_blocks) + list(r.out_blocks)
    assert len(r.in_blocks) == 12 and len(r.out_blocks) == 12 and cfg["channels"] == 640 and cfg["tier_dim"] == 32
    assert all(type(b).__name__ == "ResBlockEmb" and b.se is None and isinstance(b.skip, torch.nn.Identity) for b in blocks)
    assert len(model.temporal_blocks) == 2 and model.temporal_every == 2
    assert all(type(t).__name__ == "TemporalConv" and t.dwconv.kernel_size == (5, 1, 1) for t in model.temporal_blocks)
    norms = [m for m in model.modules() if isinstance(m, torch.nn.GroupNorm)]
    assert len(norms) == 51 and all(m.num_groups == 32 and m.eps == 1e-5 for m in norms), len(norms)
    assert type(r)._upsample_mid.__globals__["USE_LOCAL_ENSEMBLE"] is False
    rec["arch"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
    rec["tensors"] = len(sd)
    save_file({k: v.half() for k, v in sd.items()}, os.path.join(a.out, "upscaler.safetensors"),
              metadata={"source_sha256": rec["sha256"], "note": "t1104 checked copy of the 2D conv latent upscaler"})
    say("checked copy written", len(sd), "tensors")

    # the re-write against the node's own model, small latent, the three scale pairs of the task
    g = torch.Generator().manual_seed(1104)
    rec["rewrite_vs_node_max_abs"] = {}
    for (h, w), size in (((8, 12), (12, 18)), ((13, 23), (24, 42)), ((15, 20), (24, 32))):
        x = torch.randn(1, 24, 9, h, w, generator=g)
        want = model(x, scale=size[0] / h, target_hw=size, enable_chunking=False, chunk_frames=None, tier=1)
        got = rw.ref_forward(sd, x, size, tier=1)
        d = float((want - got).abs().max())
        rec["rewrite_vs_node_max_abs"][f"{h}x{w}->{size[0]}x{size[1]}"] = [d, float(want.abs().max())]
        emb_d = float((r.embed(size[0] / h, size[1] / w, tier=1) - rw.embed(sd, size[0] / h, size[1] / w, 1)).abs().max())
        assert d < 1e-3 and emb_d < 1e-5, (h, w, d, emb_d)
    say("re-write matches the node", rec["rewrite_vs_node_max_abs"])
    dump()

    mean = torch.tensor(up.LATENTS_MEAN).view(1, -1, 1, 1, 1)
    std = torch.tensor(up.LATENTS_STD).view(1, -1, 1, 1, 1)
    rec["latents_mean"], rec["latents_std"] = list(up.LATENTS_MEAN), list(up.LATENTS_STD)

    def spike_tap(stage, out, emb):
        """Spike inputs (rounded to fp16) with the node's block outputs on them, and the folded weights."""
        tag = "lo" if stage == "in" else "hi"
        blk = (r.in_blocks if stage == "in" else r.out_blocks)[0]
        tb = model.temporal_blocks[0 if stage == "in" else 1]
        x = out.half().float()
        y = blk(x, emb.expand(x.shape[0], -1)).half().float()
        z = tb(y.permute(1, 0, 2, 3)[None])[0].permute(1, 0, 2, 3)
        for name, t in (("x", x), ("rb", y), ("tc", z)):
            np.save(os.path.join(a.out, f"{name}_{tag}.npy"), thwc16(t).numpy())
        p = f"resizer.{stage}_blocks.0."
        wb, wt = rw.fold_block(sd, p, emb), rw.fold_temporal(sd, f"temporal_blocks.{0 if stage == 'in' else 1}.")
        fb = float((rw.folded_block(wb, x[:4]) - blk(x[:4], emb.expand(4, -1))).abs().max())
        ft = float((rw.folded_temporal(wt, y) - z).abs().max())
        rec[f"fold_{tag}"] = {"block_max_abs": fb, "temporal_max_abs": ft, "block_out_abs_max": float(y.abs().max()),
                              "x_abs_max": float(x.abs().max()), "x_std": float(x.std())}
        assert fb < 1e-2 and ft < 1e-2, (fb, ft)
        folded.update({f"{tag}.{k}": v.contiguous() for k, v in wb.items()})
        folded.update({f"t{tag}.{k}": v.contiguous() for k, v in wt.items()})
        say("spike refs", tag, rec[f"fold_{tag}"])
        if tag == "hi":
            save_file(folded, os.path.join(a.out, "spike-weights.safetensors"))
            dump()
            open(os.path.join(a.out, "spike-refs.ok"), "w").write("ok\n")
            if a.only_spike:
                sys.exit(0)
        return out

    folded = {}
    rec["unchunked_vs_chunked"] = {}
    for case, tap in (("c4-s42", spike_tap), ("ca-s6", None)):
        x = load_file(os.path.join(a.p1, f"p1-046-fl-{case}.safetensors"))["latent"].float()
        host = load_file(os.path.join(a.p1, f"up-046-fl-{case}.safetensors"))["latent"].float()
        y = rw.ref_forward(sd, (x - mean) / std, tuple(host.shape[3:]), tier=1, tap=tap) * std + mean
        save_file({"latent": y.contiguous()}, os.path.join(a.out, f"up-unchunked-{case}.safetensors"))
        rec["unchunked_vs_chunked"][case] = {"pcc": pcc(y, host), "max_abs": float((y - host).abs().max()),
                                             "host_abs_max": float(host.abs().max())}
        say("whole net", case, rec["unchunked_vs_chunked"][case])
        dump()
    # the two other sizes of the task, on crops of the hedgehog first pass: references for the device's parity there
    x = load_file(os.path.join(a.p1, "p1-046-fl-c4-s42.safetensors"))["latent"].float()
    for (h, w), size in (((26, 46), (48, 84)), ((30, 40), (48, 64))):
        xc = x[..., :h, :w].contiguous()
        y = rw.ref_forward(sd, (xc - mean) / std, size, tier=1) * std + mean
        save_file({"in": xc, "latent": y.contiguous()}, os.path.join(a.out, f"crop-{h}x{w}.safetensors"))
        say("crop", h, w, "done")
    rec["seconds"] = round(time.time() - T0, 1)
    dump()
    open(os.path.join(a.out, "prep.ok"), "w").write("ok\n")


if __name__ == "__main__":
    main()
