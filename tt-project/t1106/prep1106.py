"""t1106 prep (host CPU, offline): the host upscaler's unchunked upscale of task 1101's real first-pass latents at the
two new heights (30x40 -> 48x64, 26x46 -> 48x84), the references of the device parity check.

Run with `python -I` from a directory that is not the download's, through tt-project/harness/bin/fasth3-cpu:
  python -I prep1106.py
Reads, as data only: task 1104's checked copy of the upscaler's 262 tensors (ref/upscaler.safetensors, from the
untrusted download), its prep.json (the latent mean and std of the node) and task 1101's latents. The net is this
folder's copy of rewrite1104.py (task 1104 checked it against the node's own model: max error 2.3e-5).
Writes /home/smarton/fasth3/data/t1106/ref/up-unchunked-<first pass>-<case>.safetensors ('in', 'latent') and prep.json
with each one's difference from task 1101's chunked host upscale. Resumable: a file that exists is not made again.
"""
import importlib.util
import json
import os
import time

import torch
from safetensors.torch import load_file, save_file

T0 = time.time()
SRC = "/home/smarton/fasth3/data/t1104/ref"
P1 = "/home/smarton/fasth3/data/t1101/out/ad0eadcc6592-v1tm025"
OUT = "/home/smarton/fasth3/data/t1106/ref"
SIZES = (("p4x640", (30, 40), (48, 64)), ("p4x736", (26, 46), (48, 84)))


def pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])


def main():
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("rewrite1104", os.path.join(here, "rewrite1104.py"))
    rw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rw)
    sd = {k: v.float() for k, v in load_file(f"{SRC}/upscaler.safetensors").items()}
    assert len(sd) == 262, len(sd)
    prep = json.load(open(f"{SRC}/prep.json"))
    mean = torch.tensor(prep["latents_mean"]).view(1, -1, 1, 1, 1)
    std = torch.tensor(prep["latents_std"]).view(1, -1, 1, 1, 1)
    path = f"{OUT}/prep.json"
    rec = json.load(open(path)) if os.path.exists(path) else {}
    for first, low, size in SIZES:
        for case in ("c4-s42", "ca-s6"):
            name = f"up-unchunked-{first}-{case}"
            if os.path.exists(f"{OUT}/{name}.safetensors"):
                continue
            x = load_file(f"{P1}/p1-{first}-fl-{case}.safetensors")["latent"].float()
            host = load_file(f"{P1}/up-l-{first}-fl-{case}.safetensors")["latent"].float()
            assert tuple(x.shape) == (1, 24, 72, *low) and tuple(host.shape) == (1, 24, 72, *size), (x.shape, host.shape)
            y = rw.ref_forward(sd, (x - mean) / std, size, tier=1) * std + mean
            rec[name] = {"pcc_vs_chunked": pcc(y, host), "max_abs_vs_chunked": float((y - host).abs().max()),
                         "host_abs_max": float(host.abs().max()), "seconds": round(time.time() - T0, 1)}
            save_file({"in": x.contiguous(), "latent": y.contiguous()}, f"{OUT}/{name}.safetensors.tmp")
            os.replace(f"{OUT}/{name}.safetensors.tmp", f"{OUT}/{name}.safetensors")
            json.dump(rec, open(path + ".tmp", "w"), indent=1)
            os.replace(path + ".tmp", path)
            print(f"[{time.time() - T0:7.1f}s] {name} {rec[name]}", flush=True)
    open(f"{OUT}/prep.ok", "w").write("ok\n")


if __name__ == "__main__":
    main()
