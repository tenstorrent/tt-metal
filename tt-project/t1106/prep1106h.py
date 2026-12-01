"""t1106 prep (host CPU, offline): the host upscaler's unchunked upscale of the first-pass latent that job 990's
one-request alley clip (2pl-1024-fl-ca-s6, 30x40 -> 48x64) made itself. The landing job swaps it in for the device
net in the same request, so the two alley clips share a first pass and differ only in the upscaler.

Run with `python -I` through tt-project/harness/bin/fasth3-cpu, as prep1106.py (same inputs, read as data only).
Writes /home/smarton/fasth3/data/t1106/ref/up-host-2pl-1024-fl-ca-s6.safetensors ('in', 'latent') and prep-host.json
with its difference from the device upscale of the same latent in job 990.
"""
import importlib.util
import json
import os
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

T0 = time.time()
SRC = "/home/smarton/fasth3/data/t1104/ref"
ROWS = "/home/smarton/fasth3/data/t1106/rows"
OUT = "/home/smarton/fasth3/data/t1106/ref"
NAME = "2pl-1024-fl-ca-s6"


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
    x = torch.from_numpy(np.load(f"{ROWS}/{NAME}.low.npy")).float()
    dev = torch.from_numpy(np.load(f"{ROWS}/{NAME}.up.npy")).float()
    assert tuple(x.shape) == (1, 24, 72, 30, 40) and tuple(dev.shape) == (1, 24, 72, 48, 64), (x.shape, dev.shape)
    y = rw.ref_forward(sd, (x - mean) / std, (48, 64), tier=1) * std + mean
    pcc = float(torch.corrcoef(torch.stack([y.flatten().double(), dev.flatten().double()]))[0, 1])
    rec = {"pcc_vs_device_job_990": pcc, "max_abs_vs_device_job_990": float((y - dev).abs().max()),
           "host_abs_max": float(y.abs().max()), "seconds": round(time.time() - T0, 1)}
    save_file({"in": x.contiguous(), "latent": y.contiguous()}, f"{OUT}/up-host-{NAME}.safetensors.tmp")
    os.replace(f"{OUT}/up-host-{NAME}.safetensors.tmp", f"{OUT}/up-host-{NAME}.safetensors")
    json.dump(rec, open(f"{OUT}/prep-host.json", "w"), indent=1)
    print(f"[{time.time() - T0:7.1f}s] up-host-{NAME} {rec}", flush=True)


if __name__ == "__main__":
    main()
