"""t275: device-profile the DiffVAE det stages (forward_context only) on 4x8, shipped t48 defaults.

Run under `python -m tracy -r -p -o <dir>`. Warm-up forward_context (compiles), flush the profiler,
then one signposted forward_context between DET_START / DET_END and a final flush.
"""

import os
import sys
import time
from pathlib import Path

import torch

import ttnn
from models.tt_dit.models.vae.diffvae_ltx import DiffVAEOptions
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tools.diffvae_bench import heartbeat, loaded_production_decoder, open_mesh

lat_dir = Path(sys.argv[1])
with heartbeat(), open_mesh((4, 8), fabric=ttnn.FabricConfig.FABRIC_1D_RING) as mesh:
    ccl = CCLManager(mesh, num_links=2, topology=ttnn.Topology.Linear)
    decoder, _ = loaded_production_decoder(mesh, DiffVAEOptions.production(), ccl)
    latent = torch.load(lat_dir / "seed0.pt")
    gather = not decoder._wsharded_handoff
    for i in range(2):
        t0 = time.perf_counter()
        x, _ = decoder.forward_context(latent, gather_output=gather)
        ttnn.synchronize_device(mesh)
        ttnn.deallocate(x)
        print(f"[t275] warm-up det {i}: {time.perf_counter() - t0:.3f}s", flush=True)
        ttnn.ReadDeviceProfiler(mesh)
    ttnn.tracy_message("DET_START")
    t0 = time.perf_counter()
    x, _ = decoder.forward_context(latent, gather_output=gather)
    ttnn.synchronize_device(mesh)
    print(f"[t275] profiled det: {time.perf_counter() - t0:.3f}s", flush=True)
    ttnn.tracy_message("DET_END")
    ttnn.ReadDeviceProfiler(mesh)
    ttnn.deallocate(x)
print("[t275] PROF_DONE", flush=True)
