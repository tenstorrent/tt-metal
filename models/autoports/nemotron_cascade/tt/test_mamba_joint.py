# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise state ownership and register products on the served sampler and all 52 layers."""

import argparse
import os

import torch

import ttnn

from .model import Model
from .test_joint_decode import compare


def configurations(width, owners):
    options = {"control": (0, 0), "register": (1, 0)}
    if width == 16:
        for owner in owners:
            options[f"owner-{owner}"] = (1, owner)
    return options


def select(register, owner):
    os.environ["CASCADE_MAMBA_REGISTER"] = str(register)
    os.environ["CASCADE_MAMBA_OWNER"] = str(owner)


def run(mesh, widths, owners):
    data = torch.load("/tmp/cascade-reference/bench-context.pt", weights_only=True, mmap=True)
    tokens = (data["tokens"] if isinstance(data, dict) else data).flatten().int()
    m = Model(mesh, 16, 1048576, prefix_slots=2)
    plans = {b: configurations(b, owners) for b in widths}
    try:
        m.allocate_cache(320, 128)
        for b in widths:
            for name, settings in plans[b].items():
                print("warming", b, name, flush=True)
                select(*settings)
                m.warmup(b, sample=True)
        select(0, 0)
        m.prompt.warmup()
        for p in (m.prompt, m.prompt.wide, m.prompt.bulk, *m.prompt.intermediate):
            for head in (False, True):
                p.trace(head)
        for b in widths:
            for name, settings in plans[b].items():
                select(*settings)
                m._trace(b, True, True)
                m.traces[("test", b, name)] = m.traces.pop((b, True, True))
        for context in (4096, 32768):
            for b in widths:
                compare(m, tokens, context, (b,), False, False, b > 1, custom=tuple(plans[b]))
    finally:
        m.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, nargs="+", choices=(1, 2, 4, 6, 8, 16), default=[1, 16])
    p.add_argument("--owners", type=int, nargs="+", choices=(16, 24, 32, 40, 48), default=[16, 24, 32, 40, 48])
    args = p.parse_args()
    os.environ["CASCADE_PROFILE_UNIONS"] = "1"
    torch.set_num_threads(3)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=256000000,
    )
    try:
        run(dev, args.batch, args.owners)
    finally:
        ttnn.close_mesh_device(dev)
