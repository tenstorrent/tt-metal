# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare system, user and generated positions in a real request, including individual visits."""

import argparse
import json
import logging
import os
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from ..reference.metrics import compare
from ..reference.model import Reference
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.roofline import VISITS
from .cpu_order import OrderedReference


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True, mmap=True)


def capture(root, dest):
    start = monotonic()
    dest.mkdir(exist_ok=False)
    ids, pos, mask, ref = (load(root / f"{name}.pt") for name in ("ids", "positions", "mask", "logits"))
    ckpt = Checkpoint(CHECKPOINT)

    def progress(v, *args):
        print(v, "elapsed", round(monotonic() - start, 2), flush=True)

    def save(visit, index, passno, layer):
        fields = (
            "output",
            "residual",
            "router_ids",
            "mlp_input",
            "scores",
            "moe",
            "attn",
            "context",
            "q",
            "k",
            "v",
            "router_weights",
        )
        kept = {k: layer[k] for k in fields}
        torch.save(dict(kept, layer=index, visit=visit, pass_index=passno), dest / f"layer_{visit:02d}.pt")

    h, logits = Reference(ckpt).forward(ids, pos, save_layer=save, progress=progress)
    print("golden duplicate", compare(ref, logits, pos, mask), flush=True)
    torch.testing.assert_close(logits, ref, rtol=0, atol=0)
    torch.testing.assert_close(h, load(root / "hidden.pt"), rtol=0, atol=0)
    _, alt = OrderedReference(ckpt, dest).forward(ids, pos, progress=progress)
    print("reverse", compare(ref, alt, pos, mask), flush=True)
    torch.save(alt, dest / "reverse.pt")


def run(mesh, root, opts):
    import ttnn

    from ..tt.configuration import SERVING_VARIANT
    from ..tt.decoder.graph import Backbone, cache_pages
    from ..tt.decoder.variants import schedule
    from ..tt.generator import _load_backbone
    from ..tt.hybrid_layout import BUFFER_COUNT, GROUPS
    from ..tt.wide.graph import Prompt
    from ..tt.wide.routes import allocate_records, read_records

    ids, pos, mask, ref = (load(root / f"{name}.pt") for name in ("ids", "positions", "mask", "logits"))
    split = json.loads((root / "origin.json").read_text())["prompt"] - 1
    n = len(ids)
    assert torch.equal(pos, torch.arange(n)) and mask[split:].all()
    padded = (n + 31) // 32 * 32
    variant = tuple(opts.variant or SERVING_VARIANT)
    if opts.variant is None and opts.qkv_planes == opts.route_planes == opts.dense_planes == 1:
        net = _load_backbone(mesh, CHECKPOINT)
    else:
        net = Backbone(
            mesh,
            Checkpoint(CHECKPOINT),
            scaled="INK_MOE_OUTER" in variant,
            direct=True,
            paired="INK_LOW_REL" in variant,
        )
        if opts.qkv_planes > 1:
            from ..tt.decoder.planes import split_qkv

            split_qkv(net, Checkpoint(CHECKPOINT), opts.qkv_planes, full_depth=True)
        if opts.route_planes > 1:
            from ..tt.moe.planes import configure

            configure(net, Checkpoint(CHECKPOINT), opts.route_planes)
        if opts.dense_planes > 1:
            from ..tt.controller.planes import configure as configure_dense

            configure_dense(net, Checkpoint(CHECKPOINT), opts.dense_planes)
    pages = (n + 127) // 128
    count = 1 + GROUPS * pages
    store = [cache_pages(mesh, count, variant=variant, visit=i * GROUPS) for i in range(BUFFER_COUNT)]
    cache = [store[v // GROUPS] for v in range(len(VISITS))]
    table = torch.randperm(count - 1, generator=torch.Generator().manual_seed(1)).int().add_(1).reshape(GROUPS, pages)
    prompt = Prompt(net, cache, padded, 2048, dynamic=True, hybrid=True, variant=schedule(variant, 16))
    prompt.update(ids.int(), 0, table)
    records = allocate_records(mesh, padded)
    expected = []
    states = []
    residuals = []
    hosts = []
    for v, index in enumerate(VISITS):
        layer = load(opts.layers / f"layer_{v:02d}.pt")
        assert layer["layer"] == index and layer["visit"] == v
        expected.append(layer["router_ids"].sort(dim=1).values)
        states.append(layer["output"])
        residuals.append(layer["residual"])
        hosts.append(
            ttnn.from_torch(
                F.pad(states[-1], (0, 0, 0, padded - n)),
                dtype=ttnn.float32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )
        )
    expected = torch.stack(expected)
    baseline = None
    for edge in (0, 1, 3, 6, 12, 18, 24, 30, 36, 42, 48, 0):
        errors = []

        def observe(v, residual, out):
            if edge == 48 or (not edge and baseline is None):

                def relative(tensor, golden):
                    actual = ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])[:n]
                    assert torch.isfinite(actual).all()
                    return (actual - golden).norm(dim=-1) / golden.norm(dim=-1).clamp_min(1e-12)

                errors.append(torch.stack([relative(residual, residuals[v]), relative(out, states[v])], dim=1))
            if v < edge:
                ttnn.copy_host_to_device_tensor(hosts[v], out)
                if edge == 48:
                    for chip in ttnn.get_device_tensors(out):
                        torch.testing.assert_close(ttnn.to_torch(chip)[:n], states[v], rtol=0, atol=0)

        prompt.run(project_last=False, exact=True, observe=observe, records=records)
        choices = read_records(records, n).long().sort(dim=2).values
        changed = (choices != expected).any(dim=2)
        scores = []
        for i in range(0, n, 32):
            stop = min(n, i + 32)
            out = net.tail.project(prompt.final, stop - i, last_indices=list(range(i, stop)))
            scores.append(net.tail.to_host(out).clone())
        actual = torch.cat(scores)
        if baseline is None:
            if opts.control:
                torch.testing.assert_close(actual, load(opts.control), rtol=0, atol=0)
                print("all teacher-forced logits exact", flush=True)
            baseline = actual, choices
        elif edge == 0:
            torch.testing.assert_close(actual, baseline[0], rtol=0, atol=0)
            torch.testing.assert_close(choices, baseline[1], rtol=0, atol=0)
            print("restored", flush=True)
        if errors:
            errors = torch.stack(errors)
            print(
                "visits",
                edge,
                "changed",
                changed.sum(1).tolist(),
                "mean relative",
                errors.mean(dim=1).tolist(),
                flush=True,
            )
            torch.save(dict(changed=changed, errors=errors, choices=choices), opts.output / f"visit{edge}.pt")
        stats = compare(
            ref,
            actual,
            pos,
            mask,
            subsets={"prompt": mask & (pos < split), "generated": mask & (pos >= split)},
        )
        print("agent", edge, int(changed[edge:].sum()), json.dumps(stats), flush=True)
    prompt.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["cpu", "chip"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--layers", type=Path, required=True)
    p.add_argument("--control", type=Path)
    p.add_argument("--variant", nargs="+")
    p.add_argument("--output", type=Path)
    p.add_argument("--qkv-planes", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--route-planes", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--dense-planes", type=int, choices=(1, 2, 4, 8), default=1)
    opts = p.parse_args()
    if opts.mode == "cpu":
        torch.set_num_threads(5)
        capture(opts.root, opts.layers)
        return
    import ttnn

    if opts.control and (opts.variant or opts.qkv_planes != 1 or opts.route_planes != 1 or opts.dense_planes != 1):
        p.error("Compare to adapter only with the corresponding serving flags")
    if opts.output is None:
        opts.output = Path(os.environ["INKLING_LOCAL"]) / "scores" / (Path.cwd().name + "-agent")
    opts.output.mkdir(exist_ok=False)
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    from ..tt.configuration import SERVING_VARIANT
    from ..tt.decoder.variants import small_l1_bytes, worker_l1_bytes

    flags = tuple(opts.variant or SERVING_VARIANT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=small_l1_bytes(flags),
        worker_l1_size=worker_l1_bytes(flags),
        trace_region_size=32 << 20,
    )
    try:
        run(mesh, opts.root, opts)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
