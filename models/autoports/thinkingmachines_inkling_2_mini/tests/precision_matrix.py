# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hold all weights fixed except the projection formats under test. No decode performance claims."""

import argparse
import json
import logging
import os
from copy import copy
from pathlib import Path
from time import perf_counter

import torch

import ttnn

from ..reference.metrics import compare
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.decoder.graph import Backbone, cache_pages
from ..tt.decoder.planes import configure_output, split_qkv
from ..tt.decoder.variants import VARIANTS, schedule, small_l1_bytes, worker_l1_bytes
from ..tt.hybrid_layout import BUFFER_COUNT, GROUPS, VISIT_COUNT
from ..tt.moe.planes import configure
from ..tt.tail import LOCAL
from ..tt.wide.graph import Prompt
from ..tt.wide.routes import allocate_records, read_records
from .agent_drift import load
from .alignment import population

OFFSET = ("INK_BYTE_KV", "INK_NINTH_BIT", "INK_OFFSET_KV", "INK_WIDE_BYTES", "INK_PIPE_BYTES")
QKV = ("INK_HALF_QKV", "INK_SIX_QKV")
OUT = ("INK_HALF_WO",)
CASES = {
    "control": (),
    "input": QKV,
    "output": OUT,
    "both": QKV + OUT,
    "both_router": QKV + OUT + ("INK_ROUTE_SIGNS",),
    "offset": OFFSET,
    "offset_input": OFFSET + QKV,
    "offset_both": OFFSET + QKV + OUT,
    "mixed18": OFFSET + ("INK_MIXED_CACHE", "INK_PAIR_FIVE"),
    "mixed12": OFFSET + ("INK_MIXED_CACHE", "INK_PAIR_SIX"),
    "mixed6": OFFSET + ("INK_MIXED_CACHE", "INK_PAIR_SEVEN"),
    "split": ("INK_LIGHT_POST", "INK_PAIR_FOUR"),
    **{
        "split24_" + label: QKV + ("INK_LIGHT_POST", "INK_PAIR_FOUR") + stages
        for label, stages in {
            "ctrl": ("INK_POST_CTRL",),
            "wo": ("INK_POST_WO",),
            "expert": ("INK_POST_EXPERT",),
            "projections": ("INK_POST_CTRL", "INK_POST_WO"),
            "all": ("INK_POST_CTRL", "INK_POST_WO", "INK_POST_EXPERT"),
        }.items()
    },
    **{
        "mixed12_" + label: OFFSET + QKV + ("INK_MIXED_CACHE", "INK_PAIR_SIX") + options
        for label, options in {
            "early_expert": ("INK_COMPACT_PLAIN_MOE",),
            "projections": ("INK_COMPACT_PLAIN_MOE", "INK_POST_CTRL", "INK_POST_WO"),
            "all": ("INK_POST_CTRL", "INK_POST_WO", "INK_POST_EXPERT"),
        }.items()
    },
    "mixed12_scaled": OFFSET + QKV + ("INK_MIXED_CACHE", "INK_PAIR_SIX"),
    "mixed12_scaled_router": OFFSET + QKV + ("INK_MIXED_CACHE", "INK_PAIR_SIX", "INK_ROUTE_SIGNS"),
    "mixed12_router": OFFSET + ("INK_MIXED_CACHE", "INK_PAIR_SIX", "INK_ROUTE_SIGNS"),
    "split24_scaled_router": QKV + ("INK_LIGHT_POST", "INK_PAIR_FOUR", "INK_ROUTE_SIGNS"),
    "split24_router": ("INK_LIGHT_POST", "INK_PAIR_FOUR", "INK_ROUTE_SIGNS"),
    **{
        f"split{n}{suffix}": QKV + ("INK_LIGHT_POST", "INK_PAIR_" + bank) + dense
        for n, bank in ((6, "FIRST"), (12, "TWO"), (18, "THREE"), (24, "FOUR"))
        for suffix, dense in (("", ()), ("_dense", ("INK_DENSE_POST",)))
    },
}
CASES["mixed18_scaled"] = CASES["mixed18"] + QKV
CASES["mixed18_scaled_router"] = CASES["mixed18_scaled"] + ("INK_ROUTE_SIGNS",)
for _name in (
    "split24",
    "mixed12_scaled",
    "mixed12",
    "mixed12_scaled_router",
    "split24_scaled_router",
    "mixed18",
    "mixed18_scaled",
    "mixed18_scaled_router",
):
    for _n in (6, 12):
        CASES[f"{_name}_order{_n}"] = (*CASES[_name], f"INK_ORDERED_EXPERTS_{_n}")


for _kind, _flags in (("plain", ()), ("scaled", QKV), ("router", QKV + ("INK_ROUTE_SIGNS",))):
    CASES[f"mixed6_{_kind}_first"] = (*CASES["mixed6"], *_flags, "INK_ORDERED_EXPERTS_6")

for _end in (24, 30, 36):
    for _stages, _extra in (("base", ()), ("proj", ("INK_POST_CTRL", "INK_POST_WO"))):
        _cut = () if _end == 36 else (f"INK_PLAIN_EXPERTS_{_end}",)
        CASES[f"mixed12_late{_end}_{_stages}"] = (*CASES["mixed12_scaled_order12"], *_cut, *_extra)


class Fixture:
    def __init__(self, mesh, name, layers):
        self.name = name
        directory = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts" / name
        self.ids, self.pos, self.mask, self.ref = (
            load(directory / f"{k}.pt") for k in ("ids", "positions", "mask", "logits")
        )
        assert torch.equal(self.pos, torch.arange(len(self.ids)))
        self.label, self.take = population(directory, self.ids, self.pos, self.mask)
        root = directory if name == "short" else layers
        self.sets = torch.stack([load(root / f"layer_{v:02d}.pt")["router_ids"].clone() for v in range(VISIT_COUNT)])
        self.sets = self.sets.long().sort().values
        self.rows = (len(self.ids) + 31) // 32 * 32
        self.records = allocate_records(mesh, self.rows)
        self.pages = (torch.randperm(16 * GROUPS, generator=torch.Generator().manual_seed(9673)).int() + 1).view(
            GROUPS, 16
        )

    def check(self, net, cache, flags, case):
        prompt = Prompt(net, cache, self.rows, 2048, dynamic=True, hybrid=True, variant=flags)
        n = len(self.ids)
        try:
            prompt.update(self.ids.int(), 0, self.pages)
            prompt.run(exact=True, project_last=False, records=self.records)
            routes = read_records(self.records, n).long().sort().values
            changed = (routes != self.sets).any(-1)
            project = {k: net.tail.allocate(k, LOCAL) for k in {32, n % 32} if k}
            result = []
            for i in range(0, n, 32):
                k = min(n - i, 32)
                logits = net.tail.project(prompt.final, k, out=project[k], last_indices=range(i, i + k))
                result.append(net.tail.to_host(logits).clone())
            actual = torch.cat(result)
            take = self.take
            scores = compare(self.ref, actual, self.pos, self.mask)
            scores[self.label] = compare(self.ref[take], actual[take], self.pos[take], self.mask[take])
            scores.update(
                changed=changed.sum(1).tolist(), count=int(changed.sum()), first=changed.nonzero()[:4].tolist()
            )
            print("matrix", case, self.name, json.dumps(scores), flush=True)
        finally:
            prompt.close()
            ttnn.synchronize_device(net.mesh)


def run(mesh, args):
    start = perf_counter()
    assert {"INK_QKV_SIGNS", "INK_TP_SIGNS", "INK_PAIR_ALL", "INK_ROUTE_SUM", "INK_LOW_REL"} <= set(args.variant)
    assert not set(args.variant).intersection(k for flags in CASES.values() for k in flags)
    ckpt = Checkpoint(CHECKPOINT)
    net = Backbone(mesh, ckpt, scaled=True, direct=True, paired=True, signs=True)
    configure(net, ckpt, 8)
    split_qkv(net, ckpt, 1, signs=True)
    fixtures = [Fixture(mesh, name, args.layers) for name in ("short", "agent_first")]
    alternatives = {}

    def fork():
        modified = copy(net)
        modified.weights = [w.copy() for w in net.weights]
        return modified

    for case in args.cases:
        flags = tuple(k for k in args.variant if k != "INK_PAIR_ALL" or not case.startswith(("mixed", "split")))
        flags = schedule(flags + CASES[case], 16)
        selected = fork()
        for key, names in (
            ("INK_HALF_QKV", ("qkv", "controllers", "half_qkv")),
            ("INK_HALF_WO", ("o", "half_wo")),
            ("INK_ROUTE_SIGNS", ("router", "route_signs")),
        ):
            if key not in flags:
                continue
            if key not in alternatives:
                source = fork()
                if key == "INK_HALF_QKV":
                    split_qkv(source, ckpt, 1, signs=True, half=True)
                elif key == "INK_HALF_WO":
                    configure_output(source, ckpt)
                else:
                    configure(source, ckpt, 8, signs=True)
                alternatives[key] = source.weights
            for dst, src in zip(selected.weights, alternatives[key], strict=True):
                dst.update({k: src[k] for k in names})
        store = [cache_pages(mesh, 1 + 16 * GROUPS, visit=v * GROUPS, variant=flags) for v in range(BUFFER_COUNT)]
        cache = [store[i // GROUPS] for i in range(VISIT_COUNT)]
        print("start case", case, "elapsed", perf_counter() - start, flush=True)
        for fixture in fixtures:
            fixture.check(selected, cache, flags, case)
    print("matrix complete", perf_counter() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True, nargs="+")
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument("--layers", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=worker_l1_bytes(args.variant),
        l1_small_size=small_l1_bytes(args.variant),
        trace_region_size=128 << 20,
    )
    try:
        run(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
