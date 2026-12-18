# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
import argparse
import sys
import os

import torch

from common import capture, mesh, put, read, time_trace
import importlib
from pathlib import Path
import ttnn
import hashlib
api = importlib.import_module("ttnn._full_vocab_sampling")
current = Path(api._kernel_path()).resolve()
previous = Path(__file__).resolve().parent / "previous" / "distributed.cpp"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
print("DEVICE2_SOURCES", current, sha(current), previous, sha(previous), flush=True)
hashes={'fixed': {'distributed.cpp': 'f3fec78dd6446ab779690df9131685c48c9fe769ac8e82aa3a879ce8cb6ee964', 'math.hpp': '556dde8993cf636786e646da8217954555286b3c81fc558967d3a247a9aca90d', 'shortlist.hpp': '8f2d3449653fdd31b7be72b560c62292b38d72e88a29264ac8b0d0e7ee5bb69f'}, 'current': {'distributed.cpp': '9ca52ebf4c58bf663b0eaa9969ccb47b3fa25aa6e2fc322174e4e93be5d2df2b', 'math.hpp': '4e3f24af4623c375ddcc98b023e2708bdebbd3f8c17760310156eea4bb8d3289', 'shortlist.hpp': '8f2d3449653fdd31b7be72b560c62292b38d72e88a29264ac8b0d0e7ee5bb69f'}}
for version,path in [("fixed", current),("current",previous)]:
    for name,expected in hashes[version].items():
        assert sha(path.parent/name)==expected,(version,name,expected)
from bounded import make_bounded, bounded_eligible

if "TT_SOURCE" in os.environ:
    sys.path.append(os.environ["TT_SOURCE"])


def bench(device, vocab, mode, version, ref):
    generator = torch.Generator().manual_seed(421)
    x = torch.randn((32, vocab), generator=generator).clamp_(-4, 4).bfloat16()
    ids = (torch.arange(32)[None, :] * (vocab // 32) + torch.arange(32)[:, None] * 137) % vocab
    x.scatter_(1, ids, (5 + torch.arange(32) * 0.0625).bfloat16().expand(32, -1))
    if device.get_num_devices()==4:
        x=torch.nn.functional.pad(x,(0,131072-vocab),value=-float("inf"))
    logits = put(device, x.view(1, 1, 32, -1), 3, True)
    greedy = (0, 1, 0, 0)
    k32 = (32, 1, 1, 0)
    k64 = (64, 0.95, 1, 0)
    tests = {
        "k32": [k32] * 32,
        "greedy": [greedy] * 32,
        "small_mixed": [greedy, (8, 0.9, 0.7, 0), k32, (1, 1, 1, 0)] * 8,
        "k64_p95": [k64] * 32,
        "k65": [(65, 1, 1, 0)] * 32,
        "wide_mixed": [greedy,k32,(65,1,1,0),(0,0.9,1,0)]*8,
        "mixed": [greedy] * 31 + [k64],
        "p90": [(0, 0.9, 1, 0)] * 32,
        "unfiltered": [(0, 1, 1, 0)] * 32,
        "min_p": [(0, 1, 1, 0.05)] * 32,
        "k32_repeat": [k32] * 32,
    }
    if mode == "bounded":
        run, update = make_bounded(device, logits, vocab, tests["k32"])
    else:
        api._kernel_path = lambda: str(previous if version=="current" else current)
        state = api.SamplingState(device,vocab_size=vocab,shard_width=int(logits.shape[-1]),short=mode=="short")
        output = put(device,torch.zeros((1,1,1,32),dtype=torch.int32))
        def update(rows):
            k,p,t,m=zip(*rows)
            state.update(top_k=k,top_p=p,temperature=t,min_p=m,seeds=list(range(421,453)),counters=list(range(32)),active=[True]*32)
        update(tests["k32"])
        def run():
            return api.sample_full_vocab(logits,state,output_tensor=output)
    print("DEVICE2_START",version,mode,flush=True)
    with capture(device, run) as (replay, out):
        for name, rows in tests.items():
            if mode == "bounded" and not bounded_eligible(rows):
                continue
            eligible=api.SamplingState.short_eligible(top_k=[v[0] for v in rows],temperature=[v[2] for v in rows])
            if mode != "bounded" and (mode=="short") != eligible:
                continue
            update(rows)
            samples = []
            for _ in range(8):
                replay()
                values = read(out)
                assert all(torch.equal(v, values[0]) for v in values), values
                sample = values[0].flatten()
                assert ((sample >= 0) & (sample < vocab)).all(), sample
                for r, (k, p, t, m) in enumerate(rows):
                    if k == 1 or t == 0:
                        assert sample[r] == ids[r, -1], (r, sample[r], ids[r, -1])
                    elif 1 < k <= 32:
                        assert sample[r] in ids[r, -k:], (r, sample[r], ids[r, -k:])
                samples.append(sample)
            distinct = len(torch.unique(torch.stack(samples), dim=0))
            assert distinct > 1 or name == "greedy", (name, distinct)
            if mode!="bounded":
                state.check_errors()
                series=torch.stack(samples)
                if version=="current":
                    ref[name]=series
                else:
                    assert torch.equal(ref[name],series), (name,ref[name],series)
                    print("DEVICE2_EXACT",name,series.numel(),flush=True)
            time_trace(device, replay, name, windows=9, repeats=40, version=version, vocab=vocab, mode=mode, distinct=distinct)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chips", type=int, default=2)
    parser.add_argument("--group", required=True, choices=["bounded","full"])
    args=parser.parse_args()
    with mesh(args.chips) as device:
        ref={}
        if args.group=="bounded":
            bench(device,128256,"bounded","stock",ref)
        else:
            for mode in ["short","general"]:
                for version in ["current","fixed"]:
                    bench(device,128256,mode,version,ref)
            assert len(ref)==11
