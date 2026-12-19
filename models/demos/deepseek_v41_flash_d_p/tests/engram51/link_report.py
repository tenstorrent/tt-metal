# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Check the realized link bindings and summarize successful direct_fast routing probes."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .stall_report import MHZ, reduce_log
from .traffic import matrix, route


def traffic(cache: Path):
    # Demand is independent of the transport policy. Requests are indexed
    # [requester, owner], while the replies below use [owner, requester].
    demand = matrix(cache, "first")
    prefix = torch.zeros_like(demand)
    for li, (layer, rows) in enumerate(((1, 384006168), (14, 384016682))):
        ids = torch.load(cache / f"first{layer}.pt", weights_only=True, mmap=True)["indices"].reshape(32, 160, 24)
        owners = ids[:, :96] // ((rows + 31) // 32)
        group = 2 * li + torch.arange(24) % 2
        indices = (torch.arange(32)[:, None, None] * 32 + owners) * 4 + group
        prefix += torch.bincount(indices.flatten(), minlength=4096).reshape(32, 32, 4)
    packets = (((prefix + 12) // 13 + (demand - prefix + 12) // 13).sum(2)).T
    assert int(packets.sum() - packets.diag().sum()) == 21019
    return demand.sum(2).T.tolist(), packets.tolist()


def audit(chips, rows, packets, tie=False):
    assert sorted(chips) == list(range(32))
    loads, injection = Counter(), Counter()
    remote, count = 0, 0
    for q, item in chips.items():
        ch = divmod(q, 4)
        assert tuple(item["chip"]) == ch
        ports, groups = item["ports"], item["destinations"]
        assert sorted(map(len, groups)) == ([1, 1, 1, 1, 7, 7, 7, 7] if tie else [1, 1, 1, 1, 6, 6, 8, 8])
        assert sorted(d for ds in groups for d in ds) == list(range(32))
        assert len(ports) == len(set(map(tuple, ports))) == 8
        for port, ds in zip(ports, groups):
            if port == "local":
                assert ds == [q]
                continue
            direction, lane = port
            for d in ds:
                path = route(ch, divmod(d, 4), 8, 4, True, True, lane, tie)
                assert path[0][1] == direction
                volume = rows[q][d] * 320 + 128
                remote += rows[q][d] * 320
                count += packets[q][d]
                injection[q, direction, lane] += volume
                for pos, hop in path:
                    loads[pos, hop, lane] += volume
    assert (remote, count) == (76171840, 21019)
    peak = max(loads.values())
    return dict(
        remote_data_B=remote,
        data_packets=count,
        peak_link_B=peak,
        peak_sender_B=max(injection.values()),
        peak_link_floor_us=peak / 25000,
        byte_hops=sum(loads.values()),
        active_forwarding_indices=sorted({tuple(v) for c in chips.values() for v in c["links"].values()}),
    )


def counters(chips, pairs, rows, packets):
    # Remove initial request skew. Aggregate the two sets of eight-peer
    # northbound workers separately. Their reader and sender execute together.
    result = {}
    for r, s in pairs:
        q, worker = s[11], s[10]
        ds = chips[q]["destinations"][worker]
        assert r[6] == s[9] == ds[0] and sum(rows[q][d] for d in ds) == r[4] == s[6]
        port = chips[q]["ports"][worker]
        if port == "local":
            continue
        assert sum(packets[q][d] for d in ds) == s[7]
        if port[0] == "Y-":
            hops = tuple(sorted({(q // 4 - d // 4) % 8 for d in ds}))
            key = ",".join(map(str, hops))
            # wall excluding initial wait, queue starvation, credit, submit, flush, reader issue and barrier
            v = [s[0] - s[2], s[1] - s[2], s[3], s[4], s[5], r[2], r[3]]
            result.setdefault(key, []).append(v)
    assert sum(map(len, result.values())) == 64
    return {k: (np.mean(v, axis=0) / MHZ).round(3).tolist() for k, v in result.items()}


def summarize(path: Path, volumes):
    summary = reduce_log(path)
    runs = iter(summary["runs"])
    layouts = {}
    for line in path.read_text().splitlines():
        if 'ENGRAM51 {"kind":' not in line:
            continue
        e = json.JSONDecoder().raw_decode(line.split("ENGRAM51 ", 1)[1])[0]
        if e["kind"] == "mode":
            run = next(runs)
            assert run["mode"] == e["trial"] and run["rows_checked"]
            chips = {}
        if e["kind"] == "layout":
            q = 4 * e["chip"][0] + e["chip"][1]
            # Wait probes also query the plan to identify live records.
            assert chips.setdefault(q, e) == e
        if e["kind"] == "waits":
            run.setdefault("north_mean_us", []).append(counters(chips, e["metrics"], *volumes))
        if e["kind"] == "checked":
            run["traffic"] = audit(chips, *volumes, tie=run["mode"].startswith("tie"))
            key = run["mode"].removesuffix("+waits")
            assert layouts.setdefault(key, chips) == chips
            if key == "base":
                assert run["traffic"]["peak_link_B"] == 1574720
    for suffix in ("", ":flip"):
        if "stripe" + suffix in layouts and "hot" + suffix in layouts:
            for q in range(32):
                x, y = [layouts[k + suffix][q] for k in ("hot", "stripe")]
                assert x["destinations"] == y["destinations"] and x["links"] == y["links"]
                assert sum(a != b for a, b in zip(x["ports"], y["ports"])) == 2 * ((q // 4) % 2)
    for key, chips in layouts.items():
        name, _, change = key.partition(":")
        if change in ("mirror", "rotate") and name in layouts:
            for q, item in chips.items():

                def mapping(x):
                    return {tuple(port): ds for port, ds in zip(x["ports"], x["destinations"])}

                assert mapping(item) == mapping(layouts[name][q])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    volumes = traffic(Path(os.environ["C"]))
    print(json.dumps({p.stem: summarize(p, volumes) for p in args.logs}, indent=2))
