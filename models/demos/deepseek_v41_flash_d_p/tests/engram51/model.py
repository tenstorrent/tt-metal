# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Flash 1017 fixed-shape model. Bytes / (GB/s × 1000) yields microseconds."""
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).parent / "results"
Q = 160
N = Q * 32
ROWS = Q * 24 * 2
X = Q * 6144 * 17 / 16
W = 6144 * 25600 * 17 / 16
Y = Q * 25600 * 2
FLOP = 2 * Q * 6144 * 25600
DRAM = 512000
LINK = 25000
CLOCK = 1350
CORE = 2048 * CLOCK


def previous(distributed: bool) -> dict:
    # Reproduce v4 default parameters, including the checkpoint's 264-byte
    # rows and a 100-million/s materialized-hash rate.
    b = ROWS * 264
    plan = (ROWS if distributed else 4 * N) / 100
    requests = (16 * ROWS if distributed else Q * 4 * 31) / (4 * LINK)
    lookup = plan + requests + b / 128000 + 2 * b / (4 * LINK) + (2 * b + 2 * X) / DRAM
    projection = max(FLOP / (120 * CORE), (W + X + Y) / DRAM)
    return dict(lookup_us=lookup, combined_us=lookup + 2 * projection)


def model(raw: dict, cycles: list, traffic: dict, direct: bool) -> dict:
    # The average over the slowest local chip of each trial is a calibration
    # for this shape only. Stage times include waits and are not independent.
    c = np.array(cycles) / CLOCK
    critical = c[np.arange(len(c)), c.sum(axis=2).argmax(axis=1)]
    t = traffic["direct_return" if direct else "baseline_return"]
    req = traffic["direct_request"] if direct else None
    lookup = raw["lookup"]["median_us"]
    projection = np.mean([raw[k]["median_us"] for k in ("wkv1", "wkv14")])
    wire = traffic["ids"]["mean_hop_B_per_chip"] + t["mean_hop_B_per_chip"] + (req["mean_hop_B_per_chip"] if req else 0)
    # Minimum useful DRAM traffic only: 320 B read, 320 B staged write
    # and reread, packed output. Ignore map, request and metadata traffic.
    payload = ROWS * (3 * 320 + 272)
    edge = t["peak_directed_link_B"] / LINK
    return dict(
        old=previous(direct),
        worker_count=raw["lookup"]["active_workers"],
        measured_lookup_us=lookup,
        measured_projection_us=projection,
        critical_mean_us=critical.mean(0).round(3).tolist(),
        calibrated_lookup_us=critical.mean(0).sum(),
        calibration_error_pct=(critical.mean(0).sum() / lookup - 1) * 100,
        useful_lookup_dram_pct=100 * payload / (DRAM * lookup),
        return_link_floor_us=edge,
        modeled_busiest_return_link_pct=100 * edge / lookup,
        modeled_mean_directed_link_pct=100 * wire / (8 * LINK * lookup),
        mm_compute_floor_us=FLOP / (100 * CORE),
        mm_dram_floor_us=(W + X + Y) / DRAM,
        useful_mm_dram_pct=100 * (W + X + Y) / (DRAM * projection),
        useful_mm_fpu_pct=100 * FLOP / (100 * CORE * projection),
        useful_chip_fpu_pct=100 * FLOP / (120 * CORE * projection),
    )


def generate(raw_name: str, probe_name: str) -> dict:
    raw = json.loads((RESULTS / raw_name).read_text())
    assert raw["mhz"] == CLOCK
    probe = next(iter(json.loads((RESULTS / probe_name).read_text()).values()))["methods"]
    traffic = json.loads((RESULTS / "traffic.json").read_text())["first"]
    return {
        key: model(data, probe[key]["cycles_by_chip"], traffic, key.startswith("direct"))
        for key, data in raw["measurements"].items()
    }


if __name__ == "__main__":
    print(json.dumps(generate("raw1.json", "probe1.json") | generate("raw2.json", "probe2.json"), indent=2))
