#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Write a P100 soc descriptor for ttsim: the Blackhole one without DRAM channel 7.

A P100 is a Blackhole board with 7 of the 8 DRAM channels. Single-chip ttsim always
simulates all 8, so setup-ttsim installs this file as <sim>/soc_descriptor.yaml, which
tt-metal reads in place of its built-in descriptor, and tt-metal then sees 7 banks.

Usage: p100_soc_descriptor.py <blackhole_140_arch.yaml> <output.yaml>
"""

import sys

import yaml

src, dst = sys.argv[1:3]
with open(src) as f:
    desc = yaml.safe_load(f)

views = [v for v in desc["dram_views"] if v["channel"] != 7]
if len(views) != 7:
    sys.exit(f"{src}: expected dram_views for channels 0-7, found {len(desc['dram_views'])} entries")
desc["dram_views"] = views

with open(dst, "w") as f:
    yaml.safe_dump(desc, f, sort_keys=False)
