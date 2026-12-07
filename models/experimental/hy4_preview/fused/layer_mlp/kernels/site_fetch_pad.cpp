// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The riding site fetch on the cores that carry no other kernel of the program, with its pad (site_fetch.py
// append_riding, HY4_SITE_FETCH_PAD): the same text under a name of its own, so that whoever sizes a program's kernel
// groups by kernel name (fused/model tests/test_launch_ring.py) sees the padded group and the unpadded ones apart.

#include "site_fetch.cpp"
