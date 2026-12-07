# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The fabric's SECOND link between neighbours (routing plane 1) under the collective's sender.

One routing-plane connection manager holds one connection a direction (tt_metal/fabric/fabric.cpp refuses two:
"Multiple ethernet cores in the same direction are not currently supported"; routing_plane_connection_manager.hpp:
"Parallel lanes to one neighbor are routing-plane realizations, not additional logical connections"), so two links
to one neighbour are TWO senders, each the collective's kernel on a core of its own, one a plane.

    test_two_planes[pair_row | pair_col]   a chip pair, every chip sends to the other (mode "land": the transport
        alone); forms: one sender with the whole payload on link 0 / on link 1, with half of it on link 0; two
        senders with half the payload each on links 0 and 1. Every landing against the host reference, bit for bit, then the
        traced time of each form (1 and 8 calls a trace). HY4_LINK_BYTES: the whole payload (default 139,264 B: X4's
        row stage's two payloads; a multiple of 8,192). HY4_LINK_FORMS: a subset, e.g. "one0,one1".
Lines start with HY4_LINK. The first board run of link 1 is the collective's own pair test with
HY4_COLLECTIVE_LINK=1 (tests/test_collective.py -k "test_collective and pair and not galaxy").
"""

import os

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.collective import collective as cl
from models.experimental.hy4_preview.fused.collective.tests import test_collective as TC
from models.experimental.hy4_preview.fused.common import tracing

BYTES = int(os.environ.get("HY4_LINK_BYTES", "139264"))
FORMS = {
    "one0": [(0, 1.0)],  # (link, share of the payload) per sender
    "one1": [(1, 1.0)],
    "half0": [(0, 0.5)],  # (what one link takes for half the payload: what two planes would give at best)
    "two01": [(0, 0.5), (1, 0.5)],
}
# (NOT a form: two senders on the SAME link. A router channel of a direction serves one worker connection a program:
# collective.py Fragment "no other kernel of the program may connect to those routers".)
WANTED = [f for f in os.environ.get("HY4_LINK_FORMS", ",".join(FORMS)).split(",") if f]
PAIRS = {"pair_row": [[(0, 0), (0, 1)]], "pair_col": [[(0, 0), (1, 0)]]}
SENDERS = [((4, 0), (5, 0)), ((4, 2), (5, 2))]  # (sender core, landing core) of the first and the second sender


@TC.galaxy
@pytest.mark.parametrize("pair", list(PAIRS))
def test_two_planes(mesh_device, pair):
    chips = mesh_device.get_num_devices()
    out = {}
    for form in WANTED:
        made = []
        for k, (link, share) in enumerate(FORMS[form]):
            payload = int(BYTES * share)
            sender, landing = SENDERS[k]
            site = cl.Site(
                mesh_device, PAIRS[pair], payload, ttnn.float32, landing, sender_core=sender, name=f"{form}{k}"
            )
            collective = cl.Collective(mesh_device, site, "land", link=link)
            data = TC.random_data(chips, site.tiles, ttnn.float32, seed=17 + k)
            made.append((site, collective, data, collective.new_input(data), payload))
        desc, io = cl.joint_descriptor([(c, x) for _, c, _, x, _ in made])
        if cl.is_mock():
            ttnn.experimental.prepare_generic_op(io, desc)
            logger.info(f"HY4_LINK {pair} {form}: built on the mock")
        else:
            run = lambda: ttnn.generic_op(io, desc)
            run()
            ttnn.synchronize_device(mesh_device)
            worst = [
                TC.compare(f"{pair} {form} sender {k}", c, [s], d, p, ttnn.float32, "land")
                for k, (s, c, d, _, p) in enumerate(made)
            ]
            times = {
                calls: 1e3 * tracing.traced_ms(mesh_device, run, TC.REPEATS, calls=calls)["replay_ms"]
                for calls in (1, 8)
            }
            again = [
                TC.compare(f"{pair} {form} sender {k} after the traces", c, [s], d, p, ttnn.float32, "land")
                for k, (s, c, d, _, p) in enumerate(made)
            ]
            idle = all(TC.is_idle(s) for s, *_ in made)
            out[form] = times
            logger.info(
                f"HY4_LINK {pair} {form} (links {[l for l, _ in FORMS[form]]}, {BYTES} B each way): "
                f"{times[1]:.1f} us a call with 1 a trace, {times[8]:.1f} with 8; exact "
                f"{all(w['exact'] for w in worst + again)}, idle {idle}"
            )
            assert idle, f"{pair} {form}: a site is not idle"
        for site, collective, _, x, _ in made:
            ttnn.deallocate(x)
            ttnn.deallocate(collective.output)
            site.release()
    if out:
        logger.info(
            f"HY4_LINK {pair} SUMMARY, us a call (8 a trace): " + "; ".join(f"{k} {v[8]:.1f}" for k, v in out.items())
        )
