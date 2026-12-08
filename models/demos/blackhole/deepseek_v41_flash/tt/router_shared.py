# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Router and shared expert of a decode MoE layer as ONE program (DSV41_ROUTER_SHARED=1, call time; default off).

Both read the same h and nothing of each other, but as two programs they run back to back: the router (60 cores, 3.9 MB of gate weight,
about 35 % of the DRAM ceiling) and SkinnyShared (the 8 DRAM-bank cores, 4.7 MB). Merged, the router's cores and the bank cores stream at the
same time. Every kernel and its arithmetic are unchanged, only the router's cores move off the bank-core columns (x = 0, 6, 7 on both
harvesting classes of the galaxy), so the outputs are bit-identical to the two programs.
"""

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import bank_place as BP
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _hash

# router core (n, s) of the 12 x S grid: column COLS[n % 6], row 2 s + n // 6 (S <= 5 fits the 10 rows)
COLS = (1, 2, 3, 4, 5, 8)


def router_cores(S):
    return [ttnn.CoreCoord(COLS[n % 6], 2 * s + n // 6) for n in range(12) for s in range(S)]


def run(gate, sk, h, T):
    """-> (shared-expert partial [1,1,32,5120], (router weights, router ids)), or None when the gate's one-program router does not
    apply at T (the caller then runs the two ops)."""
    if not hasattr(gate, "fused2_program"):
        return None
    rc = router_cores(gate.fused2_s())
    got = gate.fused2_program(h, rc)
    if got is None:
        return None
    rprog, rio, routs = got
    taken = {(c.x, c.y) for c in rc}
    md = sk.md
    MT = 1 if T <= 8 else 2
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 5120]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
    )

    def build(cores):
        assert not taken & {(c.x, c.y) for c in cores}, "router cores overlap the bank cores"
        sprog = sk._program(cores, h, MT, out)
        prog = ttnn.merge_program_descriptors([rprog, sprog])
        prog.custom_program_hash = _hash(0x5BA, rprog.custom_program_hash, sprog.custom_program_hash)
        return prog

    BP.generic_op(md, rio + [sk.w01, sk.w2, out], build)
    return out, routs
