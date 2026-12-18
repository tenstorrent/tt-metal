"""Final readout + norm + LM head as one program per chip.

o = RMSNorm_{norm.weight}(sum_s sigmoid(readout_s) X[s]) on the hub cores (a read-only hub), multicast to the
streamers, logits[:, chip's vocab slice] = o @ output.weight[slice]^T in fp32 accumulation, written by every streamer
straight into a DRAM-interleaved TILE tensor `logits` [32, V/TP] per chip (bf16 by default: the common sampler takes bf16 tile logits; fp32 accumulation, one rounding at the pack): user b on row b, rows
>= B unused. That tensor is the interface to the sampler (persistent; allocate once, before trace capture).
"""
from __future__ import annotations

import ttnn

from .hub import D, Hub, ResidualState
from .program import KERNEL_DIR, FusedProgram, Role, Variant, cb_addr, tile_bytes
from .streamer import Dest, Job, Streamers, dram_tiles_dest, noc_xy


def logits_tensor(mesh, vocab_per_chip, dtype=ttnn.bfloat16):
    import torch

    TP = int(mesh.shape[1])
    return ttnn.from_torch(torch.zeros(32, vocab_per_chip * TP), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1))


class LMHead:
    def __init__(self, mesh, state: ResidualState, weight_slices, *, gamma, readout_logits, placement, logits,
                 wdtype=ttnn.bfloat8_b, block_tiles=8, ring_blocks=36, max_inflight=2,
                 trace=False, head=None, parity=0, cache_name=None,
                 ring_tensor=None):
        """weight_slices: per chip, output.weight rows of its vocab slice [V/TP, D] (torch).
        head: None, or (prev_write_logits, prev_retention_logits, zcount_prev): write the last sublayer's update
        (z[1 - parity]) at the head, then the readout."""
        self.mesh = mesh
        self.state = state
        p = self.plan = state.plan
        R, RT = p.R, p.RT
        self.prog = prog = FusedProgram(mesh, "lm_head")
        cores = [c for _, c in placement]
        S = len(cores)
        allc = cores + list(p.cores)
        xs, ys = [c.x for c in allc], [c.y for c in allc]
        box = [ttnn.CoreCoord(x, y) for y in range(min(ys), max(ys) + 1) for x in range(min(xs), max(xs) + 1)]
        bx0, by0 = noc_xy(mesh, ttnn.CoreCoord(min(xs), min(ys)))
        bx1, by1 = noc_xy(mesh, ttnn.CoreCoord(max(xs), max(ys)))
        kt = D // 32
        Vc = weight_slices[0].shape[0]
        if (Vc // 32) % S:
            raise ValueError(f"{Vc // 32} vocab tiles do not split over {S} streamers")
        nt = Vc // 32 // S
        tb_act = tile_bytes(ttnn.bfloat16, R)
        act = prog.cb("act", box, ttnn.bfloat16, RT * kt, tile=(R, 32))
        s_act = prog.sem("act", box)
        out = prog.cb("out", cores, logits.dtype, 2 * RT * 2, tile=(R, 32))  # the logits tensor sets the dtype
        st = self.streamers = Streamers(prog, "lm", placement, rows=R, row_tiles=RT, block_tiles=block_tiles,
                                        ring_blocks=ring_blocks, max_inflight=max_inflight, wdtype=wdtype,
                                        ring_tensor=ring_tensor)
        ct = 2 if (nt % 2 == 0 and RT <= 2 and block_tiles % 2 == 0) else 1
        if head is None:
            hub = Hub(prog, state, gamma=gamma, read_logits=readout_logits, parity=parity, head_write=False,
                      tail_write=False)
            hub.zcount = [0] * p.H
        else:
            hub = Hub(prog, state, gamma=gamma, read_logits=readout_logits, write_logits=list(head[0]),
                      retention_logits=list(head[1]), parity=parity, head_write=True, tail_write=False)
            hub.zcount = list(head[2]) if head[2] is not None else [0] * p.H
        self.hub = hub

        def dests(chip, ci, core):
            return [dram_tiles_dest(logits, ci * nt, 0, nt, mesh)]

        st.add_job(Job("lm", list(weight_slices), act, s_act, 1, out, ct=ct, dests=dests))
        nbox = len(box)
        # relay: a free core of the box; the hub's slices land there, one multicast to the box
        used = {(c.x, c.y) for c in allc}
        relay = next(c for c in box if (c.x, c.y) not in used)
        s_relay = prog.sem("relay_act", [relay])
        wait1 = hub.act_via_relay(relay, lambda off: cb_addr(act, off), s_relay)
        act_dest = Dest(1, bx0, by0, bx1, by1, cb_addr(act), s_act, nbox, 1, 0, 0, 0)
        relay_args = [1] + wait1 + [cb_addr(act), 1, RT * kt * tb_act, 1] + act_dest.words()
        prog.add_role(Role("relay", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant([relay])],
                           per_core={"brisc": lambda chip, c: relay_args, "ncrisc": lambda chip, c: [0]}))
        from ..common import heartbeat

        with heartbeat("lm_head weights", every=20):
            st.build_weights(cache_name)
        st.role()
        hub.role()
        prog.io_tensors.append(logits)
        self.logits = logits
        if trace:
            prog.enable_trace()
        self.floor_bytes = st.weight_bytes_per_chip()

    def run(self):
        return self.prog.run()
