"""Embedding lookup into the residual streams: X[b, s, :] = tok_embeddings[tok[b]] for s = 0, 1, 2.

Runs on the hub cores (they hold X); one small role (kernels/embed_role.cpp) that can be its own program or a role
of the first sublayer program. Inputs:
  * table: DRAM interleaved ROW_MAJOR bf16 [V, 3072] (one page per row), replicated on every chip;
  * tok: DRAM interleaved ROW_MAJOR int32 [1, B] (one page), the persistent token tensor (inactive rows may hold
    anything; a negative id reads row 0).
"""
from __future__ import annotations

import ttnn

from .hub import D, ResidualState
from .program import KERNEL_DIR, FusedProgram, Role, Variant


def embedding_table(mesh, weight):
    """[V, D] torch -> the replicated DRAM table."""
    return ttnn.from_torch(weight.to(dtype=__import__("torch").bfloat16), dtype=ttnn.bfloat16,
                           layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


class Embed:
    def __init__(self, prog: FusedProgram, state: ResidualState, table, tok):
        self.prog = prog
        self.state = state
        p = self.plan = state.plan
        self.table, self.tok = table, tok
        prog.io_tensors += [table, tok, state.x]
        hc = p.cores
        self.cb_x = prog.cb("emb.x", hc, ttnn.float32, 3 * p.RT * p.F, tensor=state.x)
        self.cb_e = prog.cb("emb.e", hc, ttnn.bfloat16, p.RT * p.F)
        self.tok_bytes = max(32, p.B * 4)
        self.cb_tok = prog.cb("emb.tok", hc, ttnn.uint32, 1, page=self.tok_bytes)
        self.cb_row = prog.cb("emb.row", hc, ttnn.bfloat16, 1, page=D // p.H * 2)

    def role(self):
        p = self.plan
        nd = D // p.H
        cidx = {(c.x, c.y): i for i, c in enumerate(p.cores)}

        def ncrisc(chip, core):
            h = cidx[(core.x, core.y)]
            return [self.tok.buffer_address(), p.B * 4, self.table.buffer_address(), D * 2, p.B, h * nd, nd,
                    h * p.F * 1024]

        return self.prog.add_role(Role(
            name="embed",
            source=f"{KERNEL_DIR}/embed_role.cpp",
            named=dict(emb_cb_e=self.cb_e, emb_cb_x=self.cb_x, emb_cb_tok=self.cb_tok, emb_cb_row=self.cb_row, emb_R=p.R, emb_RT=p.RT,
                       emb_F=p.F),
            variants=[Variant(cores=p.cores)],
            fp32_dest=True,
            per_core={"ncrisc": ncrisc},
        ))


def embed_program(mesh, state, table, tok, trace=False):
    prog = FusedProgram(mesh, "embed")
    Embed(prog, state, table, tok).role()
    if trace:
        prog.enable_trace()
    return prog


class SlotTable:
    """Per-step GDP slot table on one core (kernels/slot_role.cpp): slot[b] = pos[b] < 0 ? dummy : b."""

    def __init__(self, prog: FusedProgram, core, pos, slot_tab, B, dummy, pos32=None, pt=None, pt16=None):
        """pos32: optional int32 [1, 32] tensor that receives pos padded with -1 (the MQA stage's pos input);
        pt / pt16: optional page table [B, W] and its zero-padded copy [B, W16] (W16 a multiple of 16), refreshed."""
        self.prog, self.core, self.pos, self.tab, self.B, self.dummy = prog, core, pos, slot_tab, B, dummy
        self.pos32 = pos32
        self.pt, self.pt16 = pt, pt16
        if pt is not None:
            prog.io_tensors += [pt, pt16]
        prog.io_tensors += [pos, slot_tab] + ([pos32] if pos32 is not None else [])
        self.cb = prog.cb("slot.scr", [core], ttnn.uint32, 1, page=512 + (pt16.shape[-1] * 4 if pt16 is not None else 0))

    def role(self):
        pos_bytes = max(32, (self.B * 4 + 31) // 32 * 32)
        args = [self.pos.buffer_address(), pos_bytes, self.tab.buffer_address(),
                self.B, self.dummy, self.pos32.buffer_address() if self.pos32 is not None else 0]
        if self.pt is not None:
            args += [self.pt.buffer_address(), self.pt.shape[-1], self.pt16.buffer_address(), self.pt16.shape[-1]]
        else:
            args += [0, 0, 0, 0]
        return self.prog.add_role(Role(
            name="slot", source=f"{KERNEL_DIR}/slot_role.cpp", named=dict(slot_cb_scr=self.cb),
            variants=[Variant(cores=[self.core])], per_core={"ncrisc": lambda chip, core: args}))
