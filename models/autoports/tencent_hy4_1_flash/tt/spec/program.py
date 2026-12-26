# SPDX-License-Identifier: Apache-2.0
"""The verify pass: consecutive positions of one user in one step, all rows in one slot (SPECULATIVE.md). The 16-row program (tt/decode16)
with kernels of its own where rows of a pass must see each other. It shares the one-user program's rings, pool, page tables, weights, the
host's engram loop and the feed numbers. Rows in use are 0 to n - 1, in ascending positions. Nothing has to be undone after a rejection:
all state is addressed by position, and the next pass writes the rejected positions again."""
import ttnn
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID
from models.autoports.tencent_hy4_1_flash.tt.decode16 import program as D
from models.autoports.tencent_hy4_1_flash.tt.decode16.program import U
from models.autoports.tencent_hy4_1_flash.tt.decode16.users import SixteenUsers

OWN = {"u_user_dm.cpp": "s_user_dm.cpp", "u_k_a.cpp": "s_k_a.cpp"}


class Program(D.Decode16):
    def program(self, chip, items):
        p = super().program(chip, items)
        for k in p.kernels:
            f = k.kernel_source.rsplit("/", 1)[-1]
            if f in OWN:
                k.kernel_source = D.KD + OWN[f]
            if f == "u_user_dm.cpp":
                for x, y in self.r.user:
                    k.runtime_args[x][y] = [self.r.user.index((x, y)), *(self.xy(c) for c in self.r.k)]
        return p


class Verify(SixteenUsers):
    program_class = Program

    def __init__(self, one, bail=0):
        self.one, self.m, self.trace = one, one.m, None
        body = [x for x in one.d.items if x[0] not in (D.START, D.HEAD)]
        items = [x for x in one.d.items if x[0] == D.START] + body + [x for x in one.d.items if x[0] == D.HEAD]
        self.d = self.program_class(one.m, one.d.w.ck, items, bail=bail, weights=one.d.w, arena=one.d.arena, share=one.d)
        if one.loop:
            self.d.host_page = one.loop.host_addr(0)
        self.d.upload()

    def block(self, tokens, pos, slot=0, sampling=GREEDY):
        """the next pass reads tokens[2:] at pos, pos + 1, ..; tokens[0:2] are the two before them. Row i's result is the token for pos + i + 1"""
        n = len(tokens) - 2
        assert 1 <= n <= U
        rest = U - n
        self.force([list(tokens[i : i + 3]) for i in range(n)] + [[PAD_ID] * 3] * rest, [pos + i for i in range(n)] + [-1] * rest, [slot] * U, [sampling] * U)
