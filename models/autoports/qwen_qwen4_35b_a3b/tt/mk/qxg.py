# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""qmk "qxg": E exact cross-chip exchanges of one row per producer core, riding the fabric all-reduce lanes as
integer all-reduces (far_stage dtype "i32"). Kernel helpers: kernels/stages/qxg.hpp (layout, encoding).

    xg = Xchg(b, "xg", cores, nt=72, e=5)     # adds E FabricAllReduceStage (i32) to b, in order
    consts = xg.consts(b)                     # X_* constants for qxg::put_row / qxg::get (+ CSEM)
    xg.targets(core)                          # the E cumulative result-semaphore targets of `core`
    xg.res                                    # the result landing (L1, every producer core), xg.res_addr()

Every producer core must take part in every exchange of every launch (the lanes wait for all of them).
"""

from __future__ import annotations

from .builder import Call, Stage
from .far_stage import ArOut, FabricAllReduceStage


class Xchg:
    def __init__(self, b, name: str, cores, *, nt: int, e: int, lanes=None, skippable: bool = False):
        self.name, self.cores, self.nt, self.e = name, [tuple(c) for c in cores], nt, e
        self.rows = b.batch if len(self.cores) == b.batch else len(self.cores)
        self.v = 128 * self.rows
        self.res = b.l1_sharded(self.cores, [1, nt * self.v // 4], "u32")
        self.sem_key = (name, "res")
        kw = {} if lanes is None else dict(lanes=lanes)
        self.ars = [
            b.add(FabricAllReduceStage(f"{name}{i}", ArOut(self.cores, self.res, sem_key=self.sem_key),
                                       producers=self.cores, dtype="i32", ntiles=nt, rows=self.rows,
                                       skippable=skippable, **kw))
            for i in range(e)
        ]  # fmt: skip
        self.csem = b.sem(self.sem_key, self.cores)

    def res_addr(self) -> int:
        return int(self.res.buffer_address())

    def consts(self, b, prefix: str = "X_") -> dict:
        pc = self.ars[0].producer_consts(b, prefix="")
        lx = self.ars[0].lane_xy(b) + [0, 0]
        c = dict(S=pc["S"], QT=pc["QT"], V=pc["V"], SEG=pc["SEG"], ADDR_SEM=pc["ADDR_SEM"], OWN_SEM=pc["OWN_SEM"],
                 LANES=pc["LANES"], LX0=lx[0], LY0=lx[1], LX1=lx[2], LY1=lx[3], CSEM=self.csem, NT=self.nt,
                 SKIP_SEM=self.ars[0].skip_sem)  # fmt: skip
        assert pc["V"] == self.v, (pc["V"], self.v)
        return {prefix + k: v for k, v in c.items()}

    def targets(self, core) -> list:
        return [a.out.targets[tuple(core)] for a in self.ars]

    def tensors(self) -> list:
        return [self.res]


class XchgProbe(Stage):
    """test stage (tests/test_qxg.py): every core puts its row, waits, checks every row of every exchange"""

    headers = ("stages/qxg.hpp",)

    def __init__(self, name, cores, *, nt: int, e: int):
        self.name, self.cores, self.nt, self.e = name, [tuple(c) for c in cores], nt, e

    def setup(self, b):
        b.role(self.name, self.cores)
        self.buf = b.l1_sharded(self.cores, [1, 32 * self.nt + 64 + 64], "u32")
        self.xg = Xchg(b, f"{self.name}_x", self.cores, nt=self.nt, e=self.e)

    def tensors(self):
        return [self.buf] + self.xg.tensors()

    def calls(self, b):
        c = self.xg.consts(b)
        c.update(NT=self.nt, E=self.e, ROWS=self.xg.rows, CSEM=self.xg.csem)
        idx = {core: i for i, core in enumerate(self.cores)}
        rt = (
            lambda chip, core: [idx[core], chip, int(self.buf.buffer_address()), self.xg.res_addr()]
            + self.xg.targets(core)
            + [int(self.xg.ars[0].sync.buffer_address())]
        )  # noqa: E731,E501
        return [Call(self.name, "br", "qxg_probe", c, rt=rt)]
