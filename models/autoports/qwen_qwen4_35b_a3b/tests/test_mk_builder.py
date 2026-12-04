# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""qmk builder features: CB aliasing (b.cb(..., alias=)); host-side checks + one device run."""

from __future__ import annotations

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_matvec import open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import Call, MkBuilder, Stage

CORE = (4, 1)


class AliasCheck(Stage):
    headers = ("stages/cb_alias_check.hpp",)

    def __init__(self, name="alias"):
        self.name = name

    def setup(self, b):
        b.role("alias", [CORE])
        self.a = b.cb("al_a", [CORE], "bf16", 3, alias="grp")  # 6 KB
        self.b = b.cb("al_b", [CORE], "fp32", 1, alias="grp")  # 4 KB
        self.c = b.cb("al_c", [CORE], "bf16", 2)  # not aliased
        self.out = b.l1_sharded([CORE], [1, 32], "u32")
        self.pad = b.l1_sharded([CORE], [1, 32], "u32")  # generic_op wants >= 2 io tensors

    def calls(self, b):
        addr = self.out.buffer_address()
        return [Call("alias", "nc", "cb_alias_check", dict(CB_A=self.a, CB_B=self.b, CB_C=self.c),
                     rt=lambda chip, core: [addr])]  # fmt: skip

    def tensors(self):
        return [self.out, self.pad]


def test_cb_alias():
    mesh = open_mesh()
    try:
        b = MkBuilder(mesh)
        st = b.add(AliasCheck())
        # host: one region for the group, rounded to a multiple of lcm(2048, 4096); C counted separately
        assert b._alias_size(b._alias_groups()["grp"]) == 8192
        assert b.cb_bytes(CORE) == 8192 + 4096
        prog = b.build()
        prog.run()
        ttnn.synchronize_device(mesh)
        for chip, t in enumerate(ttnn.get_device_tensors(st.out)):
            o = [int(v) & 0xFFFFFFFF for v in ttnn.to_torch(t).reshape(-1)[:8].to(torch.int64)]
            print(f"chip{chip}: A {o[0]:#x} B {o[1]:#x} val {o[2]:#x} sizes {o[3]} {o[4]} C {o[5]:#x} size {o[6]}")
            assert o[7] == 1
            assert o[0] == o[1], "aliased CBs must share the region"
            assert o[2] == 0xA11A0003, "data written through A must be visible through B"
            assert o[3] == o[4]
            assert o[5] >= o[0] + o[3] or o[5] + o[6] <= o[0], "the non-aliased CB must not overlap the region"
    finally:
        ttnn.close_mesh_device(mesh)


def test_cb_alias_mismatched_cores():
    class Bad(Stage):
        def setup(self, b):
            b.cb("x1", [(4, 1)], "bf16", 1, alias="g")
            b.cb("x2", [(4, 1), (4, 2)], "bf16", 1, alias="g")

    b = MkBuilder.__new__(MkBuilder)  # host-only: no device
    b.cb_reqs = {}
    Bad().setup(b)
    try:
        b._alias_groups()
    except ValueError:
        return
    raise AssertionError("members on different core sets must be rejected")
