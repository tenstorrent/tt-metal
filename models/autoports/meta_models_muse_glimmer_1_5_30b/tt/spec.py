# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Speculation on the device: the record a cycle leaves behind and the acceptance step (DESIGN.md, Speculative decoding).

RECORD, L1 of the sampler's hub core, uint32 [128], written by kernels/spec/accept.cpp after a verify and its draws:
  0-15   draws: the target's own token after every row
  16-31  tokens the group commits (1 + matching drafts), on its leader's row; 0 elsewhere
  32-47  positions of the next cycle's rows (-1: idle), also written to the verify's `state` and the sampler's `positions`
  48-63  tokens of the next cycle: the anchor on the leader's row; the mask token elsewhere until the drafter puts its drafts there
         ; and the whole row of 16 in the sampler's `tokens`, where the verify reads them (both written here first, then by the drafter)
  64-127 scratch
For 32 rows every field has 32 places, and the record 256 words.
"""

from __future__ import annotations

from pathlib import Path

import torch

import ttnn

from . import decode as D

KERNELS = Path(__file__).parent / "kernels/spec"
MASK_TOKEN = 201818


class Accept:
    def __init__(self, mesh, dec, sampler, hub):
        """dec: the grouped decode program; sampler: its sampler, whose `tokens` lie on `hub`"""
        self.mesh = mesh
        self.record = D.l1_sharded(mesh, [hub], torch.zeros(1, 1, 1, 8 * dec.places, dtype=torch.int32), ttnn.uint32)
        halves = getattr(sampler, "halves", [sampler])
        v = lambda c: mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))  # noqa: E731
        xy = lambda cs: [q for c in cs for q in (v(c).x, v(c).y)]  # noqa: E731
        rt = ttnn.RuntimeArgs()
        rt[hub[0]][hub[1]] = [dec.rows, dec.pos.buffer_address(), sampler.tokens.buffer_address(), self.record.buffer_address(), *xy([D.HUBS[1]]),
                              dec.state.buffer_address(), MASK_TOKEN, *(h.positions.buffer_address() for h in (halves * 2)[:2]), *xy([c for h in halves for c in h.owners])]  # fmt: skip
        k = ttnn.KernelDescriptor(kernel_source=str(KERNELS / "accept.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=D.crs([hub]), compile_time_args=[dec.rows], runtime_args=rt, config=ttnn.WriterConfigDescriptor())  # fmt: skip
        # rows as a compile-time argument: the kernel takes it from the runtime ones, but the program cache must tell the lanes apart
        self.program = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
        self.io = [sampler.tokens, self.record]

    def run(self):
        """queue the step (traceable) -> the record"""
        ttnn.generic_op(self.io, self.program)
        return self.record
