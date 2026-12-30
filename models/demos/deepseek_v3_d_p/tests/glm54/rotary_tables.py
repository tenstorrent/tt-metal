# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn


def check_rotations(rt, start: int, end: int, phases: torch.Tensor, chunk: int, sp: int) -> None:
    """The layer's rotary rows of the chunk [start, end), read in token order on each TP replica, hold ``phases``
    (reference/glm_5_4/mrope.py's frequencies). ``start`` is a multiple of ``chunk``."""
    local = chunk // sp
    for key, values in (("cos_matrix", phases.real), ("sin_matrix", phases.imag)):
        t = rt.model.indexed_rope[key]
        whole = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(t.device(), dim=0))
        chips = torch.chunk(whole, t.device().get_num_devices(), dim=0)
        rows = torch.stack([x.reshape(-1, 64)[start // sp : start // sp + local] for x in chips])
        rows = rows.view(sp, -1, local, 64).transpose(0, 1).flatten(1, 2)[:, : end - start]
        expected = values[start:end].repeat_interleave(2, dim=-1)
        torch.testing.assert_close(
            rows.float(), expected.expand_as(rows), atol=0.004, rtol=0, msg=f"{key} rows [{start}, {end})"
        )
