# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exact shared-weight comparison of homogeneous and grouped TT cache layouts."""

import logging
from contextlib import ExitStack
from types import SimpleNamespace

import torch

from ..serving.launch import CHECKPOINT
from ..tt.configuration import SMALL_L1, WORKER_L1
from ..tt.generator_vllm import VOCAB
from ..tt.generator_vllm import Inkling2ForCausalLM as Uniform
from ..tt.hybrid import Inkling2ForCausalLM as Hybrid
from .history import History
from .served import prompt

CONTEXT = 4096
USERS = 16
CHUNK = 1024


def equal(label, a, b):
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise FloatingPointError(label)
    torch.testing.assert_close(a, b, rtol=0, atol=0, msg=lambda error: f"{label} {error}")
    print(label, "exact", tuple(a.shape), flush=True)


def exercise(models):
    def prefill(user, ids, start, end):
        results = []
        for adapter, history in models:
            out = adapter.prefill_forward(
                tokens=ids[None, :end],
                start_pos=[start],
                prompt_lens=[end],
                kv_cache=adapter.cache,
                **history.inputs([start], [end], [user]),
            )
            results.append(out.clone())
        equal(f"user {user} prefill {start}..{end}", *results)
        return results[1]

    ids = torch.tensor(prompt(31, 3072), dtype=torch.int32)
    branch = ids.clone()
    branch[2048:] = torch.tensor(prompt(32, 1024), dtype=torch.int32)
    cuts = [0, 127, 128, 129, 1023, 1024, 1025, 2048]
    for start, end in zip(cuts, cuts[1:]):
        prefill(0, ids, start, end)
    for _, history in models:
        history.share(0, 1, 2048)
    resumed = prefill(1, branch, 2048, 2175)
    prefill(2, branch, 0, 1024)
    prefill(2, branch, 1024, 2048)
    cold = prefill(2, branch, 2048, 2175)
    equal("shared prefix versus independent cold prompt", resumed, cold)

    # An authoritative seed at 2175, page-only refresh at 2176, then a
    # resident step. No host-authoritative token or position after step 0.
    params = SimpleNamespace(temperature=[0.0], top_k=[1], top_p=[1.0], seed=[0])
    for step in range(3):
        results = []
        pos = 2175 + step
        for adapter, history in models:
            out = adapter.decode_forward(
                tokens=cold.argmax(-1).int() if step == 0 else None,
                start_pos=torch.tensor([pos]) if step == 0 else None,
                kv_cache=adapter.cache,
                enable_trace=True,
                sampling_params=params,
                reload_inputs=step == 0,
                reload_page_table=step == 1,
                reload_sampling_params=step == 0,
                reset_sampling_state=step == 0,
                **history.inputs([pos], [pos + 1], [1]),
            )
            results.append(out.clone())
        equal(f"resident feedback step {step}", *results)
    # Page 17 overwrites an expired page that used to belong to another
    # local group. Keep the branch's eight required local pages live.
    prefill(0, ids, 2048, 3072)
    positions = [3072, 2178, 2175] + [0] * (USERS - 3)
    for step, users in enumerate((list(range(USERS)), list(reversed(range(USERS))), [1])):
        starts = [-1 if step == 0 and i in (5, 8, 15) else positions[i] for i in users]
        ends = [pos + 1 for pos in starts]
        tokens = torch.tensor(prompt(33 + step, len(users)), dtype=torch.int32)[:, None]
        results = []
        for adapter, history in models:
            out = adapter.decode_forward(
                tokens=tokens,
                start_pos=torch.tensor(starts, dtype=torch.int32),
                kv_cache=adapter.cache,
                enable_trace=True,
                **history.inputs(starts, ends, users),
            )
            if out.shape != (len(users), 1, VOCAB):
                raise ValueError(out.shape)
            if out[torch.tensor(starts) < 0].count_nonzero():
                raise AssertionError("Inactive logits changed")
            results.append(out.clone())
        equal(f"host logits with moved rows {step}", *results)
        for i, pos in zip(users, starts):
            if pos >= 0:
                positions[i] = pos + 1


def run(mesh):
    from ..tt.generator import Generator

    with ExitStack() as cleanup:
        models = []
        for hybrid in (False, True):
            generator = Generator(
                mesh, CHECKPOINT, USERS, CONTEXT, **({"model": models[0][0].generator.model} if hybrid else {})
            )
            adapter = (Hybrid if hybrid else Uniform)(generator)
            cleanup.callback(adapter.release_persistent_capture)
            history = History(CONTEXT, CHUNK, USERS, hybrid=hybrid)
            history.allocate(adapter)
            models.append((adapter, history))
        # Keep all device allocations alive before either adapter captures.
        for adapter, _ in models:
            adapter.warmup_model_prefill(kv_cache=adapter.cache, can_sample_on_device=False, enable_trace=False)
        for trace in (False, True):
            for adapter, history in models:
                adapter.warmup_model_decode(
                    kv_cache=adapter.cache,
                    max_batch_size=USERS,
                    num_blocks=history.count,
                    can_sample_on_device=True,
                    enable_trace=trace,
                )
        exercise(models)


def main():
    import ttnn

    torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=SMALL_L1, worker_l1_size=WORKER_L1, trace_region_size=512 << 20
    )
    try:
        run(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
