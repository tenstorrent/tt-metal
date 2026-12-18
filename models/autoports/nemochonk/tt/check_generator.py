# SPDX-License-Identifier: Apache-2.0
"""Device-queue check of trace and readback orchestration with endpoint kernels only."""

import argparse
from types import SimpleNamespace

import torch

import ttnn

from ..reference.fp32 import Checkpoint, snapshot_path
from ..serving.sampler.reference import VOCAB, pack, pick
from .dense import flat
from .generator import Generator
from .runtime import Runtime
from .terminal import Embedding, Head


class _Endpoints:
    """Test double. Real embedding and head with the transformer layers omitted."""

    def __init__(self, mesh, runtime, capacity):
        self.mesh = mesh
        self.runtime = runtime
        ckpt = Checkpoint(snapshot_path())
        self.embedding = Embedding(mesh, ckpt)
        self.head = Head(mesh, ckpt)
        self.ops = {}
        self.res = flat(mesh, 9 * capacity)
        self.scratch = flat(mesh, 3 * capacity)

    def bind_decode(self, cache, tokens, positions, page_table, state_ids, batch):
        res = self.res
        lookup = self.embedding.bind(tokens, res, batch)
        project, logits = self.head.bind(res, batch, scratch=self.scratch)

        def run():
            lookup()
            project()

        self.ops[batch] = tokens, run, logits
        return run, logits

    def allocate_kv_cache(self, pages, block_size):
        return object()

    def warmup_prefill(self, cache):
        pass

    def reset(self, cache):
        pass

    def prefill(self, cache, chunks, starts, page_table, slots, final):
        # With no attention or recurrence, the final token determines the logits.
        assert len(chunks) == 1
        tokens, run, logits = self.ops[1]
        data = torch.zeros(1, 32, dtype=torch.int32)
        data[0, : len(chunks)] = torch.stack([chunk[-1] for chunk in chunks])
        self.runtime.put(tokens, data)
        run()
        return logits


def check(gen, batch):
    print("checking endpoint-only generator B", batch, flush=True)
    policy = SimpleNamespace(
        seed=[2**61 + i for i in range(batch)],
        temperature=[1.0] * batch,
        top_p=[1.0] * batch,
        top_k=[VOCAB] * batch,
        min_p=[0.005] * batch,
    )
    packed = pack(policy)
    table = torch.zeros(batch, 2, dtype=torch.int32)
    table[:, 0] = torch.arange(1, batch + 1)
    inputs = torch.arange(1, batch * 31 + 1).reshape(batch, 31).int()
    pref = gen.prefill(list(inputs), [0] * batch, table, list(range(batch)), gen.cache, [True] * batch)
    assert pref.shape == (batch, 1, VOCAB)

    def launch(ids, pos, sampling, reload):
        output = gen.decode(
            ids,
            torch.full((batch,), pos),
            table,
            gen.cache,
            sampling,
            enable_trace=True,
            slot_remap=None,
            reload_inputs=reload,
            reload_page_table=not reload,
            reload_sampling_params=reload and sampling is not None,
            reset_sampling_state=reload and sampling is not None,
        )
        return gen.read_decode_output(output, async_read=True)

    def wait(result, tokens):
        handles, events = result
        assert events
        for event in events:
            ttnn.event_synchronize(event)
        return gen.process_decode_output_host(handles, is_tokens=tokens)

    one = launch(inputs[:, -1:], 31, policy, True)
    table[:, 1] = torch.arange(batch + 1, 2 * batch + 1)
    two = launch(inputs[:, -1:] * 0, -1, policy, False)
    first = wait(one, True)
    second = wait(two, True)
    for shard in ttnn.get_device_tensors(gen.positions):
        assert (ttnn.to_torch(shard).flatten()[:batch] == 33).all()
    # Reevaluate the input of step two for host logits, before testing the RNG draws.
    logits = wait(launch(first, 33, None, True), False)
    for ids, ref, position in ((first, pref, 31), (second, logits, 32)):
        expected = pick(ref[:, 0], packed, [position] * batch)[:batch]
        assert ids.shape == (batch, 1)
        torch.testing.assert_close(ids.flatten(), expected.long(), rtol=0, atol=0)
    print("async TT reads, page-only refresh, seeded feedback and host logits exact", batch, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    args = p.parse_args()
    capacity = max(args.batches)
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        runtime = Runtime(mesh)
        model = _Endpoints(mesh, runtime, capacity)
        gen = Generator(
            mesh_device=mesh,
            model_path=None,
            max_batch_size=capacity,
            max_seq_len=64,
            model=model,
            runtime=runtime,
        )
        try:
            cache = gen.allocate_kv_cache(2 * capacity + 1, 32)
            gen.warmup_prefill(cache)
            for capture in (False, True):
                print("warmup", args.batches, "capture", capture, flush=True)
                gen.warmup_decode(cache, [1, *args.batches], 2, capture)
            for batch in args.batches:
                check(gen, batch)
        finally:
            gen.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
