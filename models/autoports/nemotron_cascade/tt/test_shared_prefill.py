# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check exact cold and restored prefixes through the serving adapter."""

import argparse
import os
import time

import torch

from .generator import DeviceGenerator
from .generator_vllm import PromptCascadeForCausalLM
from .prefix import PromptCache


class Owner:
    """Weak-key request owner with vLLM's read-only slicing protocol."""

    def __init__(self, tokens):
        self.tokens = tokens.tolist()

    def __getitem__(self, key):
        return self.tokens[key]


def compare(adapter, data, *, page_tails=False, explore=False, isolated=False):
    g = adapter.generator
    prompt = g.model.prompt
    assert prompt.wide and prompt.wide.tail_min is not None
    ordinary = prompt.wide.tail_min
    assert g.batch_size >= 4 and g.model.prefix_slots >= 4
    # Page zero is vLLM's null block. Prefix, private tails and cold
    # controls have distinct backing pages even for identical histories.
    pages = torch.randperm(60, generator=torch.Generator().manual_seed(771)).reshape(6, 10).int() + 1
    failures = []

    def prefill(ids, start, slots, table, original=None):
        n = ids.shape[1]
        size = len(slots)
        logits = adapter.prefill_forward(
            ids,
            [start] * size,
            [n] * size,
            table,
            g.cache,
            empty_slots=slots,
            original_prompt_lens=[n if original is None else original] * size,
        )
        assert logits.shape == (size, 1, 131072)
        return logits

    def chain(ids, length, start, table, *, slots=(0, 1), original=None):
        before = time.perf_counter()
        logits = [prefill(ids[:, :length], start, slots, table, original)]
        ms = 1e3 * (time.perf_counter() - before)
        for pos in range(length, length + 2):
            logits.append(
                adapter.decode_forward(
                    ids[:, pos : pos + 1], torch.full((len(slots),), pos, dtype=torch.int32), table, g.cache
                )
            )
        for slot in slots:
            adapter.release_request(slot)
        result = torch.stack(logits)
        assert torch.isfinite(result).all()
        return result, ms

    def check(label, a, b):
        assert a.shape == b.shape
        counts = (a != b).reshape(a.shape[0], a.shape[1], -1).sum(-1).tolist()
        if not torch.equal(a, b):
            failures.append(label)
        print("Shared prompt", label, "diffs by step and user", counts, "max", (a - b).abs().max().item(), flush=True)

    def trial(source, end, *, tiny=False, duplicate=False):
        cache = g.prefix = PromptCache(g.batch_size, g.model.prefix_slots)
        hit = 128 * ((source - 1) // 128)
        assert 0 < hit < end and source <= end
        label = (source, end, hit, "page" if tiny else "normal", "older KV" if duplicate else "direct KV")
        prompt.wide.tail_min = 1 if tiny else ordinary
        # Row 0 reproduces the original prompt if source == end. Row 1
        # branches immediately at the last reusable boundary.
        ids = torch.stack((data[: end + 2], data[2048 : 2048 + end + 2]))
        ids[1, :hit] = ids[0, :hit]
        if ids[0, hit] == ids[1, hit]:
            ids[1, hit] = (ids[1, hit] - 999) % 30000 + 1000
        assert ids[0, hit] != ids[1, hit]
        if duplicate:
            # vLLM stores the first KV block by hash, even when the
            # prompt is exactly a page and publishes no Mamba snapshot.
            prefill(ids[:1, :128], 0, [3], pages[5:6])
            adapter.release_request(3)
            assert not cache.saved
        prefill(ids[:1, :source], 0, [3], pages[:1])
        adapter.release_request(3)
        owners = [Owner(row[:end]) for row in ids]
        assert [cache.claim(owner, hit) for owner in owners] == [hit, hit]
        assert len(cache.claims) == 2
        warm = pages[1:3].clone()
        warm[:, : hit // 128] = pages[0, : hit // 128]
        if duplicate:
            warm[:, 0] = pages[5, 0]
        restored, ms = chain(ids, end, hit, warm)
        assert cache.hits == 2 and cache.tokens == 2 * hit
        cold, cold_ms = chain(ids, end, 0, pages[3:5])
        assert not torch.equal(cold[1, 0], cold[1, 1])
        print("Two shared users, restored/cold ms", round(ms, 2), round(cold_ms, 2), flush=True)
        check(label, restored, cold)

    def isolated_duplicate():
        # The pinned scheduler's audit_isolated shows these exact origins.
        # First, no 128-token request can publish KV or recurrent state.
        cache = g.prefix = PromptCache(g.batch_size, g.model.prefix_slots)
        ids = torch.stack((data[:419], data[2048:2467]))
        ids[1, :384] = ids[0, :384]
        ids[1, 384] = (ids[0, 384] - 999) % 30000 + 1000
        prefill(ids[:1, :128], 0, [3], pages[5:6])
        adapter.release_request(3)
        assert not cache.saved
        # A 256-token request overwrites that first page. Its second KV
        # page is reusable but only the first recurrent page can be saved.
        prefill(ids[:1, :256], 0, [3], pages[5:6])
        adapter.release_request(3)
        owner = Owner(ids[0, :417])
        assert cache.claim(owner, 128) == 128
        middle = pages[:1].clone()
        middle[0, 0] = pages[5, 0]
        prefill(ids[:1, :417], 128, [3], middle)
        adapter.release_request(3)
        # First two KV pages from the 256-token prompt, third KV page
        # and 384-token recurrence from the 417-token prompt.
        owners = [Owner(row[:417]) for row in ids]
        assert [cache.claim(o, 384) for o in owners] == [384, 384]
        warm = pages[1:3].clone()
        warm[:, :2] = pages[5, :2]
        warm[:, 2] = middle[0, 2]
        restored, _ = chain(ids, 417, 384, warm)
        assert cache.hits == 3 and cache.tokens == 896
        cold, _ = chain(ids, 417, 0, pages[3:5])
        assert not torch.equal(cold[1, 0], cold[1, 1])
        check("older second KV page", restored, cold)
        # Split right after the first page, before a snapshot exists.
        # The adapter must use the full paired operands for this page
        # even when logit readout is requested.
        cache = g.prefix = PromptCache(g.batch_size, g.model.prefix_slots)
        adapter.prefill_forward(
            ids[:1, :128], [0], [128], pages[:1], g.cache, empty_slots=[0], original_prompt_lens=[417]
        )
        assert not cache.saved
        split, _ = chain(ids[:1], 417, 128, pages[:1], slots=(0,))
        assert cache.saves == 1 and cache.hits == 0
        check("initial chunk before any snapshot", split, cold[:, :1])

    def isolated_resume():
        # Force the same first output token, then preempt at position
        # 128. The pinned scheduler resumes via prefill in either case.
        # The two ways of rebuilding history must agree exactly.
        cache = g.prefix = PromptCache(g.batch_size, g.model.prefix_slots)
        ids = data[:256].reshape(1, -1)
        prefill(ids[:, :128], 0, [0], pages[:1])
        adapter.release_request(0)
        assert not cache.saved
        replay, _ = chain(ids, 129, 0, pages[1:2], slots=(0,), original=128)
        assert not cache.saved
        prefill(ids, 0, [0], pages[2:3])
        adapter.release_request(0)
        owner = Owner(ids[0, :129])
        assert cache.claim(owner, 128) == 128
        table = pages[3:4].clone()
        table[0, 0] = pages[2, 0]
        restored, _ = chain(ids, 129, 128, table, slots=(0,), original=128)
        assert cache.hits == cache.saves == 1 and cache.tokens == 128
        check("preempted 128 + one generated token", restored, replay)
        # A real uninterrupted continuation uses the decode kernels.
        # Quantify that separate arithmetic effect on the same IDs.
        active, _ = chain(ids, 128, 0, pages[4:5], slots=(0,))
        a = active[1:].double().log_softmax(-1)
        b = replay[:2].double().log_softmax(-1)
        print(
            "Uninterrupted vs resumed forced decode",
            "different logits",
            (active[1:] != replay[:2]).flatten(1).sum(1).tolist(),
            "same top1",
            (a.argmax(-1) == b.argmax(-1)).flatten().tolist(),
            "KL",
            (a.exp() * (a - b)).sum(-1).flatten().tolist(),
            flush=True,
        )

    # Packed eligibility is independent of the restored path above.
    if g.packed:
        pair = torch.stack((data[:130], data[2048:2178]))
        calls = g.packed[2].calls
        actual, _ = chain(pair, 128, 0, pages[1:3])
        assert g.packed[2].calls == calls + 1
        serial = []
        for row, table in zip(pair, pages[3:5], strict=True):
            outputs, _ = chain(row[None], 128, 0, table[None], slots=(0,))
            serial.append(outputs)
        check("packed B2 vs solo", actual, torch.cat(serial, 1))

    try:
        for source, end in ((129, 161), (129, 256), (129, 1024), (417, 417), (1024, 1024)):
            trial(source, end)
        if isolated:
            assert prompt.isolated and prompt.wide.isolated and not page_tails and not explore
            isolated_duplicate()
            isolated_resume()
        else:
            trial(417, 417, duplicate=True)
        for n in (385, 386, 415, 416, 641):
            trial(n, n, tiny=page_tails)
            if explore:
                trial(n, n, tiny=not page_tails)
    finally:
        prompt.wide.tail_min = ordinary
    if failures:
        raise AssertionError(f"Restored or packed logits differ from cold controls on {failures}")
    print("Shared prefill, isolated suffixes and two forced followups matched exactly")


def run(mesh, options):
    from .model import Model

    rows = torch.load("/tmp/cascade-reference/bench-context.pt", mmap=True, weights_only=True)
    data = (rows["tokens"] if isinstance(rows, dict) else rows).flatten()[:4096].int()
    m = Model(mesh, 16, 1048576, prefix_slots=4)
    g = DeviceGenerator(m, 16, 1048576)
    g.prefix = PromptCache(16, 4)
    adapter = PromptCascadeForCausalLM(g)
    try:
        adapter.allocate_kv_cache((64, 1, 128, 128), None, 6)
        g.prepare_traces((1, 2), False)
        m._trace(1, True)
        m._trace(2, True)
        print("Shared test page planes", m.page_planes, "relay", m.prompt.wide.full_relay, flush=True)
        compare(adapter, data, page_tails=options.page_tails, explore=options.explore, isolated=options.isolated)
    finally:
        adapter.release_persistent_capture()


if __name__ == "__main__":
    import ttnn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page-tails", action="store_true", help="Probe counted T128 even for 1..32 valid rows")
    parser.add_argument("--explore", action="store_true", help="Require exact logits on both small-tail paths")
    parser.add_argument("--isolated", action="store_true", help="Test the duplicate legal with CASCADE_ISOLATED_PAGE=1")
    args = parser.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=int(os.getenv("CASCADE_TRACE_REGION_SIZE", "256000000")),
    )
    try:
        run(device, args)
    finally:
        ttnn.close_mesh_device(device)
