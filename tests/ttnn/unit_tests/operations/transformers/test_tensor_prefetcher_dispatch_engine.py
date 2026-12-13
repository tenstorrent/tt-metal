# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The Tensor prefetcher on Quasar dispatch engines, serving MoE expert groups whose mask an op writes on device.

Fast dispatch runs the Tensor prefetcher on a dispatch engine. With a group selector it reads the expert mask
when it reaches the request, so a request queued ahead of the op that writes the mask must hold at an op-signal
wait until that op has run. These tests check that ordering from ttnn, as the MoE router uses it: an op writes the
mask, ``signal_tensor_prefetcher`` follows it, and ``queue_tensor_prefetcher_wait_for_signal`` is queued ahead of
the request that reads it. A long copy ahead of the write holds it back, so a prefetcher that ignored the wait
would read the previous mask.

With mode INDEX_LIST the selector is instead a list of expert ids, streamed in list order. ttnn.topk's indices for
one token are such a list as they are -- a [.., 1, k] TILE row whose first face row holds the ids -- and with
``prefetcher_signal_id`` topk raises the op signal itself once they land, so the MoE decode routing needs no
untilize, scatter or separate signaling op between the router and the prefetcher.

``ttnn.sparse_matmul`` over PrefetcherPipes is not brought up on Quasar, so the PrefetcherPipe validator consumes
the groups instead, in delivery order. It compares every delivered block against the weight in DRAM and hangs on a
mismatch, so a stale mask or list hangs the test rather than failing it; run with ``--timeout``.

Run on the Quasar ttsim with fast dispatch (the CQs move to DRAM on their own). ttsim needs the dispatch engines
in its SoC descriptor -- copy tt_metal/soc_descriptors/quasar_32_arch.yaml, not quasar_32_arch_ttsim.yaml, to
<sim>/soc_descriptor.yaml -- and it does not model the PLIC that FDS go signals need yet, so keep them on the NOC
(drop TT_METAL_DISABLE_FDS once ttsim supports FDS, which is expected soon):
  TT_METAL_SIMULATOR=<sim>/libttsim.so TT_METAL_SIMULATOR_HOME=<sim> TT_METAL_DISABLE_FDS=1 \
  pytest --timeout 600 tests/ttnn/unit_tests/operations/transformers/test_tensor_prefetcher_dispatch_engine.py
"""

import pytest
import torch
import ttnn

from tt_py_test_utils_common.utility_functions import is_quasar, skip_for_slow_dispatch

pytestmark = [
    pytest.mark.skipif(not is_quasar(), reason="The dispatch-engine Tensor prefetcher runs on Quasar"),
    skip_for_slow_dispatch("The dispatch-engine Tensor prefetcher runs with fast dispatch"),
]

_NUM_GROUPS = 8
_RECEIVERS_PER_BANK = 2
# One block per receiver: K_BLOCK_TILES of K by TILES_PER_RECEIVER of N, as the validator expects.
_K_BLOCK_TILES = 2
_TILES_PER_RECEIVER = 2
_RING_ENTRIES = 2
_SIGNAL_ID = 1
# The mask write is held back behind a copy of this many rows of 1024 bfloat16 values (2 KiB each) through DRAM.
# A prefetcher that passed its wait at once would read the mask while that copy runs, before the write.
# (ttnn.apply_device_delay is not brought up on Quasar.)
_DELAY_COPY_ROWS = 1024
# Each selection differs from the one before it but keeps the group count, so a request served with the previous
# mask delivers wrong blocks, which the validator catches.
_SELECTIONS = [(0, 1, 6), (2, 3, 4), (1, 5, 7), (0, 1, 6)]
# What the selector holds before the first write: none of the selections.
_INITIAL_SELECTION = (3, 5, 7)
# Top-3 expert lists in descending-score order: unsorted, and each differs from the one before it.
_TOPK_SELECTIONS = [(6, 0, 3), (2, 7, 1), (5, 4, 0), (6, 0, 3)]
_INDEX_LIST = ttnn.experimental.TensorPrefetcherSelectorMode.INDEX_LIST
# Every copy reads L1 and writes DRAM: ttnn.copy between tensors of one memory config takes a factory not brought
# up on Quasar.
_COPY_SOURCE_AND_TARGET = (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG)


@pytest.fixture(autouse=True)
def _require_dispatch_engine_prefetcher(device):
    if not ttnn.experimental.is_tensor_prefetcher_supported(device):
        pytest.skip("Needs fast dispatch on a Quasar dispatch engine serving one command queue")


class _GroupedWeightCase:
    """A grouped (1, G, K, N) bfloat16 weight -- an MoE expert stack -- in receiver-contiguous layout, one
    (G, K, N / receivers) slab per receiver round-robin over the DRAM banks, and the PrefetcherPipes that deliver
    it. A dispatch engine holds one sender endpoint per bank, so each bank's receivers share one pipe."""

    def __init__(self, device):
        self.device = device
        num_banks = device.dram_grid_size().x
        grid = device.compute_with_storage_grid_size()
        num_receivers = num_banks * _RECEIVERS_PER_BANK
        assert grid.x * grid.y >= num_receivers, f"needs {num_receivers} worker receivers"
        receivers = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(num_receivers)]
        # Slab s lives in bank s % num_banks, so bank b serves receivers b, b + num_banks, ...
        self.bank_to_receivers = [
            (
                bank,
                ttnn.CoreRangeSet({ttnn.CoreRange(r, r) for r in receivers[bank::num_banks]}),
            )
            for bank in range(num_banks)
        ]
        receiver_domain = ttnn.CoreRangeSet({ttnn.CoreRange(r, r) for r in receivers})

        self.block_count = num_receivers
        K = self.block_count * _K_BLOCK_TILES * ttnn.TILE_SIZE
        N = num_receivers * _TILES_PER_RECEIVER * ttnn.TILE_SIZE
        block_bytes = _K_BLOCK_TILES * _TILES_PER_RECEIVER * ttnn.TILE_SIZE * ttnn.TILE_SIZE * 2
        self._space = ttnn.experimental.create_prefetcher_pipe_space(
            device,
            sender_cores=ttnn.CoreRangeSet(set()),
            receiver_domain=receiver_domain,
            ring_size=_RING_ENTRIES * block_bytes,
            max_receivers_per_pipe=num_receivers,
            num_dram_senders=num_banks,
        )
        self.pipes = ttnn.experimental.create_prefetcher_pipes_for_tensor_prefetcher(
            self._space, self.bank_to_receivers
        )

        torch.manual_seed(0)
        memory_config = ttnn.MemoryConfig(
            ttnn.BufferType.DRAM,
            ttnn.NdShardSpec(
                ttnn.Shape([_NUM_GROUPS, K, N // num_receivers]),
                ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_banks - 1, 0))}),
                ttnn.ShardOrientation.ROW_MAJOR,
                ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
            ),
        )
        self.weight = ttnn.from_torch(
            torch.randn(1, _NUM_GROUPS, K, N),
            device=device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=memory_config,
        )
        delay = torch.zeros(1, 1, _DELAY_COPY_ROWS, 1024)
        self.delay_source, self.delay_target = (
            ttnn.from_torch(
                delay, device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=memory_config
            )
            for memory_config in _COPY_SOURCE_AND_TARGET
        )
        # The prefetcher does not follow the command queue on its own; finish the weight's write before any
        # request reads it.
        ttnn.synchronize_device(device)

    def queue_request(self, selector, mode=None, capture_into_trace=False):
        """Queue one request for the weight, selected by ``selector``: a mask, or with ``mode`` INDEX_LIST a list."""
        item = (self.weight, self.block_count, [], selector) + (() if mode is None else (mode,))
        ttnn.experimental.queue_tensor_prefetcher_request(
            self.device,
            [item],
            prefetcher_pipes=self.pipes,
            capture_into_trace=capture_into_trace,
        )

    def validate(self, groups):
        """Consume one request's delivery: ``groups``, in delivery order. Hangs on a wrong block."""
        ttnn.experimental.test_tensor_prefetcher_pipe_validator(
            self.device,
            self.weight,
            1,
            0,
            prefetcher_pipes=self.pipes,
            bank_to_receivers=self.bank_to_receivers,
            groups=list(groups),
        )


def _host_mask(active):
    """A [1, 1, 1, G] bfloat16 mask with ones at the ``active`` groups."""
    mask = torch.zeros(1, 1, 1, _NUM_GROUPS)
    mask[..., list(active)] = 1.0
    return ttnn.from_torch(mask, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)


def _device_mask(device, active, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.to_device(_host_mask(active), device, memory_config=memory_config)


def _route(case, mask_source, selector, capture_into_trace):
    """The MoE router's ordering: an op writes the selector -- held back by a long copy ahead of it -- and raises
    the op signal, and the wait queued ahead of the request holds the prefetcher until it does."""
    device = case.device
    ttnn.copy(case.delay_source, case.delay_target)
    ttnn.copy(mask_source, selector)
    ttnn.experimental.signal_tensor_prefetcher(device, _SIGNAL_ID)
    ttnn.experimental.queue_tensor_prefetcher_wait_for_signal(device, _SIGNAL_ID, capture_into_trace=capture_into_trace)
    case.queue_request(selector, capture_into_trace=capture_into_trace)


def test_tensor_prefetcher_dispatch_engine_reads_mask_after_op_signal(device):
    """Each request is sent to the prefetcher at once, while the op that writes its mask still waits behind the
    long copy; until then the selector holds the previous request's groups. Every request delivers the groups
    its own mask selects only if the prefetcher held at the wait."""
    case = _GroupedWeightCase(device)
    selector = _device_mask(device, _INITIAL_SELECTION)
    sources = [_device_mask(device, active, ttnn.L1_MEMORY_CONFIG) for active in _SELECTIONS]
    ttnn.synchronize_device(device)

    ttnn.experimental.start_tensor_prefetcher(device)
    try:
        for mask_source, active in zip(sources, _SELECTIONS):
            _route(case, mask_source, selector, capture_into_trace=False)
            case.validate(sorted(active))
    finally:
        ttnn.experimental.stop_tensor_prefetcher(device)
        ttnn.synchronize_device(device)


@pytest.mark.parametrize("device_params", [{"trace_region_size": 4 << 20}], indirect=True)
def test_tensor_prefetcher_dispatch_engine_reads_mask_written_in_trace(device):
    """The MoE router case in a trace: the delayed mask write, the signal, the wait and the request are all
    captured, and the host changes the mask's source between replays. Every replay waits for its own signal, so
    the prefetcher reads that replay's mask, never the previous one."""
    case = _GroupedWeightCase(device)
    mask_source = _device_mask(device, _SELECTIONS[0], ttnn.L1_MEMORY_CONFIG)
    selector = _device_mask(device, _INITIAL_SELECTION)
    ttnn.synchronize_device(device)

    ttnn.experimental.start_tensor_prefetcher(device)
    try:
        # Warmup compiles and caches the programs the trace captures.
        _route(case, mask_source, selector, capture_into_trace=True)
        case.validate(sorted(_SELECTIONS[0]))

        trace_id = ttnn.begin_trace_capture(device, cq_id=0)
        _route(case, mask_source, selector, capture_into_trace=True)
        ttnn.end_trace_capture(device, trace_id, cq_id=0)

        for active in _SELECTIONS[1:]:
            ttnn.copy_host_to_device_tensor(_host_mask(active), mask_source)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
            case.validate(sorted(active))

        ttnn.release_trace(device, trace_id)
    finally:
        ttnn.experimental.stop_tensor_prefetcher(device)
        ttnn.synchronize_device(device)


def _router_logits(ids):
    """[1, 1, 1, G] router logits whose top-k experts are `ids`, in that (descending score) order."""
    logits = torch.linspace(-4.0, -1.0, _NUM_GROUPS)
    for rank_in_topk, e in enumerate(ids):
        logits[e] = 4.0 - rank_in_topk
    return logits.reshape(1, 1, 1, _NUM_GROUPS)


def _host_logits(ids):
    return ttnn.from_torch(_router_logits(ids), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


@pytest.mark.parametrize(
    "layout, memory_config",
    [
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG),
        (ttnn.TILE_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    ],
    ids=["rm_dram", "tile_dram", "rm_l1", "tile_l1"],
)
def test_tensor_prefetcher_dispatch_engine_streams_index_list_in_order(device, layout, memory_config):
    """Host-written lists, unsorted and with a repeated id: each request delivers exactly the listed groups in list
    order, whether the list is ROW_MAJOR or TILE, in DRAM or L1 interleaved."""
    case = _GroupedWeightCase(device)
    lists = [(5, 0, 3), (2, 2), (7,)]
    tensors = [
        ttnn.from_torch(
            torch.tensor([[[list(ids)]]], dtype=torch.int32),
            device=device,
            dtype=ttnn.uint16,
            layout=layout,
            memory_config=memory_config,
        )
        for ids in lists
    ]
    ttnn.synchronize_device(device)

    ttnn.experimental.start_tensor_prefetcher(device)
    try:
        # The lists were written through the command queue, which the prefetcher does not follow on its own.
        ttnn.experimental.wait_for_cq_on_tensor_prefetcher(device)
        for tensor, ids in zip(tensors, lists):
            case.queue_request(tensor, mode=_INDEX_LIST)
            case.validate(ids)
    finally:
        ttnn.experimental.stop_tensor_prefetcher(device)
        ttnn.synchronize_device(device)


def _route_topk(case, logits, capture_into_trace):
    """MoE decode routing: topk -- held back by a long copy ahead of it -- writes the expert ids and raises the op
    signal itself, and the wait queued ahead of the request holds the prefetcher until it has."""
    device = case.device
    ttnn.copy(case.delay_source, case.delay_target)
    _values, ids = ttnn.topk(logits, k=3, dim=-1, prefetcher_signal_id=_SIGNAL_ID)
    ttnn.experimental.queue_tensor_prefetcher_wait_for_signal(device, _SIGNAL_ID, capture_into_trace=capture_into_trace)
    case.queue_request(ids, mode=_INDEX_LIST, capture_into_trace=capture_into_trace)
    return ids


def test_tensor_prefetcher_dispatch_engine_reads_topk_ids_after_topk_signal(device):
    """Each request is sent at once, while topk still waits behind the long copy; every request delivers its own
    topk's experts, in topk order, only if the prefetcher held at the wait until topk's own signal."""
    case = _GroupedWeightCase(device)
    logits = [
        ttnn.to_device(_host_logits(ids), device, memory_config=ttnn.DRAM_MEMORY_CONFIG) for ids in _TOPK_SELECTIONS
    ]
    ttnn.synchronize_device(device)

    ttnn.experimental.start_tensor_prefetcher(device)
    try:
        for tt_logits, ids in zip(logits, _TOPK_SELECTIONS):
            tt_ids = _route_topk(case, tt_logits, capture_into_trace=False)
            case.validate(ids)
            assert ttnn.to_torch(tt_ids).flatten().tolist() == list(ids)
    finally:
        ttnn.experimental.stop_tensor_prefetcher(device)
        ttnn.synchronize_device(device)


@pytest.mark.parametrize("device_params", [{"trace_region_size": 4 << 20}], indirect=True)
def test_tensor_prefetcher_dispatch_engine_reads_topk_ids_in_trace(device):
    """The same routing captured into a trace, with new logits between replays: every replay's topk signals once
    its ids land, so the prefetcher streams that replay's experts, never the previous replay's."""
    case = _GroupedWeightCase(device)
    logits = ttnn.to_device(_host_logits(_TOPK_SELECTIONS[0]), device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.synchronize_device(device)

    ttnn.experimental.start_tensor_prefetcher(device)
    try:
        _route_topk(case, logits, capture_into_trace=True)
        case.validate(_TOPK_SELECTIONS[0])

        trace_id = ttnn.begin_trace_capture(device, cq_id=0)
        _route_topk(case, logits, capture_into_trace=True)
        ttnn.end_trace_capture(device, trace_id, cq_id=0)

        for ids in _TOPK_SELECTIONS[1:]:
            ttnn.copy_host_to_device_tensor(_host_logits(ids), logits)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
            case.validate(ids)

        ttnn.release_trace(device, trace_id)
    finally:
        ttnn.experimental.stop_tensor_prefetcher(device)
        ttnn.synchronize_device(device)
