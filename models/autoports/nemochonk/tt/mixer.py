# SPDX-License-Identifier: Apache-2.0
"""A flat residual, two bank-local projections and a head-local mixer in one program."""

import copy
import math

import torch

import ttnn

from ..reference.value_columns import VALUE_SLOTS
from .attention import Attention
from .dense import BF16, Wide, coords, ring, stream
from .gdp import history as history_format
from .gdp import op as gdp
from .gdp.cases import parameters, state_tiles
from .next_input import SPARE_COLUMNS
from .probe import KERNELS


def packed_layouts(up, down, readers):
    """Stack both projections per reader, input dimension contiguous within each column."""

    def pack(w):
        return w.reshape(8, readers, -1, 32, w.shape[-1]).transpose(-1, -2).flatten(2, 3)

    for parts in zip(*(t for t in (up, down) if t is not None)):
        wt = torch.cat([pack(w) for w in parts], dim=2)
        yield wt.reshape(8, -1, 32).transpose(0, 1).reshape(-1, 256)


def input_columns(bank, slot, split, rebalance):
    if split and slot == 4:
        return 2
    if split and slot == VALUE_SLOTS[bank]:
        return 3
    return 4 if rebalance and 5 * (4 * bank + slot) + 4 in SPARE_COLUMNS else 5


def mixed_ring(workers):
    # Each worker reads W1 in exactly one format. The shared
    # allocation gives 32 low or 17 high slots. W2 can arrive
    # before all W1 inputs have been consumed, so keep it separate.
    return [
        ttnn.CBDescriptor(
            total_size=384 * 1088,
            core_ranges=workers.cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat8_b, page_size=1088),
                ttnn.CBFormatDescriptor(buffer_index=19, data_format=BF16, page_size=2048),
            ],
        ),
        workers._cb(3, BF16, 2048, 36),
    ]


class GDP:
    round_compact = False
    short_compact = False
    head_waves = False
    rebalance = False
    single_depth = 12
    direct_release = 0
    single_state_vc = -1  # Inherit the channel on each of the six recurrent readers.
    single_w1_vc = 0  # Keep the placement's channels on the projection readers.
    single_row = False
    single_notify = 0
    early_qk = 0
    parallel_gains = 0
    single_release = 0
    defer_w2 = True
    readout_mode = 0
    batch_rebalance = True
    batch_schedule = None  # defer state on the tiled B16 layout, see batch/mixer.py
    batch_gather = None
    tiled_readout = True
    bfp8_from = None
    retain = frozenset()

    @classmethod
    def uses_bfp8(cls, index):
        return cls.bfp8_from is not None and index >= cls.bfp8_from and index not in cls.retain

    protect_v = False
    shadow_v = False
    early_gate = False
    pipelined = False
    inflight = 2
    pace_output = False
    value_depth = 4
    split_values = False
    near_values = False
    pair_decode = False
    bank_profile = False
    excluded = gdp.WORKERS
    out_k = 12
    in_width = 6 * 784
    done = 6

    def __init__(self, mesh, w):
        self.mesh = mesh
        self.packed = gdp.dram(mesh, history_format.tap_parameters(parameters(w)).chunk(4), BF16)
        self.routing = ()
        self.compact = False
        self.depth = 4
        self.striped = True
        self.ready = coords(mesh, [ttnn.CoreCoord(*xy) for xy in gdp.WORKERS])
        self.reset()

    def reset(self, history=None, state=None):
        if history is None:
            history = torch.zeros(24, 3, 704)
            state = torch.zeros(24, 128, 64)
        if history_format.enabled():
            history = history_format.encode(history)
        self.history = gdp.dram(self.mesh, [a.reshape(-1, 2112) for a in history.chunk(4, dim=-3)], BF16)
        self.state = gdp.dram(self.mesh, [state_tiles(a) for a in state.chunk(4, dim=-3)], ttnn.float32)

    def weights(self, w):
        names = ("wq", "wk", "wv", "w_beta", "w_decay", "wo_gate")
        mat = torch.cat([w(k + ".weight").reshape(24, -1, 3072) for k in names], dim=1)
        if history_format.enabled():
            mat.mul_(1 << history_format.INPUT_SHIFT)
        return torch.nn.functional.pad(mat, (0, 0, 0, 12)).reshape(4, self.in_width, 3072), w("wo.weight").chunk(
            4, dim=1
        )

    def fragment(self, excluded, projected, mixed, wide=False):
        tensors = [self.packed, self.history, self.state]
        return (
            *gdp.stage(
                self.mesh,
                *tensors,
                projected,
                mixed,
                compact=self.compact,
                round_sources=self.round_compact,
                short_rows=self.short_compact and self.early_gate,
                routing=self.routing,
                early_qk=self.early_qk,
                wide=wide,
            ),
            [*tensors, *self.routing],
        )


class Mixer(stream._BankStreamOp):
    def __init__(self, mesh, ckpt, index, stage=GDP, readers=4, *, rebalance=False, stage_spares=False):
        super().__init__(mesh, readers, exclude=(ring.BOUNDARY_CORE, *stage.excluded))
        prefix = f"layers.{index}."
        self.wide = Wide(mesh, lambda k: ckpt(prefix + k), "attention")
        self.stage = stage(mesh, lambda k: ckpt(prefix + "attention." + k))
        up, down = self.stage.weights(lambda k: ckpt.raw(prefix + "attention." + k))
        workers = 8 * readers
        self.cols = math.ceil(self.stage.in_width / (32 * workers))
        self.padded = 32 * workers * self.cols
        assert 96 % workers == 0
        up = torch.nn.functional.pad(up, (0, 0, 0, self.padded - self.stage.in_width))

        self.rebalance = stage is GDP and (GDP.rebalance or rebalance)
        self.staged_chunks = None
        if stage_spares:
            # Only B1 staggered or spare-column schedules need these slots. The control
            # consumes the original columns, ignoring everything past 146.
            assert stage is GDP and stage.uses_bfp8(index) and stage.protect_v and stage.shadow_v
            assert not (self.rebalance or stage.head_waves or stage.split_values)
            self.staged_chunks = tuple(8 * input_columns(*divmod(i, 4), False, True) for i in range(32))
        if self.rebalance or stage_spares:
            assert readers == 4 and self.cols == 5
            blocks = up.view(4, 160, 32, 3072)
            blocks[:, 147:] = blocks[:, list(SPARE_COLUMNS)]

        def upload(a, b, dtype, slots=readers):
            weights = list(packed_layouts(a, b, slots))
            return stream.as_stream_tensor(mesh, weights, len(weights[0]), dtype, None)

        self.bfp8 = stage is GDP and GDP.uses_bfp8(index)
        self.head_waves = stage is GDP and GDP.head_waves and not self.bfp8
        if self.head_waves:
            assert not self.rebalance and readers == 4 and self.cols == 5
            # Pair stripes from opposite halves on the same DRAM bank.
            # Preserve the contents and order within each five-column stripe.
            order = [self.logical_stripe(j) for j in range(32)]
            up = up.view(4, 32, 160, 3072)[:, order].reshape_as(up)
            down = [w.reshape(32, 96, 384)[order].reshape_as(w) for w in down]
        self.protect_v = self.bfp8 and GDP.protect_v
        self.shadow_v = self.protect_v and GDP.shadow_v
        if self.protect_v:
            assert readers == 4 and self.cols == 5
            workers = up.reshape(4, 8, 4, 160, 3072)
            keep = torch.nn.functional.one_hot(torch.tensor(VALUE_SLOTS), num_classes=4).bool()
            low = workers[:, ~keep].reshape(4, 8 * 3 * 160, 3072)
            high = workers[:, keep].reshape(4, 8 * 160, 3072)
            if self.shadow_v:
                from ..reference.value_columns import append_shadows

                high = append_shadows(low, high)
            self.weights = upload(low, None, ttnn.bfloat8_b, 3)
            self.projection_weights = [self.weights, upload(None, down, BF16), upload(high, None, BF16, 1)]
        elif self.bfp8:
            self.weights = upload(up, None, ttnn.bfloat8_b)
            self.projection_weights = [self.weights, upload(None, down, BF16)]
        else:
            self.weights = upload(up, down, BF16)
            self.projection_weights = [self.weights]
        self.peers = coords(mesh, [a[0] for a in self.assignments])

    def logical_stripe(self, physical):
        return physical // 2 + 16 * (physical % 2) if self.head_waves else physical

    def up_weight(self, bank, slot):
        """Physical buffer, local slot and use of the dedicated BF16 input stream."""
        if self.protect_v:
            selected = VALUE_SLOTS[bank]
            if selected == slot:
                return self.projection_weights[2].buffer_address(), 0, 1
            slot -= int(slot > selected)
        return self.weights.buffer_address(), slot, 0

    @property
    def projection_defines(self):
        return ([("NEMO_BFP_UP", "1")] if self.bfp8 else []) + ([("NEMO_PROTECT_V", "1")] if self.protect_v else [])

    def projection_args(self, workers, split=False, rebalance=False):
        if not (self.protect_v or rebalance):
            return []
        args = ttnn.RuntimeArgs()
        for c, bank, slot, _ in workers.assignments:
            aux = slot == self.readers
            high = slot == VALUE_SLOTS[bank] or aux
            extra = [input_columns(bank, slot, split, rebalance), int(not aux)] if split or rebalance else []
            args[c.x][c.y] = [int(high), *extra]
        return args

    def weight_reader(
        self,
        workers,
        depth,
        panels=1,
        early=None,
        split=False,
        pace=False,
        rebalance=False,
        waves=False,
        defer=False,
        staged=None,
    ):
        """Share decode weights and bank-local reads across both decode and prefill."""
        up_tiles = 96 * self.cols
        down_tiles = self.stage.out_k * (12 // self.readers)
        chunk = math.gcd(96, self.stage.out_k)
        rt = ttnn.RuntimeArgs()
        value_depth = self.stage.value_depth if self.protect_v and early is not None and not split else 4
        assert value_depth in (4, 5, 8, 10)
        if self.bfp8:
            source = gdp.HERE / "projection" / "mixed_read.cpp"
            args = [up_tiles, down_tiles, chunk, depth, panels]
            cbs = [
                workers._cb(1, ttnn.bfloat8_b, 1088, chunk * depth),
                workers._cb(19, BF16, 2048, 96 if split else 12 * value_depth if self.protect_v else down_tiles),
            ]
        else:
            source = stream.KERNEL_DIR / "stream_linear_reader.cpp"
            args = [1, chunk, (up_tiles + down_tiles) // chunk, 2048, stream._page_bytes(chunk, 2048), depth]
            cbs = [workers._cb(1, BF16, 2048, chunk * depth)]
        if early is not None or waves:
            assert panels == 1
            source = gdp.HERE / "projection" / "mixed_read.cpp"
            args = [up_tiles, down_tiles, chunk, depth, panels]
        if defer:
            assert rebalance and early is not None and not self.bfp8 and self.readers == 4
        if pace:
            low_cores = [
                coords(
                    self.mesh_device,
                    [c for c, b, r, _ in workers.assignments if b == bank and r < self.readers and r != VALUE_SLOTS[b]],
                )
                for bank in range(8)
            ]
        for c, bank, r, vc in workers.assignments:
            aux = split and r == self.readers
            slot = VALUE_SLOTS[bank] if aux else r
            base, index, high = self.up_weight(bank, slot)
            if self.bfp8:
                tail = [index, self.projection_weights[1].buffer_address(), r, high]
            else:
                tail = [r * (up_tiles + down_tiles) * 2048]
            if waves:
                assert self.head_waves and early is None
                tail = [r]
            if early is not None:
                if not self.bfp8:
                    tail = [r, base, r, 0]
                column = early.get(self.logical_stripe(bank * self.readers + slot), (0, 0))[0]
                tail.append(96 * ((column + 3) % self.cols if aux else column))
                if rebalance:
                    tail.append(96 * input_columns(bank, r, split, rebalance))
                if defer:
                    others = [peer for peer, b, s, _ in workers.assignments if b == bank and s != r]
                    assert len(others) == 3
                    tail.extend(coords(self.mesh_device, others))
                if pace and high:
                    tail.extend(low_cores[bank])
            if staged is not None:
                assert self.shadow_v and not (split or waves or defer)
                assert pace and early is not None and panels == 1 and chunk == 12
                if rebalance:
                    assert staged.rebalance and staged.chunks is self.staged_chunks
                    assert tail[5] == staged.chunks[bank * 4 + slot] * chunk
                assert len(tail) == (8 if high else 5) + int(rebalance)
                tail.extend(staged.read(bank * 4 + slot, (base, index, high), tail[4]))
            rt[c.x][c.y] = [base, bank, vc, *tail]
        return (
            ttnn.KernelDescriptor(
                kernel_source=str(source),
                core_ranges=workers.cores,
                compile_time_args=args,
                runtime_args=rt,
                defines=([("NEMO_PROTECT_V", "1")] if self.protect_v else [])
                + ([("NEMO_EARLY_GATE", "1")] if early is not None else [])
                + ([("NEMO_DEFER_W2", "1")] if defer else [])
                + ([("NEMO_REBALANCE", "1")] if rebalance else [])
                + ([("NEMO_SPLIT_VALUE", "1")] if split else [])
                + ([("NEMO_PACE_OUTPUT", "2" if split else "1")] if pace else [])
                + ([("NEMO_VALUE_DEPTH", str(value_depth))] if value_depth != 4 else [])
                + ([("NEMO_STAGED", str(staged.depth))] if staged is not None else [])
                + (
                    [("NEMO_GDP_INFLIGHT", str(self.stage.inflight))]
                    if early is not None and self.stage.inflight > 2
                    else []
                )
                + ([("NEMO_HEAD_WAVES", "1")] if waves else [])
                + ([("NEMO_SHARED_WEIGHT_CB", "1")] if (early is not None or waves) and not self.bfp8 else []),
                config=ttnn.ReaderConfigDescriptor(),
            ),
            cbs,
        )

    def bind(self, b, site, res, out, *, ahead=None, staged=None, projection=None):
        x, update, partial, projected, mixed = b.scratch(
            3, 3, 3, math.ceil(self.padded / 1024), math.ceil(self.stage.out_k / 32)
        )
        down_cols = 12 // self.readers
        down_k = self.stage.out_k
        chunk = math.gcd(96, down_k)
        wt = ttnn.RuntimeArgs()
        indexer = isinstance(self.stage, Attention)
        wide_input = not indexer and history_format.wide_input("decode")
        input_flags = [("NEMO_GDP_INPUT", "1")] if wide_input else []
        if wide_input:
            x = b.gdp_input
        if indexer:
            assert self.readers == 3
        early = None
        if not indexer and self.stage.early_gate:
            assert self.stage.compact and self.readers == 4
            early = {}
            for h, xy in enumerate(self.stage.ready):
                # Head starts alternate between offsets 0 and 16. Beta
                # and decay therefore fit within one 32-wide column.
                owner, column = divmod((h * 784 + 704) // 32, self.cols)
                early[owner] = (column, xy)
        rebalance = (self.rebalance and early is not None) or (staged is not None and staged.rebalance)
        defer = rebalance and not self.bfp8 and self.stage.defer_w2
        split = self.protect_v and early is not None and self.stage.split_values
        pace = self.protect_v and early is not None and self.stage.pace_output
        layout = (
            stream._BankStreamOp(self.mesh_device, self.readers + 1, exclude=(ring.BOUNDARY_CORE, *self.stage.excluded))
            if split
            else self
        )
        # Restrict the placement and channel experiments to single-user GDP.
        # Use physical reader ordinals before assigning the protected columns.
        notify = 0 if indexer else self.stage.single_notify
        if notify:
            from .gdp.notify import notifications

            assert notify in (1, 2) and early is not None and self.cols == 5 and len(early) == 6
            assert not (self.head_waves or split or rebalance)
            direct_flag = ("NEMO_HEAD_NOTIFY", str(notify))
        row_layout = early is not None and self.stage.single_row
        if row_layout or (early is not None and self.stage.single_w1_vc):
            from .dsa.projection import channel

            assert not split and layout.readers == 4
            if row_layout:
                exclude = (ring.BOUNDARY_CORE, *self.stage.excluded)
                rows = stream.row_placement(self.mesh_device, self.readers, exclude=exclude)
                placed = [(c, b, r) for b in range(8) for r, c in enumerate(rows[b])]
                assert len(placed) == len({(c.x, c.y) for c, _, _ in placed}) == 32
                assert all((c.x, c.y) not in exclude for c, _, _ in placed)
                layout = stream._BankStreamOp(self.mesh_device, self.readers, placed=placed)
            if self.stage.single_w1_vc:
                layout = copy.copy(layout)
                layout.assignments = [
                    (c, b, r, channel(self.stage.single_w1_vc, b, r, vc)) for c, b, r, vc in layout.assignments
                ]
        if self.protect_v and early is not None and self.stage.near_values:
            # Assign BF16 stripes to the first cores selected by the bank
            # placement search. Preserve each core's virtual channel.
            layout = copy.copy(layout)
            remap = []
            for core, bank, r, vc in layout.assignments:
                order = [VALUE_SLOTS[bank]]
                if split:
                    order.append(self.readers)
                order.extend(i for i in range(self.readers) if i != VALUE_SLOTS[bank])
                remap.append((core, bank, order[r], vc))
            layout.assignments = remap
        # Both releases from the wide reader must reach the actual W1/W2 cores.
        targets = coords(self.mesh_device, [a[0] for a in layout.assignments]) if split or row_layout else self.peers
        bank_profile = early is not None and self.stage.bank_profile
        divide = ([("NEMO_SPLIT_VALUE", "1")] if split else []) + ([("NEMO_REBALANCE", "1")] if rebalance else [])
        release = 0 if indexer else self.stage.single_release
        if release:
            assert 1 <= release <= 5 and early is not None and not (split or rebalance)
            assert len(targets) == len(layout.assignments) == len(set(targets)) == 32 and all(targets)
        early_qk = 0 if indexer else self.stage.early_qk
        if early_qk:
            from .gdp.notify import query_key_signals

            assert early_qk in (1, 2) and self.shadow_v and rebalance and pace
            assert self.stage.pipelined and self.stage.readout_mode == 3
            assert not (notify or release or split or self.head_waves) and self.cols == 5
            rotations = [early.get(i, (0, 0))[0] for i in range(32)]
            qk_targets, qk_counts = query_key_signals(self.stage.ready, SPARE_COLUMNS, rotations)
            qk_flag = ("NEMO_EARLY_QK", str(early_qk))
        for ordinal, (core, bank, r, vc) in enumerate(layout.assignments):
            aux = split and r == self.readers
            slot = VALUE_SLOTS[bank] if aux else r
            idx = self.logical_stripe(bank * self.readers + slot)
            gate = []
            if early is not None:
                column, peer = early.get(idx, (0, 0))
                gate = [(column + 3) % self.cols, 0] if aux else [column, peer]
                timer = self.wide.substep + 64 * (1 + bank * layout.readers + r) if bank_profile else 0
                gate.extend([input_columns(bank, r, split, rebalance), int(not aux), timer])
                if notify:
                    signals_at = notifications(idx, column, self.stage.ready, notify == 2)
                    assert not signals_at[0] or peer
                    gate.extend(signals_at)
                if release in (1, 2, 4):
                    if not notify:
                        gate.extend([0] * 4)
                    gate.extend(targets[ordinal + 1 : ordinal + 4] if ordinal % 4 == 0 else [0] * 3)
                if rebalance:
                    # Real output coordinates of this worker's five logical columns.
                    gate.extend(c if c < 147 else SPARE_COLUMNS[c - 147] for c in range(idx * 5, idx * 5 + 5))
                    if early_qk:
                        gate.extend(qk_targets[idx])
            wt[core.x][core.y] = [
                *b.noc_xy,
                self.stage.normalized.buffer_address() if indexer and 16 <= idx < 22 else x.buffer_address(),
                projected.buffer_address() + (0 if rebalance else 64 * self.cols * idx),
                mixed.buffer_address(),
                partial.buffer_address() + 64 * down_cols * idx,
                *([idx, *self.stage.xy] if indexer else []),
                *gate,
            ]
        peers = layout.cores.merge(b.cores)
        # Either an index reader loads its own expert stripe or it
        # notifies a relay when index and KV bandwidth becomes available.
        participate = getattr(ahead, "direct", None) is not None or getattr(ahead, "waves", None) is not None
        # The existing 2048-byte L1 scratch page fits 384 FP32 lanes.
        tp = not indexer and gdp.tp_decode()
        history_flags = [] if indexer else history_format.flags()
        if history_flags and not self.stage.compact:
            raise ValueError("Half GDP history requires the compact recurrence")
        wide = not indexer and self.stage.compact and gdp.wide_gate("decode")
        wide_flags = [("NEMO_GDP_WIDE_GATE", "1")] if wide else []
        extra_args = (x, self.peers, ahead if participate else None) if indexer else (wide,)
        fragment, mem, signals, state = self.stage.fragment(peers, projected, mixed, *extra_args)
        depth = self.stage.weight_queue[0] if indexer else (self.stage.single_depth or self.stage.depth)
        assert 3 <= depth <= 15
        if indexer:
            peers = peers.merge(self.stage.grid)
            spare = self.stage.spare

        if early is not None:
            for kernel in fragment:
                kernel.defines = [*kernel.defines, ("NEMO_EARLY_GATE", "1")]
                if self.stage.pipelined:
                    kernel.defines = [*kernel.defines, ("NEMO_PIPELINED", "1")]
            if early_qk:
                fragment[0].defines = [*fragment[0].defines, qk_flag, ("NEMO_QK_COUNTS", str(qk_counts))]
                fragment[1].defines = [*fragment[1].defines, qk_flag]
            if self.stage.readout_mode:
                assert self.stage.pipelined
                fragment[1].defines = [*fragment[1].defines, ("NEMO_READOUT_MODE", str(self.stage.readout_mode))]
            if self.stage.single_state_vc != -1:
                assert self.stage.single_state_vc in (0, 1, 2, 3, 5)
                fragment[0].defines = [*fragment[0].defines, ("NEMO_STATE_VC", str(self.stage.single_state_vc))]
            begin, end = [ttnn.CoreCoord(*xy) for xy in (gdp.WORKERS[0], gdp.WORKERS[-1])]
            gate_cores = layout.cores.merge(ttnn.CoreRangeSet([ttnn.CoreRange(begin, end)]))

        def build():
            cb = layout._cb
            reader, wcbs = self.weight_reader(
                layout, depth, early=early, split=split, pace=pace, rebalance=rebalance, defer=defer, staged=staged
            )
            ring_flags = []
            if staged is not None and staged.ring:
                assert rebalance and pace and chunk == 12 and down_cols * down_k == 36
                wcbs = mixed_ring(layout)
                ring_flags = [("NEMO_BATCH_RING", "3")]
                reader.defines = [*reader.defines, *ring_flags]
            cbs = [
                cb(0, ttnn.float32, 128, 96, tiny=True) if wide_input else cb(0, BF16, 64, 96, tiny=True),
                *wcbs,
                cb(2, ttnn.float32 if wide else BF16, 128 if wide else 64, down_k, tiny=True),
                cb(16, BF16, 64, self.cols, tiny=True),
                cb(17, BF16, 64, down_cols, tiny=True),
            ]
            if history_flags:
                cbs[-2] = history_format.storage(cbs[-2])
            writer = ttnn.KernelDescriptor(
                kernel_source=str(gdp.HERE / "early_writer.cpp" if early is not None else KERNELS / "mixer_writer.cpp"),
                core_ranges=layout.cores,
                compile_time_args=[self.cols, down_cols, down_k],
                runtime_args=wt,
                defines=(
                    [("INDEXER", "1")]
                    if indexer
                    else divide + wide_flags + input_flags + ([("NEMO_BANK_TIMER", "1")] if bank_profile else [])
                ),
                config=ttnn.WriterConfigDescriptor(),
            )
            compute = ttnn.KernelDescriptor(
                kernel_source=str(
                    gdp.HERE.parent / "batch/project.cpp"
                    if self.bfp8 or early is not None or wide or history_flags or tp or wide_input
                    else KERNELS / "mixer_compute.cpp"
                ),
                core_ranges=layout.cores,
                compile_time_args=[self.cols, down_cols, down_k, chunk, 1],
                defines=self.projection_defines
                + history_flags
                + input_flags
                + divide
                + ring_flags
                + ([("NEMO_GDP_TP_ROWS", "1")] if tp else [])
                + wide_flags
                + ([("NEMO_FLUSH_COLS", "1")] if early is not None else []),
                runtime_args=self.projection_args(layout, split=split, rebalance=rebalance),
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
                ),
            )
            extra, kernels = self.wide.program(
                b,
                site,
                targets,
                res,
                x,
                out,
                update,
                self.stage.ready,
                self.stage.done,
                gdp_tp=tp,
                gdp_input=wide_input,
            )
            if notify:
                for desc in (writer, fragment[0], kernels[0]):
                    desc.defines = [*desc.defines, direct_flag]
            if release:
                for desc in (writer, kernels[0]):
                    desc.defines = [*desc.defines, ("NEMO_PROJECTION_RELEASE", str(release))]
            participants = peers
            if getattr(ahead, "precomputed", False):
                assert not indexer and early is not None
                storage, prior, cores = ahead.producer(layout, self.stage.excluded)
                kernels.extend(prior)
                cbs.extend(storage)
                participants = participants.merge(cores)
            sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, participants, 0) for i in (1, 2)]
            if early is not None:
                sems.append(ttnn.SemaphoreDescriptor(5, ttnn.CoreType.WORKER, gate_cores, 0))
            if indexer and ahead is not None:
                assert staged is None and not getattr(ahead, "precomputed", False)
                # Determine which input shards the expert relays reuse before
                # assigning notification addresses to the projection readers.
                relays, buffers = ahead.from_attention(spare, projection)
                kernels.extend(relays)
                cbs.extend(buffers)
            if indexer and (self.stage.projection_schedule or self.stage.index_timing is not None):
                from .dsa.projection import configure

                configure(self, reader, writer, compute, cbs, sems, fragment, projection)
            if projection is not None:
                if indexer:
                    assert self.stage.projection_schedule == 2 and staged is None
                    assert (projection.relays is None) == (ahead is None)
                else:
                    assert ahead is None
                    # Protect every shared-worker shard still being read by GDP.
                    excluded = self.stage.excluded
                    if staged is not None:
                        assert staged.buf is projection.buf
                        excluded = (*excluded, *staged.reserved)
                    kernels.append(projection.producer(layout, excluded))
            if not indexer and ahead is not None and not getattr(ahead, "precomputed", False):
                excluded = self.stage.excluded
                if staged is not None:
                    assert ahead.buf is staged.buf and staged.reserved.isdisjoint(c for c, *_ in ahead.lanes)
                    excluded = (*excluded, *staged.reserved)
                kernels.append(ahead.producer(layout, excluded))
            if early_qk:
                writer.defines = [*writer.defines, qk_flag]
                sems.append(ttnn.SemaphoreDescriptor(7, ttnn.CoreType.WORKER, gate_cores, 0))
            if not indexer and self.stage.parallel_gains:
                from .gdp.parallel import add_helpers

                assert early is not None and self.stage.compact and not (split or self.head_waves)
                workers = add_helpers(
                    self.stage.parallel_gains,
                    b,
                    self.wide,
                    res,
                    b.sites[site][0],
                    update,
                    out,
                    participants.merge(fragment[0].core_ranges),
                    kernels,
                    extra,
                    gdp_tp=tp,
                )
                # Helpers wait at their own semaphore 2 for the TP join.
                assert sems[1].id == 2
                sems[1] = ttnn.SemaphoreDescriptor(2, ttnn.CoreType.WORKER, participants.merge(workers), 0)
            if pace or defer:
                sems.append(ttnn.SemaphoreDescriptor(6, ttnn.CoreType.WORKER, layout.cores, 0))
            return ttnn.ProgramDescriptor(
                kernels=[reader, writer, compute, *kernels, *fragment], semaphores=sems + signals, cbs=cbs + extra + mem
            )

        program = b.sending_program(build, partial, site, layout.cores)
        exchange = self.stage.exchange if indexer else None
        if exchange is not None:
            program = exchange.program(existing=program)
        tensors = [
            res,
            *self.projection_weights,
            *([projection.buf] if projection is not None and staged is None and ahead is None else []),
            *([projection.layer.weights] if projection is not None and not indexer else []),
            *([staged.buf] if staged is not None and ahead is None else []),
            *(
                ahead.tensors
                if getattr(ahead, "precomputed", False)
                else [ahead.buf, *ahead.weights]
                if ahead is not None
                else []
            ),
            self.wide.gamma,
            x,
            projected,
            mixed,
            *state,
            partial,
            b.sites[site][0],
            update,
            out,
        ]
        # The entry semaphore must live as long as its captured descriptor.
        return lambda keepalive=exchange: ttnn.generic_op(tensors, program), x, update
