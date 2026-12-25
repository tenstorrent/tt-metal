# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Python side of ttnn.experimental.moe_block.flat_routed_expert: the weights in the op's bank layout and a small
wrapper that owns what a set of local experts needs across calls.

    op = FlatRoutedExpert(mesh_device, weights, m=capacity, H=H, I=I, gids=per_device_global_ids, n_global=E)
    y = op(dispatch_buffer_rm_bf16, counts, regions)   # y: [rows, H] bfp8 TILE, expert e's rows at its region
    op.close()                                         # (nothing to release: kept for callers)

The plan comes from C++ (ttnn._ttnn.operations.experimental.moe_block.flat_routed_expert_plan); flat_weight_regions
packs each device's experts into the plan's per-core regions and bank_sharded puts them in DRAM, one region list per
bank. The packing is torch work on the host, done once per weight set, so it stays in Python.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

import ttnn

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block

W_DTYPES = {"bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
ACTS = {"silu": 0, "swigluoai": 1, "situ": 2, "clamped_silu": 3, "relu2_softcap": 4}
KBLK = 8  # K tiles per gate/up weight block (the plan's kblk)


def act_ref(g, u, act="silu"):
    """Reference gate/up activation (the compute kernel's variants)."""
    F = torch.nn.functional
    if act == "relu2_softcap":
        return F.relu(16 * torch.tanh(u.float() / 16)).square()
    if act == "silu":
        return F.silu(g) * u
    if act == "swigluoai":  # GPT-OSS / MiniMax-M3: alpha 1.702, limit 7
        g = g.clamp(max=7.0)
        return (u.clamp(-7.0, 7.0) + 1) * g * torch.sigmoid(1.702 * g)
    if act == "situ":  # Kimi K3: beta 4 (gate), 25 (up)
        return 4 * torch.tanh(g / 4) * torch.sigmoid(g) * 25 * torch.tanh(u / 25)
    if act == "clamped_silu":  # DeepSeek V4: limit 10
        return F.silu(g.clamp(max=10.0)) * u.clamp(-10.0, 10.0)
    raise ValueError(act)


def down_k_block_tiles(pcd, it):
    """Down K-block tiles for a down core of pcd tile columns (the plan's FlatRoutedExpertPlan::down_k_block_tiles)."""
    return max(k for k in (8, 4, 2, 1) if k * pcd <= 16 and it % k == 0)


def _hg_units(Wg, Wu):
    """(Wg, Wu) [H, I] -> [H, 2 I]: unit u's 32 columns = gate 16 u..16 u + 15 then up 16 u..16 u + 15."""
    H, I = Wg.shape
    return torch.cat([Wg.reshape(H, I // 16, 16), Wu.reshape(H, I // 16, 16)], dim=2).reshape(H, 2 * I)


def up_residual_rows(hidden, lay):
    """Height of a transposed up correction, in input channels. A zero request uses the full input."""
    blocks = lay.get("up_residual_k_blocks", 0)
    if blocks and (not lay.get("up_residual_experts") or not 0 < blocks <= lay["gate_up_k_blocks"]):
        raise ValueError("Invalid number of up correction K blocks")
    return blocks * KBLK * 32 if blocks else hidden


def down_residual_rows(lay):
    """Total compact W2 input channels, concatenated in K-slice order."""
    blocks = lay.get("down_residual_k_blocks", 0)
    if not blocks:
        return 0
    splits = lay.get("down_ksplit", 1)
    if not lay.get("nongated") or splits <= 1:
        raise ValueError("Down corrections require split-down nongated experts")
    kt = lay["down_k_tiles"]
    block_tiles = down_k_block_tiles(splits, kt)
    if not 0 < blocks <= kt // block_tiles:
        raise ValueError("Invalid number of down correction K blocks")
    return 32 * splits * blocks * block_tiles


def flat_weight_regions(W_l, lay):
    """One device's weights in the plan's per-core bank regions. W_l: per local expert (Wg [H, I], Wu [H, I],
    Wd [I, H]), or (Wu, Wd) for a nongated plan. Its first up_residual_experts entries have
    (Wu, Wu_residual, Wd). The extra up matrices cover the leading K blocks and follow all primary matrices.
    A split-down correction adds a final Wd_residual to every tuple. Its compact K slices are in split order.
    lay: the plan's as_dict(). Returns (gate/up regions, one a weight slot; down regions, down_weight_
    regions_per_bank x dram_banks of them, region i x dram_banks + b being bank b's i-th - a down core's or zero
    padding), each a list of equal-size [tiles, 32, 32]:
    * weight slot r (one a DRAM bank: bank_sharded puts it in bank r): per expert, per K-block of KBLK tiles, its
      column_groups_per_weight_slot column groups' blocks (group r * column_groups_per_weight_slot + group):
      [KBLK x (gate, up) x gate_up_pairs_per_core] tile pairs, or with 16-column units units_per_core unit tiles
      [gate | up] of 16 columns each;
    * down core d: per expert, per K-block of down_k_block_tiles(down_columns_per_core[d]) tiles, its
      [K-block x down_columns_per_core[d]] columns from down_first_columns[d]. Block k goes to the bank in entry
      k % dram_banks of the core's bank pattern (down_bank_patterns[d]: the bank(s) nearest the core); in each of its
      banks the core's blocks sit in order of k from its region base (down_weight_region_bases[d]), in regions of
      down_weight_region_tiles (the widest core's share of one bank), zero-padded. The layout follows the plan (the
      chip's DRAM endpoints and harvesting), so a cache of packed weights is keyed on these fields; flat_weight_shapes
      sizes the tensors by running this same packing on shape-only tensors."""
    tiles = lambda w: w.view(w.shape[0] // 32, 32, w.shape[1] // 32, 32).permute(0, 2, 1, 3)  # noqa: E731
    nu = lay.get("units_per_core") or 0
    nongated = lay.get("nongated", False)
    if nongated and nu:
        raise ValueError("16-column interleaved gate/up units require a gated plan")
    extra = lay.get("up_residual_experts", 0)
    if not 0 <= extra <= len(W_l) or (extra and not nongated):
        raise ValueError("Extra up matrices require a prefix of the nongated experts")
    down_rows = down_residual_rows(lay)
    if not W_l or any(len(w) != (2 + (e < extra) + bool(down_rows) if nongated else 3) for e, w in enumerate(W_l)):
        raise ValueError("Expert matrix count disagrees with the flat plan")
    height, width = W_l[0][0].shape
    if down_rows:
        if any(w[-1].shape != (down_rows, height) for w in W_l):
            raise ValueError("Down correction shape disagrees with the flat plan")
        down_deltas = [tiles(w[-1]) for w in W_l]
        W_l = [w[:-1] for w in W_l]
    correction_rows = up_residual_rows(height, lay)
    if any(w[1].shape != (correction_rows, width) for w in W_l[:extra]):
        raise ValueError("Up correction shape disagrees with the flat plan")
    if nu:  # 16-column units: unit u's tile = [gate | up] of columns 16 u..; a column group's NU units in order
        U_l = [tiles(_hg_units(a, b)) for a, b, _ in W_l]
    T_l = [(None if nongated else tiles(w[0]), tiles(w[0 if nongated else 1]), tiles(w[-1])) for w in W_l]
    up_rows = T_l + [(None, tiles(w[1]), None) for w in W_l[:extra]]
    it = W_l[0][0].shape[1] // 32
    RG, NP = lay["column_groups_per_weight_slot"], lay["gate_up_pairs_per_core"]
    regions = []
    for r in range(lay["gate_up_weight_slots"]):
        p0 = r * RG
        blocks = []
        for e_, (Wg_t, Wu_t, _) in enumerate(up_rows):
            count = lay["gate_up_k_blocks"] if e_ < len(W_l) else correction_rows // (32 * KBLK)
            for c in range(count):
                ks = slice(c * KBLK, (c + 1) * KBLK)
                for pl in range(RG):
                    if nu:
                        Ut = U_l[e_]
                        units = range((p0 + pl) * nu, (p0 + pl + 1) * nu)
                        blocks.append(torch.stack([Ut[ks, u_] for u_ in units], dim=1).reshape(-1, 32, 32))
                        continue
                    cols = [(p0 + pl) * NP + p_ for p_ in range(NP)]
                    projections = (Wu_t,) if nongated else (Wg_t, Wu_t)
                    blocks.append(
                        torch.stack([w_[ks, c_] for c_ in cols for w_ in projections], dim=1).reshape(-1, 32, 32)
                    )
        regions.append(torch.cat(blocks))
    pcds, col0s = lay["down_columns_per_core"], lay["down_first_columns"]

    # K-split plans assign each down worker a contiguous interval of the intermediate axis.
    kt = lay.get("down_k_tiles") or it
    starts = lay.get("down_k_first") or [0] * lay["down_core_count"]
    if len(starts) != lay["down_core_count"] or kt <= 0 or any(s < 0 or s + kt > it for s in starts):
        raise ValueError("Invalid down projection K slices")

    def dreg(d):
        p_ = pcds[d]
        k_ = down_k_block_tiles(p_, kt)
        cols = slice(col0s[d], col0s[d] + p_)
        start = starts[d]
        blocks = []
        for e, (_, _, down) in enumerate(T_l):
            blocks.append(down[start : start + kt, cols].reshape(-1, 32, 32))
            if down_rows:
                count = lay["down_residual_k_blocks"] * k_
                offset = start // kt * count
                blocks.append(down_deltas[e][offset : offset + count, cols].reshape(-1, 32, 32))
        return torch.cat(blocks)

    # down core d's block k goes to the bank in pattern entry k % banks. A core with c entries naming bank b takes c
    # consecutive regions there, from its region base u: regions (u .. u + c - 1) x banks + b (bank_sharded puts region
    # i x banks + b in bank b at offset i x region), holding the core's blocks of that bank in order of k, zero-padded
    banks, sub = lay["dram_banks"], lay["down_weight_region_tiles"]
    pats, bases = lay["down_bank_patterns"], lay["down_weight_region_bases"]
    dregs = [None] * lay["down_weight_regions_per_bank"] * banks
    for d in range(lay["down_core_count"]):
        # (a malformed pattern would raise an IndexError below or write into another bank's regions)
        pat = pats[d]
        assert len(pat) == banks and all(0 <= b < banks for b in pat), f"down core {d}: bad bank pattern {pat}"
        k_ = down_k_block_tiles(pcds[d], kt)
        blocks = dreg(d).reshape(-1, k_ * pcds[d], 32, 32)
        for b in sorted(set(pats[d])):
            c = pats[d].count(b)
            mine = blocks[[k for k in range(blocks.shape[0]) if pats[d][k % banks] == b]].reshape(-1, 32, 32)
            if mine.shape[0] > c * sub:
                raise ValueError(f"down core {d}: {mine.shape[0]} tiles in bank {b} past its {c} regions of {sub}")
            pad = torch.zeros(c * sub - mine.shape[0], 32, 32, dtype=mine.dtype, device=mine.device)
            run = torch.cat([mine, pad])
            for i in range(c):
                r = (bases[d] + i) * banks + b
                if dregs[r] is not None:
                    raise ValueError(f"down core {d}: region {bases[d] + i} of bank {b} is another core's")
                dregs[r] = run[i * sub : (i + 1) * sub]
    ref = next(r_ for r_ in dregs if r_ is not None)
    return regions, [torch.zeros_like(ref) if r_ is None else r_ for r_ in dregs]


def bank_host_tensor(regions, banks):
    """Equal-size regions [tiles, 32, 32] -> the [rows, banks * 32] host matrix whose column block b is bank b: region
    i contiguous in bank i % banks at row offset (i // banks) * region rows (zero regions pad the list to whole
    banks)."""
    per = -(-len(regions) // banks)
    regions = list(regions) + [torch.zeros_like(regions[0])] * (per * banks - len(regions))
    return torch.cat(
        [torch.cat([regions[b + h * banks] for h in range(per)]).reshape(-1, 32) for b in range(banks)], dim=1
    )


def _bank_memory_config(rows, banks):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(grid, (rows, 32), ttnn.ShardOrientation.ROW_MAJOR),
    )


def bank_sharded(regions_per_dev, banks, dtype, mesh_device, replicate=False):
    """Per-core weight regions -> one width-sharded DRAM tensor (bank_host_tensor's layout). One region list per
    device (row-major device order; lockstep allocation gives every device the same address); ``replicate``: one
    list, the same on every device."""
    hosts = [bank_host_tensor(regions, banks) for regions in regions_per_dev]
    mc = _bank_memory_config(hosts[0].shape[0], banks)
    one = len(hosts) == 1 or replicate
    host = ttnn.from_torch(
        hosts[0] if one else torch.stack(hosts),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=mc,
        mesh_mapper=None if one else ttnn.ShardTensorToMesh(mesh_device, dim=0),
    )
    return host.to(mesh_device, mc)


class PackedFlatWeights(NamedTuple):
    """One device's experts in a plan's bank layout, converted on the host (bank_sharded's replicated tensors before
    the upload): packed once, uploaded to any mesh whose plan lays them out the same (FlatRoutedExpert's weights)."""

    lay: dict  # (the plan's as_dict the regions were cut for)
    w_gu: ttnn.Tensor
    w_d: ttnn.Tensor


def pack_flat_weights(W_l, lay, dtype) -> PackedFlatWeights:
    """One device's experts (Wg [H, I], Wu [H, I], Wd [I, H] each) -> PackedFlatWeights on the host."""
    banks = lay["dram_banks"]

    def host(regions):
        h = bank_host_tensor(regions, banks)
        return ttnn.from_torch(
            h, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=_bank_memory_config(h.shape[0], banks)
        )

    regions, dregs = flat_weight_regions(W_l, lay)
    return PackedFlatWeights(lay, host(regions), host(dregs))


def upload_flat_weights(packed: PackedFlatWeights, mesh_device):
    """(w_gu, w_d) on the device, the same on every chip."""
    banks = packed.lay["dram_banks"]
    return tuple(t.to(mesh_device, _bank_memory_config(t.shape[0], banks)) for t in (packed.w_gu, packed.w_d))


def uninitialized_bank_sharded(n_regions, region_tiles, banks, dtype, mesh_device):
    """An uninitialised device tensor with bank_sharded's spec (perf runs: the bfp matmuls take the same time whatever
    the bytes are, so the host packing and upload are skipped)."""
    rows = -(-n_regions // banks) * region_tiles * 32
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows, banks * 32]), dtype, ttnn.TILE_LAYOUT, mesh_device, _bank_memory_config(rows, banks)
    )


def flat_weight_shapes(H, I, E, lay):
    """(regions, tiles per region) of each laid-out weight tensor, from flat_weight_regions on shape-only tensors."""
    meta = lambda r, c: torch.empty(r, c, device="meta")  # noqa: E731
    weights = (meta(H, I), meta(I, H))
    if not lay.get("nongated"):
        weights = (meta(H, I), *weights)
    extra = lay.get("up_residual_experts", 0)
    correction = meta(up_residual_rows(H, lay), I)
    with_extra = (weights[0], correction, weights[-1])
    down_rows = down_residual_rows(lay)
    if down_rows:
        delta = (meta(down_rows, H),)
        weights += delta
        with_extra += delta
    regions, dregs = flat_weight_regions([with_extra if e < extra else weights for e in range(E)], lay)
    return {"w_gu": (len(regions), regions[0].shape[0]), "w_d": (len(dregs), dregs[0].shape[0])}


FLAT_LAYOUT_FIELDS = (
    "arena_bytes",
    "x_bf16",
    "h_bf16",
    "relu2_softcap",
    "split_down_k",
    "pin_two_experts",
    "up_residual_experts",
    "up_residual_k_blocks",
    "down_residual_k_blocks",
)

# The plan's (as_dict) fields the weights' bank layout is made from (flat_weight_regions / flat_weight_shapes): the
# gate/up weight slots and their column groups, the down cores' columns, DRAM bank patterns and region bases, the banks.
# Two plans alike in these take the same packed weights (the rest - the x ring, row passes, the arena - is the
# program's, not the weights').
FLAT_PACKING_FIELDS = (
    "up_residual_experts",
    "up_residual_k_blocks",
    "down_residual_k_blocks",
    "nongated",
    "down_k_tiles",
    "down_k_first",
    "dram_banks",
    "gate_up_weight_slots",
    "column_groups_per_weight_slot",
    "gate_up_pairs_per_core",
    "units_per_core",
    "gate_up_k_blocks",
    "down_core_count",
    "down_columns_per_core",
    "down_first_columns",
    "down_weight_region_tiles",
    # (each down core's DRAM banks and region base: the plan picks them by the chip's bank anchors - its DRAM
    # endpoints and harvesting - so the layout is a function of these, not of the layout options alone)
    "down_bank_patterns",
    "down_weight_region_bases",
    "down_weight_regions_per_bank",
)


def same_packing(lay_a, lay_b):
    """Whether weights packed for plan lay_a (as_dict) fit plan lay_b: their FLAT_PACKING_FIELDS agree."""
    return all(lay_a.get(k) == lay_b.get(k) for k in FLAT_PACKING_FIELDS)


def flat_layout(layout=None, **kw):
    """A FlatLayoutOptions from a dict of fields / an existing FlatLayoutOptions / None, plus field overrides."""
    opts = moe_block_utils.FlatLayoutOptions
    if isinstance(layout, opts):
        layout = {f: getattr(layout, f) for f in FLAT_LAYOUT_FIELDS}
    return opts(**{**(layout or {}), **kw})


class FlatRoutedExpert:
    """ttnn.experimental.moe_block.flat_routed_expert for one set of local experts per device: the plan, the weights in
    its bank layout, the expert id table and the done words, kept across calls.

    ``weights``: per device (row-major device order), per local expert (Wg [H, I], Wu [H, I], Wd [I, H]); a callable
    returning that; a PackedFlatWeights (one device's experts, packed: the same on every device); or
    ``"uninitialized"`` (perf runs: weight tensors of the right spec, no packing / upload, garbage outputs). ``gids``: per device, the local experts' global ids (rows of the routing's counts / regions).
    ``keep_packed``: the same experts on every device are kept packed on the host as ``self.packed`` (a
    PackedFlatWeights another FlatRoutedExpert on the same plan takes, e.g. after the mesh is reopened).
    ``layout``: FlatLayoutOptions fields (dict) or a FlatLayoutOptions. ``done_buffer_type``: L1 or L1_SMALL."""

    def __init__(
        self,
        mesh_device,
        weights,
        *,
        m,
        H,
        I,
        gids,
        n_global,
        wdtype="bf4",
        act="silu",
        pin=1,
        layout=None,
        done_buffer_type=None,
        keep_packed=False,
    ):
        E, n_dev = len(gids[0]), len(gids)
        self.mesh_device, self.H, self.I, self.m, self.pin = mesh_device, H, I, m, pin
        self.layout = flat_layout(layout)
        if (act == "relu2_softcap") != self.layout.relu2_softcap:
            raise ValueError("Flat activation and two-matrix weight layout must agree")
        self.act = ACTS[act]
        self.plan = moe_block_utils.flat_routed_expert_plan(
            mesh_device, H, I, E, n_global, m, weights_bf8=wdtype == "bf8", pin=pin, layout=self.layout
        )
        lay = self.plan.as_dict()
        self.lay = lay
        dtype, banks = W_DTYPES[wdtype], lay["dram_banks"]
        self.packed = None
        if callable(weights):
            weights = weights()
        if isinstance(weights, PackedFlatWeights):
            assert same_packing(weights.lay, lay), "the packed weights were cut for another plan's weight layout"
            self.packed = weights
            self.w_gu, self.w_d = upload_flat_weights(weights, mesh_device)
        elif isinstance(weights, str):
            assert weights == "uninitialized", weights
            shapes = flat_weight_shapes(H, I, E, lay)
            self.w_gu, self.w_d = (
                uninitialized_bank_sharded(*shapes[n], banks, dtype, mesh_device) for n in ("w_gu", "w_d")
            )
        else:
            assert len(weights) == n_dev and all(len(w_) == E for w_ in weights)
            # every device the same experts (e.g. a test's one expert set everywhere): pack once, replicate
            same = n_dev > 1 and all(all(a is b for a, b in zip(w_, weights[0])) for w_ in weights[1:])
            if same and keep_packed:
                self.packed = pack_flat_weights(weights[0], lay, dtype)
                self.w_gu, self.w_d = upload_flat_weights(self.packed, mesh_device)
            else:
                packed = [flat_weight_regions(W_l, lay) for W_l in (weights[:1] if same else weights)]
                self.w_gu = bank_sharded([p[0] for p in packed], banks, dtype, mesh_device, replicate=same)
                self.w_d = bank_sharded([p[1] for p in packed], banks, dtype, mesh_device, replicate=same)
        gid_host = torch.tensor(gids, dtype=torch.int32).reshape(n_dev, 1, E)
        self.gidx = ttnn.from_torch(
            gid_host if n_dev > 1 else gid_host[0],
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0) if n_dev > 1 else None,
        )
        self.done = moe_block_utils.create_flat_routed_expert_done_words(mesh_device, self.plan, done_buffer_type)

    def __call__(
        self,
        x,
        counts,
        regions,
        token_index=None,
        x_pages_per_row=1,
        y_row_major=False,
        down_fp32=False,
        math_fidelity=0,
        output=None,
    ):
        """x: the row-major bf16 dispatch buffer [rows, H]; counts / regions: the routing's [1, n_global] uint32
        rows. See ttnn.experimental.moe_block.flat_routed_expert for the options."""
        return ttnn.experimental.moe_block.flat_routed_expert(
            x,
            counts,
            regions,
            self.gidx,
            self.w_gu,
            self.w_d,
            self.done,
            self.I,
            self.m,
            activation=self.act,
            pin=self.pin,
            token_index=token_index,
            x_pages_per_row=x_pages_per_row,
            y_row_major=y_row_major,
            down_fp32=down_fp32,
            math_fidelity=math_fidelity,
            layout=self.layout,
            output=output,
        )

    def close(self):
        """Nothing to release (the tensors go with the object); kept for callers."""
