# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""conv2d's plan selection: which design a call gets, and its plan.

`plan_of` is the one selection function: the entry point (conv2d.py) takes the call's plan from it, and the plan's
type says which program is built. `split_of` names the design a plan runs, by the names of SPLITS.
"""

from __future__ import annotations

from ttnn.operations._op_placement import memory_axes, on_host

from .axes import call_entry, config_fields, is_matmul, padding4, slice_word, through_dram

# The designs ("splits") a call can get, by name. A name is a base, the regime the input's placement selects, with the
# layers the plan adds to it joined by "+".
SPLITS = {
    "WS2D": "clusters on a g_m x g_n grid: M groups of whole rounds of output tile-rows by N groups of channel "
    "tiles; each cluster stages the input rows its windows read (halo included) once from the input's L1 "
    "shards into an L1 band (a 1x1 window reads the shards straight), gathers and tilizes its own windows "
    "from it and holds its weight slice resident. An input from the host is height-sharded into the L1 of the "
    "plan's own clusters by the op (knob host_upload) and is this split: it never crosses DRAM",
    "BAND": "WS2D's grid for an input not sharded in L1 (interleaved in L1 or DRAM; an input from the host only where "
    "no plan fits it in L1 shards): each cluster first stages the input rows its windows read "
    "(halo included) from DRAM or the L1 banks into an L1 band, then gathers from the band (a 1x1 window "
    "gathers straight from the source)",
    "UNBAND": "WS2D's grid for an input in tile layout, wherever it is: each cluster reads the input tile-rows its "
    "windows read (halo included) as whole tiles, its NEOs untilize them into an L1 band of row-major "
    "sticks, and the gather reads the band",
    # DENSE layers onto any of them: C_in not a multiple of 32, so a tile-row's window is gathered as one dense im2col
    # block (the taps back to back, K = kH*kW*C_in values zero-padded to whole tiles) instead of one block per tap.
    "WS2D+DENSE": "WS2D with dense window rows (C_in not a multiple of 32)",
    "BAND+DENSE": "BAND with dense window rows (C_in not a multiple of 32)",
    "UNBAND+DENSE": "UNBAND with dense window rows (C_in not a multiple of 32)",
    # WMC layers onto any of them where the plan has several M groups: the weight slice of an N group is read from
    # DRAM once, in shares read by evenly spaced members at once and multicast in K order to the group's rectangles
    # (the wave); the compute starts unit 0's product as the shares land.
    "WS2D+WMC": "WS2D with the weight slice multicast down the M groups",
    "BAND+WMC": "BAND with the weight slice multicast down the M groups",
    "UNBAND+WMC": "UNBAND with the weight slice multicast down the M groups",
    "WS2D+DENSE+WMC": "WS2D+DENSE with the weight slice multicast down the M groups",
    "BAND+DENSE+WMC": "BAND+DENSE with the weight slice multicast down the M groups",
    "UNBAND+DENSE+WMC": "UNBAND+DENSE with the weight slice multicast down the M groups",
    # FUSED2 layers onto a WMC split whose window is several entries a tile-row (not DENSE, not UNBAND): a unit of two
    # output tile-rows x N_b <= DEST/2 channel tiles, every unit unpacking its window straight from the gathered
    # row-major entries (no tilize, no tilized-window ring) with a snake product (the fresh operand alternating sides);
    # rounds of 8 tile-rows; with g_n > 1 each N group on grid rows of its own.
    "WS2D+WMC+FUSED2": "WS2D+WMC with the fused two-tile-row unit",
    "BAND+WMC+FUSED2": "BAND+WMC with the fused two-tile-row unit",
    # FUSED2 also takes a window of ONE entry a tile-row gathered in L1 (a 1x1 window, stride 1 or 2, on whole channel
    # tiles): the unit's two entries stay in the ring over the unit, which runs its N_b channel tiles in subblocks of
    # N_sub <= DEST/2 (no extra N group for a wide output); and it runs without the weight multicast too (one M group,
    # or a slice under WMC_MIN_SLICE_TILES): the resident slice waited for once.
    "WS2D+FUSED2": "WS2D with the fused two-tile-row unit on a one-entry window, every cluster reading its slice",
    "BAND+FUSED2": "BAND with the fused two-tile-row unit on a one-entry window, every cluster reading its slice",
    # TAPS layers onto WS2D or BAND in DENSE's place where C_in is a multiple of 16 that is not a multiple of 32: a
    # tile-row's window is one entry, tap-major, the taps' blocks back to back and each the tile-row's 32 sticks back
    # to back at the stick's pitch (a run of adjacent positions one NoC read, where DENSE issues one read per position
    # and window row), unpacked by the one-entry fused two-tile-row unit with the stick as its row pitch against a
    # weight prepared tap-major with every tap padded to whole tiles (K_t = taps x C_in_t: the tile products of DENSE's
    # K_t = ceil32(taps x C_in)/32 and more). Every unit is the fused one, so a TAPS split is a FUSED2 split, with the
    # weight multicast or with every cluster reading its own slice, as FUSED2's one-entry form.
    "WS2D+TAPS+WMC+FUSED2": "WS2D+WMC+FUSED2 on a tap-major window entry at the stick's pitch (C_in % 32 == 16)",
    "BAND+TAPS+WMC+FUSED2": "BAND+WMC+FUSED2 on a tap-major window entry at the stick's pitch (C_in % 32 == 16)",
    "WS2D+TAPS+FUSED2": "WS2D+FUSED2 on a tap-major window entry at the stick's pitch, every cluster reading its slice",
    "BAND+TAPS+FUSED2": "BAND+FUSED2 on a tap-major window entry at the stick's pitch, every cluster reading its slice",
    # PADGRID in WS2D's place for a window at stride 1 and dilation 1 on whole channel tiles, on a row-major input
    # height-sharded in L1: each cluster stages its input rows once as the PADDED image (images stacked at hp x wp
    # sticks, every padded position a zero stick) into one ALL ring, and the output is computed on the padded grid
    # (h_out x wp positions an image), so every tap of a tile-row is 32 consecutive sticks of that band: the one-entry
    # fused two-tile-row unit unpacks every window tile straight from it (no gather, no window ring); the real rows are
    # compacted into the output by the writers. Always with the weight multicast (WMC).
    "WS2D+PADGRID+WMC+FUSED2": "the product on a zero-padded output grid: every window tile unpacked from the "
    "cluster's padded band (no gather), the real rows compacted into the output; the weight multicast",
    # IMG layers onto PADGRID where an image is not a whole number of rounds: the M groups are whole IMAGES (i images a
    # group; its rounds hold the group's padded tile-rows with slots to spare, which recompute the group's last
    # tile-row and are never stored), so a cluster's band is its own padded images and nothing of a neighbour's, and a
    # plan of 16 images takes 16 M groups (the whole grid at g_n = 2). The rule ranks the two cuts by PadPlan.limit
    # (conv2d_padgrid.choose_padgrid_plan); each cut can be pinned by its split's name.
    "WS2D+PADGRID+IMG+WMC+FUSED2": "PADGRID with M groups of whole images: a cluster's band is its own padded images, "
    "the slots past a group's last tile-row recompute it and are never stored",
    # STAIR layers onto PADGRID (and IMG): a cluster's tiles are dealt to its NEOs as C equal runs of one staircase
    # path (strips of two channel tiles walked as a boustrophedon: consecutive tiles share a tile-row or a channel
    # tile, the fresh operand alternating), each in passes of at most DEST tiles, instead of rounds of 2 C slots of two
    # tile-rows: no slot to spare.
    "WS2D+PADGRID+STAIR+WMC+FUSED2": "PADGRID with a cluster's tiles dealt to its NEOs as equal runs of one staircase "
    "path, in passes of at most DEST tiles",
    "WS2D+PADGRID+IMG+STAIR+WMC+FUSED2": "PADGRID+IMG with a cluster's tiles dealt to its NEOs as equal runs of one "
    "staircase path, in passes of at most DEST tiles",
    # NEON in WS2D's place for a 1x1 window at stride 1 on whole channel tiles, on a row-major input height-sharded in
    # L1 (or from the host and put there), the output in L1: a cluster takes whole row-pairs (two output tile-rows) and
    # the whole C_out, and its NEOs are dealt over N: all of them work on the same row-pairs, NEO t on its own N_t / C
    # channel tiles in passes of 2 x N_sub accumulators (the one-entry fused unit's snake), so one row-pair engages a
    # whole cluster. The cluster's sticks are staged once into one ALL ring and every window tile is unpacked from it
    # in place (no gather, no tilize); the weight slice's slots are pass-major, so the passes follow the wave's shares;
    # the output is packed in place into the cluster's own shard. Always with the weight multicast. A device input's
    # clusters sit on the cores that hold their sticks and the band comes row-pair by row-pair; the slice comes by the
    # streamed head-first wave where the group is one rectangle, the NEOs waiting K tile by K tile; a pass is R
    # tile-rows x 2 channel tiles where that fills DEST (all of the cluster's tile-rows, or two row-pairs).
    "WS2D+NEON+WMC+FUSED2": "a cluster's NEOs dealt over N on shared row-pairs: the window unpacked in place from the "
    "cluster's band, the passes following a pass-major weight slice as the wave lands",
    # KSPLIT: K across clusters for a 1x1 window at stride 1 on a bfloat16 input from the host with a 16-bit
    # accumulator: g_m M groups x g_k K groups, cluster (m, k) on core (m, k) holding its block of the input (uploaded
    # block-sharded: M group m's sticks x K slice k's channels, unpacked in place) and K group k's weight slice (the
    # wave down grid row k); its NEOs take its row-pairs and run g_k passes over the output's N blocks, the other K
    # groups' blocks first (their partials written to the owners), its own last (the partials added by identity
    # products); the output block-sharded, packed in place by the owners.
    "KSPLIT+WMC+FUSED2": "K across clusters: each cluster's block of the input unpacked in place, its K group's weight "
    "slice by the wave, partial sums written to the owner of each N block and added there",
    # PLANES for a window on whole channel tiles over one image that comes from the host, the output interleaved in
    # DRAM (where a convolution run through DRAM leaves it): the op uploads the input as TAP PLANES (min(kH, s_h) x kW
    # shifted, decimated, zero-padded copies of the image, in which the 32 positions of an output tile-row are 32
    # consecutive sticks for every tap), each cluster's stick ranges as its own L1 shard; g_m M groups x g_n N groups,
    # each N group on grid rows of its own, cluster (m, n) unpacking every window tile in place from its shard (no band
    # staged, nothing gathered) against N group n's weight slice (the whole K, by the wave), in the fused two-tile-row
    # unit; the output's tiles written to DRAM.
    "PLANES+WMC+FUSED2": "a host input uploaded as tap planes into each cluster's L1: every window tile unpacked in "
    "place (no band, no gather), each N group's weight slice by the wave along grid rows of its "
    "own, the output's tiles written to DRAM",
}

# None: the op picks. A test sets a split's name here to run calls through the entry point with that split.
PINNED = None


def _split(split):
    chosen = split or PINNED
    if chosen is not None and chosen not in SPLITS:
        raise ValueError(f"conv2d: no split {chosen!r}; the op has {sorted(SPLITS)}")
    return chosen


def regime_of(geo) -> str:
    """The regime a call's input selects: UNBAND for an input in tile layout, else WS2D for an input height-sharded
    in L1, BAND otherwise; with DENSE layered on it where C_in is not a multiple of 32 (Geometry.dense), or TAPS where
    the plan rule laid the window out that way (Geometry.taps_regime). A host input is read where the op puts it
    (Geometry.host_upload): height-sharded in L1 it is WS2D, in DRAM it is BAND."""
    base = "UNBAND" if geo.unband else ("WS2D" if geo.source == "shard" else "BAND")
    return f"{base}+TAPS" if geo.taps_regime else (f"{base}+DENSE" if geo.dense else base)


def regimes_of(geo) -> list:
    """The regimes a call's input can select, the one its geometry has first: for a channel count regime TAPS can lay
    out (taps_geometry) both DENSE and TAPS on the placement's base; the plan rule picks between them (choose_plan)."""
    from .conv2d_program_artifacts import taps_geometry

    own = regime_of(geo)
    return [own] + ([own[: -len("+DENSE")] + "+TAPS"] if own.endswith("+DENSE") and taps_geometry(geo) else [])


def prepared_form(geo, weight_tensor):
    """A weight that comes back prepared (a device tensor an earlier call returned): which form of the call laid it
    out, read from its rows. None: a host weight, or a window whose two forms are one layout (C_in a multiple of 32; a
    one-tap window, where DENSE's ceil32(C_in) rows are TAPS' rows): the rule picks. True: TAPS' rows (taps x
    ceil32(C_in)); False: DENSE's (ceil32(taps x C_in)). `geo` is the call's geometry as geometry_of gives it (not a
    TAPS one)."""
    from .conv2d_program_artifacts import TILE

    if on_host(weight_tensor):
        return None
    rows = int(weight_tensor.shape[2])
    own, tap_rows = geo.k_t * TILE, geo.taps * geo.c_in_t * TILE
    if rows == own == tap_rows:
        return None
    if rows == tap_rows:
        return True
    if rows == own:
        return False
    raise ValueError(
        f"conv2d: the prepared weight has {rows} rows; this call's window is {own} rows"
        + (f", or {tap_rows} tap-major with every tap padded to whole tiles" if tap_rows != own else "")
    )


def split_of(plan) -> str:
    """The split a plan runs: its input's regime (regime_of), with WMC layered on where it multicasts the weight, and
    FUSED2 where its unit is the fused two-tile-row unit (Plan.mb2)."""
    from . import conv2d_neon
    from .conv2d_padgrid import PadPlan, split_name

    if isinstance(plan, PadPlan):  # with IMG and STAIR where the plan has them
        return split_name(plan)
    if isinstance(plan, conv2d_neon.NeonPlan):
        return conv2d_neon.SPLIT
    from . import conv2d_ksplit

    if isinstance(plan, conv2d_ksplit.KsplitPlan):
        return conv2d_ksplit.SPLIT
    from . import conv2d_planes

    if isinstance(plan, conv2d_planes.PlanesPlan):
        return conv2d_planes.SPLIT
    return regime_of(plan.geo) + ("+WMC" if plan.wmc else "") + ("+FUSED2" if plan.mb2 else "")


def output_in_dram(arguments) -> bool:
    """Whether the output goes to DRAM, interleaved, as tt-metal's conv2d leaves it (`through_dram`: a convolution that
    is not one matrix product, its input in DRAM or on the host). Elsewhere it is height-sharded in L1."""
    entry = call_entry(**{k: v for k, v in arguments.items() if k not in ("device", "compute_config", "split")})
    axes = {
        "memory_config": memory_axes(arguments["input_tensor"], host=True)["memory_config"],
        "slice_config": slice_word(arguments.get("slice_config")),
        "shard_layout": config_fields(arguments.get("conv_config"))["shard_layout"],
    }
    return through_dram(entry, axes)


def plan_of(
    *,
    input_tensor,
    weight_tensor,
    in_channels,
    out_channels,
    batch_size,
    input_height,
    input_width,
    kernel_size,
    stride=(1, 1),
    padding=(0, 0),
    dilation=(1, 1),
    bias_tensor=None,
    compute_config=None,
    device=None,
    split=None,
    **others,
):
    """The plan of this call: `choose_plan` on the call's geometry, this device's grid and L1 budget, then the designs
    with a plan rule of their own (NEON, KSPLIT, PLANES, PADGRID) where theirs ranks under it. The one selection
    function of the op. The output is in DRAM where `output_in_dram` says; a matrix product whose input is not in L1
    (the output's placement is then the op's choice) keeps it in L1 when a plan fits, else in DRAM.

    `split` (a name of SPLITS) pins the design, for tests: the call gets that design's plan, or a ValueError naming
    the predicate that fails."""
    from .conv2d import resolve_compute_config
    from .conv2d_program_artifacts import (
        HOST_DRAM,
        HOST_L1_SHARDS,
        HOST_UPLOADS,
        choose_plan,
        geometry_of,
        host_l1_budget,
        l1_budget,
    )

    from . import conv2d_neon
    from .conv2d_padgrid import (
        SPLIT as PADGRID_SPLIT,
        SPLIT_IMAGES as PADGRID_IMAGES_SPLIT,
        choose_padgrid_plan,
        SPLIT_STAIR as PADGRID_STAIR_SPLIT,
        SPLIT_IMAGES_STAIR as PADGRID_IMAGES_STAIR_SPLIT,
        padgrid_choice,
    )

    pinned = _split(split)
    config = resolve_compute_config(compute_config)

    def geometry(host_upload=HOST_DRAM):
        return geometry_of(
            input_tensor,
            in_channels=in_channels,
            out_channels=out_channels,
            batch_size=batch_size,
            input_height=input_height,
            input_width=input_width,
            kernel=tuple(int(k) for k in kernel_size),
            stride=tuple(int(s) for s in stride),
            padding4=padding4(tuple(int(p) for p in padding)),
            dilation=tuple(int(d) for d in dilation),
            fp32_dest_acc_en=config.fp32_dest_acc_en,
            has_bias=bias_tensor is not None,
            host_upload=host_upload,
        )

    # The split PADGRID pinned takes its own plan rule (conv2d_padgrid.choose_padgrid_plan), or refuses the call
    # naming the predicate that failed. Pinned, PADGRID is its plans of whole rounds and PADGRID+IMG its plans of whole
    # images (the rule chooses between the two by PadPlan.limit).
    if pinned in (PADGRID_SPLIT, PADGRID_IMAGES_SPLIT, PADGRID_STAIR_SPLIT, PADGRID_IMAGES_STAIR_SPLIT):
        if on_host(input_tensor):
            raise ValueError(
                f"conv2d: split {pinned} cannot take this call: PADGRID: a row-major input "
                f"height-sharded in L1 (this one is on the host)"
            )
        geo = geometry()
        grid = input_tensor.device().compute_with_storage_grid_size()
        if output_in_dram(
            dict(
                input_tensor=input_tensor,
                weight_tensor=weight_tensor,
                in_channels=in_channels,
                out_channels=out_channels,
                batch_size=batch_size,
                input_height=input_height,
                input_width=input_width,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias_tensor=bias_tensor,
                **others,
            )
        ):
            raise ValueError(f"conv2d: split {pinned} cannot take this call: its output goes to DRAM")
        try:
            return choose_padgrid_plan(
                geo,
                grid.x * grid.y,
                l1_budget(),
                grid.x,
                by_image=pinned in (PADGRID_IMAGES_SPLIT, PADGRID_IMAGES_STAIR_SPLIT),
                stair=pinned in (PADGRID_STAIR_SPLIT, PADGRID_IMAGES_STAIR_SPLIT),
            )
        except NotImplementedError as exc:
            raise ValueError(f"conv2d: split {pinned} cannot take this call: {exc}") from exc
    # The split NEON pinned takes its own plan rule (conv2d_neon.choose_neon_plan), or refuses the call naming the
    # predicate that failed. An input on the host is put in L1 shards of the plan's M groups (host_upload =
    # l1_shards), as WS2D's.
    if pinned == conv2d_neon.SPLIT:
        host = on_host(input_tensor)
        geo = geometry(HOST_L1_SHARDS) if host else geometry()
        target = device if host else input_tensor.device()
        grid = target.compute_with_storage_grid_size()
        if output_in_dram(
            dict(
                input_tensor=input_tensor,
                weight_tensor=weight_tensor,
                in_channels=in_channels,
                out_channels=out_channels,
                batch_size=batch_size,
                input_height=input_height,
                input_width=input_width,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias_tensor=bias_tensor,
                **others,
            )
        ):
            raise ValueError(f"conv2d: split {pinned} cannot take this call: its output goes to DRAM")
        try:
            return conv2d_neon.choose_neon_plan(
                geo, grid.x * grid.y, host_l1_budget(target) if host else l1_budget(), grid.x
            )
        except NotImplementedError as exc:
            raise ValueError(f"conv2d: split {pinned} cannot take this call: {exc}") from exc
    # The split KSPLIT pinned takes its own plan rule (conv2d_ksplit.choose_ksplit_plan), or refuses the call naming
    # the predicate that failed.
    from . import conv2d_ksplit

    def ksplit_call():
        conv_config = others.get("conv_config")
        weight_dtype = config_fields(conv_config)["weights_dtype"] or weight_tensor.dtype
        return dict(
            weight_dtype=weight_dtype,
            shard_layout=geo_shard_layout(conv_config),
            memory_config=others.get("memory_config"),
        )

    if pinned == conv2d_ksplit.SPLIT:
        if not on_host(input_tensor):
            raise ValueError(f"conv2d: split {pinned} cannot take this call: KSPLIT: a row-major input from the host")
        why = conv2d_ksplit.ksplit_call_reason(**ksplit_call())
        if why:
            raise ValueError(f"conv2d: split {pinned} cannot take this call: {why}")
        grid = device.compute_with_storage_grid_size()
        try:
            return conv2d_ksplit.choose_ksplit_plan(geometry(HOST_L1_SHARDS), grid.x, grid.y, host_l1_budget(device))
        except NotImplementedError as exc:
            raise ValueError(f"conv2d: split {pinned} cannot take this call: {exc}") from exc
    # The split PLANES pinned takes its own plan rule (conv2d_planes.choose_planes_plan), or refuses the call naming
    # the predicate that failed.
    from . import conv2d_planes

    def planes_call():
        weight_dtype = config_fields(others.get("conv_config"))["weights_dtype"] or weight_tensor.dtype
        return dict(
            weight_dtype=weight_dtype,
            out_dram=output_in_dram(
                dict(
                    input_tensor=input_tensor,
                    weight_tensor=weight_tensor,
                    in_channels=in_channels,
                    out_channels=out_channels,
                    batch_size=batch_size,
                    input_height=input_height,
                    input_width=input_width,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    bias_tensor=bias_tensor,
                    **others,
                )
            ),
        )

    if pinned == conv2d_planes.SPLIT:
        if not on_host(input_tensor):
            raise ValueError(f"conv2d: split {pinned} cannot take this call: PLANES: a row-major input from the host")
        why = conv2d_planes.planes_call_reason(**planes_call())
        if why:
            raise ValueError(f"conv2d: split {pinned} cannot take this call: {why}")
        grid = device.compute_with_storage_grid_size()
        try:
            return conv2d_planes.choose_planes_plan(geometry(HOST_L1_SHARDS), grid.x, grid.y, host_l1_budget(device))
        except NotImplementedError as exc:
            raise ValueError(f"conv2d: split {pinned} cannot take this call: {exc}") from exc
    pinned_fused = pinned is not None and pinned.endswith("+FUSED2")
    if pinned_fused:
        pinned = pinned[: -len("+FUSED2")]
    pinned_wmc = pinned is not None and pinned.endswith("+WMC")
    pinned_base = pinned[: -len("+WMC")] if pinned_wmc else pinned
    # A pinned split names the window's form too (TAPS, DENSE, or the plain per-tap window of whole tiles)
    pinned_taps = pinned_base is not None and pinned_base.endswith("+TAPS")
    # A host input is put where the rule says (host_upload_of): one geometry for each place it may go, in
    # HOST_UPLOADS' order. A pinned split names the place by its regime: WS2D the L1 shards, BAND DRAM (a tile-layout
    # input is UNBAND in either, and the rule chooses). An input on the device has the one geometry it is found in.
    geos = [geometry(upload) for upload in HOST_UPLOADS] if on_host(input_tensor) else [geometry()]
    if pinned is not None:
        selected = sorted({regime for geo in geos for regime in regimes_of(geo)})
        geos = [geo for geo in geos if pinned_base in regimes_of(geo)]
        if not geos:
            raise ValueError(
                f"conv2d: split {pinned} cannot take this call: its input selects {' or '.join(selected)} "
                f"(UNBAND: tile layout; WS2D: row-major, height-sharded in L1, or on the host and put "
                f"there; BAND: row-major, interleaved in L1 or DRAM, or on the host and put in DRAM; "
                f"DENSE: input channels not a multiple of 32; TAPS: a multiple of 16 that is not)"
            )
    # The window's form: the pinned split's, else the rule's choice (None), unless the weight comes back prepared (an
    # earlier call returned it): its rows say which form laid it out, and the call takes it as it is.
    taps = pinned_taps if pinned is not None else None
    returned = prepared_form(geos[0], weight_tensor)
    if returned is not None:
        if taps is not None and taps != returned:
            raise ValueError(
                f"conv2d: split {pinned} cannot take this call: its weight was prepared "
                f"{'tap-major with padded taps (TAPS)' if returned else 'as dense window rows (DENSE)'}"
            )
        taps = returned
    target = device if on_host(input_tensor) else input_tensor.device()
    grid = target.compute_with_storage_grid_size()
    arguments = dict(
        input_tensor=input_tensor,
        weight_tensor=weight_tensor,
        in_channels=in_channels,
        out_channels=out_channels,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        bias_tensor=bias_tensor,
        **others,
    )
    out_dram = output_in_dram(arguments)
    # WMC: the rule's choice (WEIGHT_MCAST), or the pinned split's: with it, or without it.
    from .conv2d_program_artifacts import WEIGHT_MCAST

    mcast = WEIGHT_MCAST if pinned is None else pinned_wmc

    def plan_for(geo):
        """The plan of the call with its input as `geo` has it: `choose_plan` on the L1 budget of the place
        (host_l1_budget where the op's copy of a host input goes into L1)."""
        budget = host_l1_budget(target) if geo.host_upload == HOST_L1_SHARDS else l1_budget()
        try:
            plan = choose_plan(
                geo,
                grid.x * grid.y,
                budget,
                out_dram=out_dram,
                weight_mcast=mcast,
                grid_x=grid.x,
                fused=None if split is None and PINNED is None else pinned_fused,
                taps=taps,
            )
            if pinned_wmc and not plan.wmc:
                raise ValueError(
                    f"conv2d: split {pinned} cannot take this call: its plan has one M group "
                    f"({plan.g_m} x {plan.g_n}), nothing to multicast the weight to"
                )
            return plan
        except NotImplementedError:
            # A matrix product whose input the caller did not shard in L1 (interleaved, or from the host wherever the
            # op then puts it): the output's placement is the op's choice.
            matmul_off_l1 = (geo.source != "shard" or bool(geo.host_upload)) and is_matmul(
                (None,) * 8 + (kernel_size, stride, padding, dilation),
                {"shard_layout": geo_shard_layout(others.get("conv_config"))},
            )
            if out_dram or not matmul_off_l1:
                raise
            return choose_plan(
                geo,
                grid.x * grid.y,
                budget,
                out_dram=True,
                weight_mcast=mcast,
                grid_x=grid.x,
                fused=None if split is None and PINNED is None else pinned_fused,
                taps=taps,
            )

    try:
        theirs = host_upload_of(geos, plan_for)
    except NotImplementedError as exc:
        if split is not None:
            raise ValueError(str(exc)) from exc
        theirs, refusal = None, exc
    # The rule takes NEON where neon_choice ranks it under the
    # op's own plan, in the place that plan has its input (a host input: the L1 shards, sized by NEON's own M groups);
    # never with a split pinned, nor for an output in DRAM.
    if pinned is None and not out_dram and (theirs is None or not theirs.out_dram):
        place = geos[0] if theirs is None else next(g for g in geos if g.host_upload == theirs.geo.host_upload)
        neon = conv2d_neon.neon_choice(
            place,
            theirs,
            grid.x * grid.y,
            host_l1_budget(target) if place.host_upload == HOST_L1_SHARDS else l1_budget(),
            grid.x,
        )
        # The rule takes KSPLIT where ksplit_choice ranks it under the op's plan as chosen so far (NEON's where the
        # rule took it); only for an input from the host.
        if on_host(input_tensor):
            ks = conv2d_ksplit.ksplit_choice(
                geometry(HOST_L1_SHARDS), neon or theirs, grid.x, grid.y, host_l1_budget(target), **ksplit_call()
            )
            if ks is not None:
                return ks
        if neon is not None:
            return neon
    # The rule takes PLANES where planes_choice ranks it under the op's plan; only for an input from the host whose
    # output is left in DRAM, never with a split pinned.
    if pinned is None and on_host(input_tensor) and out_dram:
        pl = conv2d_planes.planes_choice(
            geometry(HOST_L1_SHARDS), theirs, grid.x, grid.y, host_l1_budget(target), **planes_call()
        )
        if pl is not None:
            return pl
    # The rule takes PADGRID where padgrid_choice says, comparing it with the op's best plan; never with a split
    # pinned, nor for an input on the host or an output in DRAM.
    if pinned is None and not on_host(input_tensor) and not out_dram:
        pad = padgrid_choice(geos[0], theirs, grid.x * grid.y, l1_budget(), grid.x)
        if pad is not None:
            return pad
    if theirs is None:
        raise refusal
    return theirs


def host_upload_of(geos, plan_for):
    """The rule of the knob `host_upload`: where a host input goes, and with it the call's plan. `geos` are
    the call's geometry with its input in each place it may go (HOST_UPLOADS' order: the L1 shards first; one geometry
    for an input on the device), `plan_for(geo)` the plan rule on one of them. The place whose plan has the smaller
    limit (`Plan.unit_limit`, as the rule ranks its units), the L1 shards on a tie. A place for which no plan fits L1
    (rings, band, the input's shard and the output's within the budget on every engaged core: for the L1
    shards, an input too large for the plan's clusters beside what they hold) is out; with none left the call is
    refused with DRAM's reason, the predicate that failed for the place that asks least of L1."""
    plans, refusal = [], None
    for geo in geos:
        try:
            plans.append(plan_for(geo))
        except (NotImplementedError, ValueError) as exc:  # no plan fits; or the pinned split cannot take this place
            refusal = exc
    if not plans:
        raise refusal
    return min(plans, key=lambda plan: plan.unit_limit())


def geo_shard_layout(conv_config):
    return config_fields(conv_config)["shard_layout"]
