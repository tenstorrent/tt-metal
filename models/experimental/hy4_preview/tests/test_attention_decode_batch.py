# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A decode step of attention with the users as rows (tt/attention_decode.py) against the same
step taken one user at a time, on the 8x4 mesh.

tests/test_attention_decode.py holds one user's step to the reference, stage by stage and end to
end. A batch runs the same code with U rows, so what is left to show is that a row of a batch is
that user's own step:

* the rows the step appends to the cache (latent, index key) are the rows a single-user step
  appends, bit for bit, on the chip that owns each user's position;
* a full layer picks the SAME POSITIONS for every user and lists them at the same places: every
  user is scored over its own stripe, masked at its own position;
* the sublayer output of every row is the single-user output, bit for bit.

The batch runs first, over a cache that does not hold the new tokens yet; then every user steps
alone at the same position, which rewrites its row and selects again. Users sit at different
positions (different chips, different rounds, below and above the top-k), in the cache's order, in
another order, and as a part of the cache's users. The stripes hold random rows, different for
every user, so a row read from another user's stripe or a pick made over another user's keys
shows.

After those: the ttnn calls of a full and of a shared layer for 8 users, per user and as a
batch; the same comparison stage by stage (which stage a row first leaves the single-user step
at, were it to); and what ttnn.all_reduce does to one user's values under the shapes a batch gives
them, which is why the absorbed core stacks the users' rows for it.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.reference.indexer import full_layers
from models.experimental.hy4_preview.tests.common import GALAXY_MESH, SC1_HIDDEN_AXIS, pcc
from models.experimental.hy4_preview.tests.test_attention_decode import CONFIGS, ROUND, _Model, _whole, galaxy
from models.experimental.hy4_preview.tt import prefill_bridge
from models.experimental.hy4_preview.tt.attention_decode import begin_decode_step
from models.experimental.hy4_preview.tt.common import MeshPlan
from models.experimental.hy4_preview.tt.kv_cache import INDEX_KEY, LATENT

# The single-user output of a row against the batch's. The arithmetic of a row does not depend on
# the rows next to it, and a row of a batch is the single-user step BIT FOR BIT (asserted), on the
# plain 8x4 mesh and on the mesh the model opens. What that took, and what these tests pin:
# * The list of picks has to be the single-user list, entry by entry. Users whose contexts reach
#   different numbers of stripe rows are therefore selected in groups (TtHy4AttentionDecode.select):
#   scored together over the longest context's rows they get the same picks listed in another
#   order (picks tie in the top-k's bf16 ranking), and the softmax over the list, which runs in
#   bf16, is not exact under a permutation (0.999983 measured on such rows before the groups).
# * An fp32 ttnn.all_reduce is about 1e-3 of the largest value away from the exact sum, and how it
#   rounds follows the tensor's shape: on the torus fabric one user's logits come out differently
#   inside [1, U, heads, K] than alone (2.5e-3 on the logits, one bf16 step on the output), and
#   with a top-k of 64 a batch of 8 takes another path through the all-reduce altogether (2e-4 of
#   the logits on the plain mesh). With the users' rows stacked, [1, 1, U * heads, K], a user's
#   sums are the bits of its own reduce (test_reduce_shapes), which is how the absorbed core
#   reduces them.


class OpCounter:
    """Counts the ttnn operations called while it is open (what the host issues: a composite such
    as an all-reduce is one call)."""

    def __init__(self):
        self.count = 0
        self._saved = []

    def __enter__(self):
        kind = type(ttnn.matmul)
        for module in (ttnn, ttnn.experimental, ttnn.kv_cache):
            for name in dir(module):
                op = getattr(module, name)
                if isinstance(op, kind):
                    self._saved.append((module, name, op))
                    setattr(module, name, self._counting(op))
        return self

    def _counting(self, op):
        def call(*args, **kwargs):
            self.count += 1
            return op(*args, **kwargs)

        return call

    def __exit__(self, *exc):
        for module, name, op in self._saved:
            setattr(module, name, op)
        self._saved = []

    def take(self) -> int:
        count, self.count = self.count, 0
        return count


def _fill(model: _Model, lengths: dict, seed: int, latents: bool = True):
    """Random rows at positions [0, lengths[user]) of every layer's stripes, other rows for every user."""
    g = torch.Generator().manual_seed(seed)
    for n in model.layers:
        for user, length in lengths.items():
            if latents:
                model.cache.write_prefill_host(n, user, latent=torch.randn(length, model.acfg.latent_dim, generator=g))
            if model.types[n] == "full":
                model.cache.write_prefill_host(n, user, index_key=torch.randn(length, model.icfg.head_dim, generator=g))


def _stored_row(model: _Model, layer, kind, user, position):
    """The row the cache holds for ``position`` of ``user``, read from the chip that owns it."""
    chip, slot = int(model.layout.chip(position)), int(model.layout.slot(position))
    first = slot // ttnn.TILE_SIZE * ttnn.TILE_SIZE
    width = model.cache.cfg.width(kind)
    strip = ttnn.slice(
        model.cache.stripe(layer, kind), [user, 0, first, 0], [user + 1, 1, first + ttnn.TILE_SIZE, width]
    )
    return ttnn.to_torch(ttnn.get_device_tensors(strip)[chip]).float()[0, 0, slot - first]


def _step(model: _Model, xs, users, positions, counter=None):
    """One step of ``users`` (one call per layer) on the inputs ``xs[layer]`` [U, hidden]. Returns
    per layer {"out" [U, hidden], "picks" (positions [U, K], valid [U, K]) on a full layer,
    "latent" / "key": the stored row of every user, "calls": ttnn calls of the layer}."""
    plan, single = model.plan, len(users) == 1
    if single:
        step = begin_decode_step(plan, model.cache, model.acfg, positions[0], user=users[0])
    else:
        step = begin_decode_step(plan, model.cache, model.acfg, list(positions), user=list(users))
    out = {}
    for n in model.layers:
        d_x = model.x_up(xs[n])
        if counter is not None:
            counter.take()
        d_out = model.tt[n](d_x, step)
        result = {"calls": counter.take() if counter is not None else None}
        assert tuple(d_out.shape)[:3] == (1, 1, len(users)), tuple(d_out.shape)
        result["out"] = plan.to_torch_hidden_concat(d_out, dim=-1)[0, 0].float()
        assert torch.isfinite(result["out"]).all()
        full = model.types[n] == "full"
        if full:
            picks = model.index_cache.picks(n)
            result["picks"] = (_whole(picks.positions)[0, 0].round().long(), _whole(picks.valid)[0, 0] > 0.5)
        result["latent"] = [_stored_row(model, n, LATENT, u, p) for u, p in zip(users, positions)]
        if full:
            result["key"] = [_stored_row(model, n, INDEX_KEY, u, p) for u, p in zip(users, positions)]
        out[n] = result
    step.end()
    return out


def _compare(model: _Model, users, positions, label, seed, outputs=True):
    """The batch's step, then every user's own, at the same positions; returns a summary dict."""
    users, positions = list(users), list(positions)
    xs = model.inputs(len(users), seed)
    batch = _step(model, xs, users, positions)
    k = model.icfg.topk
    summary = {"picks_equal_in_order": True, "outputs_bit_equal": True, "rows_bit_equal": True}
    for row, (user, position) in enumerate(zip(users, positions)):
        alone = _step(model, {n: x[row : row + 1] for n, x in xs.items()}, [user], [position])
        for n in model.layers:
            what = f"{label} L{n} user {user} P{position}"
            b, a = batch[n], alone[n]
            if "picks" in b:
                b_pos, b_valid = b["picks"][0][row], b["picks"][1][row]
                a_pos, a_valid = a["picks"][0][0], a["picks"][1][0]
                want = min(k, position + 1)
                assert int(b_valid.sum()) == int(a_valid.sum()) == want, (
                    f"{what}: {int(b_valid.sum())} valid picks in the batch, {int(a_valid.sum())} alone, "
                    f"expected {want}"
                )
                b_ids, a_ids = b_pos[b_valid], a_pos[a_valid]
                assert b_ids.unique().numel() == want, f"{what}: the batch picked a position twice"
                differ = set(b_ids.tolist()) ^ set(a_ids.tolist())
                assert not differ, (
                    f"{what}: the batch's picks are not the single-user picks: {len(differ)} ids differ, "
                    f"first {sorted(differ)[:6]}"
                )
                in_order = torch.equal(b_valid, a_valid) and torch.equal(b_ids, a_ids)
                summary["picks_equal_in_order"] &= in_order
                assert in_order, f"{what}: the batch lists its picks in another order than the single-user step"
                logger.info(f"{what}: {want} picks, the single-user step's, listed at the same places")
            for kind in ("latent", "key"):
                if kind in b:
                    stored_b, stored_a = b[kind][row], a[kind][0]
                    assert stored_b.abs().max() > 0, f"{what}: the batch wrote no {kind} row"
                    equal = torch.equal(stored_b, stored_a)
                    summary["rows_bit_equal"] &= equal
                    assert equal, f"{what}: the stored {kind} row is not the row the single-user step stores"
            if outputs:
                o_b, o_a = b["out"][row], a["out"][0]
                equal = torch.equal(o_b, o_a)
                summary["outputs_bit_equal"] &= equal
                score = pcc(o_a, o_b)
                logger.info(
                    f"{what} batch row against the single-user step: pcc={score:.6f} | "
                    f"max|Δ|={(o_a - o_b).abs().max().item():.2e}{' (bit-equal)' if equal else ''}"
                )
                assert equal, f"{what}: the batch's row is not the single-user row (pcc={score:.6f})"
    logger.info(f"BATCH {label} users {users} at {positions}: {summary}")
    return summary


# id -> (config, dtype, users the cache holds, [(users of a step, their positions)])
CASES = {
    # every user of the cache, in order. Positions below a block, below and at the top-k, across the
    # first round, in the second and third rounds: three groups of stripe lengths in one step.
    "top64-8users": ("narrow-top64", "bfp8", 8, [(range(8), [40, 300, 2047, 3000, 4095, 4096, 5000, 8000])]),
    "narrow-8users": ("narrow", "bfp8", 8, [(range(8), [40, 300, 2047, 2048, 4095, 4096, 5000, 8000])]),
    "full-width-8users": ("full-width", "bfp8", 8, [(range(8), [2500, 300, 2047, 3000, 4095, 4096, 5000, 8000])]),
    # a part of the cache's users: in another order, a run of neighbours, and one user
    "narrow-some-users": (
        "narrow",
        "bf16",
        4,
        [((2, 0), [3000, 5000]), ((1, 2), [300, 3001]), ((3, 1, 0), [6000, 301, 5001]), ((3,), [6001])],
    ),
    "top64-some-users": ("narrow-top64", "bfp8", 4, [((2, 0), [3000, 5000]), ((1, 2, 3), [300, 3001, 7000])]),
}


# The mesh as the model opens it (the prefill stack's torus fabric and payload, an L1_SMALL region)
model_mesh = pytest.mark.parametrize(
    "device_params, mesh_device", [(prefill_bridge.device_params(), GALAXY_MESH)], indirect=True, ids=["8x4-torus"]
)


@galaxy
@pytest.mark.parametrize("core", ["absorb", "expand"])
@pytest.mark.parametrize("case", list(CASES))
def test_batch_is_every_users_own_step(mesh_device, case, core):
    if core == "expand" and case != "narrow-some-users":
        pytest.skip("the expanded core runs the users one after the other: one case covers it")
    _every_users_own_step(mesh_device, case, core)


@model_mesh
@pytest.mark.parametrize("case", ["full-width-8users", "narrow-some-users", "top64-8users"])
def test_batch_is_every_users_own_step_on_the_model_mesh(mesh_device, case):
    """The same on the mesh the model runs on, where the collectives go round a torus."""
    _every_users_own_step(mesh_device, case, "absorb")


def _every_users_own_step(mesh_device, case, core):
    config, dtype, max_users, batches = CASES[case]
    plan = MeshPlan(mesh_device, hidden_axis=SC1_HIDDEN_AXIS)
    highest = max(max(positions) for _, positions in batches)
    model = _Model(
        plan,
        CONFIGS[config],
        dtype,
        max_context=highest + ROUND,
        types=full_layers(3),
        core=core,
        max_users=max_users,
        record=False,
    )
    lengths = {}
    for users, positions in batches:
        for user, position in zip(users, positions):
            lengths[user] = max(lengths.get(user, 0), position)
    _fill(model, lengths, seed=61)
    for index, (users, positions) in enumerate(batches):
        _compare(model, users, positions, f"batch {case} {core}", seed=62 + index)
    model.cache.deallocate()


@model_mesh
def test_batch_scoring_the_whole_stripe(mesh_device):
    """``score_whole_stripe``: every user is scored over every row of its stripe, in one scoring for
    the batch whatever the users' context lengths (no shape of the step follows a position). The
    batch is then every user's own step WITH THE SAME SETTING, bit for bit, and against the default
    (each user over the rows its own context reaches) the picks are the same positions, listed in
    another order where they tie."""
    config, dtype, max_users, batches = CASES["narrow-8users"]
    users, positions = list(batches[0][0]), list(batches[0][1])
    plan = MeshPlan(mesh_device, hidden_axis=SC1_HIDDEN_AXIS)
    model = _Model(
        plan,
        CONFIGS[config],
        dtype,
        max_context=max(positions) + ROUND,
        types=full_layers(3),
        max_users=max_users,
        record=False,
    )
    _fill(model, dict(zip(users, positions)), seed=61)
    xs = model.inputs(len(users), seed=62)
    default = _step(model, xs, users, positions)  # in groups, over the rows each context reaches
    for tt in model.tt.values():
        tt.score_whole_stripe = True
    _compare(model, users, positions, "batch narrow-8users whole stripe", seed=62)
    whole = _step(model, xs, users, positions)
    reordered = 0
    for n in model.layers:
        if "picks" not in whole[n]:
            continue
        for row, (user, position) in enumerate(zip(users, positions)):
            (w_pos, w_valid), (d_pos, d_valid) = (
                (picks[0][row], picks[1][row]) for picks in (whole[n]["picks"], default[n]["picks"])
            )
            differ = set(w_pos[w_valid].tolist()) ^ set(d_pos[d_valid].tolist())
            assert not differ, f"L{n} user {user} P{position}: the whole stripe gives {len(differ) // 2} other picks"
            reordered += not torch.equal(w_pos[w_valid], d_pos[d_valid])
    logger.info(
        f"BATCH whole stripe against each user's own rows: the same picks for every user on every full layer; "
        f"listed in another order on {reordered} of them"
    )
    model.cache.deallocate()


@galaxy
@pytest.mark.parametrize("head_sum", ["matmul", "fp32"], ids=["matmul-sum", "fp32-sum"])
def test_batch_picks_with_a_local_top_k(mesh_device, head_sum):
    """Stripes longer than the top-k (2304 rows per chip at 70,000 positions): every chip's local
    top-2048 runs on a row per user, with users far apart in their contexts."""
    plan = MeshPlan(mesh_device, hidden_axis=SC1_HIDDEN_AXIS)
    users, positions = [0, 1, 2], [70000, 66000, 3000]
    model = _Model(
        plan,
        CONFIGS["narrow"],
        "bfp8",
        max_context=70000 + ROUND,
        types=full_layers(3),
        max_users=3,
        head_sum=head_sum,
        record=False,
    )
    _fill(model, dict(zip(users, positions)), seed=71)
    _compare(model, users, positions, f"batch narrow 70K {head_sum} sum", seed=72)
    model.cache.deallocate()


@galaxy
def test_batch_picks_at_one_million(mesh_device):
    """8 users at the end of one-million-position stripes (32,768 rows per chip) at Hy4's widths:
    the batch's picks are every user's own. Only the index keys are filled (the latents stay zero),
    so this checks the selection and the appended rows; it runs alone."""
    plan = MeshPlan(mesh_device, hidden_axis=SC1_HIDDEN_AXIS)
    count, capacity = 8, 1 << 20
    model = _Model(
        plan,
        CONFIGS["full-width"],
        "bfp8",
        max_context=capacity,
        types=full_layers(3),
        layers=(1, 2),
        max_users=count,
        head_sum="fp32",
        record=False,
    )
    assert model.cache.cfg.slots == 32768
    positions = [capacity - 64 - 4096 * user for user in range(count)]
    g = torch.Generator().manual_seed(81)
    keys = torch.randn(capacity, model.icfg.head_dim, generator=g)
    for user in range(count):  # the same rows moved by a few thousand positions per user
        model.cache.write_prefill_host(
            1, user, index_key=torch.roll(keys, 1009 * (user + 1), dims=0)[: positions[user]]
        )
    del keys
    _compare(model, range(count), positions, "batch full-width one million", seed=82, outputs=False)
    model.cache.deallocate()


@galaxy
def test_batch_ttnn_calls(mesh_device):
    """The ttnn calls an attention sublayer issues for 8 users, as 8 single-user steps and as one
    batch, on a full layer and on the shared layer above it (Hy4's widths, 8-user cache)."""
    plan = MeshPlan(mesh_device, hidden_axis=SC1_HIDDEN_AXIS)
    count, context = 8, 5000
    model = _Model(
        plan,
        CONFIGS["full-width"],
        "bfp8",
        max_context=context + ROUND,
        types=full_layers(3),
        layers=(1, 2),
        max_users=count,
        head_sum="fp32",
        record=False,
    )
    _fill(model, {user: context for user in range(count)}, seed=91)
    xs = model.inputs(count, seed=92)
    users, positions = list(range(count)), [context] * count
    _step(model, xs, users, positions)  # builds the tables that are made on first use
    for row, user in enumerate(users):
        _step(model, {n: x[row : row + 1] for n, x in xs.items()}, [user], [context])
    with OpCounter() as counter:
        batch = _step(model, xs, users, [context + 1] * count, counter=counter)
        alone = [
            _step(model, {n: x[row : row + 1] for n, x in xs.items()}, [user], [context + 2], counter=counter)
            for row, user in enumerate(users)
        ]
    for n in model.layers:
        per_user = [a[n]["calls"] for a in alone]
        logger.info(
            f"MEASURED ttnn calls of the attention sublayer, {model.types[n]} layer, {count} users: "
            f"{sum(per_user)} as {count} single-user steps ({per_user[0]} each), {batch[n]['calls']} as one batch"
        )
        assert batch[n]["calls"] < sum(per_user)
    model.cache.deallocate()


def _stages(model: _Model, layer, x, users, positions):
    """One step of ``users`` through ``layer`` stage by stage; every stage on the host with the users
    on the first dim."""
    plan, tt = model.plan, model.tt[layer]
    U = len(users)
    if U == 1:
        step = begin_decode_step(plan, model.cache, model.acfg, positions[0], user=users[0])
    else:
        step = begin_decode_step(plan, model.cache, model.acfg, list(positions), user=list(users))
    d_x = model.x_up(x)
    out = {}
    q_resid, index_q, index_w = tt.new_token(d_x, step)
    out["q_resid"] = _whole(q_resid)[0, 0]  # [U, q_lora]
    selection = tt.selection(step, index_q, index_w)
    out["positions"] = _whole(selection.picks.positions)[0, 0]  # [U, K]
    out["valid"] = _whole(selection.picks.valid)[0, 0]
    out["mask"] = _whole(selection.mask)[0, :, 0]  # [U, K]
    selected = tt.selected_rows(selection)
    out["selected"] = _whole(selected)[0]  # [U, K, latent]
    q, gate = tt.query_gate(d_x, q_resid)
    out["gate"] = plan.to_torch_head_concat(gate, dim=-1)[0, 0].float()  # [U, H * v]
    q = tt.attention.queries(q, step.cos, step.sin)
    out["q"] = plan.to_torch_head_concat(q, dim=1)[0].float().transpose(0, 1)  # [U, H, qk]
    logits, k_slice = tt.absorbed_logits(q, selected, selection.mask)
    out["logits"] = plan.to_torch_head_concat(logits, dim=2)[0].float()  # [U, H, K]
    combined = ttnn.typecast(ttnn.concat([logits, tt._sinks(U)], dim=-1), tt.attention.dtype)
    out["probs"] = plan.to_torch_head_concat(ttnn.softmax(combined, dim=-1), dim=2)[0].float()  # [U, H, K + 1]
    ctx = ttnn.matmul(
        ttnn.slice(ttnn.softmax(combined, dim=-1), [0, 0, 0, 0], [1, U, tt.heads, selected.shape[-2]]),
        k_slice,
        compute_kernel_config=tt.attention.core_ckc,
    )
    out["ctx"] = torch.stack(
        [ttnn.to_torch(t).float()[0] for t in ttnn.get_device_tensors(ctx)], dim=1
    )  # [U, chips, h, in]
    attn = tt.absorbed_core(q, selected, selection.mask)
    out["attn"] = plan.to_torch_head_concat(attn, dim=1)[0].float().transpose(0, 1)  # [U, H, v]
    d_out = tt.attention.output(attn, gate)
    out["out"] = plan.to_torch_hidden_concat(d_out, dim=-1)[0, 0].float()  # [U, hidden]
    step.end()
    return out


@galaxy
@pytest.mark.parametrize("case", ["top64-8users", "narrow-8users", "full-width-8users"])
def test_batch_stage_by_stage(mesh_device, case):
    """Where a row of a batch first leaves the single-user step: every stage of a full layer (the
    absorbed core) for the batch and for each user alone, compared bit for bit. Logged per stage;
    the stages before the selection, and the picks, must be equal."""
    _stage_by_stage(mesh_device, case)


@model_mesh
@pytest.mark.parametrize("case", ["full-width-8users"])
def test_batch_stage_by_stage_on_the_model_mesh(mesh_device, case):
    """The same on the mesh the model runs on."""
    _stage_by_stage(mesh_device, case)


def _stage_by_stage(mesh_device, case):
    config, dtype, max_users, batches = CASES[case]
    users, positions = list(batches[0][0]), list(batches[0][1])
    plan = MeshPlan(mesh_device, hidden_axis=SC1_HIDDEN_AXIS)
    model = _Model(
        plan,
        CONFIGS[config],
        dtype,
        max_context=max(positions) + ROUND,
        types=full_layers(3),
        layers=(0,),
        max_users=max_users,
        record=False,
    )
    _fill(model, dict(zip(users, positions)), seed=61)
    x = model.inputs(len(users), seed=62)[0]
    batch = _stages(model, 0, x, users, positions)
    for row, (user, position) in enumerate(zip(users, positions)):
        alone = _stages(model, 0, x[row : row + 1], [user], [position])
        line, first = [], None
        for stage, value in batch.items():
            b, a = value[row], alone[stage][0]
            equal = torch.equal(b, a)
            if not equal and first is None:
                first = stage
            line.append(f"{stage} {'=' if equal else f'max|Δ|={(a - b).abs().max().item():.2e}'}")
        valid = alone["valid"][0] > 0.5
        same_ids = set(batch["positions"][row][batch["valid"][row] > 0.5].tolist()) == set(
            alone["positions"][0][valid].tolist()
        )
        logger.info(f"STAGES {case} user {user} P{position}: first difference at {first}; " + ", ".join(line))
        assert torch.equal(batch["q_resid"][row], alone["q_resid"][0]), f"user {user}: q_resid differs"
        assert same_ids, f"user {user}: the batch's picks are not the single-user picks"
    model.cache.deallocate()


def _per_chip_up(mesh_device, per_chip: torch.Tensor, dtype):
    """per_chip[c] (4D) on chip c, chips row-major."""
    shards = [ttnn.from_torch(per_chip[c].contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT) for c in range(32)]
    return ttnn.to_device(ttnn.from_host_shards(shards, mesh_device.shape), mesh_device)


def _reduce_shapes(mesh_device, label):
    """ttnn.all_reduce over the hidden axis of the same values under the shapes a single-user step
    and a batch give them: is a user's result the same bits whatever the tensor around it?

    The absorbed core sums two fp32 tensors over the 4 chips of the hidden axis: the logits,
    [1, 1, heads, K] for one user and [1, U, heads, K] for a batch, and the output, [1, 1, heads, v]
    for one user and [1, heads, U, v] for a batch. Each is compared with one user's own reduce, and
    with the exact sum (float64 on the host): how far an fp32 all_reduce is from exact, and whether
    two shapes round alike."""
    plan = MeshPlan(mesh_device, hidden_axis=SC1_HIDDEN_AXIS)
    U, h = 8, 8
    g = torch.Generator().manual_seed(17)

    def reduce(per_chip):
        out = plan.all_reduce(_per_chip_up(mesh_device, per_chip, ttnn.float32), plan.hidden_axis)
        return torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)])  # [chips, ...]

    def report(what, got, exact, single):
        """got / single: [chips, h, W] one user's result under two shapes; exact: [chips, h, W] float64."""
        error = (got.double() - exact).abs().max().item() / exact.abs().max().item()
        same = torch.equal(got, single)
        logger.info(
            f"REDUCE {label} {what}: against the user's own reduce "
            + ("bit-equal" if same else f"max|Δ|={(got - single).abs().max().item():.2e}")
            + f"; furthest from the exact sum {error:.2e} of the largest value"
        )
        return same

    results = {}
    for name, W in (("logits", 2048), ("output", 256)):
        data = torch.randn(32, U, h, W, generator=g)  # chip, user, head, width
        # the exact sum over the 4 chips of each mesh row, on every chip of that row
        exact = data.double().reshape(8, 4, U, h, W).sum(1, keepdim=True).expand(8, 4, U, h, W).reshape(32, U, h, W)
        for user in (0, 3, 7):
            single = reduce(data[:, user].reshape(32, 1, 1, h, W))[:, 0, 0]  # [chips, h, W]
            report(f"{name} user {user} alone [1,1,{h},{W}]", single, exact[:, user], single)
            if user == 0:
                again = reduce(data[:, user].reshape(32, 1, 1, h, W))[:, 0, 0]
                results[f"{name} repeatable"] = report(f"{name} user 0 alone, again", again, exact[:, user], single)
            shapes = {
                f"users as batches [1,{U},{h},{W}]": reduce(data.reshape(32, 1, U, h, W))[:, 0, user],
                f"heads as batches [1,{h},{U},{W}]": reduce(data.transpose(1, 2).reshape(32, 1, h, U, W))[
                    :, 0, :, user
                ],
                f"rows stacked [1,1,{U * h},{W}]": reduce(data.reshape(32, 1, 1, U * h, W))[
                    :, 0, 0, user * h : (user + 1) * h
                ],
            }
            for shape, got in shapes.items():
                same = report(f"{name} user {user} in {shape}", got, exact[:, user], single)
                results[f"{name} {shape}"] = results.get(f"{name} {shape}", True) and same
    logger.info(f"REDUCE {label} bit-equal to one user's own reduce: {results}")
    return results


@galaxy
def test_reduce_shapes(mesh_device):
    _reduce_shapes(mesh_device, "8x4 mesh")


@model_mesh
def test_reduce_shapes_on_the_model_mesh(mesh_device):
    _reduce_shapes(mesh_device, "8x4 torus (the model's mesh)")
