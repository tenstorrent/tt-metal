# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The MTP head on device: drafts the token after next for speculative decoding (tt/spec_verify.py).

The checkpoint's mtp.* weights in the reading perf/mtp_acceptance.py confirmed on 48-layer Galaxy transcripts
(tests/mtp_reference.py "per_stream": 84% of the drafts of generated tokens equal the greedy token, under 50% for the
other readings). For the main model's final residual h at position t (four streams, before its mixer) and the token
at t + 1:
    e = fc_embedding(rmsnorm(embed(token t + 1)) * (1 + w_e))                        [N, H]
    s = fc_hidden(rmsnorm(h_s) * (1 + w_h,s)) for each stream s of h                 [N, 4H]
    x = s + e on every stream
then one decoder layer (full attention with its QSA indexer and KV cache, MoE, hyper-connections: the model's own
layer structure, mtp.layers.0.*), the MTP hyper-connection mixer and the model's lm_head: the logits of token t + 2.

Position t of an MTP pair is the position of h, so the head runs on the main model's passes: its decoder layer takes the
same pass (SlotPass for a prefill chunk or a decode step, spec_verify.VerifyPass for a verify step) as the main layers,
with the pass's token ids shifted by one. On a verify pass its QSA block sum goes into prefix slots as the main
attention layers' (P4; the KV rows of rejected inputs are rewritten by the next pass); without them it rolls back with
the main model's state (rollback name "mtp").

Chained drafts (plan S5, MtpChain): draft 1 comes from the head on the verify pass (or the first draft after a
prefill); draft d = 2..k from a one-row decode pass of the head alone at position (draft 1's) + d - 1 on its own output
residual of draft d - 1 (the decoder layer's output, before the MTP mixer) and the embedding of draft d - 1's token, as
tests/mtp_reference.chained_draft_logits. Each depth is the same program (one trace per QSA width, reused at every
depth): its input residual comes through one exact one-hot select over [the head's rows of the verify pass; the last
depth's residual] (row a of the verify pass at depth 2, the previous depth's residual after). The chain writes the
head's KV rows and closes its QSA blocks at positions the next verify pass writes again, in order, before any query
reads them (as rejected inputs); the head's running block sum is settled from its selected slot before the chain and
put back after it.
"""

import torch

import ttnn
from models.demos.qwen38_flash_next.tt.decoder_layer import Qwen38FlashNextDecoderLayer
from models.demos.qwen38_flash_next.tt.hyper_connection import HyperConnection, expand_streams
from models.demos.qwen38_flash_next.tt.matmul_configs import call_program_config
from models.demos.qwen38_flash_next.tt.moe import COMPUTE_HIFI4

MTP_ROLLBACK_NAME = "mtp"


def mtp_layer_index(args):
    """The layer index the MTP decoder layer is built as: the model's last attention layer, so it gets the attention
    layer type (args.attention_type_list) and no PLE."""
    return max(i for i, t in enumerate(args.attention_type_list) if t != "linear_attention")


def fuse_compute_config(args):
    """The compute config of the fuse's rms_norms and fc linears: HiFi4 with fp32 accumulation with
    args.mtp_fuse_hifi4 (QWEN38_MTP_FUSE_HIFI4, on by default, tt/run_config.py), else None (ttnn's defaults:
    rms_norm HiFi4 without fp32 accumulation, a bf16 linear HiFi2 with bf16 partial sums). Args without the field (built
    outside RunConfig) take the default."""
    return COMPUTE_HIFI4 if getattr(args, "mtp_fuse_hifi4", True) else None


class Qwen38MtpHead:
    def __init__(self, model, sd, cache_dir=None):
        """model: the Qwen38FlashNextModel whose embedding and lm_head the head shares; sd: the checkpoint's MTP view
        (checkpoint.mtp(): fc_*, pre_fc_norm_*, layers.0.*, hyper_connection_mixer.*); cache_dir: device-weight cache
        directory of the head."""
        assert len(sd), "the checkpoint has no MTP head (mtp.* tensors)"
        self.model = model
        mesh, args = model.mesh, model.args
        self.dim, self.hc_count = args.dim, args.hc_count
        self.eps = args.norm_eps
        self.fuse_compute = fuse_compute_config(args)  # None: ttnn's default arithmetic
        # The fc projections on matmul_configs DECODE_CONFIGS["mtp_fc"] at one tile row (model.mtp_fc_config,
        # QWEN38_MTP_FC_CONFIG); otherwise, and at more rows, ttnn's default program.
        self.fc_config = bool(getattr(model, "mtp_fc_config", False))
        self.grid = mesh.compute_with_storage_grid_size()

        def put(name, t, dtype=ttnn.bfloat16):
            return ttnn.as_tensor(
                t.to(torch.bfloat16).contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                cache_file_name=None if cache_dir is None else str(cache_dir / name),
            )

        # The norms' zero-centred weights as their scales (1 + w), and the projections as [H_in, H_out].
        self.norm_embedding = put(
            "norm_embedding", (1.0 + sd["pre_fc_norm_embedding.weight"].float())[None, None, None]
        )
        self.norm_hidden = put("norm_hidden", (1.0 + sd["pre_fc_norm_hidden.weight"].float())[None, None, None])
        self.fc_embedding = put("fc_embedding", sd["fc_embedding.weight"].T[None, None])
        self.fc_hidden = put("fc_hidden", sd["fc_hidden.weight"].T[None, None])
        attention = next((layer for layer in model.layers if not layer.is_linear), None)
        self.layer = Qwen38FlashNextDecoderLayer(
            mesh,
            args,
            sd.sub("layers.0."),
            mtp_layer_index(args),
            model.tt_ccl,
            cache_dir=None if cache_dir is None else cache_dir / "layers.0",
            indexer_cfg=None if attention is None else attention.attention.indexer.cfg,
            slot_users=model.cols if model.slots is not None else None,
            async_tp_reducer=model.async_tp_reducer,
            max_tokens_per_row=model.prefill_chunk * (model.cols if model.slots is not None else 1),
            fabric2d_buffers=model.fabric2d_buffers,
        )
        self.layer.rollback_name = MTP_ROLLBACK_NAME
        self.mixer = HyperConnection(
            mesh,
            args.dim,
            args.hc_count,
            args.hc_lowrank,
            sd.sub("hyper_connection_mixer."),
            eps=args.norm_eps,
            combine=False,
            cache_dir=None if cache_dir is None else cache_dir / "hyper_connection_mixer",
        )

    def fuse(self, h, tokens, ids=None):
        """The MTP residual: h [1, 1, N, 4H] (the main model's final residual of N rows), tokens [rows, N] host ids of
        the token after each row's (ids: the same on device) -> [1, 1, N, 4H]."""
        n, H, hc = h.shape[-2], self.dim, self.hc_count
        compute = self.fuse_compute
        emb = self.model.embed_tokens(tokens, ids)  # [1, 1, N, H]
        normed = ttnn.rms_norm(emb, epsilon=self.eps, compute_kernel_config=compute)
        ttnn.deallocate(emb)
        scaled = ttnn.multiply(normed, self.norm_embedding)
        ttnn.deallocate(normed)
        e = self._fc(scaled, self.fc_embedding)
        ttnn.deallocate(scaled)
        # Per-stream norm: the streams of a row as rows of H ([N, 4H] -> [4N, H]), normed, scaled by their own weights.
        streams = ttnn.reshape(h, (1, 1, n * hc, H))
        normed = ttnn.rms_norm(streams, epsilon=self.eps, compute_kernel_config=compute)
        ttnn.deallocate(streams)
        normed = ttnn.reshape(normed, (1, 1, n, hc * H))
        scaled = ttnn.multiply(normed, self.norm_hidden)
        ttnn.deallocate(normed)
        s = self._fc(ttnn.reshape(scaled, (1, 1, n * hc, H)), self.fc_hidden)  # fc_hidden on every stream
        ttnn.deallocate(scaled)
        s = ttnn.reshape(s, (1, 1, n, hc * H))
        e4 = expand_streams(e, hc)  # the embedding term on every stream
        ttnn.deallocate(e)
        x = ttnn.add(s, e4)
        ttnn.deallocate(s)
        ttnn.deallocate(e4)
        return x

    def _fc(self, x, w):
        """One fuse projection x [1, 1, M, H] x w [H, H] (fuse_compute arithmetic), on the mtp_fc program config when
        fc_config is on and M is one tile row."""
        config = call_program_config(self.fc_config, "mtp_fc", x, w, self.grid)
        return ttnn.linear(x, w, program_config=config, compute_kernel_config=self.fuse_compute)

    def forward(self, h, tokens, slots, ids=None, residual_out=None):
        """The MTP hidden state [1, 1, N, H] (the lm_head input) of the pass `slots` (the main layers' SlotPass or
        VerifyPass, whose positions are h's): fuse, the MTP decoder layer, the MTP mixer. residual_out: a [1, 1, N, 4H]
        tensor that takes the decoder layer's output (the hidden input of a chained draft, MtpChain), in place."""
        x = self.fuse(h, tokens, ids)
        out = self.layer.forward(x, mode=slots.mode, slots=slots)
        ttnn.deallocate(x)
        mixed = self.mixer.mix(out)
        if residual_out is not None:
            ttnn.copy(out, residual_out)
        ttnn.deallocate(out)
        return mixed

    def prefill_split(self, h, tokens, ids, step, chunk_size, rope):
        """The head's prompt pass inside a row-split prefill step (Qwen38FlashNextModel._prefill_split_step): its
        decoder layer on the step as the main attention layers run it (split=step: every row's part of the prompt, the
        K / V and indexer keys of all rows written to every chip's caches), so the user's chip ends with the head's KV
        and QSA state over the prompt, as after a slot prefill's MTP pass (_mtp_prefill_pass). h: the main layers'
        output [1, 1, C, 4H] (row r: its chunk; kept); tokens / ids: the next token of each position, host [rows, C]
        and on device (RowSplitStep.mtp_row_ids); chunk_size / rope: as the main layers' forward (the step's (cos, sin)
        and full-head tables). Nothing is returned: the head's logits are not needed (the first draft comes from the
        verify steps)."""
        x = self.fuse(h, tokens, ids)
        out = self.layer.forward(x, mode="prefill", chunk_size=chunk_size, split=step, **rope)
        ttnn.deallocate(x)
        ttnn.deallocate(out)

    def logits(self, h, tokens, slots, ids=None, residual_out=None):
        """forward, then the model's lm_head -> device logits (vocab sharded over each row's columns): row t's are
        the drafts of token t + 2."""
        mixed = self.forward(h, tokens, slots, ids, residual_out)
        logits = self.model.lm_head_logits(mixed)
        ttnn.deallocate(mixed)
        return logits


# ------------------------------------------------------------------------------------- chained drafts (S5)
def chain_depths(k):
    """The draft depths a chain runs after draft 1: 2 .. k."""
    return range(2, k + 1)


def chain_activity(active, limits, k):
    """active bool [rows, cols] (the users that got draft 1), limits int [rows, cols] (the most drafts each may take
    in its next step) -> bool [k - 1, rows, cols]: entry d - 2 is whether the user runs depth d (a user past its limit
    does not: its KV row is skipped and its block sum held, DecodeKeep)."""
    active = torch.as_tensor(active, dtype=torch.bool)
    limits = torch.as_tensor(limits, dtype=torch.long)
    return torch.stack([active & (limits >= d) for d in chain_depths(k)]) if k > 1 else torch.zeros(0, *active.shape)


def chain_source_rows(kept, cols, k, from_verify):
    """The source row of each user's input residual at a depth (MtpChain.select): row (kept - 1) * cols + c of the
    head's verify-pass rows (depth 2 after a verify step: the residual of the pair after the user's last kept input),
    else row (k + 1) * cols + c, the chain's residual (the previous depth's, or the first draft's after a prefill).
    kept int [rows, cols] (1 .. k + 1) -> int64 [rows, cols]."""
    kept = torch.as_tensor(kept, dtype=torch.long)
    users = torch.arange(cols)[None, :]
    if from_verify:
        assert bool(((kept >= 1) & (kept <= k + 1)).all()), f"kept {kept.tolist()} outside 1 .. {k + 1}"
        return (kept - 1) * cols + users
    return torch.full_like(kept, (k + 1) * cols) + users


def chain_select_host(source, cols, k):
    """source int [rows, cols] (chain_source_rows) -> one-hot [rows, cols, 1, 1, cols, (k + 2) * cols] (chip (r, c):
    mesh row r's): row c picks source row source[r, c] of [verify rows; chain residual]."""
    rows = source.shape[0]
    select = torch.zeros(rows, cols, (k + 2) * cols)
    select[torch.arange(rows)[:, None], torch.arange(cols)[None, :], source] = 1.0
    return select[:, None, None, None].expand(rows, cols, 1, 1, cols, (k + 2) * cols).contiguous()


def run_chain(first, active, limits, k, depth_step):
    """The host loop of a chain: first int [rows, cols] (draft 1 of every user), active, limits as chain_activity,
    depth_step(depth, tokens, takes) -> the depth's drafts int [rows, cols] (tokens: the previous depth's drafts, the
    pass's input tokens; takes: chain_activity's entry; the device pass at depth d runs at the users' position + d - 2,
    MtpChain) -> drafts int64 [rows, cols, k]: depth d in d - 1, repeated from the last depth a user ran past its
    limit (never taken: SpeculativeBatch.verify_inputs cuts each user's drafts at its limit)."""
    first = torch.as_tensor(first, dtype=torch.long)
    drafts = first[..., None].repeat(1, 1, k)
    takes = chain_activity(active, limits, k)
    for d in chain_depths(k):
        if not takes[d - 2].any():
            break
        tokens = drafts[..., d - 2]
        out = torch.as_tensor(depth_step(d, tokens, takes[d - 2]), dtype=torch.long)
        drafts[..., d - 1] = torch.where(takes[d - 2], out, tokens)
        drafts[..., d:] = drafts[..., d - 1 : d]
    return drafts


def run_chain_deferred(first, active, limits, k, enqueue, collect):
    """run_chain with the depths fed on device: enqueue(depth, takes) launches depth d (its input tokens are the
    previous depth's drafts already on device: depth 2's are `first`, which the caller has put there), collect(depths)
    -> the drafts [rows, cols] of each enqueued depth, read once after the last one. Assembles the same drafts as
    run_chain given the same per-depth device drafts: a user that takes depth d took every earlier depth
    (chain_activity is monotone), so its device input at d is its own previous draft; the others do not run.
    -> drafts int64 [rows, cols, k]."""
    first = torch.as_tensor(first, dtype=torch.long)
    takes = chain_activity(active, limits, k)
    depths = []
    for d in chain_depths(k):
        if not takes[d - 2].any():
            break
        enqueue(d, takes[d - 2])
        depths.append(d)
    outs = collect(depths) if depths else []
    assert len(outs) == len(depths), f"{len(outs)} drafts read for depths {depths}"
    drafts = first[..., None].repeat(1, 1, k)
    for d, out in zip(depths, outs):
        tokens = drafts[..., d - 2]
        drafts[..., d - 1] = torch.where(takes[d - 2], torch.as_tensor(out, dtype=torch.long), tokens)
        drafts[..., d:] = drafts[..., d - 1 : d]
    return drafts


class MtpChain:
    """The device tensors of chained drafts for verify steps of k drafts (Qwen38FlashNextModel.prepare_mtp_chain):
    rows [1, 1, (k + 1) * cols, 4H] (the head's decoder-layer output of the verify pass, written by mtp_verify_device),
    the model's chain residual [1, 1, cols, 4H] (shared by every k: the first draft and each depth write it), the
    one-hot select [1, 1, cols, (k + 2) * cols] bf16 (host-written per depth, chain_select_host), and a copy of the
    head's running block sum (put back after the chain)."""

    def __init__(self, model, k, residual):
        from models.demos.qwen38_flash_next.tt.slots import SlotDecodeInputs

        self.model, self.k, self.residual = model, k, residual
        H4 = model.args.dim * model.args.hc_count
        self.rows = ttnn.from_torch(
            torch.zeros(1, 1, (k + 1) * model.cols, H4),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=model.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(model.mesh),
        )
        acc = model.mtp.layer.attention.indexer._acc
        self.saved_block_sum = ttnn.clone(acc)
        self._inputs = SlotDecodeInputs()  # the select: one fixed tensor, a chain trace reads it where it was captured
        residual = chain_source_rows(torch.ones(model.rows, model.cols, dtype=torch.long), model.cols, k, False)
        self.write_select(residual)
        # The select of every depth after the first (the previous depth's residual: the same for every user, whatever
        # it kept), constant: a chain trace with device positions copies it into select after each depth.
        self._residual = SlotDecodeInputs()
        self._residual.write(model.mesh, "select", self._select_host(residual))

    @property
    def select(self):
        return self._inputs.tensors["select"]

    @property
    def select_residual(self):
        return self._residual.tensors["select"]

    def _select_host(self, source):
        from models.demos.qwen38_flash_next.tt.slots import chip_blocks

        model = self.model
        return ttnn.from_torch(
            chip_blocks(chain_select_host(torch.as_tensor(source), model.cols, self.k)),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(model.mesh, mesh_shape=(model.rows, model.cols), dims=(0, 1)),
        )

    def write_select(self, source):
        """source int [rows, cols] (chain_source_rows) -> the select tensor, one host-to-device write."""
        self._inputs.write(self.model.mesh, "select", self._select_host(source))

    def save_block_sum(self):
        ttnn.copy(self.model.mtp.layer.attention.indexer._acc, self.saved_block_sum)

    def restore_block_sum(self):
        ttnn.copy(self.saved_block_sum, self.model.mtp.layer.attention.indexer._acc)

    def free(self):
        for t in (self.rows, self.saved_block_sum):
            ttnn.deallocate(t)
        self._inputs.free()
        self._residual.free()
