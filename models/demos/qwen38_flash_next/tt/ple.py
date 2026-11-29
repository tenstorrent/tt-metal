# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8 Flash-Next PLE on TTNN.

Input/output: [1, 1, N, hc_count * hidden_size] TILE on a TTNN mesh.
N-gram embedding lookup is deliberately external: pass its [1,1,N,ple_embed_dim]
TTNN tensor as ``ngram_embeddings``. This module never loads the ~102 GB table.

Weights are HF names relative to ``layers.<layer>.ple.``. This implementation
uses replicated weights, a device-side 4-tap dilated depthwise convolution and
an optional persistent device-side decode history. It is a functional baseline,
not an optimized Galaxy tensor-parallel implementation.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.demos.qwen38_flash_next.sim import PACKER_L1_ACC
from models.demos.qwen38_flash_next.tt.ple_slots import ple_conv_rows, ple_tap_conv

COMPUTE_HIFI4 = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=PACKER_L1_ACC,
)


@dataclass(frozen=True)
class PLEConfig:
    hidden: int
    hc_count: int = 4
    embed_dim: int = 2560
    conv_kernel_size: int = 4
    conv_dilation: int = 3
    eps: float = 1e-6

    @property
    def channels(self):
        return self.hidden * self.hc_count

    @property
    def history_len(self):
        return (self.conv_kernel_size - 1) * self.conv_dilation

    @classmethod
    def from_args(cls, args):
        return cls(
            hidden=getattr(args, "dim", getattr(args, "hidden_size", None)),
            hc_count=getattr(args, "hc_count", 4),
            embed_dim=getattr(args, "ple_embed_dim", 2560),
            conv_kernel_size=getattr(args, "ple_conv_kernel_size", 4),
            conv_dilation=getattr(args, "ngram_size", 3),
            eps=getattr(args, "rms_norm_eps", 1e-6),
        )


class Qwen38PLE:
    """Device-side PLE. `sd` maps HF relative weight names to torch tensors.

    The optional `history` is a row-sharded TTNN tensor with local
    shape [1,1,history_len,C]: TILE fp32 with use_tiled_conv,
    else ROW_MAJOR bf16. Each DP row has independent history, replicated
    across its TP columns.
    `forward` returns (injection, next_history), where injection is added to
    the four-stream residual *before* attention hyper-connection.
    """

    def __init__(self, mesh, cfg: PLEConfig, sd, cache_dir=None, *, use_tiled_conv: bool = True):
        self.mesh, self.cfg = mesh, cfg
        self.use_tiled_conv = use_tiled_conv
        # TEN-151: the users' decode conv and a verify pass's rows as a tap chain on packed rows
        # (ple_slots.ple_tap_conv, run_config.PLE_TAP_CHAIN_ENV; set by the decoder layer). False: the masked-window sum.
        self.tap_chain = False
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        replicate = ttnn.ReplicateTensorToMesh(mesh)

        def put(name, value, *, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16):
            return ttnn.as_tensor(
                value.contiguous(),
                device=mesh,
                dtype=dtype,
                layout=layout,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate,
                cache_file_name=None if self.cache_dir is None else str(self.cache_dir / name),
            )

        c = cfg.channels
        self.w_key = put("key_proj", sd["key_proj.weight"].T[None, None])
        self.w_value = put("value_proj", sd["value_proj.weight"].T[None, None])
        # HF RMSNorm uses (1 + weight), with per-stream groups of `hidden`.
        self.norm_key = put(
            "norm_key_fp32_scaled",
            ((1 + sd["norm_key.weight"].float()) / (cfg.hidden**0.5)).reshape(1, 1, 1, c),
            dtype=ttnn.float32,
        )
        self.norm_query = put(
            "norm_query_fp32",
            (1 + sd["norm_query.weight"].float()).reshape(1, 1, 1, c),
            dtype=ttnn.float32,
        )
        self.norm_conv = put("norm_conv", (1 + sd["norm_conv.weight"]).reshape(1, 1, 1, c))
        conv = sd["conv1d.weight"]
        if tuple(conv.shape) != (c, 1, cfg.conv_kernel_size):
            raise ValueError(f"Expected conv1d.weight {(c,1,cfg.conv_kernel_size)}, got {tuple(conv.shape)}")
        # Store one broadcastable [1,1,1,C] tensor per tap (oldest -> newest).
        self.conv_taps = [
            put(
                f"conv_tap_fp32_{i}",
                conv[:, 0, i].float().reshape(1, 1, 1, c),
                dtype=ttnn.float32,
            )
            for i in range(cfg.conv_kernel_size)
        ]

        # TEN-51: sparse depthwise convolution mask.
        # Position i*dilation contains tap i; all other positions are zero.
        # Shape: [1, 1, history_len + 1, channels].
        window_len = cfg.history_len + 1
        mask = torch.zeros(
            (1, 1, window_len, c),
            dtype=torch.float32,
        )

        for i in range(cfg.conv_kernel_size):
            mask[0, 0, i * cfg.conv_dilation, :] = conv[:, 0, i].float()

        self.conv_window_mask = put(
            "conv_window_mask_fp32",
            mask,
            dtype=ttnn.float32,
        )

        # Persistent broadcast weights.
        self._prepare_batch_broadcast_weights()

    def _group_rms(self, x, weight):
        """RMSNorm per residual stream, preserving input precision."""
        cfg = self.cfg
        n = x.shape[-2]

        grouped = ttnn.reshape(
            x,
            (x.shape[0], 1, n * cfg.hc_count, cfg.hidden),
        )

        normalized = ttnn.rms_norm(
            grouped,
            epsilon=cfg.eps,
            compute_kernel_config=COMPUTE_HIFI4,
        )

        out = ttnn.reshape(
            normalized,
            (x.shape[0], 1, n, cfg.channels),
        )

        # Match the norm weight dtype to the normalized activation.
        if out.dtype != weight.dtype:
            weight = ttnn.typecast(weight, out.dtype)

        return self._mul_batch_broadcast(out, weight)

    _PREFILL_OPT_MIN_TOKENS = 1024

    def _mul_batch_broadcast(self, x, weight):
        """Optional batch-broadcast multiplication.

        Uses persistent expanded weights where available.
        Uses the original operation for short or unsupported inputs.
        """
        import os

        n, c = x.shape[-2], x.shape[-1]

        mode = os.getenv("QWEN38_PLE_BATCH_BCAST", "auto")
        if mode == "0" or (mode != "1" and n < self._PREFILL_OPT_MIN_TOKENS):
            return ttnn.mul(x, weight)

        if n < 32 or n % 32 != 0 or tuple(x.shape)[:2] != (1, 1) or tuple(weight.shape) != (1, 1, 1, c):
            return ttnn.mul(x, weight)

        expanded = next(
            (cached for original, cached in self._ple_bcast_weights if original is weight and cached.dtype == x.dtype),
            None,
        )

        if expanded is None:
            return ttnn.mul(x, weight)

        # Rank-4 batch representation.
        x_batch = ttnn.reshape(x, (1, n // 32, 32, c))

        result_batch = ttnn.mul(x_batch, expanded)

        # Reshape back to the original token-major representation.
        return ttnn.reshape(result_batch, tuple(x.shape))

    def _prepare_batch_broadcast_weights(self):
        """Prepare persistent expanded broadcast weights."""
        import os

        self._ple_bcast_weights = []

        if os.getenv("QWEN38_PLE_BATCH_BCAST", "auto") == "0":
            return

        weights = [
            self.norm_key,
            self.norm_query,
            self.norm_conv,
            *self.conv_taps,
        ]

        for weight in weights:
            expanded = ttnn.repeat(
                weight,
                ttnn.Shape((1, 1, 32, 1)),
            )

            self._ple_bcast_weights.append((weight, expanded))

    def _to_tiled_fp32_history(self, history):
        """Convert convolution history to persistent TILE FP32.

        Preserves the existing per-device tensor distribution:
        each DP row retains its own history, replicated over TP.
        """
        if history.dtype != ttnn.float32:
            converted = ttnn.typecast(history, ttnn.float32)
            ttnn.deallocate(history)
            history = converted

        if history.layout != ttnn.TILE_LAYOUT:
            converted = ttnn.to_layout(
                history,
                ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(history)
            history = converted

        return history

    def _conv_tiled_decode(self, x, history):
        """TEN-51: FP32 tiled-window convolution for one decode token.

        x:       local [1,1,1,C]
        history: local [1,1,L,C], TILE FP32 or None

        History is DP-row-local and TP-column-replicated.
        """
        cfg = self.cfg
        c = cfg.channels
        l = cfg.history_len

        if x.shape[-2] != 1:
            raise ValueError("Tiled decode requires exactly one token")

        x_fp32 = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)

        if history is None:
            dp_size = self.mesh.shape[0]
            zeros = torch.zeros(
                (dp_size, 1, l, c),
                dtype=torch.float32,
            )
            history = ttnn.from_torch(
                zeros,
                device=self.mesh,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    self.mesh,
                    dims=(0, None),
                    mesh_shape=tuple(self.mesh.shape),
                ),
            )
        else:
            if tuple(history.shape) != (1, 1, l, c):
                raise ValueError(f"Expected history {(1,1,l,c)}, got {tuple(history.shape)}")
            if history.dtype != ttnn.float32:
                raise ValueError("Expected persistent FP32 history")
            if history.layout != ttnn.TILE_LAYOUT:
                raise ValueError("Expected persistent TILE history")

        # Logical window: [h(t-9), ..., h(t-1), x(t)].
        window = ttnn.concat(
            [history, x_fp32],
            dim=2,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        if x_fp32 is not x:
            ttnn.deallocate(x_fp32)

        # Sparse mask selects positions 0, 3, 6 and 9.
        weighted = ttnn.mul(
            window,
            self.conv_window_mask,
        )

        # Reduce across the logical time dimension.
        reduced = ttnn.sum(
            weighted,
            dim=2,
            keepdim=True,
        )

        result = ttnn.silu(reduced)

        # Shift window by one position, retaining the last L tokens.
        next_history = ttnn.slice(
            window,
            (0, 0, 1, 0),
            (1, 1, l + 1, c),
        )

        ttnn.deallocate(weighted)
        ttnn.deallocate(reduced)
        ttnn.deallocate(window)

        return result, next_history

    def _conv(self, x, history=None, valid_len=None, history_select=None):
        """Causal dilated depthwise conv, using TTNN slice/mul/add, no host roundtrip.

        x: [1,1,N,C] TILE; history: [1,1,L,C] ROW_MAJOR bf16 or TILE fp32 (use_tiled_conv), None, or a callable
        x_rm -> history (row-split prefill; the caller keeps ownership of what it returns).
        valid_len: real positions of x (the rest is right padding); the history ends at the last real one.
        history_select: optional one-hot [1,1,L,L+N] TILE per mesh row: the next history is those rows of
        [history | x] (a row whose sequence ends before N keeps the L inputs up to its end; a row that only waits
        keeps its history). Overrides valid_len. Default: the last L rows. Or a callable joined -> that one-hot or None
        (row-split prefill: built once the dtype of [history | x] is known; None: valid_len applies; the caller keeps
        ownership of what it returns).
        Returns (silu(conv(x)), updated history: TILE fp32 with use_tiled_conv, else ROW_MAJOR).
        """
        cfg = self.cfg
        n, c, l = x.shape[-2], cfg.channels, cfg.history_len

        if self.use_tiled_conv and n == 1 and valid_len in (None, 1) and history_select is None:
            return self._conv_tiled_decode(x, history)

        # Original convolution remains the reference/fallback path.
        x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        if callable(history):
            # Row-split prefill: the history depends on this call's inputs (the previous mesh row's tail).
            history = history(x_rm)
        if history is None:
            # Independent convolution history for each DP row.
            # Replicated only across the TP columns within that row.
            dp_size = self.mesh.shape[0]
            zeros = torch.zeros((dp_size, 1, l, c), dtype=torch.bfloat16)
            history = ttnn.from_torch(
                zeros,
                device=self.mesh,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    self.mesh,
                    dims=(0, None),
                    mesh_shape=tuple(self.mesh.shape),
                ),
            )
        # DP sharding distributes the global [DP, 1, L, C] history
        # into local [1, 1, L, C] tensors, replicated across TP columns.
        expected_local_shape = (1, 1, l, c)
        if tuple(history.shape) != expected_local_shape:
            raise ValueError(f"Expected local history {expected_local_shape}, " f"got {tuple(history.shape)}")
        # TEN-51: multi-token convolution must accept persistent
        # TILE FP32 history produced by prefill or previous decode.
        # TTNN concat requires all inputs in TILE layout.
        history_tile = history if history.layout == ttnn.TILE_LAYOUT else ttnn.to_layout(history, ttnn.TILE_LAYOUT)
        x_tile = ttnn.to_layout(x_rm, ttnn.TILE_LAYOUT)

        if history_tile.dtype != x_tile.dtype:
            casted_x_tile = ttnn.typecast(x_tile, history_tile.dtype)
            ttnn.deallocate(x_tile)
            x_tile = casted_x_tile

        joined = ttnn.concat([history_tile, x_tile], dim=2)

        if history_tile is not history:
            ttnn.deallocate(history_tile)
        ttnn.deallocate(x_tile)
        accum = None

        # Experimental FP32 convolution accumulation to reduce BF16 rounding.
        for i, tap in enumerate(self.conv_taps):
            start = i * cfg.conv_dilation

            segment = ttnn.slice(
                joined,
                (0, 0, start, 0),
                (1, 1, start + n, c),
            )
            segment = ttnn.to_layout(segment, ttnn.TILE_LAYOUT)

            # Avoid redundant FP32 -> FP32 typecasts.
            segment_fp32 = segment if segment.dtype == ttnn.float32 else ttnn.typecast(segment, ttnn.float32)
            # Tap is already FP32.

            term = self._mul_batch_broadcast(segment_fp32, tap)

            if accum is None:
                accum = term
            else:
                updated = ttnn.add(accum, term)
                ttnn.deallocate(accum)
                ttnn.deallocate(term)
                accum = updated

            if segment_fp32 is not segment:
                ttnn.deallocate(segment_fp32)
            # Persistent convolution tap: do not deallocate.
            ttnn.deallocate(segment)

        result = ttnn.silu(accum)
        ttnn.deallocate(accum)
        if callable(history_select):
            history_select = history_select(joined)
        if history_select is None:
            end = n if valid_len is None else valid_len
            next_history = ttnn.slice(joined, (0, 0, end, 0), (1, 1, end + l, c))
        else:
            # The one-hot select is exact on bf16 inputs (fp32 inputs would go through the matmul's tf32
            # sources). The history and x hold only the bf16 normed conv inputs, so the bf16 copy is exact.
            joined_bf16 = joined if joined.dtype == ttnn.bfloat16 else ttnn.typecast(joined, ttnn.bfloat16)
            picked = ttnn.matmul(history_select, joined_bf16, compute_kernel_config=COMPUTE_HIFI4)
            if joined_bf16 is not joined:
                ttnn.deallocate(joined_bf16)
            if self.use_tiled_conv:
                next_history = picked  # made TILE fp32 below
            else:
                next_history = ttnn.to_layout(picked, ttnn.ROW_MAJOR_LAYOUT)
                ttnn.deallocate(picked)
        ttnn.deallocate(joined)
        ttnn.deallocate(x_rm)
        if self.use_tiled_conv:
            next_history = self._to_tiled_fp32_history(next_history)

        return result, next_history

    def _conv_users(self, x, history):
        """The tiled fp32 decode conv (_conv_tiled_decode) for one token of each of U users of a mesh row:
        x [1, 1, U, C] TILE (row u = user u), history [U, 1, L, C] TILE fp32 (user u's history in batch u). Each
        user's conv sees only its own history and token. Returns (silu(conv(x)) [1, 1, U, C] fp32, the users' next
        history [U, 1, L, C] TILE fp32)."""
        cfg = self.cfg
        u, c, l = x.shape[-2], cfg.channels, cfg.history_len
        if not self.use_tiled_conv:
            raise ValueError("the users' decode conv needs use_tiled_conv (TILE fp32 history)")
        if tuple(history.shape) != (u, 1, l, c):
            raise ValueError(f"Expected users' history {(u, 1, l, c)}, got {tuple(history.shape)}")
        if history.dtype != ttnn.float32 or history.layout != ttnn.TILE_LAYOUT:
            raise ValueError("Expected the users' history TILE fp32")
        x_fp32 = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
        if self.tap_chain:  # the verify rows' conv at n = 1 (ple_slots.ple_tap_conv): verify == plain bitwise
            result, next_history, _ = ple_tap_conv(ttnn, x_fp32, history, self.conv_taps, cfg.conv_dilation, 1, u)
            if x_fp32 is not x:
                ttnn.deallocate(x_fp32)
            return result, next_history
        # A reshape may return a view of its input, so only the tensors this function created are deallocated
        # explicitly; the reshaped handles are released when they go out of scope.
        x_users = ttnn.reshape(x_fp32, (u, 1, 1, c))
        # Each user's window [h(t-L), ..., h(t-1), x(t)]: [U, 1, L + 1, C].
        window = ttnn.concat([history, x_users], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if x_fp32 is not x:
            ttnn.deallocate(x_fp32)
        weighted = ttnn.mul(window, self.conv_window_mask)  # the taps at positions 0, d, 2d, 3d; same for every user
        reduced = ttnn.sum(weighted, dim=2, keepdim=True)  # [U, 1, 1, C]
        ttnn.deallocate(weighted)
        result = ttnn.silu(ttnn.reshape(reduced, (1, 1, u, c)))
        ttnn.deallocate(reduced)
        next_history = ttnn.slice(window, (0, 0, 1, 0), (u, 1, l + 1, c))
        ttnn.deallocate(window)
        return result, next_history

    def forward(
        self,
        hyper_input,
        ngram_embeddings,
        history=None,
        conv_mask=None,
        valid_len=None,
        history_select=None,
        history_users=None,
    ):
        """Return (PLE injection, next history); do NOT add injection twice.

        conv_mask, when provided, must be TTNN [1,1,N,1] containing 0/1.
        It is applied to both pre-conv residual and conv inputs as in HF.
        valid_len: the first valid_len of the N positions are real, the rest right padding: the causal conv keeps
        them out of the real outputs, and the next history is taken from the real tail.
        history_users: decode of N users of a mesh row, one token each (row u = user u), with their histories
        [N, 1, L, C] TILE fp32 (see _conv_users); history / valid_len / history_select are then unused.
        """
        gated, normed = self._pre_conv(hyper_input, ngram_embeddings, conv_mask)
        if history_users is not None:  # decode of the users of a mesh row: one token each (_conv_users)
            conv, next_history = self._conv_users(normed, history_users)
        else:
            conv, next_history = self._conv(normed, history, valid_len, history_select)
        injection = ttnn.add(gated, conv)
        # Caller owns hyper_input, ngram_embeddings, and returned history/output.
        return injection, next_history

    __call__ = forward

    def forward_rows(self, hyper_input, ngram_embeddings, history_users, n):
        """A verify pass of n inputs per user of a mesh row in one call (tt/ple_slots.py): hyper_input [1, 1, n * U, 4H]
        and ngram_embeddings [1, 1, n * U, E] token-major (row t * U + b: user b's input t), history_users [U, 1, L, C]
        TILE fp32 (each user's start history) -> (injection [1, 1, n * U, C], ext [U, 1, L + n, C]: [history; the
        inputs], whose rows hold the history after every input, ple_slots.ple_write_slots). Every op before the conv
        is row-wise, and the conv makes each (input, user) window as _conv_users does, so each row is bitwise the
        per-input forward(history_users=...) of its input: on the device as long as n * U rows fit in one tile row
        (n * U <= 32, e.g. k <= 7 at U = 4), where the n-gram key / value linears run the same matmul program as over U
        rows; past that the program (and its K accumulation order) may differ by a bf16 step (review2 finding 4)."""
        users = history_users.shape[0]
        gated, normed = self._pre_conv(hyper_input, ngram_embeddings, None)
        x = normed if normed.dtype == ttnn.float32 else ttnn.typecast(normed, ttnn.float32)
        if self.tap_chain:  # -> (injection, (history after input 0, inputs 1 .. n - 1)): ple_slots.ple_write_parts
            conv, after_first, later = ple_tap_conv(
                ttnn, x, history_users, self.conv_taps, self.cfg.conv_dilation, n, users
            )
            return ttnn.add(gated, conv), (after_first, later)
        conv, ext = ple_conv_rows(ttnn, x, history_users, self.conv_window_mask, n, users)
        injection = ttnn.add(gated, conv)
        return injection, ext

    def _pre_conv(self, hyper_input, ngram_embeddings, conv_mask):
        """Everything of forward before the conv, row-wise: -> (gated, normed) [1, 1, N, C]."""
        cfg = self.cfg
        n = hyper_input.shape[-2]
        if hyper_input.shape[-1] != cfg.channels:
            raise ValueError(f"Expected {cfg.channels} residual channels")
        if (ngram_embeddings.shape[-2], ngram_embeddings.shape[-1]) != (n, cfg.embed_dim):
            raise ValueError(f"Expected embedding trailing shape {(n,cfg.embed_dim)}")
        key = ttnn.linear(ngram_embeddings, self.w_key, compute_kernel_config=COMPUTE_HIFI4)
        value = ttnn.linear(ngram_embeddings, self.w_value, compute_kernel_config=COMPUTE_HIFI4)
        # Preserve FP32 precision before normalization and gating.
        key = self._group_rms(
            ttnn.typecast(key, ttnn.float32),
            self.norm_key,
        )
        query = self._group_rms(
            ttnn.typecast(hyper_input, ttnn.float32),
            self.norm_query,
        )

        # [1,1,N,4,H] -> per-stream scalar gate [1,1,N,4,1]
        k = ttnn.reshape(
            key,
            (key.shape[0], 1, n * cfg.hc_count, cfg.hidden),
        )
        q = ttnn.reshape(
            query,
            (query.shape[0], 1, n * cfg.hc_count, cfg.hidden),
        )

        # Keep the entire dot-product and gate path in FP32.
        prod = ttnn.mul(k, q)
        dot = ttnn.sum(prod, dim=-1, keepdim=True)
        ttnn.deallocate(prod)

        # The scaling factor is already folded into norm_key.
        scaled_dot = dot

        # signed_sqrt(z) = sign(z) * sqrt(max(abs(z), 1e-6))
        abs_dot = ttnn.abs(scaled_dot)
        clamped = ttnn.maximum(abs_dot, 1e-6)
        magnitude = ttnn.sqrt(clamped)
        sign = ttnn.sign(scaled_dot)
        signed_magnitude = ttnn.mul(magnitude, sign)

        gate_fp32 = ttnn.sigmoid(signed_magnitude)

        # Convert only the final gate to BF16 for the value branch.
        gate = ttnn.typecast(gate_fp32, ttnn.bfloat16)

        ttnn.deallocate(abs_dot)
        ttnn.deallocate(clamped)
        ttnn.deallocate(magnitude)
        ttnn.deallocate(sign)
        ttnn.deallocate(signed_magnitude)
        ttnn.deallocate(scaled_dot)
        ttnn.deallocate(gate_fp32)

        # Direct token-major value replication.
        # Preserve the original implementation as fallback.
        import os

        repeat_mode = os.getenv("QWEN38_PLE_DIRECT_VALUE_REPEAT", "auto")
        use_direct_repeat = repeat_mode == "1" or (repeat_mode != "0" and n >= self._PREFILL_OPT_MIN_TOKENS)

        if use_direct_repeat and hasattr(ttnn, "repeat_interleave"):
            v = ttnn.repeat_interleave(
                value,
                repeats=cfg.hc_count,
                dim=2,
            )
        else:
            v = ttnn.repeat(
                value,
                ttnn.Shape((1, 1, cfg.hc_count, 1)),
            )
            if n == 1:
                v = ttnn.reshape(
                    v,
                    (value.shape[0], 1, cfg.hc_count, cfg.hidden),
                )
            else:
                v = ttnn.reshape(
                    v,
                    (
                        value.shape[0],
                        1,
                        cfg.hc_count,
                        n,
                        cfg.hidden,
                    ),
                )
                v = ttnn.permute(v, (0, 1, 3, 2, 4))
                v = ttnn.reshape(
                    v,
                    (
                        value.shape[0],
                        1,
                        n * cfg.hc_count,
                        cfg.hidden,
                    ),
                )
        gated = ttnn.mul(v, gate)
        gated = ttnn.reshape(gated, (value.shape[0], 1, n, cfg.channels))
        normed = self._group_rms(gated, self.norm_conv)
        if conv_mask is not None:
            gated = ttnn.mul(gated, conv_mask)
            normed = ttnn.mul(normed, conv_mask)
        return gated, normed
