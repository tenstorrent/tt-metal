# SPDX-License-Identifier: Apache-2.0
"""One program per TP4 clamped ReLU² FFN including both wide residual operations."""

import os

import torch

import ttnn
from models.demos.gpt_oss.tt.fused_decode import boundary as ring
from models.demos.gpt_oss.tt.fused_decode import stream

from .probe import KERNELS

HIDDEN = 3072
BF16 = ttnn.bfloat16


def routed_rms(path):
    mode = os.getenv("NEMO_ROUTED_RMS", "off")
    if mode not in ("off", "decode", "prompt", "both"):
        raise ValueError("Invalid routed RMS mode")
    return mode in (path, "both")


def flat(mesh, pages, value=None, *, dtype=BF16):
    config = ring.flat_memory_config(mesh, HIDDEN, pages)
    shape = ring.flat_shape(HIDDEN, pages)
    if value is None:
        return ttnn.empty(shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=config)
    assert value.numel() == 1024 * pages
    return ttnn.from_torch(
        ring.flat_to_tile_rows(value.contiguous(), pages).reshape(shape),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def layouts(w1, w2, readers):
    """Each bank has readers contiguous regions, each reader streams W1 columns then W2 columns."""
    assert w1.shape == (4 * HIDDEN, HIDDEN) and w1.shape == w2.T.shape

    def columns(w):
        return w.reshape(8, readers, -1, 32, HIDDEN).transpose(-1, -2)

    for up, down in zip(w1.chunk(4, 0), w2.chunk(4, 1)):
        wt = torch.cat((columns(up), columns(down)), dim=2)
        yield wt.reshape(8, -1, 32).transpose(0, 1).reshape(-1, 256)


def coords(mesh, cores):
    xy = [mesh.worker_core_from_logical_core(c) for c in cores]
    return [(p.x << 16) | p.y for p in xy]


def args(core, values):
    rt = ttnn.RuntimeArgs()
    rt[core.x][core.y] = values
    return rt


class Wide:
    """Mix, normalize and consume a four-way fabric reduction on the flat-buffer core."""

    precise = True
    accum_update = True
    scalar_mode = None
    retain_mode = 1
    moe_retain_mode = 3
    b1_input = 0  # B1 only. Scaler fill, folded residual mix, or both plus register gate RMS.

    direct_unpack = True

    @classmethod
    def compute(cls, res, *, moe=False, precise=None, correction=False, retain=False):
        if not cls.direct_unpack:
            return ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
            )
        from .gdp.prefill_op import compute_config

        # Copy-only inputs may unpack directly to DST. Leave CB9 on the
        # broadcast source path and the latent FPU reduction on default CB8.
        exact = [3] if res.dtype == ttnn.float32 else []
        if precise is None:
            precise = cls.precise
        if precise:
            exact.extend([7, 11])
            if not moe:
                exact.append(8)
            if correction:
                exact.append(13)
        if retain:
            exact.append(18)
        config = compute_config(exact)
        # Mode 2 holds the sum, three scaled copies, and three residuals.
        # Modes 3 and 5 hold three partial reductions and three scratch tiles.
        # Mode 7 keeps all four rank outputs and three residuals.
        config.dst_full_sync_en = retain in (2, 3, 5, 7)
        return config

    def formats(self, res, out):
        flags = {
            "NEMO_FP32_IN": res.dtype == ttnn.float32,
            "NEMO_FP32_OUT": out.dtype == ttnn.float32,
            "EXACT_MIX": self.precise,
            "NEMO_RMS_SCALE": self.precise and self.scalar_mode in ("decode", "both"),
            "NEMO_ACCUM_UPDATE": self.accum_update,
        }
        return [(key, "1") for key, enabled in flags.items() if enabled]

    def __init__(self, mesh, w, branch):
        self.substep = None
        base = branch + "_connection."
        read = w(base + "reader.read_logit").sigmoid()
        retain = 1 - 0.1 * (-w(base + "writer.discount.retention_logit")).sigmoid()
        gain = 2 * w(base + "writer.write_logit").sigmoid()
        self.scalars = [ring._f32_bits(v) for v in torch.cat((read, retain, gain)).tolist()]
        self.gamma = ttnn.from_torch(
            w(branch + "_norm.weight").reshape(1, 1, 1, -1),
            dtype=BF16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def program(
        self,
        b,
        site,
        peers,
        res,
        x,
        out,
        update,
        mixer=(),
        done=0,
        moe=None,
        *,
        routed_tp=False,
        ffn_tp=False,
        gdp_tp=False,
        gdp_input=False,
    ):
        assert not (mixer and ffn_tp)
        assert not gdp_tp or (mixer and not moe)
        recv, sem = b.sites[site]
        cb = b._cb
        cbs = [
            cb(3, 9 * (4096 if res.dtype == ttnn.float32 else 2048), res.dtype, tensor=res),
            cb(4, 4 * b.payload, tensor=recv),
            cb(5, 3 * 2048),
            cb(6, 2048),
            cb(7, 3 * 4096, ttnn.float32) if self.precise else cb(7, 3 * 2048),
            cb(8, 4096, ttnn.float32),
            cb(9, 4096, ttnn.float32),
            cb(10, 3 * 4096, ttnn.float32, tensor=x) if gdp_input else cb(10, 3 * 2048, tensor=x),
            cb(11, 3 * 4096, ttnn.float32),
            cb(12, 9 * (4096 if out.dtype == ttnn.float32 else 2048), out.dtype, tensor=out),
            cb(13, 3 * 2048, tensor=update),
        ]
        retain = self.moe_retain_mode if moe else self.retain_mode
        if retain:
            assert self.direct_unpack and self.accum_update
            cbs.append(cb(18, 9 * 4096, ttnn.float32))
        variant = [("MOE", "1")] if moe else []
        if moe:
            routed, latent, gamma = moe
            subtotal = cb(17, 4096, ttnn.float32) if routed_tp else cb(17, 2048)
            cbs.extend([cb(14, 6144, tensor=routed), cb(15, 2048, tensor=latent), cb(16, 2048, tensor=gamma), subtotal])
        if mixer:
            variant = [("MIXER", str(len(mixer))), ("MIXER_DONE", str(done))]
        if self.substep:
            variant.append(("NEMO_SUBSTEP", "1"))
        reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "wide_reader.cpp"),
            core_ranges=b.cores,
            compile_time_args=[len(peers)] + ttnn.TensorAccessorArgs(self.gamma).get_compile_time_args(),
            runtime_args=args(
                b.core,
                [
                    self.gamma.buffer_address(),
                    recv.buffer_address(),
                    ttnn.get_global_semaphore_address(sem),
                    *peers,
                    *mixer,
                    *([self.substep] if self.substep else []),
                ],
            ),
            defines=variant,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "wide_compute.cpp"),
            core_ranges=b.cores,
            compile_time_args=[],
            runtime_args=args(b.core, self.scalars),
            defines=self.formats(res, out)
            + ([("MOE", "1")] if moe else [])
            + ([("NEMO_ROUTED_TP", "1")] if moe and routed_tp else [])
            + ([("NEMO_ROUTED_RMS", "1")] if moe and routed_rms("decode") else [])
            + ([("NEMO_FFN_TP", "1")] if ffn_tp or gdp_tp else [])
            + ([("NEMO_GDP_INPUT", "1")] if gdp_input else [])
            + ([("NEMO_RETAIN", str(retain))] if retain else []),
            config=self.compute(res, moe=bool(moe), retain=retain),
        )
        if self.b1_input:
            assert self.b1_input in (1, 2, 3) and self.precise and self.direct_unpack
            reader.defines = [*reader.defines, ("NEMO_B1_SCALE", "1")]
            if self.b1_input >= 2:
                compute.defines = [*compute.defines, ("NEMO_FUSED_MIX", "2")]
        return cbs, [reader, compute]


class Dense(stream._BankStreamOp):
    dense_tp = False
    wide_dense = False

    def __init__(self, mesh, ckpt, index, readers=3):
        super().__init__(mesh, readers, exclude=(ring.BOUNDARY_CORE,))
        assert index in (1, 3, 69, 71) and 12 % readers == 0
        prefix = f"layers.{index}."
        self.wide = Wide(mesh, lambda k: ckpt(prefix + k), "ffn")
        weights = list(layouts(ckpt.raw(prefix + "ffn.ffn.w1.weight"), ckpt.raw(prefix + "ffn.ffn.w2.weight"), readers))
        self.weights = stream.as_stream_tensor(mesh, weights, len(weights[0]), BF16, None)
        self.peers = coords(mesh, [a[0] for a in self.assignments])

    def bind(self, b, site, res, out):
        assert b.links == 1
        x, update, partial = b.scratch(3, 3, 3)
        cols = 12 // self.readers
        rt = ttnn.RuntimeArgs()
        wt = ttnn.RuntimeArgs()
        for core, bank, r, vc in self.assignments:
            rt[core.x][core.y] = [self.weights.buffer_address(), bank, vc, r * cols * 2 * 96 * 2048]
            wt[core.x][core.y] = [
                x.buffer_address(),
                partial.buffer_address(),
                bank * self.readers + r,
                *b.noc_xy,
                *self.peers,
            ]

        def build():
            cb = self._cb
            flags = [("NEMO_WIDE_DENSE", "1")] if self.wide_dense else []
            if self.wide_dense:
                cbs = [
                    cb(0, BF16, 64, 96, tiny=True),
                    cb(1, BF16, 2048, 96 * 3),
                    cb(2, ttnn.float32, 128, 96, tiny=True),
                    cb(16, ttnn.float32, 128, cols, tiny=True),
                    cb(17, BF16, 64, cols, tiny=True),
                ]
            else:
                cbs = [
                    cb(0, BF16, 64, 192, tiny=True),
                    cb(1, BF16, 2048, 96 * 3),
                    cb(16, BF16, 64, 2 * cols, tiny=True),
                ]
            reader = ttnn.KernelDescriptor(
                kernel_source=str(stream.KERNEL_DIR / "stream_linear_reader.cpp"),
                core_ranges=self.cores,
                compile_time_args=[1, 96, 2 * cols, 2048, stream._page_bytes(96, 2048), 3],
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / "dense_writer.cpp"),
                core_ranges=self.cores,
                compile_time_args=[cols],
                runtime_args=wt,
                defines=flags,
                config=ttnn.WriterConfigDescriptor(),
            )
            compute = ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / "dense_compute.cpp"),
                core_ranges=self.cores,
                compile_time_args=[cols],
                runtime_args=[],
                defines=flags + ([("NEMO_FFN_TP", "1")] if self.dense_tp else []),
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
                ),
            )
            extra, kernels = self.wide.program(b, site, self.peers, res, x, out, update, ffn_tp=self.dense_tp)
            sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, self.cores.merge(b.cores), 0) for i in (1, 2)]
            return ttnn.ProgramDescriptor(kernels=[reader, writer, compute, *kernels], semaphores=sems, cbs=cbs + extra)

        program = b.sending_program(build, partial, site, self.cores)
        tensors = [res, self.weights, self.wide.gamma, x, partial, b.sites[site][0], update, out]
        return lambda: ttnn.generic_op(tensors, program), x, update


class Exchange:
    """Use the fabric-only portion of the GPT-OSS sender on 3072-wide flat vectors."""

    def _cb(self, index, size, dtype=BF16, tensor=None):
        if tensor is None:
            return ring.DecodeBoundary._cb(self, index, size, dtype)
        # B1 uses the leader's allocation in a row-sharded workspace.
        return ttnn.cb_descriptor_from_sharded_tensor(index, tensor, 0, size, self.cores)

    _neighbor = ring.DecodeBoundary._neighbor
    _sender_kernel = ring.DecodeBoundary._sender_kernel
    _add_sender = ring.DecodeBoundary._add_sender
    sending_program = ring.DecodeBoundary.sending_program
    links = 1
    cluster_axis = 1
    ring = 4
    fwd_hops = 2
    bwd_hops = 1
    mc = False
    payload = 6144

    @property
    def gdp_input(self):
        if not hasattr(self, "_gdp_input"):
            self._gdp_input = flat(self.mesh_device, 3, dtype=ttnn.float32)
        return self._gdp_input

    def scratch(self, *pages):
        """Reuse temporaries on the same queue. Negative sizes require initial zero padding."""
        result = []
        for slot, size in enumerate(pages):
            key = (slot, size)
            if key not in self._buffers:
                self._buffers[key] = flat(self.mesh_device, abs(size), torch.zeros(-size * 1024) if size < 0 else None)
            result.append(self._buffers[key])
        return result

    def __init__(self, mesh, sites=None):
        self._buffers = {}
        self.mesh_device = mesh
        self.core = ttnn.CoreCoord(0, 1)
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(self.core, self.core)])
        grid = mesh.compute_with_storage_grid_size()
        all_workers = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        self.coords = [ttnn.MeshCoordinate(0, i) for i in range(4)]
        phys = mesh.worker_core_from_logical_core(self.core)
        self.noc_xy = (phys.x, phys.y)
        self.sites = sites or [
            (flat(mesh, 4 * self.payload // 2048), ttnn.create_global_semaphore(mesh, all_workers, 0)) for _ in range(2)
        ]
        self.chunk = min(self.payload, int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 2048 * 2048)
        self.chunks = -(-self.payload // self.chunk)
