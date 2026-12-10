# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Token -> mel stage of Chatterbox S3Gen (`CausalMaskedDiffWithXvec.inference`), entirely on device.

One ttnn trace per length bucket covers the conformer encoder and the 10 Euler steps of the CFM (with
classifier-free guidance). A request only uploads its token embeddings, speaker/prompt conditioning and noise, replays
the trace and reads the mel back.
"""

import contextlib
import time

import torch
import torch.nn.functional as F

import ttnn
from models.demos.audio.chatterbox_vc.tt.encoder import TtUpsampleEncoder
from models.demos.audio.chatterbox_vc.tt.estimator import TtCfmEstimator

CFG_RATE = 0.7  # inference_cfg_rate of the checkpoint


class NeedsWarmup(KeyError):
    """A length bucket that was not prepared before the traces were captured (device state can't be added after)."""


def bucket(t_in, step=128):
    """Padded token count for `t_in` tokens: a multiple of `step`, so only a few shapes are ever compiled."""
    return ((t_in + step - 1) // step) * step


class TtFlow:
    def __init__(self, device, s3gen, n_timesteps=10, bucket_step=128, use_trace=True):
        self.device = device
        self.flow = s3gen.flow
        self.n_timesteps = n_timesteps
        self.bucket_step = bucket_step
        self.use_trace = use_trace
        self.est = self.flow.decoder.estimator.eval()
        t_span = torch.linspace(0, 1, n_timesteps + 1)
        self.t_span = (1 - torch.cos(t_span * 0.5 * torch.pi)).tolist()  # cosine scheduler
        self._state = {}  # t_in -> dict(estimator, encoder, buffers, trace)
        self.frozen = False  # set once any trace is captured: no new persistent device tensors after that
        self.lock = contextlib.nullcontext()
        self._temb = None
        self.prof = {}

    # ---- per-bucket device state ---------------------------------------------------------------------------------
    def _from(self, t, dtype=ttnn.bfloat16):
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.device,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _run(self, st):
        """Encoder + 10 Euler steps. Everything is read from / written to the persistent buffers in `st`."""
        enc, est = st["enc"], st["est"]
        mu = enc.forward(st["emb"])  # [1,1,t_pad,80]
        s0 = ttnn.concat([mu, st["sc"]], dim=3)  # mu | spks | cond
        static = ttnn.concat([s0, st["zeros"]], dim=0)  # batch 1 = unconditional pass
        x = st["x"]
        for i in range(self.n_timesteps):
            dt = self.t_span[i + 1] - self.t_span[i]
            xb = ttnn.typecast(x, ttnn.bfloat16)
            xin = ttnn.concat([ttnn.concat([xb, xb], dim=0), static], dim=3)
            y = est.forward(xin, self._temb[i])
            c = y[0:1]
            u = y[1:2]
            d = ttnn.subtract(ttnn.multiply(c, 1.0 + CFG_RATE), ttnn.multiply(u, CFG_RATE))
            x = ttnn.add(x, ttnn.typecast(ttnn.multiply(d, dt), ttnn.float32))
        return x

    def prepare(self, t_in):
        """Allocate this bucket's persistent tensors and run it once (compiles). No trace yet."""
        st = self._state.get(t_in)
        if st is not None:
            return st
        if self.frozen:
            raise NeedsWarmup(t_in)
        t_pad = 2 * t_in
        est = TtCfmEstimator(self.device, self.est, t_pad)
        enc = TtUpsampleEncoder(self.device, self.flow.encoder, self.flow.encoder_proj, t_in)
        if self._temb is None:
            self._temb = est.time_embeddings(self.t_span[:-1])
        enc.set_length(t_in - 1)
        est.set_length(t_pad - 2)  # allocate the bias buffers; updated per request
        st = dict(
            est=est,
            enc=enc,
            emb=self._from(torch.zeros(1, 1, t_in, 512)),
            sc=self._from(torch.zeros(1, 1, t_pad, 160)),
            x=self._from(torch.zeros(1, 1, t_pad, 80), ttnn.float32),
            zeros=self._from(torch.zeros(1, 1, t_pad, 240)),
            trace=None,
        )
        st["out"] = self._run(st)  # compile
        ttnn.synchronize_device(self.device)
        self._state[t_in] = st
        return st

    def capture(self, t_in):
        """Capture the bucket's trace. After the first capture nothing new may be allocated persistently."""
        st = self._state[t_in]
        if st["trace"] is not None or not self.use_trace:
            return
        ttnn.deallocate(st["out"])
        trace = ttnn.begin_trace_capture(self.device, cq_id=0)
        st["out"] = self._run(st)
        ttnn.end_trace_capture(self.device, trace, cq_id=0)
        ttnn.synchronize_device(self.device)
        st["trace"] = trace
        self.frozen = True

    def warmup(self, token_counts):
        """Prepare every bucket for these token counts (prompt + speech), then capture all their traces."""
        buckets = sorted({bucket(n, self.bucket_step) for n in token_counts})
        for b in buckets:
            self.prepare(b)
        for b in buckets:
            self.capture(b)

    # ---- request -------------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def inference(self, token, ref_dict, noise=None):
        """token [1, Ns] speech tokens -> mel [1, 80, 2*Ns] for the speech part (prompt frames dropped)."""
        P = self.prof = {}
        t0 = time.perf_counter()
        fl = self.flow
        embedding = F.normalize(torch.atleast_2d(ref_dict["embedding"]), dim=1)
        spks = fl.spk_embed_affine_layer(embedding)  # [1, 80]
        tokens = torch.cat([ref_dict["prompt_token"], token], dim=1)
        n = tokens.shape[1]
        t_in = bucket(n, self.bucket_step)
        t_pad = 2 * t_in
        st = self._state.get(t_in) or self.prepare(t_in)  # raises NeedsWarmup once frozen
        t1 = time.perf_counter()

        emb = torch.zeros(1, 1, t_in, 512)
        emb[0, 0, :n] = fl.input_embedding(tokens.long())[0]
        sc = torch.zeros(1, 1, t_pad, 160)
        sc[0, 0, : 2 * n, :80] = spks
        prompt_feat = ref_dict["prompt_feat"]  # [1, Tp, 80]
        sc[0, 0, : prompt_feat.shape[1], 80:] = prompt_feat[0]
        x0 = torch.zeros(1, 1, t_pad, 80)
        x0[0, 0, : 2 * n] = (torch.randn(1, 80, 2 * n) if noise is None else noise)[0].t()
        host = lambda a, dt: ttnn.from_torch(a, dtype=dt, layout=ttnn.TILE_LAYOUT)  # noqa: E731
        h_emb, h_sc, h_x0 = host(emb, ttnn.bfloat16), host(sc, ttnn.bfloat16), host(x0, ttnn.float32)
        t2 = time.perf_counter()
        with self.lock:
            st["enc"].set_length(n)
            st["est"].set_length(2 * n)
            ttnn.copy_host_to_device_tensor(h_emb, st["emb"])
            ttnn.copy_host_to_device_tensor(h_sc, st["sc"])
            ttnn.copy_host_to_device_tensor(h_x0, st["x"])
            if st["trace"] is not None:
                ttnn.execute_trace(self.device, st["trace"], cq_id=0, blocking=False)
                out = st["out"]
            else:
                out = self._run(st)
            mel = ttnn.to_torch(out)[0, 0, : 2 * n, :].t().float()[None]
        t3 = time.perf_counter()
        P.update(prepare=t1 - t0, upload=t2 - t1, run_and_read=t3 - t2)
        return mel[:, :, prompt_feat.shape[1] :]
