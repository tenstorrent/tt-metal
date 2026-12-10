# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn port of Chatterbox's HiFT vocoder decoder (`HiFTGenerator.decode`, up to and including `conv_post`).

The neural source (F0 predictor, harmonic sine source, its STFT) and the final iSTFT stay on the host: they are
cheap and sequential. On device, per length bucket: conv_pre, three (leaky-ReLU, transposed-conv upsample, source
injection, 3 Snake ResBlocks) stages, conv_post. Everything is channel-last tile tensors [1, 1, T, C].

* ConvTranspose1d(k, s, p) is its polyphase form: a 3-tap conv with s*Cout output channels whose output rows are
  re-interleaved with a reshape (valid for the three upsamplers of this model, where m in {-1, 0, 1}).
* Rows past the real length are zeroed after every conv so zero padding at the end behaves like the reference.
"""

import contextlib
import os

import torch

import ttnn

LRELU = 0.1
SNAKE_FP32 = os.environ.get("CB_SNAKE_FP32", "1") == "1"


class _Conv:
    def __init__(self, weight, bias, k, stride, padding, dilation, device, ck, height_sharded=False):
        w = weight.detach().float()
        self.cout, self.cin = w.shape[0], w.shape[1]
        self.k, self.stride, self.padding, self.dilation = k, stride, padding, dilation
        self.wh = ttnn.from_torch(w.reshape(self.cout, self.cin, 1, k), dtype=ttnn.float32)
        self.bh = ttnn.from_torch(bias.detach().float().reshape(1, 1, 1, self.cout), dtype=ttnn.float32)
        self.w = self.b = None
        self.device, self.ck = device, ck
        self.cfg = ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16)
        if height_sharded:
            self.cfg = ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16, shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED)

    def __call__(self, x):
        t = x.shape[2]
        kw = dict(
            input_tensor=x, device=self.device, in_channels=self.cin, out_channels=self.cout, batch_size=1,
            input_length=t, kernel_size=self.k, stride=self.stride, padding=self.padding, dilation=self.dilation,
            conv_config=self.cfg, compute_config=self.ck,
        )
        if self.w is None:
            y, (self.w, self.b) = ttnn.conv1d(weight_tensor=self.wh, bias_tensor=self.bh, return_weights_and_bias=True, **kw)
            return y
        return ttnn.conv1d(weight_tensor=self.w, bias_tensor=self.b, **kw)


def _row(v, device):
    return ttnn.from_torch(v.detach().float().reshape(1, 1, 1, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)


class _ResBlock:
    def __init__(self, rb, device, ck):
        self.dil = []
        for c1, c2, a1, a2 in zip(rb.convs1, rb.convs2, rb.activations1, rb.activations2):
            k = c1.kernel_size[0]
            self.dil.append(dict(
                c1=_Conv(c1.weight, c1.bias, k, 1, c1.padding[0], c1.dilation[0], device, ck),
                c2=_Conv(c2.weight, c2.bias, k, 1, c2.padding[0], 1, device, ck),
                a1=(_row(a1.alpha, device), _row(1.0 / (a1.alpha + 1e-9), device)),
                a2=(_row(a2.alpha, device), _row(1.0 / (a2.alpha + 1e-9), device)),
            ))


def snake(x, a):
    """x + sin^2(alpha x) / alpha, alpha per channel."""
    if SNAKE_FP32:
        xf = ttnn.typecast(x, ttnn.float32)
        s = ttnn.sin(ttnn.multiply(xf, a[0]))
        return ttnn.typecast(ttnn.add(xf, ttnn.multiply(ttnn.multiply(s, s), a[1])), ttnn.bfloat16)
    s = ttnn.sin(ttnn.multiply(x, a[0]))
    return ttnn.add(x, ttnn.multiply(ttnn.multiply(s, s), a[1]))


class TtHiFT:
    def __init__(self, device, hift):
        self.device = device
        h = hift
        self.ck = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("CB_HIFT_FID", "HiFi4")), math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        ck = self.ck
        self.conv_pre = _Conv(h.conv_pre.weight, h.conv_pre.bias, 7, 1, 3, 1, device, ck)
        self.conv_post = _Conv(h.conv_post.weight, h.conv_post.bias, 7, 1, 3, 1, device, ck)
        self.ups = [self._polyphase(u, device, ck) for u in h.ups]
        self.src_down = []
        for sd in h.source_downs:
            self.src_down.append(_Conv(sd.weight, sd.bias, sd.kernel_size[0], sd.stride[0], sd.padding[0], 1, device, ck))
        self.src_res = [_ResBlock(r, device, ck) for r in h.source_resblocks]
        self.resblocks = [_ResBlock(r, device, ck) for r in h.resblocks]
        self.n_k = h.num_kernels

    @staticmethod
    def _polyphase(ct, device, ck):
        """ConvTranspose1d(k, s, p) -> 3-tap convs over groups of output phases (<= 512 channels per conv)."""
        wc = ct.weight.detach().float()  # [Cin, Cout, k]
        cin, cout, k = wc.shape
        s, p = ct.stride[0], ct.padding[0]
        per = max(1, 512 // cout)
        convs = []
        for r0 in range(0, s, per):
            rs = list(range(r0, min(s, r0 + per)))
            w = torch.zeros(len(rs) * cout, cin, 3)
            for gi, r in enumerate(rs):
                for m in (-1, 0, 1):
                    j = r + p + s * m
                    if 0 <= j < k:
                        w[gi * cout : (gi + 1) * cout, :, 1 - m] = wc[:, :, j].t()
            convs.append(_Conv(w, ct.bias.detach().float().repeat(len(rs)), 3, 1, 1, 1, device, ck))
        return dict(convs=convs, s=s, cout=cout)

    # ---- ops -----------------------------------------------------------------------------------------------------
    def _mask(self, y, m):
        return y if m is None else ttnn.multiply(y, m)

    def _upsample(self, x, up):
        t = x.shape[2]
        outs = [c(x) for c in up["convs"]]
        y = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=3)  # [1,1,t,s*cout], phase-major channels
        y = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)
        y = ttnn.reshape(y, (1, 1, t * up["s"], up["cout"]))
        return ttnn.to_layout(y, ttnn.TILE_LAYOUT)

    def _resblock(self, x, rb, mask):
        for d in rb.dil:
            xt = snake(x, d["a1"])
            xt = self._mask(d["c1"](xt), mask)
            xt = snake(xt, d["a2"])
            xt = self._mask(d["c2"](xt), mask)
            x = ttnn.add(xt, x)
        return x

    def decode(self, mel, s_stft, masks=None):
        """mel [1,1,L,80], s_stft [1,1,Ts,18] (tile bf16) -> conv_post output [1,1,Ts',18].
        masks: optional dict of [1,1,T,1] row masks keyed by stage ('m0'..'m3') for padded buckets."""
        mk = masks or {}
        x = self._mask(self.conv_pre(mel), mk.get("m0"))
        for i in range(3):
            x = ttnn.leaky_relu(x, negative_slope=LRELU)
            x = self._upsample(x, self.ups[i])
            if i == 2:  # ReflectionPad1d((1, 0))
                xr = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
                first = ttnn.slice(xr, [0, 0, 1, 0], [1, 1, 2, xr.shape[3]])
                x = ttnn.to_layout(ttnn.concat([first, xr], dim=2), ttnn.TILE_LAYOUT)
            m = mk.get(f"m{i + 1}")
            x = self._mask(x, m)
            si = self._mask(self.src_down[i](s_stft), m)
            si = self._resblock(si, self.src_res[i], m)
            x = ttnn.add(x, si)
            xs = None
            for j in range(self.n_k):
                r = self._resblock(x, self.resblocks[i * self.n_k + j], m)
                xs = r if xs is None else ttnn.add(xs, r)
            x = ttnn.multiply(xs, 1.0 / self.n_k)
        x = ttnn.leaky_relu(x, negative_slope=0.01)
        return self.conv_post(x)


HOP = 480  # output samples per mel frame
FRAME_BUCKET = 128  # mel frames (2.56 s) per length bucket


class TtHiFTVocoder:
    """mel [1, 80, M] -> waveform [1, 480*M]. Host: F0, harmonic source, its STFT, iSTFT. Device: `TtHiFT.decode` as one
    trace per length bucket."""

    def __init__(self, device, hift, use_trace=True):
        self.device = device
        self.h = hift.eval()
        self.tt = TtHiFT(device, hift)
        self.use_trace = use_trace
        self._state = {}
        self.frozen = False
        self.lock = contextlib.nullcontext()
        self.prof = {}

    def _from(self, t, dtype=ttnn.bfloat16):
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.device)

    def _masks(self, st, lb):
        """[1,1,T,1] bf16 row masks for the 4 stage resolutions, computed on device from the real frame count."""
        out = {}
        for name, iota, n in zip(("m0", "m1", "m2", "m3"), st["iota"], st["n"]):
            out[name] = ttnn.typecast(ttnn.lt(iota, n), ttnn.bfloat16)
        return out

    def _run(self, st, lb):
        return self.tt.decode(st["mel"], st["s"], masks=self._masks(st, lb))

    def prepare(self, lb):
        st = self._state.get(lb)
        if st is not None:
            return st
        if self.frozen:
            from models.demos.audio.chatterbox_vc.tt.flow import NeedsWarmup  # noqa: PLC0415

            raise NeedsWarmup(lb)
        sizes = [lb, 8 * lb, 40 * lb, 120 * lb + 1]
        st = dict(
            mel=self._from(torch.zeros(1, 1, lb, 80)),
            s=self._from(torch.zeros(1, 1, 120 * lb + 1, 18)),
            iota=[self._from(torch.arange(t, dtype=torch.float32).reshape(1, 1, t, 1), ttnn.float32) for t in sizes],
            n=[self._from(torch.full((1, 1, 1, 1), float(t)), ttnn.float32) for t in sizes],
            trace=None,
        )
        st["out"] = self._run(st, lb)  # compile + prepare conv weights
        ttnn.synchronize_device(self.device)
        self._state[lb] = st
        return st

    def capture(self, lb):
        st = self._state[lb]
        if st["trace"] is not None or not self.use_trace:
            return
        ttnn.deallocate(st["out"])
        trace = ttnn.begin_trace_capture(self.device, cq_id=0)
        st["out"] = self._run(st, lb)
        ttnn.end_trace_capture(self.device, trace, cq_id=0)
        ttnn.synchronize_device(self.device)
        st["trace"] = trace
        self.frozen = True

    def warmup(self, frame_counts):
        buckets = sorted({-(-m // FRAME_BUCKET) * FRAME_BUCKET for m in frame_counts})
        for b in buckets:
            self.prepare(b)
        for b in buckets:
            self.capture(b)

    @torch.inference_mode()
    def __call__(self, mel):
        import time  # noqa: PLC0415

        P = self.prof = {}
        h = self.h
        t0 = time.perf_counter()
        m = mel.shape[2]
        lb = -(-m // FRAME_BUCKET) * FRAME_BUCKET
        st = self._state.get(lb) or self.prepare(lb)  # raises NeedsWarmup once frozen
        t1 = time.perf_counter()
        f0 = h.f0_predictor(mel)
        s = h.m_source(h.f0_upsamp(f0[:, None]).transpose(1, 2))[0].transpose(1, 2)
        re, im = h._stft(s.squeeze(1))
        s_stft = torch.cat([re, im], dim=1)  # [1, 18, 120m+1]
        t2 = time.perf_counter()
        mel_in = torch.zeros(1, 1, lb, 80)
        mel_in[0, 0, :m] = mel[0].t()
        s_in = torch.zeros(1, 1, 120 * lb + 1, 18)
        s_in[0, 0, : s_stft.shape[2]] = s_stft[0].t()
        host = lambda a, dt=ttnn.bfloat16: ttnn.from_torch(a, dtype=dt, layout=ttnn.TILE_LAYOUT)  # noqa: E731
        h_mel, h_s = host(mel_in), host(s_in)
        h_n = [host(torch.full((1, 1, 1, 1), float(n)), ttnn.float32) for n in (m, 8 * m, 40 * m, 120 * m + 1)]
        t3 = time.perf_counter()
        with self.lock:
            ttnn.copy_host_to_device_tensor(h_mel, st["mel"])
            ttnn.copy_host_to_device_tensor(h_s, st["s"])
            for dst, hn in zip(st["n"], h_n):
                ttnn.copy_host_to_device_tensor(hn, dst)
            if st["trace"] is not None:
                ttnn.execute_trace(self.device, st["trace"], cq_id=0, blocking=False)
                out = st["out"]
            else:
                out = self._run(st, lb)
            post = ttnn.to_torch(out)[0, 0, : 120 * m + 1].t().float()[None]  # [1, 18, 120m+1]
        t4 = time.perf_counter()
        wav = torch.clamp(h._istft(torch.exp(post[:, :9]), torch.sin(post[:, 9:])), -h.audio_limit, h.audio_limit)
        t5 = time.perf_counter()
        P.update(prepare=t1 - t0, source=t2 - t1, upload=t3 - t2, device=t4 - t3, istft=t5 - t4)
        return wav
