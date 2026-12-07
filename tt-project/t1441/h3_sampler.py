"""res_multistep (ComfyUI's res_multistep, eta 0) on the served H3 tree's Euler denoise loop.

The tree takes plain Euler steps: x = (1-s)*x0 + s*noise, v = x0 - noise, x' = x + (s - s')*v, timesteps = 1 - the
video sigmas. use(pipe, RES_MULTISTEP) wraps the pipeline module's tqdm so that, for one render, its "Denoising"
loop rewrites the state after each step: at yield k the step from s_i to s_{i+1} (i = k-1) has just been taken, so
v = (x_e - x_i)/(s_i - s_{i+1}) and the denoised D_i = x_i + s_i*v; then step() gives x_{i+1} from D_i and D_{i-1}.
The first step stays Euler (no D_{i-1}) and the last (to s' = 0) is never touched, as in ComfyUI. Video and audio
each step on their own scheduler's sigmas (captured from _build_schedulers). The latents go to the host and back
between steps; the measured s/gen includes that.

Any failure in res_multistep's own work (a tree without that loop, a latent not replicated over the mesh, a timestep
that is not 1 - the captured sigma, a missing attribute, an error reading or writing a latent) leaves the render on
plain Euler from there, said once in the log: still a valid render, never a failed job."""
from __future__ import annotations

import contextlib
import math
import sys
import types

EULER = "euler"
RES_MULTISTEP = "res_multistep"
DESC = "Denoising"          # the tqdm desc of the tree's denoise loop (its warm-up loops pass other descs)
_ACTIVE: dict = {}          # the render use() is in: {"pipe", "name"}; empty: every loop passes through
_TOL = 2e-3                 # how far a timestep may be from 1 - its captured video sigma (bf16)
_NO_LOOP: set = set()       # pipeline classes said to have no loop to step (said once each)


def phis(h: float) -> tuple[float, float]:
    """phi1(-h) and phi2(-h) (ComfyUI k-diffusion's exponential integrator weights)."""
    p1 = math.expm1(-h) / (-h)
    return p1, (p1 - 1.0) / (-h)


def step(x, d, d_prev, s_prev: float, s: float, s_next: float):
    """res_multistep's x_{i+1} from x_i at sigma s, its denoised d (at s) and d_prev (at s_prev), toward s_next > 0."""
    t, t_next, t_prev = -math.log(s), -math.log(s_next), -math.log(s_prev)
    h = t_next - t
    c2 = (t_prev - t) / h
    p1, p2 = phis(h)
    b1, b2 = p1 - p2 / c2, p2 / c2
    return math.exp(-h) * x + h * (b1 * d + b2 * d_prev)


class Loop:
    """One denoise loop's res_multistep, per latent m ('v', 'a'): first(m, x) with the starting state, then
    after(m, k, sigmas, x_e) at each later yield k, where x_e is the state the tree's Euler step k-1 left; it returns
    the state to write back, or None to keep x_e (the first step)."""

    def __init__(self):
        self.prev: dict = {}

    def first(self, m, x):
        self.prev[m] = {"x": x, "live": x.abs().sum(-1, keepdim=True) > 0, "d": None}

    def after(self, m, k: int, sig, x_e):
        import torch
        i, p = k - 1, self.prev[m]
        s, s2 = sig[i], sig[i + 1]
        if not 0.0 < s2 < s <= 1.0:
            raise ValueError(f"{m} sigmas {s} -> {s2} out of order")
        d = p["x"] + s * (x_e - p["x"]) / (s - s2)
        x_new = None if p["d"] is None else torch.where(p["live"], step(p["x"], d, p["d"], sig[i - 1], s, s2), x_e)
        p["d"] = d
        # the next step starts from what the device holds: the bf16 of what was written
        p["x"] = x_e if x_new is None else x_new.to(torch.bfloat16).float()
        return x_new


def _denoise_module(pipe):
    """The module whose class defines the pipeline's _denoise (its tqdm runs the loop), or None."""
    for c in type(pipe).__mro__:
        if "_denoise" in vars(c):
            return sys.modules.get(c.__module__)
    return None


class _Proxy(types.ModuleType):
    def __init__(self, real):
        super().__init__("tqdm")
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def tqdm(self, iterable=None, *args, **kw):
        bar = self._real.tqdm(iterable, *args, **kw)
        act = dict(_ACTIVE)
        if kw.get("desc") != DESC or act.get("name") != RES_MULTISTEP:
            return bar
        return _run(act["pipe"], bar)


def _install(pipe) -> bool:
    """Wrap the pipeline module's tqdm (once per module) and this pipeline's _build_schedulers (once per object).
    False for a tree without the loop it steps (or one that imports tqdm other than as the module)."""
    mod = _denoise_module(pipe)
    if mod is None or not isinstance(getattr(mod, "tqdm", None), types.ModuleType) \
            or not hasattr(pipe, "_build_schedulers"):
        return False
    if not isinstance(mod.tqdm, _Proxy):
        mod.tqdm = _Proxy(mod.tqdm)
    if "_h3_sampler_sigmas" not in vars(pipe):
        orig = pipe._build_schedulers
        pipe._h3_sampler_sigmas = {}

        def build(n):
            out = orig(n)
            sig = pipe._h3_sampler_sigmas
            sig.clear()
            try:
                v, a = out
                sig.update(v=[float(x) for x in v.sigmas], a=[float(x) for x in a.sigmas])
            except Exception:       # no sigmas to step on: _run finds none and the render stays on Euler
                sig.clear()
            return out
        pipe._build_schedulers = build
    return True


@contextlib.contextmanager
def use(pipe, name: str):
    """Render with sampler `name` inside the block (EULER: the tree's own loop, untouched)."""
    if name not in (EULER, RES_MULTISTEP):
        raise ValueError(f"unknown sampler {name!r}")
    ok, why = name != EULER, "has no denoise loop to step"
    if ok:
        try:
            ok = _install(pipe)
        except Exception as e:      # a tree shaped otherwise: the render goes on with Euler, never fails
            ok, why = False, f"could not wrap its denoise loop ({type(e).__name__}: {e})"
    if not ok:
        if name != EULER and type(pipe) not in _NO_LOOP:
            _NO_LOOP.add(type(pipe))
            print(f"h3_sampler: {type(pipe).__name__} {why}, rendering with Euler", flush=True)
        yield
        return
    _ACTIVE.update(pipe=pipe, name=name)
    try:
        yield
    finally:
        _ACTIVE.clear()


def _step(pipe, loop: Loop, k: int, t):
    """At yield k of the tree's loop: record the starting latents (k = 0), else write res_multistep's state over
    the Euler step k-1 just took."""
    import torch
    import ttnn
    sig = pipe._h3_sampler_sigmas
    sv = sig.get("v")
    if not sv or abs((1.0 - float(t)) - sv[k]) > _TOL:
        raise ValueError(f"step {k} timestep {float(t)} is not 1 - the captured video sigma")
    for m, lat in (("v", pipe._tt_video), ("a", pipe._tt_audio)):
        x = ttnn.to_torch(ttnn.get_device_tensors(lat.value)[0]).float()
        if k == 0:
            if not torch.equal(x, ttnn.to_torch(ttnn.get_device_tensors(lat.value)[-1]).float()):
                raise ValueError(f"the {m} latent is not replicated over the mesh")
            loop.first(m, x)
            continue
        x_new = loop.after(m, k, sig[m], x)
        if x_new is not None:
            tmod = sys.modules[type(pipe._tt_video).__module__].tensor
            src = tmod.from_torch(x_new.to(torch.bfloat16), device=pipe.mesh_device, dtype=ttnn.bfloat16)
            try:
                ttnn.copy(src, lat.value)
            finally:
                ttnn.deallocate(src)
    if k:
        ttnn.synchronize_device(pipe.mesh_device)


def _run(pipe, it):
    """The tree's denoise iterator, with res_multistep's state written back between its Euler steps. Any failure
    there (a tree shaped otherwise, a mismatch, an error in the readback or write) leaves the rest of the render
    on Euler, said once in the log: the tree's own steps and forwards run outside it, so the job still renders."""
    loop, on = Loop(), True
    for k, t in enumerate(it):
        if on:
            try:
                _step(pipe, loop, k, t)
            except Exception as e:
                on = False
                print(f"h3_sampler: res_multistep off for the rest of this render, Euler from step {k} "
                      f"({type(e).__name__}: {e})", flush=True)
        yield t
