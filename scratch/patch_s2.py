"""One-off: add the T1891_FWD hooks (job s2) to drive1891.py."""
import sys
from pathlib import Path

p = Path(sys.argv[1])
s = p.read_text()

a = 'STAGES = os.environ.get("T1891_STAGES", "0") == "1"  # each clip row gets hashes of the request\'s stages\n'
assert s.count(a) == 1
s = s.replace(
    a,
    a
    + 'FWD = os.environ.get("T1891_FWD", "0") == "1"  # hash each forward\'s inputs, blocks and outputs on every device\n'
    + 'FWD_BUDGET = float(os.environ.get("T1891_FWD_BUDGET", "60"))  # seconds of read-back a process may spend\n'
    + 'SETUP = "first" if "traces" in LOAD else "lazy"  # audio decode traces captured before the first forward, or not\n',
)

cls = '''class _Fwd:
    """T1891_FWD: hash what each denoise forward reads and hands on, on every device, down to a block's parts.

    One row per point in fwd-<setup>.jsonl (forward, point, per-device digests of the raw bytes, the program cache
    count, the first device's buffer address), a sample of each point and the whole outputs in fwd-<setup>-f<N>.npz.
    The second set-up of a job reads the first one's rows and names the first point that differs.
    """

    def __init__(self, pipeline, transformer):
        self.dev = pipeline.mesh_device
        self.tr = transformer
        self.f = -1
        self.spent = 0.0
        self.rows, self.keep, self.calls = [], {}, {}
        self.block = None
        self.live = False
        self.pc0 = None
        self.diverged = None
        self.stop_sub = None
        self.other = {}
        other = ROOT / "fwd-lazy.jsonl"
        if SETUP != "lazy" and other.exists():
            for line in other.read_text().splitlines():
                r = json.loads(line)
                self.other[(r["f"], r["at"])] = r["sha"]
        put = object.__setattr__
        put(transformer, "prologue", self._prologue(transformer.prologue))
        put(transformer, "epilogue", self._epilogue(transformer.epilogue))
        seen = set()
        for i, block in enumerate(transformer.transformer_blocks):
            put(block, "forward", self._wrap(block.forward, None, "blk", i))
            for part in ("norm1", "attn", "norm2", "ff"):
                mod = getattr(block, part, None)
                if mod is not None and hasattr(mod, "forward") and id(mod) not in seen:
                    seen.add(id(mod))
                    put(mod, "forward", self._wrap(mod.forward, part, "sub", None))
        _append({"kind": "fwd_hooks", "setup": SETUP, "blocks": i + 1, "parts": len(seen), "other": len(self.other)})

    def _pc(self):
        try:
            return int(self.dev.num_program_cache_entries())
        except Exception:  # noqa: BLE001
            return None

    def _mem(self):
        out = {}
        for kind in ("DRAM", "L1", "TRACE"):
            try:
                v = ttnn.get_memory_view(self.dev, getattr(ttnn.BufferType, kind))
                out[kind] = [int(v.total_bytes_allocated_per_bank), int(v.largest_contiguous_bytes_free_per_bank)]
            except Exception as exc:  # noqa: BLE001
                out[kind] = f"unread:{type(exc).__name__}"
        return out

    def _mode(self, level):
        """Every device, the first device only, or no read: by the level and the read-back seconds spent."""
        if level == "fwd":
            return "all"
        if level == "one":
            return "one"
        if level == "blk":
            return "all" if self.spent < FWD_BUDGET else ("one" if self.spent < 1.3 * FWD_BUDGET else None)
        if self.f != 0 or self.spent >= 0.5 * FWD_BUDGET:
            return None
        if self.stop_sub is not None and (self.block or 0) > self.stop_sub:
            return None
        return "all"

    def _leaves(self, name, x):
        if isinstance(x, (ttnn.Tensor, torch.Tensor, np.ndarray)) or isinstance(x, (bool, int, float, str)):
            yield name, x
        elif isinstance(x, dict):
            for key, val in x.items():
                yield from self._leaves(f"{name}.{key}", val)
        elif isinstance(x, (list, tuple)):
            for n, val in enumerate(x):
                yield from self._leaves(f"{name}.{n}", val)

    def _read(self, x, mode):
        """Per-device digests of the raw bytes, a sample of the values, the arrays themselves."""
        if isinstance(x, ttnn.Tensor):
            parts = ttnn.get_device_tensors(x)
            parts = [ttnn.to_torch(p) for p in (parts if mode == "all" else parts[:1])]
        else:
            parts = [torch.as_tensor(x)]
        digs, samples, full = [], [], []
        for t in parts:
            t = t.detach().cpu().contiguous()
            raw = t.view(torch.int16).numpy() if t.dtype == torch.bfloat16 else t.numpy()
            digs.append(hashlib.blake2b(np.ascontiguousarray(raw), digest_size=4).hexdigest())
            flat = t.reshape(-1)
            samples.append(flat[:: max(1, flat.numel() // 1024)][:1024].float().numpy())
            full.append(flat)
        return digs, samples, full

    def _point(self, at, x, level, keep=False):
        mode = self._mode(level)
        if mode is None:
            return
        t0 = time.perf_counter()
        pc = self._pc()
        for name, leaf in self._leaves(at, x):
            row = {"f": self.f, "at": name, "lvl": level, "pc": pc}
            if isinstance(leaf, (bool, int, float, str)):
                row.update(val=repr(leaf)[:80], sha=repr(leaf)[:80])
            else:
                try:
                    digs, samples, full = self._read(leaf, mode)
                    row.update(
                        shape=[int(d) for d in leaf.shape],
                        dtype=str(leaf.dtype).split(".")[-1],
                        ndev=len(digs),
                        sha=hashlib.blake2b("".join(digs).encode(), digest_size=6).hexdigest(),
                        dev=digs,
                    )
                    self.keep[name.replace("/", "_")] = np.concatenate(samples)
                    if keep:
                        self.keep["full." + name] = np.concatenate([f.float().numpy() for f in full])
                except Exception as exc:  # noqa: BLE001 (a point that cannot be read is named, the clip goes on)
                    row["sha"] = f"unread:{type(exc).__name__}:{str(exc)[:80]}"
                try:
                    row["addr"] = int(leaf.buffer_address())
                except Exception:  # noqa: BLE001
                    pass
            self.rows.append(row)
            want = self.other.get((self.f, name))
            if want is not None and want != row["sha"] and self.diverged is None:
                self.diverged = {"f": self.f, "at": name, "lvl": level}
                self.stop_sub = (self.block or 0) + 1
                _append({"kind": "fwd_diverged", "setup": SETUP, **self.diverged, "lazy": want, "here": row["sha"]})
        self.spent += time.perf_counter() - t0

    def _prologue(self, inner):
        def run(*a, **k):
            self.f += 1
            self.rows, self.keep, self.calls = [], {}, {}
            self.block = None
            self.live = not k.get("traced")
            self.pc0 = self._pc()
            self.rows.append(
                {"f": self.f, "at": "start", "lvl": "fwd", "pc": self.pc0, "traced": bool(k.get("traced")),
                 "mem": self._mem(), "sha": "-"}
            )
            self._point("in", {key: val for key, val in k.items() if key != "traced"}, "fwd")
            if self.f == 0:
                self._point("adaln", getattr(self.tr, "_adaln_tables", None), "one")
            hidden, carry = inner(*a, **k)
            self._point("pro.hidden", hidden, "fwd")
            self._point("pro.args", tuple(carry.stack_args), "fwd")
            self._point("pro.kwargs", dict(carry.stack_kwargs or {}), "one")
            return hidden, carry

        return run

    def _wrap(self, inner, part, level, index):
        def run(*a, **k):
            if level == "blk":
                self.block = index
            out = inner(*a, **k)
            if self.live:
                name = "b--" if self.block is None else f"b{self.block:02d}"
                name = name if part is None else f"{name}.{part}"
                n = self.calls.get(name, 0)
                self.calls[name] = n + 1
                self._point(name if not n else f"{name}#{n}", out, level)
            return out

        return run

    def _epilogue(self, inner):
        def run(*a, **k):
            self.block = None
            out = inner(*a, **k)
            self._point("out", out, "fwd", keep=True)
            self._end()
            return out

        return run

    def _end(self):
        t0 = time.perf_counter()
        with open(ROOT / f"fwd-{SETUP}.jsonl", "a") as f:
            for row in self.rows:
                f.write(json.dumps(row) + "\\n")
        np.savez(ROOT / f"fwd-{SETUP}-f{self.f}.npz", **self.keep)
        out = [r["sha"] for r in self.rows if r["at"].startswith("out")]
        self.spent += time.perf_counter() - t0
        _append(
            {"kind": "fwd", "setup": SETUP, "f": self.f, "points": len(self.rows), "spent_s": round(self.spent, 1),
             "pc0": self.pc0, "pc1": self._pc(), "out_sha": out, "diverged": self.diverged}
        )
        self.rows, self.keep = [], {}


'''
b = "def _clips(pipeline, stacks):\n"
assert s.count(b) == 1
s = s.replace(b, cls + b)

c = "        row.update(\n            wall_s=round(wall, 3),\n"
assert s.count(c) == 1
s = s.replace(
    c,
    "        if FWD:\n"
    '            np.save(ROOT / f"clip-{SETUP}-frames.npy", frames)\n'
    '            np.save(ROOT / f"clip-{SETUP}-sound.npy", sound)\n' + c,
)

d = '            with _Stage("dit"):\n                pipeline._prepare_transformer()\n'
assert s.count(d) == 1
s = s.replace(
    d,
    '            with _Stage("dit"):\n                transformer = pipeline._prepare_transformer()\n'
    "            if FWD:\n                _Fwd(pipeline, transformer)\n",
)
p.write_text(s)
