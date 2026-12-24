"""p7demo: where P's DRAM goes (P-in-rel7 headroom). ``dram(md)`` = the allocator's per-bank view; ``breakdown(roots, md)`` walks the given objects
(P's runtime, its KV caches) for device tensors in DRAM, dedups them, and sums their per-chip bytes by kind (attribute path keywords), / 8 banks
(interleaved DRAM). Sizes are computed from shape x dtype (bfloat8_b 1088 / 1024 B, bfloat4_b 576 / 1024 B per value), so they are an estimate
of the allocation [C]; the stage deltas from the allocator are the measurement [M]."""
import json
import re

ELEM = {
    "BFLOAT16": 2.0,
    "FLOAT32": 4.0,
    "UINT32": 4.0,
    "INT32": 4.0,
    "UINT16": 2.0,
    "UINT8": 1.0,
    "BFLOAT8_B": 1088 / 1024,
    "BFLOAT4_B": 576 / 1024,
}
KINDS = [  # (kind, regex over the lower-case attribute path), first match wins
    ("routed_experts", r"expert|w_gu|w_d\b|routed|moe_blk|flat"),
    ("shared_expert", r"shared"),
    ("engram", r"engram"),
    ("kv_slots", r"kv|slab|slot|cache|history|window|ring|snapshot"),
    ("attention_dense", r"attn|wq|wkv|wo_|q_a|q_b|kv_a|kv_b|compress|index|rope"),
    ("norms_mhc", r"norm|mhc|hc_|collapse"),
    ("embed_head", r"embed|head|lm_"),
    ("router", r"router|gate"),
]
BANKS = 8


def dram(md):
    import ttnn

    ttnn.synchronize_device(md)
    mv = ttnn.get_memory_view(md, ttnn.BufferType.DRAM)
    return dict(
        alloc_mib=round(mv.total_bytes_allocated_per_bank / 2**20, 1),
        free_mib=round(mv.total_bytes_free_per_bank / 2**20, 1),
    )


def l1_small(md):
    """the L1_SMALL bank's allocated / free bytes (per bank), or None where it cannot be read"""
    try:
        import ttnn

        mv = ttnn.get_memory_view(md, ttnn.BufferType.L1_SMALL)
        return dict(alloc=int(mv.total_bytes_allocated_per_bank), free=int(mv.total_bytes_free_per_bank))
    except Exception:  # noqa: BLE001
        return None


def l1_small_need(lane_delta, lane_slab, size_slab, reserve):
    """DSV41_RFP2_FINAL_SIZES: the L1_SMALL a bank an added P size needs before it builds [C]: what the lane's build took (lane_delta [M],
    with the shared snapshot sends already shared), its words slab swapped for the added size's, plus what the serving warm still takes
    after P (reserve). -> bytes"""
    return int(lane_delta) - int(lane_slab) + int(size_slab) + int(reserve)


def _is_tensor(x):
    return type(x).__name__ == "Tensor" and type(x).__module__.startswith("ttnn")


def _bytes_per_chip(t):
    """per-device bytes of a DRAM device tensor (0 for host / L1 tensors)"""
    try:
        if "DEVICE" not in str(t.storage_type()).upper():
            return 0
        mc = t.memory_config()
        if "DRAM" not in str(mc.buffer_type).upper():
            return 0
        shape = list(t.padded_shape)
        vol = 1
        for s in shape:
            vol *= int(s)
        dt = str(t.dtype).split(".")[-1].upper()
        return vol * ELEM.get(dt, 2.0)
    except Exception:  # noqa: BLE001 - deallocated / odd tensors
        return 0


def _buf_key(t):
    """a device tensor's buffer identity (its address, else the object): the same buffer behind two Python wrappers counts once"""
    try:
        return ("addr", int(t.buffer_address()))
    except Exception:  # noqa: BLE001
        return ("id", id(t))


# nanobind objects without __dict__ that hold device tensors (the MoE block's prepared weights): their tensor attributes by name
_NB_FIELDS = {
    "MoEHeadWeights": ("w", "w_router", "router_bias", "router_index"),
    "MoEBlockWeights": ("head", "expert_ids", "gate_up", "down"),
}


def breakdown(roots, max_objects=3_000_000, exclude=None, collect=None):
    """roots: {name: object}. -> dict(kind -> MiB per bank [C]), top paths, n tensors. ``exclude``: buffer keys (_buf_key) not counted (a
    sibling P size's breakdown without the main model's buffers); ``collect``: a set the counted buffers' keys are added to
    """
    seen, out, top = set(), {}, []
    stack = [(name, obj, 0) for name, obj in roots.items()]
    n_obj = 0
    while stack and n_obj < max_objects:
        path, x, d = stack.pop()
        n_obj += 1
        if id(x) in seen or d > 14:
            continue
        seen.add(id(x))
        if _is_tensor(x):
            b = _bytes_per_chip(x)
            if b:
                bk = _buf_key(x)
                if exclude is not None and bk in exclude:
                    continue
                if collect is not None:
                    if bk in collect and exclude is not None:
                        continue
                    collect.add(bk)
                kind = next((k for k, rx in KINDS if re.search(rx, path.lower())), "other")
                out[kind] = out.get(kind, 0.0) + b
                top.append((b, path, kind))
            continue
        if isinstance(x, (str, bytes, int, float, bool, type(None))) or type(x).__name__ in (
            "module",
            "function",
            "builtin_function_or_method",
            "type",
            "method",
        ):
            continue
        nb = _NB_FIELDS.get(type(x).__name__)
        if nb is not None:
            stack.extend((f"{path}.{a}", getattr(x, a, None), d + 1) for a in nb)
            continue
        if isinstance(x, dict):
            items = list(x.items())[:20000]
            stack.extend((f"{path}[{k!r}]"[:300], v, d + 1) for k, v in items)
        elif isinstance(x, (list, tuple, set)):
            stack.extend((f"{path}[{i}]", v, d + 1) for i, v in enumerate(list(x)[:20000]))
        elif hasattr(x, "__dict__") and not type(x).__module__.startswith(
            ("torch", "numpy", "loguru", "threading", "queue", "concurrent")
        ):
            try:
                stack.extend((f"{path}.{k}", v, d + 1) for k, v in vars(x).items())
            except TypeError:
                pass
    mib = {k: round(v / BANKS / 2**20, 1) for k, v in sorted(out.items(), key=lambda kv: -kv[1])}
    top.sort(key=lambda t: -t[0])
    by_name, n_name = {}, {}
    for (
        b_,
        p_,
        _k,
    ) in (
        top
    ):  # leaf name: the last two attribute components, indices stripped (e.g. attention.rope.sin -> rope.sin, blocks[3].moe_block.w_gu -> moe_block.w_gu)
        comps = [c for c in re.sub(r"\[[^\]]*\]", "", p_).split(".") if c]
        nm = ".".join(comps[-2:])
        by_name[nm] = by_name.get(nm, 0.0) + b_
        n_name[nm] = n_name.get(nm, 0) + 1
    by_name = {
        k: (round(v / BANKS / 2**20, 2), n_name[k]) for k, v in sorted(by_name.items(), key=lambda kv: -kv[1])[:60]
    }
    return dict(
        mib_per_bank=mib,
        total_mib_per_bank=round(sum(out.values()) / BANKS / 2**20, 1),
        n_tensors=len(top),
        top=[(round(b / BANKS / 2**20, 2), p, k) for b, p, k in top[:40]],
        by_name=by_name,
        objects_walked=n_obj,
    )


def dumps(d):
    return json.dumps(d, default=str)
