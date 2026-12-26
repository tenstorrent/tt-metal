# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run as a device job with python -m models.autoports.nemotron_cascade.tt.test_attention."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F


def pack_weights(w):
    q = w["q_proj.weight"].view(4, 1024, 2688)
    k, v = (w[f"{name}_proj.weight"].view(2, 128, 2688).repeat_interleave(2, 0) for name in "kv")
    return torch.cat([q, k, v], 1).transpose(1, 2), w["o_proj.weight"].T.reshape(4, 1024, 2688)


def project(mesh, weights, x, pos, table, cache):
    import ttnn

    from . import attention, layer

    def metadata(value):
        return ttnn.from_torch(
            value,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            device=mesh,
        )

    b = len(pos)
    meta = torch.full((1, 32), -1, dtype=torch.int32)
    meta[0, : 2 * b : 2] = torch.arange(b).flip(0)
    meta[0, 1 : 2 * b : 2] = torch.tensor(pos)
    out = layer.upload(mesh, torch.zeros(4, 32, 2688), True)
    src = layer.upload(mesh, F.pad(x, (0, 0, 0, 32 - b)))
    layer.run(
        mesh,
        b,
        "ATTENTION",
        40,
        src,
        *weights,
        out,
        metadata(meta),
        metadata(table),
        cache,
        attention.cbs(),
        attention.unpack_modes(),
    )
    return torch.stack([ttnn.to_torch(t).view(32, -1)[:b].float() for t in ttnn.get_device_tensors(out)])


def real_layer(mesh, index, goldens, tokens):
    from . import attention, layer

    print(f"Real attention {index} positions 0..{tokens-1}", flush=True)
    hidden = torch.load(goldens, mmap=True, weights_only=True)["hidden"]
    x = hidden[index, :tokens]
    residual = hidden[index + 1, :tokens] - x
    gamma, w = layer.Weights().layer(index)
    up, down = pack_weights(w)
    weights = (layer.upload(mesh, gamma.expand(32, -1)), layer.upload(mesh, up, True), layer.upload(mesh, down, True))
    cache = attention.prepare(mesh, (tokens + 127) // 128 + 1, 128)
    table = torch.zeros(1, 8192, dtype=torch.int32)
    table[0, : (tokens + 127) // 128] = torch.arange((tokens + 127) // 128, 0, -1)
    outputs = []
    for i in range(tokens):
        y = project(mesh, weights, x[i : i + 1], [i], table, cache).sum(0)
        if i in (0, 1, 15, 16, 31, 32, 63, tokens - 1):
            print(f"position={i} y={y[0,:4]} ref={residual[i,:4]}", flush=True)
        outputs.append(y)
    y = torch.cat(outputs)
    layer.check(y, residual)
    layer.check(y + x, hidden[index + 1, :tokens])
    return y.view(torch.int32)


def synthetic(mesh, batch, position, every_row):
    import ttnn

    from . import layer

    print(f"Synthetic B={batch}, max position={position}", flush=True)
    # Exact one-hot projections isolate attention from quantization of
    # projection weights and RMSNorm. ±1 inputs have unit RMS.
    x = torch.randint(0, 2, (batch, 2688)).float() * 2 - 1
    up = torch.eye(2688, 1280).expand(4, -1, -1)
    down = torch.eye(1024, 2688).expand(4, -1, -1)
    weights = (layer.upload(mesh, torch.ones(32, 2688)), layer.upload(mesh, up, True), layer.upload(mesh, down, True))
    positions = [max(0, position - 17 * i) for i in range(batch)]
    lengths = [p // 128 + 1 for p in positions]
    pages = sum(lengths)
    if pages > 8224:
        raise ValueError("Synthetic test exceeds the 1M shared cache budget")
    order = torch.randperm(pages)
    table = torch.zeros(batch, 8192, dtype=torch.int32)
    for i, ids in enumerate(order.split(lengths)):
        table[i, : len(ids)] = ids
    cache = [torch.randn(pages, 128, 128, dtype=torch.bfloat16) for _ in range(2)]
    gold = []
    for i, p in enumerate(positions):
        for c in cache:
            c[table[i, p // 128], p % 128 :] = float("nan")
        q = x[i, :1024].view(8, 128)
        k, v = [
            torch.cat([c[table[i, : lengths[i]]].flatten(0, 1)[:p].float(), x[i, offset : offset + 128].view(1, 128)])
            for c, offset in zip(cache, (1024, 1152), strict=True)
        ]
        gold.append(F.scaled_dot_product_attention(q, k, v).flatten())
    kv = [layer.upload(mesh, c) for c in cache]
    result = project(mesh, weights, x, positions, table, kv)
    for rank in result:
        layer.check(rank[:, :1024], torch.stack(gold))
        assert not rank[:, 1024:].count_nonzero()
    if batch > 1:
        for i in range(batch if every_row else 1):
            solo = project(mesh, weights, x[i : i + 1], positions[i : i + 1], table[i : i + 1], kv)
            torch.testing.assert_close(result[:, i : i + 1], solo, rtol=0, atol=0)
            assert torch.equal(result[:, i : i + 1].view(torch.int32), solo.view(torch.int32))
        print("Rows exactly matching B1", batch if every_row else 1, flush=True)
    for buf, offset in zip(kv, (1024, 1152), strict=True):
        host = ttnn.to_torch(ttnn.get_device_tensors(buf)[0])
        for i, p in enumerate(positions):
            torch.testing.assert_close(
                host[table[i, p // 128], p % 128].float(), x[i, offset : offset + 128], rtol=0, atol=0
            )
    return result.view(torch.int32)


def comparison_kernels(original, revision, folder="gqa-baseline"):
    """Compare only the attention mixer with an earlier compatible snapshot."""
    root = Path(os.environ["TT_METAL_HOME"])
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"], cwd=root, text=True
    ).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=root, check=True)
    directory = Path.cwd() / folder
    shutil.copytree(original, directory)
    tree = f"{commit}:models/autoports/nemotron_cascade/tt/kernels"
    names = ["attention_reader.hpp", "attention_writer.hpp", "attention_compute.hpp", "attention_state.hpp"]
    listing = subprocess.check_output(["git", "ls-tree", "--name-only", tree], cwd=root, text=True)
    for name in ("attention_pair.hpp", "attention_prefill_fused.hpp", "attention_max.hpp"):
        if name in listing.splitlines():
            names.append(name)
    for name in names:
        source = f"{commit}:models/autoports/nemotron_cascade/tt/kernels/{name}"
        (directory / name).write_bytes(subprocess.check_output(["git", "show", source], cwd=root))
    print("Baseline mixer", commit, flush=True)
    return directory


MERGE_STUDIES = ("short", "early", "factor", "both", "overlap", "held", "pages", "tree", "whole", "whole_early")


def hold_vectors(path, pages, tree):
    body = path.read_text()
    start = body.index("namespace cascade_attention")
    header = Path(__file__).with_name("kernels").joinpath("attention_state.hpp").read_text()
    body = body[:start] + header + body[start:]
    if pages:
        before = "cascade_state::accumulate<1, VectorMode::R>(m, f, new_m);"
        assert body.count(before) == 1
        body = body.replace(before, "update_page(m, f, new_m);")
    if tree:
        start = body.index("void merge_child(")
        for fifo in ("f", "child_f"):
            for op in ("reserve_back", "pop_front"):
                text = f"    cb_{op}({fifo}, 1);\n"
                assert body[start:].count(text) == 1
                body = body[:start] + body[start:].replace(text, "")
        a = body.index("    tile_regs_commit();", start)
        b = body.index("    cb_push_back(new_l", a)
        body = (
            body[:a]
            + """
    ckernel::cascade_save_factors<true>();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(2, new_m);
    tile_regs_release();
    cb_push_back(new_m, 1);
    cb_wait_front(l, 1);
    cb_wait_front(child_l, 1);
    cb_reserve_back(new_l, 1);
    tile_regs_acquire();
    copy_tile(l, 0, 0);
    copy_tile(child_l, 0, 1);
    ckernel::cascade_apply_factors<true, false>();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, new_l);
    tile_regs_release();
    cb_wait_front(o, 4);
    cb_wait_front(child_o, 4);
    cb_reserve_back(new_o, 4);
    update_values<true>(o, child_o, new_o);
"""
            + body[b:]
        )
    path.write_text(body)


def study_kernels(original, name):
    """Generate a private kernel tree. The production build has no experiment flags."""
    directory = Path.cwd() / f"gqa-merge-{name}"
    shutil.copytree(original, directory)
    candidate = name
    if name in ("tree", "whole", "whole_early"):
        name = "overlap" if name == "whole_early" else "both"
    if name in ("short", "early", "both", "overlap"):
        path = directory / "attention_writer.hpp"
        body = path.read_text()
        begin = body.index("    noc_async_read(", body.index("inline void receive("))
        end = body.index("    cb_push_back(25, 4);", begin)
        early = name in ("early", "overlap")
        read = """
    // A rank has eight query rows. Only the upper eight rows of each
    // face in the top half of the tile participate in later arithmetic.
    constexpr uint32_t live = 8 * 16 * sizeof(float);
    noc_async_read(peer_addr(child, get_read_ptr(state)), get_write_ptr(23), live);
    noc_async_read(peer_addr(child, get_read_ptr(state + 1)), get_write_ptr(24), live);
"""
        announce = """
    noc_async_read_barrier();
    cb_push_back(23, 1);
    cb_push_back(24, 1);
"""
        products = """
    const uint32_t first = get_read_ptr(state + 2);
    const uint32_t target = get_write_ptr(25);
    for (uint32_t tile = 0; tile < 4; ++tile) {
        for (uint32_t face = 0; face < 2; ++face) {
            const auto offset = tile * 4096 + face * 1024;
            noc_async_read(peer_addr(child, first + offset), target + offset, live);
        }
    }
"""
        read += announce + products + "    noc_async_read_barrier();\n" if early else products + announce
        path.write_text(body[:begin] + read + body[end:])
    if name in ("factor", "both", "overlap"):
        path = directory / "attention_compute.hpp"
        body = path.read_text()
        start = body.index("namespace cascade_attention")
        header = Path(__file__).with_name("kernels").joinpath("attention_pair.hpp").read_text()
        body = body[:start] + header + body[start:]
        begin = body.index("    binary_max_tile_init();", body.index("void merge_child("))
        end = body.index("    tile_regs_commit();", begin)
        body = (
            body[:begin]
            + """
    binary_max_tile_init();
    ckernel::cascade_merge_factors<scale>();
    exp_tile_init<false>();
    ckernel::cascade_exp_eight(0);
    ckernel::cascade_exp_eight(1);
"""
            + body[end:]
        )
        path.write_text(body)
    if candidate in ("held", "pages", "tree", "whole", "whole_early"):
        hold_vectors(
            directory / "attention_compute.hpp", candidate in ("pages", "whole", "whole_early"), candidate != "pages"
        )
    return directory


class FullSync:
    """Per-study compute configuration, independent of the selected model defaults."""

    def __init__(self, ttnn):
        self.ttnn = ttnn

    def __getattr__(self, name):
        return getattr(self.ttnn, name)

    def ComputeConfigDescriptor(self, **config):
        config["dst_full_sync_en"] = True
        return self.ttnn.ComputeConfigDescriptor(**config)


def place_direct(directory):
    path = directory / "attention_compute.hpp"
    body = path.read_text()
    a = body.index("    for (uint32_t page = leaf;")
    b = body.index("        cb_pop_front(q, 4);", a)
    body = (
        body[:a]
        + """    // The last leaf on this worker retains the writer's expected
            // bank parity. Other leaves finish in a left-child stack
            // slot. Each new left subtree is one level above the last
            // completed right sibling, or at level zero for even leaves.
            const bool save = leaf + 1 < end;
            for (uint32_t page = leaf; page < pages; page += 96) {
                const bool direct = save && !(leaf & 1) && page + 96 >= pages;
                const uint32_t next = direct ? 37 : 37 - state;
                page_step(page == leaf, page == pages - 1 && pos % 128 != 127, state, next);
                state = next;
            }
            for (uint32_t stride = 1, level = 0; stride < width; stride *= 2, ++level) {
                if (leaf & stride) {
                    const uint32_t saved = 37 + level * 3;
                    const bool direct = save && !(leaf & (stride * 2));
                    const uint32_t next = direct ? saved + 3 : 37 - state;
                    merge_child(saved, next, state);
                    state = next;
                } else if (save) {
                    break;
                }
            }
        }
"""
        + body[b:]
    )
    path.write_text(body)


def score_kernels(original, name):
    """Reuse the complete-page prefill arithmetic but visit eight active rows."""
    directory = comparison_kernels(original, "9aa1e408a00", f"gqa-full-{name}")
    if name in ("stack", "joined"):
        place_direct(directory)
    if name in ("sync", "stack"):
        return directory
    maximum = directory / "attention_max.hpp"
    source = maximum.read_text()
    assert source.count("pair < 4;") == 1
    maximum.write_text(source.replace("pair < 4;", "pair < 1;"))
    score = (original / "attention_scores.hpp").read_text()
    path = directory / "attention_compute.hpp"
    body = path.read_text()
    pos = body.index("// Decode has eight")
    body = body[:pos] + "}  // namespace cascade_attention\n" + score + "\nnamespace cascade_attention {\n" + body[pos:]
    start = body.index("    reconfig_data_format(k, q);", body.index("inline void page_step("))
    end = body.index("    reconfig_data_format(v, scores);", start)
    body = (
        body[:start]
        + """
    if (!masked) {
        complete_scores(first, m, new_m);
    } else {
"""
        + body[start:end]
        + """
        if (!first) {
            cascade_factor<scale, factor_vectors>(m, new_m, f, 1);
            cb_pop_front(m, 1);
        }
    }
"""
        + body[end:].replace(
            "        cascade_factor<scale, factor_vectors>(m, new_m, f, 1);\n        cb_pop_front(m, 1);\n", ""
        )
    )
    if name in ("pv", "joined"):
        values = (directory / "attention_prefill_fused.hpp").read_text()
        assert values.count("band < 8;") == 1
        values = values.replace("band < 8;", "band < 2;")
        values = values.replace('#include "attention_prefill_overlap.hpp"', "")
        values = values.replace(
            "namespace cascade_prefill {\n", "namespace cascade_prefill {\nconstexpr uint32_t heads = 1;\n"
        )
        pos = body.index("namespace cascade_attention")
        body = body[:pos] + values + body[pos:]
        begin = body.index("    reconfig_data_format(v, scores);", body.index("inline void page_step("))
        end = body.index("\n}", begin)
        body = body[:begin] + "    cascade_prefill::output_page<scores, v, f>(m, new_m, first);" + body[end:]
    path.write_text(body)
    return directory


def main():
    import ttnn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", nargs="*", type=int, default=[5])
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--goldens", type=Path, default=Path("/tmp/cascade-reference/short.pt"))
    parser.add_argument("--positions", nargs="*", type=int, default=[128, 379, 8192, 32768])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--every-row", action="store_true")
    parser.add_argument("--extra-cases", nargs="+", default=[], metavar="BATCH,POSITION")
    parser.add_argument("--profile", nargs="+", type=int)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--against", help="A local ancestor with the same CB layout and compatible headers")
    parser.add_argument("--merge-studies", choices=MERGE_STUDIES, nargs="+", default=[])
    parser.add_argument("--score-studies", choices=("stack", "sync", "qk", "pv", "joined"), nargs="+", default=[])
    parser.add_argument("--unity-pair", action="store_true", help="Compare corrected factors over eight vs all rows")
    parser.add_argument(
        "--fused-pair", action="store_true", help="Compare full-DST SDPA and direct stack with original"
    )
    args = parser.parse_args()
    if args.fused_pair and (args.against or args.merge_studies or args.score_studies or args.unity_pair):
        parser.error("--fused-pair uses its own three-run comparison")
    if args.against or args.score_studies or args.merge_studies:
        os.environ["CASCADE_FUSED_GQA"] = "0"
    if args.unity_pair and (args.against or args.merge_studies or args.score_studies):
        parser.error("--unity-pair uses its own three-run comparison")
    if args.profile:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    torch.set_num_threads(2)
    torch.manual_seed(794)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=32000000 if args.profile else 16000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        print(
            "NoC0 worker diagonal",
            [mesh.worker_core_from_logical_core(ttnn.CoreCoord(i, i)) for i in range(10)],
            flush=True,
        )
        from . import layer

        original = layer.KERNELS
        baseline = None
        if (args.against or args.merge_studies or args.score_studies or args.unity_pair or args.fused_pair) and not (
            args.layers or args.positions or args.extra_cases
        ):
            raise ValueError("Select at least one bitwise comparison")
        variants = [comparison_kernels(original, args.against), original] if args.against else [original]
        if args.merge_studies:
            # The controlled study isolates each change relative to its
            # archived kernel tree, including the two prior arithmetic headers.
            archived = comparison_kernels(original, "a0586a133f2", "gqa-archive")
            variants.append(archived)
            variants.extend(study_kernels(archived, mode) for mode in args.merge_studies)
            variants.append(original)
        studies = {score_kernels(original, mode): mode for mode in args.score_studies}
        if studies:
            variants.extend(studies)
            variants.append(original)
        if args.unity_pair or args.fused_pair:
            variants = [original] * 3
        for run_index, variant in enumerate(variants):
            if args.fused_pair:
                os.environ["CASCADE_FUSED_GQA"] = ("0", "1", "0")[run_index]
                print("Compare full-DST decode", os.environ["CASCADE_FUSED_GQA"], flush=True)
            if args.unity_pair:
                os.environ["CASCADE_UNITY"] = ("2", "1", "2")[run_index]
                print("Compare corrected decode", os.environ["CASCADE_UNITY"], flush=True)
            layer.ttnn = FullSync(ttnn) if studies.get(variant) in ("sync", "qk", "pv", "joined") else ttnn
            layer.KERNELS = variant
            print("Mixer kernels", variant, flush=True)
            torch.manual_seed(794)
            values = []
            for index in args.layers:
                values.append(real_layer(mesh, index, args.goldens, args.tokens))
            for position in args.positions:
                values.append(synthetic(mesh, args.batch, position, args.every_row))
            for case in args.extra_cases:
                batch, position = map(int, case.split(","))
                if not (1 <= batch <= 16 and 0 <= position < 1048576):
                    raise ValueError("Synthetic case exceeds the served range")
                values.append(synthetic(mesh, batch, position, args.every_row))
            if args.profile:
                from .profile_layer import profile

                source = torch.load(args.goldens, weights_only=True, mmap=True)
                weights = layer.Weights()
                for batch in sorted({1, args.batch}):
                    for context in args.profile:
                        torch.manual_seed(502)
                        profile(mesh, weights, source, 5, batch, args.reps, False, context=context)
            if baseline is None:
                baseline = values
            else:
                for a, b in zip(baseline, values, strict=True):
                    assert torch.equal(a, b), int(torch.count_nonzero(a != b))
                print("Bitwise baseline match", variant, flush=True)
        layer.KERNELS = original
        layer.ttnn = ttnn
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
