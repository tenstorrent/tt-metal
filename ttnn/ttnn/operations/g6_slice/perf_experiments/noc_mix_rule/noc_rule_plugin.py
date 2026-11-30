"""pytest plugin (-p noc_rule_plugin, this dir on PYTHONPATH). NOC_RULE=<rule> replaces the op's noc_mix core choice
(g6_slice_program_descriptor._noc_groups) before the shared bench runs; the op files stay untouched.

rules (period 3, phase 2 throughout; programs the op leaves at noc_mix_period 0 stay at one group):
  skew   - the op's own rule (x + 2y) % 3 == 2 (no patch; the baseline)
  kmod   - Perf 2's assignment-order rule k % 3 == 2
  bank   - read-bank aware: cores are grouped by the DRAM/L1 bank of their FIRST read page; within each bank group,
           in assignment order, every 3rd core (j % 3 == 2) swaps. Every bank then sees ~1/3 of its readers on NoC1.
  row    - output-tile-row: a core swaps when the output tile row of its first page, start // out_wt, is
           = phase mod 3. Whole output rows go to NoC1 together; a row's read banks are (r * in_wt + c0 + c) % nb,
           so every read bank gets ~1/3 of its readers swapped on any grid width (pattern defined in page space).
  rowg   - row where total_out_pages < 2 * cores (every core but the remainder moves one page), else skew.
  bankx  - bank, but the j-th reader of a bank counts from a per-bank offset (j + bank) % 3 so the swapped
           columns of banks that share columns do not line up.
"""
import importlib
import os
from collections import Counter


def _first_in_page(plan, start):
    n4, b4, m4 = plan["n4"], plan["b4"], plan["m4"]
    in_ht, in_wt = plan["tensor_in_ht_tiles"], plan["tensor_in_wt_tiles"]
    out_ht, out_wt = plan["tensor_out_ht_tiles"], plan["tensor_out_wt_tiles"]
    image = start // (out_ht * out_wt)
    o0, o1 = image // m4[1], image % m4[1]
    th, tw = (start // out_wt) % out_ht, start % out_wt
    return (
        (((b4[0] + o0) * n4[1] + b4[1] + o1) * in_ht + plan["first_input_tile_row"] + th) * in_wt
        + plan["first_input_tile_col"]
        + tw
    )


def _rule(name):
    def groups(plan):
        period, phase = plan["noc_mix_period"], plan["noc_mix_phase"]
        a = plan["assignment"]
        if period == 0:
            return [False] * len(a)
        if name == "kmod":
            out = [k % period == phase for k in range(len(a))]
        elif name in ("row", "rowg"):
            wt = plan["tensor_out_wt_tiles"]
            # rowg: only where a core's first page fixes its read bank - every core but the remainder holds one page
            one_page = plan["total_out_pages"] < 2 * len(a)
            out = []
            for core, start, pages, shard in a:
                if (
                    not isinstance(start, int)
                    or plan["segments"] is not None
                    or plan["sharded"]
                    or (name == "rowg" and not one_page)
                ):
                    out.append((core.x + 2 * core.y) % period == phase)  # the op's own rule
                else:
                    out.append((start // wt) % period == phase)
        elif name in ("bank", "bankx"):
            nb = plan["in_num_banks"]
            seen = Counter()
            out = []
            for core, start, pages, shard in a:
                if not isinstance(start, int) or plan["segments"] is not None or plan["sharded"]:
                    b = 0  # not a page walk: fall back to assignment order
                else:
                    b = _first_in_page(plan, start) % nb
                j = seen[b] + (b if name == "bankx" else 0)
                out.append(j % period == phase)
                seen[b] += 1
        else:
            raise ValueError(name)
        if not getattr(groups, "_said", False):
            groups._said = True
            print(f"\nNOC_RULE {name} cores={len(a)} swapped={sum(out)}", flush=True)
        return out

    return groups


def pytest_configure(config):
    name = os.environ.get("NOC_RULE", "skew")
    if name == "skew":
        print("\nNOC_RULE skew (op's own)", flush=True)
        return
    import ttnn

    g6 = importlib.import_module("ttnn.operations.g6_slice.g6_slice")
    pd = importlib.import_module("ttnn.operations.g6_slice.g6_slice_program_descriptor")
    real_plan = g6._plan

    def plan_with_banks(input_tensor, *args, **kwargs):
        plan = real_plan(input_tensor, *args, **kwargs)
        bt = input_tensor.memory_config().buffer_type
        plan["in_num_banks"] = ttnn.get_memory_view(input_tensor.device(), bt).num_banks
        return plan

    g6._plan = plan_with_banks
    pd._noc_groups = _rule(name)
