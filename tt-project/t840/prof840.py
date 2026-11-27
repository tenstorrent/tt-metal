# FastH3 t840: put the profiling marks (t767_prof.hpp of this folder) into a kernel snapshot. Profiling only,
# never pushed. t767's prof767.py placed its marks by the line numbers of ce7d111b5cdd's files; this one maps
# each of those lines onto the target file (difflib), so the same marks go into the ltx-rt tip's kernels, and it
# adds marks to the ring all-gather kernels, the SDPA writer and the dense op's kernels.
# usage: python prof840.py <target tree> <base tree (ce7d111b5cdd)> <t767_prof.hpp> [--gather]
#   trees: folders holding ttnn/cpp/ttnn/operations/... (git archive output); the target is changed in place.
import difflib
import shutil
import sys

T, B, HDR = sys.argv[1:4]
GATHER = "--gather" in sys.argv
K = "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels"
G = "ttnn/cpp/ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/kernels"
INC = '#include "{}ttnn/operations/transformer/sdpa/device/kernels/t767_prof.hpp"'
# Kernel ids (slot 33's cycles field): 1 sparse reader, 2 sparse compute, 3 gather reader, 4 gather writer
# (+16 for direction 1), 5 sparse writer, 6 dense reader, 7 dense compute, 8 dense writer, 9 balance pre-pass.
# (line in the base file, text expected on it, "b" before / "a" after, inserted text)
READER = [
    (24, "sparse_ring_balance_plan.hpp", "a", INC.format("")),
    (129, "void kernel_main() {", "a", "T767_INIT(); T767_ID(1);"),
    (460, "if constexpr (balance) {", "b", "T767_T0(bal);"),
    (503, "}", "a", "T767_ADD(29, bal);"),
    (526, "const uint32_t ring_id = [&]() -> uint32_t {", "b", "T767_T0(sync);"),
    (537, "}();", "a", "T767_ADD(16, sync); T767_MARK(0);"),
    (541, "continue;", "b", "T767_MARK(1);"),
    (573, "if (!q_pushed) {", "b", "T767_T0(q);"),
    (605, "}", "a", "T767_ADD(17, q);"),
    (609, "cb_plan.reserve_back(1);", "b", "T767_T0(pr);"),
    (609, "cb_plan.reserve_back(1);", "a", "T767_ADD(18, pr);"),
    (656, "for (uint32_t i = 0; i < n_res; ++i) {", "b", "T767_T0(plan);"),
    (657, "read_shard_slice(i);", "b", "T767_T0(mask);"),
    (657, "read_shard_slice(i);", "a", "T767_ADD(19, mask);"),
    (718, "}", "a", "T767_ADD(20, plan);"),
    (877, "if (g_ahead == 0) {", "b", "T767_T0(cw);"),
    (882, "}", "a", "T767_ADD(26, cw);"),
    (887, "g_grant_ahead();", "b", "T767_T0(gr);"),
    (887, "g_grant_ahead();", "a", "T767_ADD(31, gr);"),
    (896, "cb_k.reserve_back(k_chunk_tiles);", "b", "T767_T0(rs);"),
    (897, "cb_v.reserve_back(v_chunk_tiles);", "a", "T767_ADD(22, rs);"),
    (900, "{", "b", "T767_T0(df);"),
    (908, "}", "a", "T767_ADD(23, df);"),
    (917, "Semaphore<>(head_sender_semaphore_id).wait_min", "b", "T767_T0(cr);"),
    (917, "Semaphore<>(head_sender_semaphore_id).wait_min", "a", "T767_ADD(24, cr); T767_T0(mc);"),
    (949, "noc.async_writes_flushed();", "a", "T767_ADD(25, mc);"),
    (952, "{", "b", "T767_T0(stream);"),
    (990, "stream_piece(res_nb[i0], res_nq[i0], k, j < n_pieces);", "b", "T767_T0(ch);"),
    (990, "stream_piece(res_nb[i0], res_nq[i0], k, j < n_pieces);", "a", "T767_ADD(27, ch);"),
    (993, "stream_piece(res_nb[i0], res_nq[i0], k, j < n_pieces);", "b", "T767_T0(ch);"),
    (993, "stream_piece(res_nb[i0], res_nq[i0], k, j < n_pieces);", "a", "T767_ADD(27, ch);"),
    (995, "push_key_bias(k);", "b", "T767_T0(kb);"),
    (995, "push_key_bias(k);", "a", "T767_ADD(30, kb);"),
    (1002, "}", "a", "T767_ADD(21, stream);"),
    (1004, "if constexpr (pooled_route) {", "b", "T767_T0(pool);"),
    (1100, "}", "a", "T767_ADD(28, pool);"),
    (1102, "pooled_pending = false;", "b", "T767_MARK(1);"),
]
STREAMING = [
    (32, "sdpa_streaming_common.hpp", "a", INC.format("cpp/")),
    (273, "CircularBuffer(cb_v_in).wait_front(st.v_wait_tiles);", "b", "T767_T0(vw);"),
    (273, "CircularBuffer(cb_v_in).wait_front(st.v_wait_tiles);", "a", "T767_ADD(27, vw);"),
    (496, "CircularBuffer(cb_qkt_im).reserve_back(qk_cap);", "b", "T767_T0(kq);"),
    (498, "CircularBuffer(cb_q_in).wait_front(q_wait_tiles);", "a", "T767_ADD(20, kq); T767_T0(s1);"),
    (630, "CircularBuffer(cb_qkt_im).wait_front(qk_cap);", "a", "T767_ADD(21, s1); T767_T0(s2);"),
    (688, "CircularBuffer(cb_exp_max_diff).wait_front(stats_cap);", "a", "T767_ADD(22, s2); T767_T0(s2b);"),
    (748, "}", "a", "T767_ADD(23, s2b); T767_T0(s3);"),
    (847, "}", "a", "T767_SYNC(); T767_ADD(24, s3);"),
    (848, "}  // S2-S4", "a", "T767_T0(s5);"),
    (915, "sdpa_maybe_reconfig_data_format<cb_v_in, cb_sum_identity", "b", "T767_SYNC(); T767_ADD(25, s5); T767_T0(s6b);"),
    (963, "t6_semaphore_get<>(semaphore::PACK_DONE)", "a", "T767_SYNC(); T767_ADD(26, s6b);"),
    (1143, "plan_copy[kPlanInL1", "b", "T767_T0(pw);"),
    (1161, "}", "a", "T767_ADD(16, pw); T767_MARK(0);"),
    (1247, "sdpa_resident_piece_step_compact<", "b", "T767_T0(step);"),
    (1281, "step_n_bias);", "a", "T767_ADD(19, step);"),
    (1304, "CircularBuffer(cb_kt_in).wait_front(kt_entry_tiles);", "b", "T767_T0(pk);"),
    (1307, "sdpa_cb_pop_front_out_of_line(cb_v_in, v_entry_tiles);", "a", "T767_ADD(17, pk);"),
    (1330, "const auto step_pieces = [&]", "a", "T767_T0(sp);"),
    (1396, "if (n_group > 0) {", "b", "T767_ADD(32, sp);"),
    (1412, "}", "a", "T767_ADD(18, sp);"),
    (1420, "bool one_head = true;", "b", "T767_T0(loop);"),
    (1472, "}", "a", "T767_ADD(31, loop);"),
    (1477, "if constexpr (pooled_route) {", "b", "T767_T0(pool);"),
    (1513, "}", "a", "T767_ADD(29, pool);"),
    (1516, "if (is_last_ring_iter) {", "b", "T767_T0(nm);"),
    (1547, "}", "a", "T767_SYNC(); T767_ADD(28, nm);"),
    (1551, "}", "a", "T767_MARK(1);"),
]
KERNEL = [(26, "void kernel_main() {", "a", "T767_INIT(); T767_ID(2);")]
# New in t840 (lines of the target's own file: these kernels are the same on both heads)
SWRITER = [
    (22, "sparse_ring_balance_plan.hpp", "a", INC.format("")),
    (37, "void kernel_main() {", "a", "T767_INIT(); T767_ID(5);"),
]
BALANCE = [
    (12, "sparse_ring_balance_plan.hpp", "a", INC.format("")),
    (21, "void kernel_main() {", "a", "T767_INIT(); T767_ID(9);"),
]
DREADER = [
    (13, "ring_mla_packing_plan.hpp", "a", INC.format("")),
    (232, "void kernel_main() {", "a", "T767_INIT(); T767_ID(6);"),
]
DWRITER = [
    (17, "ring_mla_packing_plan.hpp", "a", INC.format("")),
    (481, "void kernel_main() {", "a", "T767_INIT(); T767_ID(8);"),
]
DCOMPUTE = [
    (20, "ring_mla_packing_plan.hpp", "a", INC.format("cpp/")),
    (36, "void kernel_main() {", "a", "T767_INIT(); T767_ID(7);"),
]
# Ring all-gather reader: 17 = start to own slice handed to the writer, 16 = wait for a slice to arrive (kind 0
# mark: its first part is here), 18 = signalling the SDPA reader, 19 = wait for the slice's second part (kind 1
# mark: all of it is here), 20 = reading a received slice back to relay it.
GREADER = [
    (13, "metadata_scalar_read.hpp", "a", INC.format("cpp/")),
    (131, "void kernel_main() {", "a", "T767_INIT(); T767_ID(3 + 16 * direction); T767_T0(loc);"),
    (361, "while (slices_received < slices_expected) {", "b", "T767_ADD(17, loc);"),
    (374, "const uint32_t next_slice = slices_received + 1;", "b", "T767_T0(rx);"),
    (379, "}", "a", "T767_ADD(16, rx); T767_MARK(0); T767_T0(sg);"),
    (400, "}", "a", "T767_ADD(18, sg); T767_T0(rx2);"),
    (407, "slices_received = next_slice;", "b", "T767_ADD(19, rx2); T767_MARK(1); T767_T0(fw);"),
    (527, "}", "a", "T767_ADD(20, fw);"),
]
# Ring all-gather writer: 17 = start to own slice sent (kind 0 mark), 18 = one relayed slice, waiting for the
# reader's packets included (kind 1 mark at its end), 19 = close (balance finish, barriers).
GWRITER = [
    (8, "core_local_mem.h", "a", INC.format("cpp/")),
    (150, "void kernel_main() {", "a", "T767_INIT(); T767_ID(4 + 16 * direction); T767_T0(loc);"),
    (465, "noc_obj.async_write_barrier();", "a", "T767_ADD(17, loc); T767_MARK(0);"),
    (502, "while (slice_writes < writes_expected) {", "a", "T767_T0(fw);"),
    (658, "slice_writes++;", "b", "T767_ADD(18, fw); T767_MARK(1);"),
    (661, "balance.finish(fabric_direction_connection);", "b", "T767_T0(fin);"),
    (667, "fabric_connection.close();", "b", "T767_ADD(19, fin);"),
]


def patch(root, rel, edits, base=None):
    path = f"{T}/{root}/{rel}"
    lines = open(path).read().split("\n")
    if any("T767_" in l for l in lines):
        sys.exit(f"{rel}: already has marks")
    to = {}  # base line number -> target line number
    if base:
        old = open(f"{B}/{root}/{rel}").read().split("\n")
        for a, b, n in difflib.SequenceMatcher(None, old, lines, autojunk=False).get_matching_blocks():
            for i in range(n):
                to[a + i + 1] = b + i + 1
    moved = 0
    for n0, want, where, text in sorted(edits, key=lambda e: (-e[0], e[2] == "b")):
        n = to.get(n0) if base else n0
        if n is None:
            sys.exit(f"{rel}:{n0}: the base line has no match in the target ({want!r})")
        moved += n != n0
        got = lines[n - 1].strip()
        if not (got == want or (len(want) > 3 and want in got)):
            sys.exit(f"{rel}:{n0}->{n}: expected {want!r}, found {got!r}")
        lines.insert(n - 1 if where == "b" else n, text)
    open(path, "w").write("\n".join(lines))
    print(f"{rel}: {len(edits)} marks ({moved} on a moved line)")


patch(K, "dataflow/sparse_ring_reader.cpp", READER, base=True)
patch(K, "compute/sparse_ring_streaming.hpp", STREAMING, base=True)
patch(K, "compute/sparse_ring_sdpa.cpp", KERNEL, base=True)
shutil.copy(HDR, f"{T}/{K}/t767_prof.hpp")
if GATHER:
    patch(K, "dataflow/sparse_ring_writer.cpp", SWRITER)
    patch(K, "dataflow/sparse_ring_balance.cpp", BALANCE)
    patch(K, "dataflow/ring_joint_reader.cpp", DREADER)
    patch(K, "dataflow/ring_joint_writer.cpp", DWRITER)
    patch(K, "compute/ring_joint_sdpa.cpp", DCOMPUTE)
    patch(G, "ring_attention_all_gather_reader.cpp", GREADER)
    patch(G, "ring_attention_all_gather_writer.cpp", GWRITER)
