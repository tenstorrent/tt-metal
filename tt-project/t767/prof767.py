# FastH3 t767: put the profiling marks (t767_prof.hpp, same folder as this script's header copy) into a kernel
# snapshot made by snap767.sh from the base commit. Profiling only, never pushed.
# usage: python prof767.py <snapshot kernels dir>
# Line numbers are those of COMMIT.build's files; each edit checks the text it expects on that line.
import sys

K = sys.argv[1]
INC = '#include "{}ttnn/operations/transformer/sdpa/device/kernels/t767_prof.hpp"'
# (line, text expected on it, "b" before / "a" after, inserted text)
READER = [
    (24, "sparse_ring_balance_plan.hpp", "a", INC.format("")),
    (129, "void kernel_main() {", "a", "T767_INIT();"),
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
KERNEL = [(26, "void kernel_main() {", "a", "T767_INIT();")]


def patch(rel, edits):
    path = f"{K}/{rel}"
    lines = open(path).read().split("\n")
    if any("T767_" in l for l in lines):
        sys.exit(f"{rel}: already has marks")
    for n, want, where, text in sorted(edits, key=lambda e: (-e[0], e[2] == "b")):
        got = lines[n - 1].strip()
        if not (got == want or (len(want) > 3 and want in got)):
            sys.exit(f"{rel}:{n}: expected {want!r}, found {got!r}")
        lines.insert(n - 1 if where == "b" else n, text)
    open(path, "w").write("\n".join(lines))
    print(f"{rel}: {len(edits)} marks")


patch("dataflow/sparse_ring_reader.cpp", READER)
patch("compute/sparse_ring_streaming.hpp", STREAMING)
patch("compute/sparse_ring_sdpa.cpp", KERNEL)
