"""Generates k_multi{2,3,4}/gen_repeat_shard_gather.cpp from k_runs': the reads round-robin over NB command
buffers of this RISC's NoC (read, write, write-reg, atomic), each set to a read state once and restored at the end."""
import shutil
from pathlib import Path

here = Path(__file__).parent
src = (here / "k_runs/gen_repeat_shard_gather.cpp").read_text()

ISSUE_OLD = src[src.index("// Raw read issue on a command buffer") : src.index("FORCE_INLINE void count_reads")]
ISSUE_NEW = """// Raw read issue, round-robin over NB command buffers of this RISC's NoC. A command buffer stays busy for
// ~25-35 cycles after a send (measured: one buffer 64 x 256 B local reads = 1.67 us); with NB buffers the
// poll on buffer b is mostly already satisfied when b comes round again.
constexpr uint32_t NB = SG_NB;
static_assert(NB >= 1 && NB <= 4, "SG_NB in 1..4");
static_assert(noc_mode == DM_DEDICATED_NOC || NB <= 2, "dynamic NoC mode: write and write-reg buffers alias");
constexpr uint32_t BUFS[4] = {read_cmd_buf, write_cmd_buf, write_reg_cmd_buf, write_at_cmd_buf};

template <uint32_t buf>
FORCE_INLINE void issue_on(uint32_t src_lo, uint32_t dst) {
    while (!noc_cmd_buf_ready(noc_index, buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_RET_ADDR_LO, dst);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_TARG_ADDR_LO, src_lo);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

// Issue on buffer k (0..NB-1): the buffer index is a compile-time constant in every branch.
FORCE_INLINE void issue_k(uint32_t k, uint32_t src_lo, uint32_t dst) {
    if constexpr (NB == 1) {
        issue_on<BUFS[0]>(src_lo, dst);
    } else {
        switch (k) {
            case 0: issue_on<BUFS[0]>(src_lo, dst); break;
            case 1: issue_on<BUFS[1]>(src_lo, dst); break;
            case 2: issue_on<BUFS[NB > 2 ? 2 : 0]>(src_lo, dst); break;
            default: issue_on<BUFS[NB > 3 ? 3 : 0]>(src_lo, dst); break;
        }
    }
}

"""
assert ISSUE_OLD
src = src.replace(ISSUE_OLD, ISSUE_NEW)

SETUP_OLD = "    ncrisc_noc_read_set_state<noc_mode, true /*one_packet*/>(noc_index, read_cmd_buf, 0, stick_bytes);\n"
SETUP_NEW = """    ncrisc_noc_read_set_state<noc_mode, true /*one_packet*/>(noc_index, read_cmd_buf, 0, stick_bytes);
    // Borrowed buffers (1..NB-1): saved, set to the read buffer's state, restored after the barrier.
    NocCmdBufState saved[NB];
    const uint32_t local_coord =
        static_cast<uint32_t>(get_noc_addr(0) >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
    for (uint32_t b = 0; b < NB; ++b) {
        if (b == 0) {
            continue;
        }
        while (!noc_cmd_buf_ready(noc_index, BUFS[b]));
        noc_cmd_buf_save_state(noc_index, BUFS[b], &saved[b]);
        NOC_CMD_BUF_WRITE_REG(noc_index, BUFS[b], NOC_CTRL,
            NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(1));
        NOC_CMD_BUF_WRITE_REG(noc_index, BUFS[b], NOC_RET_ADDR_COORDINATE, local_coord);
        NOC_CMD_BUF_WRITE_REG(noc_index, BUFS[b], NOC_RET_ADDR_MID, 0);
        NOC_CMD_BUF_WRITE_REG(noc_index, BUFS[b], NOC_TARG_ADDR_MID, 0);
        NOC_CMD_BUF_WRITE_REG(noc_index, BUFS[b], NOC_PACKET_TAG, 0);
        NOC_CMD_BUF_WRITE_REG(noc_index, BUFS[b], NOC_AT_LEN_BE, stick_bytes);
    }
    uint32_t nb = 0;  // next buffer
"""
assert SETUP_OLD in src
src = src.replace(SETUP_OLD, SETUP_NEW)

COORD_OLD = """                if (coord != cur_coord) {
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_COORDINATE, coord);
                    cur_coord = coord;
                }"""
COORD_NEW = """                if (coord != cur_coord) {
                    for (uint32_t b = 0; b < NB; ++b) {
                        while (!noc_cmd_buf_ready(noc_index, BUFS[b]));
                        NOC_CMD_BUF_WRITE_REG(noc_index, BUFS[b], NOC_TARG_ADDR_COORDINATE, coord);
                    }
                    cur_coord = coord;
                }"""
assert COORD_OLD in src
src = src.replace(COORD_OLD, COORD_NEW)

LOOP_OLD = """                    for (uint32_t c = 0; c < rep_w; ++c) {
                        issue_read(src_lo, dst + c * stick_bytes);
                    }"""
LOOP_NEW = """                    for (uint32_t c = 0; c < rep_w; ++c) {
                        issue_k(nb, src_lo, dst + c * stick_bytes);
                        nb = (nb + 1 == NB) ? 0 : nb + 1;
                    }"""
assert LOOP_OLD in src
src = src.replace(LOOP_OLD, LOOP_NEW)

END_OLD = """        noc_async_read_barrier();
    }"""
END_NEW = """        noc_async_read_barrier();
    }
    for (uint32_t b = 1; b < NB; ++b) {
        noc_cmd_buf_restore_state(noc_index, BUFS[b], &saved[b]);
    }"""
assert END_OLD in src
src = src.replace(END_OLD, END_NEW)

for nb in (1, 2, 3, 4):
    d = here / f"k_rr{nb}"
    d.mkdir(exist_ok=True)
    for f in (here / "k_runs").iterdir():
        shutil.copy(f, d / f.name)
    (d / "gen_repeat_shard_gather.cpp").write_text(f"#define SG_NB {nb}\n" + src)
print("ok")
