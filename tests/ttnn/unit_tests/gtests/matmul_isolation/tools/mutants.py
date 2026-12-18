# Planted bugs for the isolation tests. Each is a list of exact edits to the current kernel source;
# an edit that no longer matches exactly once fails loudly, so drift in the kernels is noticed.
#
#   python3 mutants.py <out dir>        writes <out dir>/<name>.cpp and prints "name env test" lines
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[6]
DATAFLOW = REPO / "ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow"
IN0 = (
    DATAFLOW / "reader_bmm_tile_layout_in0_sender_padding_metal2.cpp",
    "TT_MATMUL_ISOLATE_IN0_SENDER_SOURCE",
    "In0ReaderPerConfig",
)
IN0_BS = (
    DATAFLOW / "reader_bmm_tile_layout_in0_sender_receiver_padding_block_sharded_metal2.cpp",
    "TT_MATMUL_ISOLATE_IN0_SENDER_SOURCE",
    "In0ReaderPerConfig",
)
IN1 = (
    DATAFLOW / "reader_bmm_tile_layout_in1_sender_writer_padding_metal2.cpp",
    "TT_MATMUL_ISOLATE_IN1_SENDER_SOURCE",
    "In1ReaderWriterPerConfig",
)

# Spelled indirectly so formatters that rewrite C++ integer types leave the snippets alone.
U32 = "".join(["u", "i", "nt", "32", "_t"])

MUTANTS = {
    "no_bw_reread": (
        IN0,
        [
            (
                "                for ({u32} bw = 0; bw < num_blocks_w_dim; ++bw) {\n#ifdef IN0_SHARDED\n",
                "                {u32} in0_tensor_current_inner_dim_block_start_tile_id = in0_tensor_current_h_dim_block_tile_id;\n"
                "                for ({u32} bw = 0; bw < num_blocks_w_dim; ++bw) {\n#ifdef IN0_SHARDED\n",
            ),
            (
                "                    {u32} in0_tensor_current_inner_dim_block_start_tile_id = in0_tensor_current_h_dim_block_tile_id;\n",
                "",
            ),
        ],
    ),
    "no_batch_advance": (
        IN0,
        [("        if constexpr (bcast_A) {\n            in0_tensor_start_tile_id += MtKt;\n        }", "")],
    ),
    "last_row_dropped": (
        IN0,
        [
            (
                "if (bh < num_blocks_h_dim - 1 || h < last_block_h) {",
                "if (bh < num_blocks_h_dim - 1 || h + 1 < last_block_h) {",
            )
        ],
    ),
    "no_ktile_zero": (
        IN0,
        [
            (
                "                                        pad_last_ktile<in0_data_format, in0_last_ktile_w>(\n"
                "                                            dfb_in0.get_write_ptr() + in0_write_offset);",
                "",
            )
        ],
    ),
    "bs_wrong_sender": (
        IN0_BS,
        [
            (
                "{u32} block_id = block / num_blocks_per_shard;",
                "{u32} block_id = (num_blocks_inner_dim - 1 - block) / num_blocks_per_shard;",
            )
        ],
    ),
    "bs_no_extract_advance": (
        IN0_BS,
        [("                            in0_tensor_current_inner_dim_block_start_addr += shard_read_width;\n", "")],
    ),
    "bs_no_plain_advance": (
        IN0_BS,
        [("                            in0_tensor_current_inner_dim_block_start_addr += in0_block_size_bytes;\n", "")],
    ),
    "w_no_addr_skip": (IN1, [("                                out_read_offset += subblock_tiles_addr_skip;\n", "")]),
    "w_no_subblock_stride": (
        IN1,
        [("                            out_tensor_sbw_start_tile_id += out_tensor_next_subblock_stride_w;\n", "")],
    ),
    "w_last_col_dropped": (
        IN1,
        [("out_subblock_w_ = out_last_subblock_w;", "out_subblock_w_ = out_last_subblock_w - 1;")],
    ),
    "in1_last_col_dropped": (
        IN1,
        [
            (
                "bw < num_blocks_w_dim - 1 ? in1_block_w : last_block_w);",
                "bw < num_blocks_w_dim - 1 ? in1_block_w : last_block_w - 1);",
            )
        ],
    ),
    "bias_no_advance": (IN1, [("                    in3_tensor_current_w_dim_block_tile_id += in1_block_w;\n", "")]),
}


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, ((source, env, test), edits) in MUTANTS.items():
        text = source.read_text()
        for old, new in edits:
            old, new = old.replace("{u32}", U32), new.replace("{u32}", U32)
            count = text.count(old)
            if count != 1:
                sys.exit(f"{name}: edit matches {count} times in {source.name}")
            text = text.replace(old, new)
        (out / f"{name}.cpp").write_text(text)
        print(name, env, test)


if __name__ == "__main__":
    main(sys.argv[1])
