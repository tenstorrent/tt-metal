// SPDX-FileCopyrightText: © 2024 Martin Chang
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string_view>
#include <vector>

using namespace tt::tt_metal;
using CoreSpec = std::variant<CoreCoord, CoreRange, CoreRangeSet>;

constexpr uint32_t TILE_WIDTH = 32;
constexpr uint32_t TILE_HEIGHT = 32;

std::shared_ptr<distributed::MeshBuffer> MakeBuffer(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, uint32_t size, uint32_t /*page_size*/, bool sram) {
    constexpr uint32_t tile_size = sizeof(bfloat16) * TILE_WIDTH * TILE_HEIGHT;
    const uint32_t page_tiles = sram ? size : 1;
    const distributed::DeviceLocalBufferConfig device_local_config{
        .page_size = page_tiles * tile_size, .buffer_type = (sram ? BufferType::L1 : BufferType::DRAM)};
    const distributed::ReplicatedBufferConfig buffer_config{.size = tile_size * size};
    return distributed::MeshBuffer::create(buffer_config, device_local_config, mesh_device.get());
}

// Allocate a buffer on DRAM or SRAM. Assuming the buffer holds BFP16 data.
// A tile on Tenstorrent is 32x32 elements, given us using BFP16, we need 2 bytes per element.
// Making the tile size 32x32x2 = 2048 bytes.
// @param device: The device to allocate the buffer on.
// @param n_tiles: The number of tiles to allocate.
// @param sram: If true, allocate the buffer on SRAM, otherwise allocate it on DRAM.
std::shared_ptr<distributed::MeshBuffer> MakeBufferBFP16(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, uint32_t n_tiles, bool sram) {
    constexpr uint32_t tile_size = sizeof(bfloat16) * TILE_WIDTH * TILE_HEIGHT;
    const uint32_t page_tiles = sram ? n_tiles : 1;
    const distributed::DeviceLocalBufferConfig device_local_config{
        .page_size = page_tiles * tile_size,
        .buffer_type = (sram ? BufferType::L1 : BufferType::DRAM),
        .bottom_up = false};
    const distributed::ReplicatedBufferConfig buffer_config{.size = tile_size * n_tiles};
    return distributed::MeshBuffer::create(buffer_config, device_local_config, mesh_device.get());
}

CBHandle MakeCircularBuffer(
    Program& program, const CoreSpec& core, tt::CBIndex cb, uint32_t size, uint32_t page_size, tt::DataFormat format) {
    CircularBufferConfig cb_config = CircularBufferConfig(size, {{cb, format}}).set_page_size(cb, page_size);
    return CreateCircularBuffer(program, core, cb_config);
}

// Circular buffers are Tenstorrent's way of communicating between the data movement and the compute kernels.
// kernels queue tiles into the circular buffer and takes them when they are ready. The circular buffer is
// backed by SRAM. There can be multiple circular buffers on a single Tensix core.
// @param program: The program to create the circular buffer on.
// @param core: The core to create the circular buffer on.
// @param cb: Which circular buffer to create (c_in0, c_in1, c_out0, c_out1, etc..). This is just an ID
// @param n_tiles: The number of tiles the circular buffer can hold.
CBHandle MakeCircularBufferBFP16(Program& program, const CoreSpec& core, tt::CBIndex cb, uint32_t n_tiles) {
    constexpr uint32_t tile_size = sizeof(bfloat16) * TILE_WIDTH * TILE_HEIGHT;
    return MakeCircularBuffer(program, core, cb, n_tiles * tile_size, tile_size, tt::DataFormat::Float16_b);
}

std::string next_arg(int& i, int argc, char** argv) {
    if (i + 1 >= argc) {
        std::cerr << "Expected argument after " << argv[i] << std::endl;
        exit(1);
    }
    return argv[++i];
}

void help(std::string_view program_name) {
    std::cout << "Usage: " << program_name << " [options]\n";
    std::cout << "This program demonstrates how to add two vectors using tt-Metalium.\n";
    std::cout << "\n";
    std::cout << "Options:\n";
    std::cout << "  --device, -d <device_id>  Specify the device to run the program on. Default is 0.\n";
    std::cout << "  --seed, -s <seed>         Specify the seed for the random number generator. Default is random.\n";
    exit(0);
}

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif
int main(int argc, char** argv) {
    int seed = std::random_device{}();
    int device_id = 0;

    // Quick and dirty argument parsing.
    for (int i = 1; i < argc; i++) {
        std::string_view arg = argv[i];
        if (arg == "--device" || arg == "-d") {
            device_id = std::stoi(next_arg(i, argc, argv));
        } else if (arg == "--seed" || arg == "-s") {
            seed = std::stoi(next_arg(i, argc, argv));
        } else if (arg == "--help" || arg == "-h") {
            help(argv[0]);
            return 0;
        } else {
            std::cout << "Unknown argument: " << arg << std::endl;
            help(argv[0]);
        }
    }

    std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);
    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());
    distributed::MeshWorkload workload;
    Program program = CreateProgram(*mesh_device);
    // This example program will only use 1 Tensix core. So we set the core to {0, 0}.
    CoreCoord core = {0, 0};
    const auto device_coord = distributed::MeshCoordinate(0, 0);

    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
    const uint32_t n_tiles = 64;
    const uint32_t tile_size = TILE_WIDTH * TILE_HEIGHT;
    // Create 3 buffers on DRAM. These will hold the input and output data. A and B are the input buffers, C is the
    // output buffer.
    auto a = MakeBufferBFP16(mesh_device, n_tiles, false);
    auto b = MakeBufferBFP16(mesh_device, n_tiles, false);
    auto c = MakeBufferBFP16(mesh_device, n_tiles, false);

    std::mt19937 rng(seed);
    std::vector<bfloat16> a_data = create_random_vector_of_bfloat16_native(tile_size * n_tiles * 2, 10, rng());
    std::vector<bfloat16> b_data = create_random_vector_of_bfloat16_native(tile_size * n_tiles * 2, 10, rng());

    // The device works on 32x32 tiles, each stored as four 16x16 faces. Treat each input as a row-major matrix that is
    // one tile wide and n_tiles tiles high, and convert both to the tiled layout before the upload.
    const uint32_t n_rows = n_tiles * TILE_HEIGHT;
    const uint32_t n_cols = TILE_WIDTH;
    // The tiled-layout check at the end compares the sum at row-major offset 16 with the tiled result at offset 256.
    // Give offsets 16 and 256 sums of 7 and 1.5, so that check fails without the layout conversions, whatever the seed.
    a_data[16] = bfloat16(3.0f);
    b_data[16] = bfloat16(4.0f);
    a_data[256] = bfloat16(1.0f);
    b_data[256] = bfloat16(0.5f);
    std::vector<bfloat16> a_tiled = tilize_nfaces(a_data, n_rows, n_cols);
    std::vector<bfloat16> b_tiled = tilize_nfaces(b_data, n_rows, n_cols);

    const uint32_t tiles_per_cb = 4;
    // Create 3 circular buffers. These will be used by the data movement kernels to stream data into the compute cores
    // and for the compute cores to stream data out.
    MakeCircularBufferBFP16(program, core, tt::CBIndex::c_0, tiles_per_cb);
    MakeCircularBufferBFP16(program, core, tt::CBIndex::c_1, tiles_per_cb);
    MakeCircularBufferBFP16(program, core, tt::CBIndex::c_16, tiles_per_cb);

    // We're writing to a shard allocated on MeshCoordinate 0, 0, since this is a 1x1 MeshDevice
    //  When the MeshDevice is 2 dimensional, this API can be used to target specific physical devices
    // The last argument indicates if the operation is blocking or not.
    distributed::WriteShard(cq, a, a_tiled, device_coord, false);
    distributed::WriteShard(cq, b, b_tiled, device_coord, false);

    // A Tensix core is made up with 5 processors. 2 data movement processors, and 3 compute processors. The 2 data
    // movement processors act independent to other cores. And the 3 compute processors act together (hence 1 kernel for
    // compute). There is no need to explicitly parallelize the compute kernels. Unlike traditional CPU/GPU style SPMD
    // programming, the 3 compute processors moves data from SRAM into the FPU(tensor engine)/SFPU(SIMD engine),
    // operates on the data, and move it back to SRAM. The data movement processors moves data from the NoC, or in our
    // case, the DRAM, into the SRAM.
    //
    // The vector add example consists of 3 kernels. `interleaved_tile_read` reads tiles from the input buffers A and B
    // into 2 circular buffers. `add` reads tiles from the circular buffers, adds them together, and dumps the result
    // into a third circular buffer. `tile_write` reads tiles from the third circular buffer and writes them to the
    // output buffer C.
    std::vector<uint32_t> reader_compile_time_args;
    TensorAccessorArgs(*a).append_to(reader_compile_time_args);
    TensorAccessorArgs(*b).append_to(reader_compile_time_args);
    auto reader = CreateKernel(
        program,
        OVERRIDE_KERNEL_PREFIX "contributed/vecadd/kernels/interleaved_tile_read.cpp",
        core,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = reader_compile_time_args});
    std::vector<uint32_t> writer_compile_time_args;
    TensorAccessorArgs(*c).append_to(writer_compile_time_args);
    auto writer = CreateKernel(
        program,
        OVERRIDE_KERNEL_PREFIX "contributed/vecadd/kernels/tile_write.cpp",
        core,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::RISCV_1_default,
            .compile_args = writer_compile_time_args});
    auto compute = CreateKernel(
        program,
        OVERRIDE_KERNEL_PREFIX "contributed/vecadd/kernels/add.cpp",
        core,
        ComputeConfig{.math_approx_mode = false, .compile_args = {}, .defines = {}});

    // Set the runtime arguments for the kernels. This also registers
    // the kernels with the program.
    SetRuntimeArgs(program, reader, core, {a->address(), b->address(), n_tiles});
    SetRuntimeArgs(program, writer, core, {c->address(), n_tiles});
    SetRuntimeArgs(program, compute, core, {n_tiles});

    // We have setup the program. Now we can add it to the workload and queue it for execution.
    // The last argument to EnqueueMeshWorkload is a boolean that specifies whether
    // we wait for the program to finish execution before returning. I've set
    // it to true. But alternatively, you can set it to false and call
    // `Finish(cq)` to wait for all programs to finish.
    // But it shouldn't matter in this case since we block on reading the output
    // buffer.
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, true);
    // distributed::Finish(cq);
    std::cout << "Kernel execution finished" << std::endl;

    // Read the output buffer.
    std::vector<bfloat16> c_data;

    // We're reading from a shard allocated on Device Coordinate 0, 0, since this is a 1x1
    //  When the MeshDevice is 2 dimensional, this API can be used to target specific physical devices
    distributed::EnqueueReadMeshBuffer(cq, c_data, c, true);
    // The result comes back in the tiled layout. Keep it to check below, and convert it back to row-major to line it up
    // with a_data and b_data.
    const std::vector<bfloat16> c_tiled = c_data;
    c_data = untilize_nfaces(c_data, n_rows, n_cols);

    // Print partial results so we can see the output is correct (plus or minus some error due to BFP16 precision)
    std::cout << "Partial results: (note we are running under BFP16. It's going to be less accurate)\n";
    size_t n = std::min((size_t)10, (size_t)tile_size * n_tiles);
    for (int i = 0; i < n; i++) {
        std::cout << "  " << static_cast<float>(a_data[i]) << " + " << static_cast<float>(b_data[i]) << " = "
                  << static_cast<float>(c_data[i]) << "\n";
    }
    std::cout << std::flush;

    // Check every sum. The bfloat16 inputs and output allow an error of about 1% of the sum, plus 0.001 for sums near
    // zero, so a result of 0 fails for any sum above about 0.001.
    auto is_close = [](float expected, float result) {
        return std::abs(expected - result) <= (1e-2f * std::abs(expected)) + 1e-3f;
    };
    size_t n_mismatches = 0;
    for (size_t i = 0; i < c_data.size(); ++i) {
        if (!is_close(static_cast<float>(a_data[i]) + static_cast<float>(b_data[i]), static_cast<float>(c_data[i]))) {
            n_mismatches++;
        }
    }
    // Addition gives the right sums even if the data never enters the tiled layout, so also check one value of the
    // tiled result: row 0, column 16 is at offset 256 there (the first row of the second 16x16 face), and at offset 16
    // in row-major order.
    const bool tiled_value_ok =
        is_close(static_cast<float>(a_data[16]) + static_cast<float>(b_data[16]), static_cast<float>(c_tiled[256]));

    // Finally, we close the device.
    mesh_device->close();
    if (n_mismatches > 0 || !tiled_value_ok) {
        std::cout << "Test Failed: " << n_mismatches << " of " << c_data.size() << " sums are wrong, and the tiled "
                  << "result at offset 256 is " << (tiled_value_ok ? "right" : "wrong") << std::endl;
        return 1;
    }
    std::cout << "Test Passed" << std::endl;
    return 0;
}
