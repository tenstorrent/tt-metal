// SPDX-License-Identifier: Apache-2.0
// DataFormat::Bfp2_b has no corresponding public Tensor DataType.
// Only the source CB needs a descriptor. It never backs a TTNN tensor.
#include <nanobind/nanobind.h>
#include <tt-metalium/program_descriptors.hpp>

NB_MODULE(_nemo_expert_format, module) {
    module.def("bfp2", [](uint8_t index) {
        return tt::tt_metal::CBFormatDescriptor{
            .buffer_index = index, .data_format = tt::DataFormat::Bfp2_b, .page_size = 320};
    });
    // A raw 16-bit page has no TTNN tensor conversion. The Blackhole JIT
    // uses the A-family format for a raw word at both pack and unpack.
    module.def("raw16", [](uint8_t index, uint32_t bytes) {
        return tt::tt_metal::CBFormatDescriptor{
            .buffer_index = index, .data_format = tt::DataFormat::RawUInt16, .page_size = bytes};
    });
}
