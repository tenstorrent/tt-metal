// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "automatmul_nanobind.hpp"

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/variant.h>

#if __has_include(<tt-metalium/workload/legacy/program_descriptors.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#else
#include <tt-metalium/program_descriptors.hpp>
#endif

#include "automatmul.hpp"
#include "automatmul_ops.hpp"
#include "device/amm_debug.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include "native_matmul.hpp"
#include "ccl_ops.hpp"
#include "die_contour.hpp"
#include "calibrate.hpp"
#include "device/model/planner.hpp"
#include "weight_prep.hpp"
#include "device/model/call_path.hpp"
#include "device/amm_hw.hpp"
#include "device/amm_unary.hpp"
#include "device/arg_tables.hpp"
#include <nanobind/stl/map.h>
#include "device/automatmul_program_factory.hpp"
#include "device/gcb/gcb_device_operation.hpp"
#include "device/pipe/pipe_device_operation.hpp"
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/memory/cross_program/global_circular_buffer.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include "ttnn/tensor/tensor_ops.hpp"
#include <nanobind/stl/pair.h>

namespace nb = nanobind;

namespace ttnn::operations::experimental::automatmul::detail {

namespace amm = ttnn::experimental::automatmul;
namespace prim = ttnn::experimental::prim::automatmul;

namespace {

using CommonSlotTuple = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>;  // kernel, index, io, offset
using CoreSlotTuple = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;  // kernel, x, y, i, io, off

amm::LaunchSpecs to_specs(const std::vector<std::shared_ptr<prim::LaunchSpec>>& v) {
    return amm::LaunchSpecs(v.begin(), v.end());
}

std::string act_str(const std::optional<std::string>& a) { return a.value_or(std::string{}); }

// CollectiveWeight._calls: a dict-like view of the planned calls (tests clear it; values() -> (key, call view))
struct CclCallsView {
    amm::CollectiveWeight* w = nullptr;
};

}  // namespace

void bind_automatmul(nb::module_& mod) {
    nb::class_<amm::CclLaunchInfo>(mod, "AutomatmulCclLaunch")
        .def_ro("spmd", &amm::CclLaunchInfo::spmd)
        .def_ro("core_slots", &amm::CclLaunchInfo::core_slots);
    nb::class_<amm::CclCallInfo>(mod, "AutomatmulCclCall")
        .def_ro("path", &amm::CclCallInfo::path)
        .def_ro("program", &amm::CclCallInfo::program)
        .def_ro("launchers", &amm::CclCallInfo::launchers);
    nb::class_<CclCallsView>(mod, "AutomatmulCclCalls")
        .def("clear", [](CclCallsView& v) { amm::ccl_clear_calls(*v.w); })
        .def("values", [](CclCallsView& v) { return amm::ccl_calls(*v.w); })
        .def("keys",
             [](CclCallsView& v) {
                 std::vector<std::string> k;
                 for (const auto& [key, ci] : amm::ccl_calls(*v.w)) {
                     k.push_back(key);
                 }
                 return k;
             })
        .def("__len__", [](CclCallsView& v) { return v.w->calls.size(); });
    nb::class_<prim::LaunchSpec>(
        mod,
        "AutomatmulLaunchSpec",
        R"doc(One planned automatmul program: its program descriptor and where the io addresses
        (0 activation, 1 weight, 2 output) go. Built once per call signature.)doc")
        .def(
            "__init__",
            [](prim::LaunchSpec* self,
               const tt::tt_metal::ProgramDescriptor& program,
               const std::vector<CommonSlotTuple>& common_slots,
               const std::vector<CoreSlotTuple>& core_slots) {
                std::vector<prim::CommonSlot> cs;
                cs.reserve(common_slots.size());
                for (const auto& [k, i, io, off] : common_slots) {
                    cs.push_back(prim::CommonSlot{.kernel = k, .index = i, .io = io, .offset = off});
                }
                std::vector<prim::CoreSlot> ps;
                ps.reserve(core_slots.size());
                for (const auto& [k, x, y, i, io, off] : core_slots) {
                    ps.push_back(prim::CoreSlot{
                        .kernel = k, .core = tt::tt_metal::CoreCoord{x, y}, .index = i, .io = io, .offset = off});
                }
                new (self) prim::LaunchSpec(program, std::move(cs), std::move(ps));
            },
            nb::arg("program_descriptor"),
            nb::arg("common_slots"),
            nb::arg("core_slots"))
        .def_prop_ro("hash", [](const prim::LaunchSpec& s) { return s.hash; })
        .def_prop_ro("num_common_slots", [](const prim::LaunchSpec& s) { return s.common_slots.size(); })
        .def_prop_ro("num_core_slots", [](const prim::LaunchSpec& s) { return s.core_slots.size(); });

    nb::class_<amm::Handle>(
        mod,
        "AutomatmulHandle",
        R"doc(Per-weight cache of planned calls. run() is the whole per-call path of a planned signature.)doc")
        .def(nb::init<>())
        .def(
            "run",
            [](amm::Handle& h,
               const Tensor& a,
               const Tensor& w,
               const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
               const std::optional<std::string>& activation,
               const std::optional<tt::tt_metal::DataType>& dtype,
               const std::optional<Tensor>& output_tensor) {
                return h.run(a, w, memory_config, act_str(activation), dtype, output_tensor);
            },
            nb::arg("a"),
            nb::arg("w"),
            nb::arg("memory_config") = nb::none(),
            nb::arg("activation") = nb::none(),
            nb::arg("dtype") = nb::none(),
            nb::arg("output_tensor") = nb::none())
        .def(
            "insert",
            [](amm::Handle& h,
               const Tensor& a,
               const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
               bool preallocated,
               const std::optional<std::string>& activation,
               const std::optional<tt::tt_metal::DataType>& dtype,
               const std::vector<std::shared_ptr<prim::LaunchSpec>>& launches,
               const tt::tt_metal::TensorSpec& out_spec) {
                h.insert(
                    amm::make_key(a, memory_config, preallocated, act_str(activation), dtype),
                    to_specs(launches),
                    out_spec);
            },
            nb::arg("a"),
            nb::arg("memory_config"),
            nb::arg("preallocated"),
            nb::arg("activation"),
            nb::arg("dtype"),
            nb::arg("launches"),
            nb::arg("out_spec"))
        .def("clear", &amm::Handle::clear)
        .def("__len__", &amm::Handle::size);

    mod.def(
        "automatmul_launch",
        [](const Tensor& a,
           const Tensor& w,
           const std::vector<std::shared_ptr<prim::LaunchSpec>>& launches,
           const tt::tt_metal::TensorSpec& out_spec,
           const std::optional<Tensor>& output_tensor) {
            return amm::launch(a, w, to_specs(launches), out_spec, output_tensor);
        },
        nb::arg("a"),
        nb::arg("w"),
        nb::arg("launches"),
        nb::arg("out_spec"),
        nb::arg("output_tensor") = nb::none(),
        R"doc(Run planned programs (a list of AutomatmulLaunchSpec) into a new (or the given) output.)doc");

    nb::class_<prim::AutomatmulBandsProgramConfig>(
        mod,
        "AutomatmulBandsProgramConfig",
        R"doc(BANDS(P, cs, ks) program config: row bands P, cores per strip cs, K split ks, activation tile height,
        NoC swap, activation sender groups ("onerect" | "split" | "aside"), compact decode block, optional smaller CB
        budget (KB).)doc")
        .def(
            "__init__",
            [](prim::AutomatmulBandsProgramConfig* self,
               uint32_t P,
               uint32_t cs,
               uint32_t ks,
               uint32_t tile_h,
               bool swap,
               const std::string& act,
               bool compact,
               std::optional<uint32_t> l1b_kb) {
                new (self) prim::AutomatmulBandsProgramConfig{};
                self->P = P;
                self->cs = cs;
                self->ks = ks;
                self->tile_h = tile_h;
                self->swap = swap;
                self->act = act == "aside" ? prim::BandsActGroups::Aside
                                           : (act == "split" ? prim::BandsActGroups::Split : prim::BandsActGroups::OneRect);
                self->compact = compact;
                self->l1b_kb = l1b_kb;
            },
            nb::arg("P") = 1,
            nb::arg("cs") = 1,
            nb::arg("ks") = 1,
            nb::arg("tile_h") = 32,
            nb::arg("swap") = false,
            nb::arg("act") = "onerect",
            nb::arg("compact") = false,
            nb::arg("l1b_kb") = nb::none())
        .def_rw("P", &prim::AutomatmulBandsProgramConfig::P)
        .def_rw("cs", &prim::AutomatmulBandsProgramConfig::cs)
        .def_rw("ks", &prim::AutomatmulBandsProgramConfig::ks)
        .def_rw("tile_h", &prim::AutomatmulBandsProgramConfig::tile_h)
        .def_rw("swap", &prim::AutomatmulBandsProgramConfig::swap)
        .def_rw("compact", &prim::AutomatmulBandsProgramConfig::compact)
        .def_rw("l1b_kb", &prim::AutomatmulBandsProgramConfig::l1b_kb);

    nb::class_<prim::Automatmul2DChunk>(
        mod,
        "Automatmul2DChunk",
        R"doc(One program of a 2D multicast call: output block (Mt, Nt) at (mt0, nt0), K block ibw, subblock
        (sub_h, sub_w) with an optional remainder width, per-core block (pcm, pcn), packer L1 accumulation, the in1
        read-ahead, the CB budget and the in0 sender ("tt" | "amm").)doc")
        .def(
            "__init__",
            [](prim::Automatmul2DChunk* self, uint32_t Mt, uint32_t Nt, uint32_t mt0, uint32_t nt0, uint32_t ibw,
               uint32_t sub_h, uint32_t sub_w, uint32_t rem, uint32_t pcm, uint32_t pcn, bool l1acc, bool read_ahead,
               uint32_t cb_budget, const std::string& in0, bool tr, uint32_t nob, uint32_t nobw) {
                new (self) prim::Automatmul2DChunk{
                    Mt, Nt, mt0, nt0, ibw, sub_h, sub_w, rem, pcm, pcn, l1acc, read_ahead, cb_budget, in0 == "amm", tr,
                    nob, nobw};
            },
            nb::arg("Mt"), nb::arg("Nt"), nb::arg("mt0") = 0, nb::arg("nt0") = 0, nb::arg("ibw"), nb::arg("sub_h"),
            nb::arg("sub_w"), nb::arg("rem") = 0, nb::arg("pcm"), nb::arg("pcn"), nb::arg("l1acc") = true,
            nb::arg("read_ahead") = false, nb::arg("cb_budget") = 1400 * 1024, nb::arg("in0") = "tt", nb::arg("tr") = false,
            nb::arg("nob") = 1, nb::arg("nobw") = 1);

    nb::class_<prim::WeightLayout>(
        mod,
        "AutomatmulWeightLayout",
        R"doc(A prepared weight's strip layout and die geometry (what the C++ program factories read).)doc")
        .def(
            "__init__",
            [](prim::WeightLayout* self,
               uint32_t K,
               uint32_t N,
               uint32_t Kt,
               uint32_t Nt,
               const std::string& wdtype,
               const std::string& fidelity,
               uint32_t tb,
               bool pairs,
               uint32_t n_half,
               uint32_t out_perm,
               uint32_t kt8,
               uint32_t kr,
               uint32_t gx,
               uint32_t gy,
               const std::vector<std::array<uint32_t, 6>>& co,
               const std::vector<std::array<uint32_t, 4>>& readers,
               const std::vector<std::array<uint32_t, 6>>& strips) {
                new (self) prim::WeightLayout{};
                self->K = K;
                self->N = N;
                self->Kt = Kt;
                self->Nt = Nt;
                self->wdtype = wdtype == "bfloat16" ? prim::WeightDtype::BF16
                                                    : (wdtype == "bfloat4_b" ? prim::WeightDtype::BF4 : prim::WeightDtype::BF8);
                self->fidelity = fidelity == "HiFi4" ? prim::Fidelity::HiFi4
                                                     : (fidelity == "HiFi2" ? prim::Fidelity::HiFi2 : prim::Fidelity::LoFi);
                self->tb = tb;
                self->pairs = pairs;
                self->n_half = n_half;
                self->out_perm = out_perm;
                self->kt8 = kt8;
                self->kr = kr;
                self->gx = gx;
                self->gy = gy;
                for (const auto& c : co) {
                    self->co[{c[0], c[1]}] = {c[2], c[3], c[4], c[5]};
                }
                self->readers = readers;
                for (const auto& st : strips) {
                    self->strips.push_back(prim::Strip{st[0], st[1], st[2], st[3], st[4], st[5]});
                }
            },
            nb::arg("K"), nb::arg("N"), nb::arg("Kt"), nb::arg("Nt"), nb::arg("wdtype"), nb::arg("fidelity"),
            nb::arg("tb"), nb::arg("pairs"), nb::arg("n_half"), nb::arg("out_perm"), nb::arg("kt8"), nb::arg("kr"),
            nb::arg("gx"), nb::arg("gy"), nb::arg("co"), nb::arg("readers"), nb::arg("strips"))
        .def_prop_ro("content_hash", &prim::WeightLayout::content_hash)
        .def_ro("dst_fp32", &prim::WeightLayout::dst_fp32)
        .def_ro("act_exact", &prim::WeightLayout::act_exact)
        .def_ro("K", &prim::WeightLayout::K)
        .def_ro("N", &prim::WeightLayout::N)
        .def_ro("Kt", &prim::WeightLayout::Kt)
        .def_ro("Nt", &prim::WeightLayout::Nt)
        .def_ro("tb", &prim::WeightLayout::tb)
        .def_ro("pairs", &prim::WeightLayout::pairs)
        .def_ro("n_half", &prim::WeightLayout::n_half)
        .def_ro("out_perm", &prim::WeightLayout::out_perm)
        .def_ro("il", &prim::WeightLayout::il)
        .def_ro("trb", &prim::WeightLayout::trb)
        .def_ro("ttr", &prim::WeightLayout::ttr)
        .def_ro("batch", &prim::WeightLayout::batch)
        .def_ro("bpb", &prim::WeightLayout::bpb)
        .def_ro("dsh", &prim::WeightLayout::dsh)  // NAT6
        .def_ro("tw", &prim::WeightLayout::tw)  // NAT8: the weight's tile width (32, or 16 for 32x16 tiles)
        .def_ro("l1_banks", &prim::WeightLayout::l1_banks)  // NWT R3: an L1 weight's banks (0: DRAM)
        .def_ro("l1_bps", &prim::WeightLayout::l1_bps)  // NWT-3: batches per shard of an in-place batched weight
        .def_ro("l1_shard_cores", &prim::WeightLayout::l1_shard_cores)  // NWT-3: its shard cores (logical)
        .def_ro("gx", &prim::WeightLayout::gx)
        .def_ro("gy", &prim::WeightLayout::gy)
        .def_ro("readers", &prim::WeightLayout::readers)
        .def_ro("phys_x", &prim::WeightLayout::phys_x)  // HRV2: the column model's NoC0 column per logical x
        .def_ro("die_phys_x", &prim::WeightLayout::die_phys_x)  // HRV2: the probed die's columns (diagnostic)
        .def_prop_ro(
            "co",
            [](const prim::WeightLayout& w) {
                std::vector<std::array<uint32_t, 6>> v;
                for (const auto& [c, x] : w.co) {
                    v.push_back({c.first, c.second, x[0], x[1], x[2], x[3]});
                }
                return v;
            })
        .def_prop_ro("strips", [](const prim::WeightLayout& w) {
            std::vector<std::array<uint32_t, 6>> v;
            for (const auto& s : w.strips) {
                v.push_back({s.bank, s.j, s.w, s.c0, s.off_tiles, s.row_stride});
            }
            return v;
        });

    mod.def(
        "automatmul_bands",
        [](const Tensor& a,
           const Tensor& w,
           const std::shared_ptr<prim::WeightLayout>& layout,
           const prim::AutomatmulBandsProgramConfig& config,
           const std::optional<std::string>& activation,
           const std::optional<tt::tt_metal::DataType>& dtype,
           const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
           std::optional<uint32_t> cb_room,
           const std::string& kernel_dir,
           const std::optional<Tensor>& output_tensor,
           bool arg_tables) {
            const auto bt = memory_config.has_value() ? memory_config->buffer_type() : tt::tt_metal::BufferType::DRAM;
            return amm::automatmul_bands(
                a, w, layout, config, activation, amm::odt_of(dtype), bt,
                cb_room, kernel_dir, output_tensor, arg_tables);
        },
        nb::arg("a"),
        nb::arg("w"),
        nb::arg("layout"),
        nb::arg("config"),
        nb::arg("activation") = nb::none(),
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("cb_room") = nb::none(),
        nb::arg("kernel_dir") = "",
        nb::arg("output_tensor") = nb::none(),
        nb::arg("arg_tables") = true,
        R"doc(The BANDS program built by the C++ factory from a program config.)doc");

    nb::class_<prim::MeshLaunchSpec>(
        mod,
        "AutomatmulMeshLaunchSpec",
        R"doc(Per-die planned programs of one call: [(ttnn.MeshCoordinateRange, AutomatmulLaunchSpec), ...].)doc")
        .def(
            "__init__",
            [](prim::MeshLaunchSpec* self,
               const std::vector<std::pair<ttnn::MeshCoordinateRange, std::shared_ptr<prim::LaunchSpec>>>& programs) {
                std::vector<std::pair<ttnn::MeshCoordinateRange, std::shared_ptr<const prim::LaunchSpec>>> p(
                    programs.begin(), programs.end());
                new (self) prim::MeshLaunchSpec(std::move(p));
            },
            nb::arg("programs"))
        .def_prop_ro("hash", [](const prim::MeshLaunchSpec& s) { return s.hash; });

    mod.def(
        "automatmul_mesh_launch",
        [](const Tensor& a, const Tensor& w, const prim::MeshLaunchSpec& spec, const tt::tt_metal::TensorSpec& out_spec,
           const std::optional<Tensor>& output_tensor) {
            Tensor out = output_tensor.has_value() ? *output_tensor : ttnn::create_device_tensor(out_spec, a.device());
            return ttnn::prim::automatmul_mesh_launch(a, w, out, spec);
        },
        nb::arg("a"),
        nb::arg("w"),
        nb::arg("spec"),
        nb::arg("out_spec"),
        nb::arg("output_tensor") = nb::none(),
        R"doc(Run per-die planned programs (the fused collectives' launch) into a new (or the given) output.)doc");

    mod.def(
        "automatmul_2d",
        [](const Tensor& a,
           const Tensor& w,
           const std::shared_ptr<prim::WeightLayout>& layout,
           const std::vector<prim::Automatmul2DChunk>& chunks,
           const std::optional<std::string>& activation,
           const std::optional<tt::tt_metal::DataType>& dtype,
           const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
           std::optional<uint32_t> cb_room,
           const std::string& kernel_dir,
           const std::optional<Tensor>& output_tensor,
           bool arg_tables) {
            const auto bt = memory_config.has_value() ? memory_config->buffer_type() : tt::tt_metal::BufferType::DRAM;
            return amm::automatmul_2d(
                a, w, layout, chunks, activation, amm::odt_of(dtype), bt,
                cb_room, kernel_dir, output_tensor, arg_tables);
        },
        nb::arg("a"),
        nb::arg("w"),
        nb::arg("layout"),
        nb::arg("chunks"),
        nb::arg("activation") = nb::none(),
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("cb_room") = nb::none(),
        nb::arg("kernel_dir") = "",
        nb::arg("output_tensor") = nb::none(),
        nb::arg("arg_tables") = true,
        R"doc(A 2D multicast call (its chunks as consecutive programs) built by the C++ factory.)doc");

    nb::class_<prim::AutomatmulRowsProgramConfig>(
        mod, "AutomatmulRowsProgramConfig", R"doc(ROWS program config (read-ahead depths of the debug hooks).)doc")
        .def(
            "__init__",
            [](prim::AutomatmulRowsProgramConfig* self, uint32_t act_ra, uint32_t wdist_ra) {
                new (self) prim::AutomatmulRowsProgramConfig{act_ra, wdist_ra};
            },
            nb::arg("act_ra") = 1,
            nb::arg("wdist_ra") = 0)
        .def_rw("act_ra", &prim::AutomatmulRowsProgramConfig::act_ra)
        .def_rw("wdist_ra", &prim::AutomatmulRowsProgramConfig::wdist_ra);

    mod.def(
        "automatmul_rows",
        [](const Tensor& a,
           const Tensor& w,
           const std::shared_ptr<prim::WeightLayout>& layout,
           const prim::AutomatmulRowsProgramConfig& config,
           const std::optional<std::string>& activation,
           const std::optional<tt::tt_metal::DataType>& dtype,
           const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
           std::optional<uint32_t> cb_room,
           const std::string& kernel_dir,
           const std::optional<Tensor>& output_tensor,
           bool arg_tables) {
            const auto bt = memory_config.has_value() ? memory_config->buffer_type() : tt::tt_metal::BufferType::DRAM;
            return amm::automatmul_rows(
                a, w, layout, config, activation, amm::odt_of(dtype), bt,
                cb_room, kernel_dir, output_tensor, arg_tables);
        },
        nb::arg("a"),
        nb::arg("w"),
        nb::arg("layout"),
        nb::arg("config"),
        nb::arg("activation") = nb::none(),
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("cb_room") = nb::none(),
        nb::arg("kernel_dir") = "",
        nb::arg("output_tensor") = nb::none(),
        nb::arg("arg_tables") = true,
        R"doc(A ROWS call built by the C++ factory.)doc");

    nb::class_<prim::AutomatmulGatherProgramConfig>(
        mod, "AutomatmulGatherProgramConfig",
        R"doc(L1S GATHER config: a BANDS config whose activation is read from a sharded L1 input.)doc")
        .def(
            "__init__",
            [](prim::AutomatmulGatherProgramConfig* self, const prim::AutomatmulBandsProgramConfig& bands,
               std::optional<uint32_t> s_force) { new (self) prim::AutomatmulGatherProgramConfig{bands, s_force}; },
            nb::arg("bands"),
            nb::arg("s_force") = nb::none());

    mod.def(
        "automatmul_gather",
        [](const Tensor& a,
           const Tensor& w,
           const std::shared_ptr<prim::WeightLayout>& layout,
           const prim::AutomatmulGatherProgramConfig& config,
           const std::optional<std::string>& activation,
           const std::optional<tt::tt_metal::DataType>& dtype,
           const tt::tt_metal::MemoryConfig& memory_config,
           std::optional<uint32_t> cb_room,
           const std::string& kernel_dir,
           const std::optional<Tensor>& output_tensor,
           bool arg_tables) {
            return amm::automatmul_gather(
                a, w, layout, config, activation, amm::odt_of(dtype),
                memory_config, cb_room, kernel_dir, output_tensor, arg_tables);
        },
        nb::arg("a"),
        nb::arg("w"),
        nb::arg("layout"),
        nb::arg("config"),
        nb::arg("activation") = nb::none(),
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config"),
        nb::arg("cb_room") = nb::none(),
        nb::arg("kernel_dir") = "",
        nb::arg("output_tensor") = nb::none(),
        nb::arg("arg_tables") = true,
        R"doc(An L1S GATHER call (sharded L1 input / output) built by the C++ factory.)doc");

    nb::class_<prim::Automatmul1DProgramConfig>(
        mod, "Automatmul1DProgramConfig",
        R"doc(1D activation-multicast config (_mode1d's cfg: per-core width pcn, K block ibw, subblock, CB slots, in0
        sender, sender corner, slice placement "blind" | "near" | "rows", and the die geometry it was placed on).)doc")
        .def(
            "__init__",
            [](prim::Automatmul1DProgramConfig* self, uint32_t Mt, uint32_t pcn, uint32_t ibw, uint32_t sub_h,
               uint32_t sub_w, uint32_t nslot0, uint32_t nslot1, const std::string& in0, bool corner,
               const std::string& place, int east_anchor, uint32_t geo_gx, uint32_t geo_gy,
               const std::vector<int>& phys_x, bool w_interleaved, bool fence_early) {
                new (self) prim::Automatmul1DProgramConfig{};
                self->w_interleaved = w_interleaved;
                self->fence_early = fence_early;
                self->Mt = Mt;
                self->pcn = pcn;
                self->ibw = ibw;
                self->sub_h = sub_h;
                self->sub_w = sub_w;
                self->nslot0 = nslot0;
                self->nslot1 = nslot1;
                self->in0_amm = in0 == "amm";
                self->corner = corner;
                self->place = place == "rows" ? prim::Placement1D::Rows
                                              : (place == "near" ? prim::Placement1D::Near : prim::Placement1D::Blind);
                self->east_anchor = east_anchor;
                self->geo_gx = geo_gx;
                self->geo_gy = geo_gy;
                self->phys_x = phys_x;
            },
            nb::arg("Mt"), nb::arg("pcn"), nb::arg("ibw"), nb::arg("sub_h"), nb::arg("sub_w"), nb::arg("nslot0"),
            nb::arg("nslot1"), nb::arg("in0") = "tt", nb::arg("corner") = true, nb::arg("place") = "blind",
            nb::arg("east_anchor") = 6, nb::arg("geo_gx") = 11, nb::arg("geo_gy") = 10,
            nb::arg("phys_x") = std::vector<int>{}, nb::arg("w_interleaved") = false, nb::arg("fence_early") = false);

    mod.def(
        "automatmul_1d",
        [](const Tensor& a,
           const Tensor& w,
           const std::shared_ptr<prim::WeightLayout>& layout,
           const prim::Automatmul1DProgramConfig& config,
           const std::optional<std::string>& activation,
           const std::optional<tt::tt_metal::DataType>& dtype,
           const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
           std::optional<uint32_t> cb_room,
           const std::string& kernel_dir,
           const std::optional<Tensor>& output_tensor,
           bool arg_tables) {
            const auto bt = memory_config.has_value() ? memory_config->buffer_type() : tt::tt_metal::BufferType::DRAM;
            return amm::automatmul_1d(
                a, w, layout, config, activation, amm::odt_of(dtype), bt,
                cb_room, kernel_dir, output_tensor, arg_tables);
        },
        nb::arg("a"), nb::arg("w"), nb::arg("layout"), nb::arg("config"), nb::arg("activation") = nb::none(),
        nb::arg("dtype") = nb::none(), nb::arg("memory_config") = nb::none(), nb::arg("cb_room") = nb::none(),
        nb::arg("kernel_dir") = "", nb::arg("output_tensor") = nb::none(), nb::arg("arg_tables") = true,
        R"doc(A 1D call built by the C++ factory.)doc");

    nb::class_<prim::AutomatmulMlpProgramConfig>(
        mod, "AutomatmulMlpProgramConfig",
        R"doc(The fused decode MLP's config (_mlp's plan: each phase's BANDS P1 config and CB room).)doc")
        .def(
            "__init__",
            [](prim::AutomatmulMlpProgramConfig* self, const prim::AutomatmulBandsProgramConfig& phase_a,
               const prim::AutomatmulBandsProgramConfig& phase_b, uint32_t room_a, uint32_t room_b) {
                new (self) prim::AutomatmulMlpProgramConfig{};
                self->phase_a = phase_a;
                self->phase_b = phase_b;
                self->room_a = room_a;
                self->room_b = room_b;
            },
            nb::arg("phase_a"), nb::arg("phase_b"), nb::arg("room_a"), nb::arg("room_b"));

    mod.def(
        "automatmul_mlp",
        [](const Tensor& a,
           const Tensor& w_gu,
           const Tensor& w_dn,
           const std::shared_ptr<prim::WeightLayout>& layout_gu,
           const std::shared_ptr<prim::WeightLayout>& layout_dn,
           const prim::AutomatmulMlpProgramConfig& config,
           const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
           const std::string& kernel_dir,
           const std::optional<Tensor>& output_tensor,
           bool arg_tables) {
            const auto bt = memory_config.has_value() ? memory_config->buffer_type() : tt::tt_metal::BufferType::DRAM;
            return amm::automatmul_mlp(
                a, w_gu, w_dn, layout_gu, layout_dn, config, bt, kernel_dir, output_tensor, arg_tables);
        },
        nb::arg("a"), nb::arg("w_gu"), nb::arg("w_dn"), nb::arg("layout_gu"), nb::arg("layout_dn"), nb::arg("config"),
        nb::arg("memory_config") = nb::none(), nb::arg("kernel_dir") = "", nb::arg("output_tensor") = nb::none(),
        nb::arg("arg_tables") = true,
        R"doc(The fused decode MLP built by the C++ factory (io [x, W_gu, W_down, hidden, y]).)doc");

    mod.def(
        "automatmul_debug_from_vector",
        [](const Tensor& host, tt::tt_metal::DataType dtype) {
            using namespace tt::tt_metal;
            const TensorSpec spec(host.logical_shape(), TensorLayout(dtype, PageConfig(Layout::TILE), MemoryConfig{}));
            return Tensor::from_vector(host.to_vector<float>(), spec);
        },
        nb::arg("host"), nb::arg("dtype"), R"doc(Debug: a host float32 tensor through Tensor::from_vector (C++ prep's path).)doc");
    mod.def(
        "automatmul_debug_to_strips",
        [](const std::shared_ptr<prim::WeightLayout>& lay, const Tensor& host) {
            using namespace tt::tt_metal;
            const auto v = amm::to_strips(*lay, host.to_vector<float>());
            const uint32_t rows = v.size() / 32;
            const TensorSpec spec(Shape({1, 1, rows, 32}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
            return Tensor::from_vector(v, spec);
        },
        nb::arg("layout"), nb::arg("host"));
    mod.def(
        "automatmul_cb_room",
        [](tt::tt_metal::distributed::MeshDevice* device, uint32_t extra) {
            return prim::cost::cb_room_from_allocator(device, extra);
        },
        nb::arg("device"), nb::arg("extra_per_bank") = 0);
    // ---- the fused collectives (all_gather_matmul / matmul_reduce_scatter on either axis of a 2D mesh)
    nb::class_<amm::CollectiveWeight>(mod, "AutomatmulCollectiveWeight",
                                      R"doc(A per-die weight prepared for a fused collective (kind "ag" or "rs").)doc")
        .def_ro("kind", &amm::CollectiveWeight::kind)
        .def_ro("W", &amm::CollectiveWeight::W)
        .def_ro("Ktl", &amm::CollectiveWeight::Ktl)
        .def_ro("kbw", &amm::CollectiveWeight::kbw)
        .def_ro("ilv", &amm::CollectiveWeight::ilv)
        .def_ro("Nb", &amm::CollectiveWeight::Nb)
        .def_ro("axis", &amm::CollectiveWeight::axis)
        .def_prop_ro("layout", [](const amm::CollectiveWeight& w) {
            return std::const_pointer_cast<prim::WeightLayout>(w.layout);
        })
        .def_prop_ro(
            "_calls",
            [](amm::CollectiveWeight& w) { return CclCallsView{&w}; },
            nb::rv_policy::move,
            R"doc(The planned calls (key -> (key, path / program / launchers)); clear() drops them.)doc");
    mod.def(
        "automatmul_input_tile_height",
        [](const std::shared_ptr<prim::WeightLayout>& layout, uint32_t M) {
            // CAL (DESIGN §2.57): the weight's device's clock model
            const prim::clk::ModelScope clk_scope(layout->clock ? layout->clock->get() : nullptr);
            prim::cost::Planner pl(*layout, prim::cost::CostEpi{}, std::nullopt);
            return pl.plan(M, std::nullopt, prim::cost::Force{}, false, false).first.tile_h;
        },
        nb::arg("layout"), nb::arg("M"), R"doc(The input tile height (8, 16 or 32) the planner prefers at M.)doc");
    mod.def(
        "automatmul_new_device",
        [](tt::tt_metal::distributed::MeshDevice* device) { return amm::new_device(device); }, nb::arg("device"),
        R"doc(Per-device setup (the dies' clock contour, the table store): -> (contour key, measured contour in use).)doc");
    mod.def(
        "automatmul_contour_cache_path",
        [](const std::vector<uint64_t>& chip_ids) { return prim::clk::cache_path(prim::clk::key_of(chip_ids)); },
        nb::arg("chip_ids"),
        R"doc(CALFIX: the contour cache file of a mesh with these chip ids (a long key is hashed into the name).)doc");
    mod.def(
        "automatmul_set_clock",
        [](tt::tt_metal::distributed::MeshDevice* device, std::optional<double> mhz) { amm::set_clock(device, mhz); },
        nb::arg("device"), nb::arg("mhz") = nb::none(),
        R"doc(CLK: price this device's plans at a pinned AICLK (MHz, 800..1350; ValueError outside), or clear the pin
        (None). Over AMM_AICLK_MHZ and the contour. It does not set the device's clock.)doc");
    mod.def(
        "automatmul_clock",
        [](tt::tt_metal::distributed::MeshDevice* device) -> std::map<std::string, nb::object> {
            std::map<std::string, nb::object> out;
            const auto c = amm::clock_info(device);
            out["pin_mhz"] = c.pin_mhz ? nb::cast(*c.pin_mhz) : nb::none();
            out["source"] = nb::cast(c.source);
            // CAL (DESIGN §2.57): the device's own model (no process model any more): its pin covers every die
            out["model_pin_mhz"] = c.pin_mhz ? nb::cast(*c.pin_mhz) : nb::none();
            out["model_all_pinned"] = nb::cast(c.pin_mhz.has_value());
            out["contour"] = nb::cast(c.contour);
            out["measured"] = nb::cast(c.measured);
            out["tdp_w"] = c.tdp_w ? nb::cast(*c.tdp_w) : nb::none();
            nb::list tdps;
            for (const auto& v : c.tdps_w) {
                tdps.append(v ? nb::cast(*v) : nb::none());
            }
            out["tdps_w"] = tdps;
            out["key"] = c.key ? nb::cast(*c.key) : nb::none();
            out["contour_id"] = nb::cast(c.contour_id);
            return out;
        },
        nb::arg("device"),
        R"doc(CLK / CAL: the device's clock model: pin_mhz and source ("amm.set_clock" | "AMM_AICLK_MHZ" | "contour"),
        contour (where it came from), measured, tdp_w (the lowest chip TDP cap over the dies) and tdps_w (every die's),
        key (the cache key), contour_id; model_pin_mhz / model_all_pinned as pin_mhz (the model is per device).)doc");
    mod.def(
        "automatmul_calibrate",
        [](tt::tt_metal::distributed::MeshDevice* device, const std::string& kernel_dir,
           const std::vector<std::pair<std::string, std::string>>& precisions, const std::vector<int>& cores, bool write,
           bool merge, bool install, double warm_s, bool verbose, const std::string& role) {
            amm::CalibrateOptions o;
            o.precisions = precisions;
            o.cores = cores;
            o.write = write;
            o.merge = merge;
            o.install = install;
            o.warm_s = warm_s;
            o.verbose = verbose;
            o.kernel_dir = kernel_dir;
            o.role = role;
            return amm::calibrate(device, o);
        },
        nb::arg("device"), nb::arg("kernel_dir"), nb::arg("precisions") = std::vector<std::pair<std::string, std::string>>{},
        nb::arg("cores") = std::vector<int>{}, nb::arg("write") = true, nb::arg("merge") = true, nb::arg("install") = true,
        nb::arg("warm_s") = 2.0, nb::arg("verbose") = false, nb::arg("role") = std::string(),
        nb::call_guard<nb::gil_scoped_release>(),
        R"doc(CAL: measure the device's TDP contour (amm.calibrate); -> the cache record as JSON text. role (CAL-1): a role
        probe instead (calibrate.hpp CalibrateOptions::role), nothing written or installed.)doc");
    mod.def(
        "automatmul_reload_contour",
        [](tt::tt_metal::distributed::MeshDevice* device) { amm::reload_contour(device); }, nb::arg("device"),
        R"doc(CAL: re-read the device's contour from its sources (AMM_DIE_CONTOUR, the cache, the TDP record).)doc");
    mod.def(
        "automatmul_check_dies", [](tt::tt_metal::distributed::MeshDevice* device) { amm::check_dies(device); },
        nb::arg("device"),
        R"doc(CAL: ValueError unless every die has die 0's grid, translated worker map and DRAM bank table.)doc");
    mod.def(
        "automatmul_ccl_prices",
        [](amm::CollectiveWeight& w, uint32_t S, const std::optional<std::string>& activation) {
            return amm::ccl_prices(w, S, activation);
        },
        nb::arg("w"), nb::arg("S"), nb::arg("activation") = nb::none());
    mod.def(
        "automatmul_ccl_tt_rs",
        [](const Tensor& p, amm::CollectiveWeight& w, const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
           const std::optional<Tensor>& output_tensor, const std::optional<Tensor>& addcmul_a,
           const std::optional<Tensor>& addcmul_b, std::optional<float> scalar) {
            return amm::ccl_tt_rs(p, w, memory_config, output_tensor, addcmul_a, addcmul_b, scalar.value_or(1.0f));
        },
        nb::arg("p"), nb::arg("w"), nb::arg("memory_config") = nb::none(), nb::arg("output_tensor") = nb::none(),
        nb::arg("addcmul_a") = nb::none(), nb::arg("addcmul_b") = nb::none(), nb::arg("scalar") = nb::none(),
        R"doc(GCL2: tt-metal's reduce-scatter of a matmul output over the weight's groups (the split path's second half).)doc");
    mod.def("automatmul_ccl_path", &amm::ccl_path, nb::arg("w"), nb::arg("S"), nb::arg("activation") = nb::none());
    mod.def(
        "automatmul_ccl_topology",
        [](tt::tt_metal::distributed::MeshDevice* mesh, uint32_t axis) { return amm::ccl_topology(mesh, axis); },
        nb::arg("mesh"), nb::arg("axis"),
        R"doc(GCL: a mesh axis' groups as the collectives see them: (dies per group, ring, links, groups).)doc");

    mod.def(
        "automatmul_matmul_stats",
        []() {
            const auto s = amm::matmul_stats();
            return std::map<std::string, uint64_t>{{"calls", s.calls},          {"planned", s.planned},
                                                   {"replanned", s.replanned},  {"plan_ns", s.plan_ns},
                                                   {"plan_max_ns", s.plan_max_ns}, {"evicted", s.evicted},
                                                   {"imported", s.imported},
                                                   {"plan_cache_max", uint64_t(amm::plan_cache_max())}};
        });
    mod.def(
        "automatmul_export_plans",
        [](tt::tt_metal::distributed::MeshDevice* device) { return amm::export_plans(device); }, nb::arg("device"),
        R"doc(USE2: every call signature planned in this generation as JSON text, with the planning identity of this
        process on `device` (amm.export_plans writes it to a file).)doc");
    mod.def(
        "automatmul_import_plans",
        [](tt::tt_metal::distributed::MeshDevice* device, const std::string& text) {
            return amm::import_plans(device, text);
        },
        nb::arg("device"), nb::arg("text"),
        R"doc(USE2: read plans export_plans wrote (ValueError when the format version or the planning identity differs);
        their call signatures then skip planning on their first calls. -> the number of plans read.)doc");
    mod.def("automatmul_clear_plans", &amm::clear_plans);
    mod.def(
        "automatmul_plan_cache_limit",
        [](std::optional<size_t> n) {
            if (n.has_value()) {
                amm::set_plan_cache_max(*n);
            }
            return amm::plan_cache_max();
        },
        nb::arg("n") = nb::none(),
        R"doc(USE (tests): the per-weight plan-cache bound (PLAN_CACHE_MAX = 256); n sets it. -> the bound in use.)doc");

    mod.def(
        "automatmul_argtab_reserve",
        [](tt::tt_metal::distributed::MeshDevice* device, uint32_t kb) {
            amm::check_supported(device);
            prim::argtab::Store::of(device).reserve(kb);
            return prim::argtab::Store::of(device).bytes_per_core();
        },
        nb::arg("device"), nb::arg("kb") = 16,
        R"doc(Hold at least kb KB per core (capped at 64) in the device's arg-table store now: call while L1 is empty, e.g.
        right after opening the device, so it sits at the top of L1; a chunk made later below the caller's L1 tensors is
        refused (N13) and its kernels then keep per-core runtime args. -> bytes per core held.)doc");
    mod.def(
        "automatmul_argtab_release",
        [](tt::tt_metal::distributed::MeshDevice* device) { return prim::argtab::Store::release(device); },
        nb::arg("device"),
        R"doc(USE: free the device's arg-table store (refused during a trace capture and after a fused collective ran
        on the device). Programs built before are never launched again (the release epoch is in their key); release
        traces that hold automatmul calls first. -> bytes per core freed.)doc");
    mod.def(
        "automatmul_capturing",
        [](tt::tt_metal::distributed::MeshDevice* device) { return prim::argtab::capturing(device); },
        nb::arg("device"), R"doc(USE: whether a trace is being captured on the device's current command queue.)doc");
    mod.def(
        "automatmul_check_supported",
        [](tt::tt_metal::distributed::MeshDevice* device) { amm::check_supported(device); }, nb::arg("device"),
        R"doc(USE: ValueError unless the device is a Blackhole die with 8 DRAM banks and an 11 x 10 / 12 x 10 grid.)doc");
    mod.def(
        "automatmul_argtab_stats",
        [](tt::tt_metal::distributed::MeshDevice* device) {
            const auto c = prim::argtab::convert_stats();
            auto& s = prim::argtab::Store::of(device);
            return std::map<std::string, uint64_t>{
                {"converted", c.converted},
                {"kept_unwrappable", c.kept_unwrappable},
                {"kept_store", c.kept_store},
                {"chunks", s.chunks()},
                {"refused_n13", s.refused_n13()},
                {"broken", s.broken() ? 1u : 0u},
                {"bytes_per_core", s.bytes_per_core()},
                {"used_bytes_per_core", s.used_bytes_per_core()},
                {"max_bytes_per_core", s.max_bytes_per_core()},
                {"refused_full", s.refused_full()},
                {"writes", s.writes()},
                {"write_ns", s.write_ns()},
                // USE2: the store's L1 on the whole device: bytes per core x worker cores x dies
                {"l1_bytes_total", uint64_t(s.bytes_per_core()) * device->compute_with_storage_grid_size().x *
                                       device->compute_with_storage_grid_size().y *
                                       std::max<uint64_t>(1, device->num_devices())},
                {"release_epoch", prim::argtab::release_epoch()}};
        },
        nb::arg("device"),
        R"doc(Arg-table conversion counters of this process and the device's store (chunks, N13 refusals, bytes).)doc");

    mod.def(
        "automatmul_native_descriptor",
        [](const Tensor& a,
           const Tensor& w,
           const Tensor& output,
           const std::shared_ptr<prim::WeightLayout>& layout,
           const std::variant<
               prim::AutomatmulBandsProgramConfig,
               prim::Automatmul2DChunk,
               prim::AutomatmulRowsProgramConfig,
               prim::Automatmul1DProgramConfig>& config,
           const std::optional<std::string>& activation,
           const std::optional<tt::tt_metal::DataType>& dtype,
           std::optional<uint32_t> cb_room,
           const std::string& kernel_dir) {
            prim::NativeLaunch L;
            std::visit([&](const auto& c) { L.config = c; }, config);
            L.weight = layout;
            L.weight_hash = layout->content_hash();
            L.epi.odt = amm::odt_of(dtype);
            L.epi.idt = amm::dt_of(a.dtype());
            L.epi.act = prim::hw::act_variant(prim::hw::act_key(activation), L.epi.odt, layout->act_exact);
            L.cb_room = cb_room;
            L.kernel_dir = kernel_dir;
            return prim::native_descriptor(L, prim::AutomatmulInputs{a, w, output}, output).program;
        },
        nb::arg("a"),
        nb::arg("w"),
        nb::arg("output"),
        nb::arg("layout"),
        nb::arg("config"),
        nb::arg("activation") = nb::none(),
        nb::arg("dtype") = nb::none(),
        nb::arg("cb_room") = nb::none(),
        nb::arg("kernel_dir") = "",
        R"doc(The program a C++ factory builds for these tensors (before the arg-table conversion): its compile-time
        args, defines and CBs, for inspection.)doc");

    mod.def(
        "automatmul_fabric_bit",
        [](tt::tt_metal::distributed::MeshDevice* device) { return amm::fabric_enabled(device); }, nb::arg("device"),
        R"doc(FAB (DESIGN.md 2.41 item 4): whether calls on this device plan and build under the fabric bit (fabric
        enabled on a mesh of more than one device, or the debug hook FABRIC_BIT=1).)doc");
    mod.def("automatmul_generation", &amm::generation);
    mod.def("automatmul_bump_generation", &amm::bump_generation);

    // NPY (2026-12-11): the activation-key helpers (hw::act_*) for the epilogue tests and the SFPU cycle probes
    // (kernels/act_probe.cpp), which read them from the removed Python planner before. activation: what the package
    // passes to automatmul_matmul (a name, or "KEY:op:p0:p1:p2"); a key comes back as (op, p0, p1, p2).
    mod.def(
        "automatmul_act_key",
        [](const std::optional<std::string>& activation,
           const std::optional<tt::tt_metal::DataType>& dtype,
           bool variant) -> std::optional<std::tuple<std::string, uint32_t, uint32_t, uint32_t>> {
            auto k = prim::hw::act_key(activation);
            if (variant) {
                k = prim::hw::act_variant(k, amm::odt_of(dtype));
            }
            if (!k.has_value()) {
                return std::nullopt;
            }
            return std::make_tuple(k->op, k->p0, k->p1, k->p2);
        },
        nb::arg("activation"),
        nb::arg("dtype") = nb::none(),
        nb::arg("variant") = false,
        R"doc(The activation's key (op, p0, p1, p2), or None; variant=True: with the epilogue form bits a call with
        output dtype `dtype` (None: bf16) runs under the current debug hooks (hw::act_variant).)doc");
    mod.def(
        "automatmul_act_half",
        [](const std::optional<std::string>& activation, uint32_t M, uint32_t th) {
            return prim::hw::act_half(prim::hw::act_key(activation), M, th);
        },
        nb::arg("activation"),
        nb::arg("M"),
        nb::arg("th"),
        R"doc(Rows of every output tile the epilogue covers when it may run on part of a tile, else 0 (hw::act_half).)doc");
    mod.def(
        "automatmul_unary_name",
        [](const std::string& activation) {
            const auto k = prim::hw::act_key(activation);
            return prim::hw::is_unary_key(k) ? prim::hw::unary_op_name(*k) : std::string();
        },
        nb::arg("activation"),
        R"doc(NAT12: a KEY:UNARY:... activation's ttnn UnaryOpType name (hw::unary_op_name; "" for any other key).)doc");
    mod.def(
        "automatmul_act_defines",
        [](const std::optional<std::string>& activation, uint32_t half) {
            const auto k = prim::hw::act_key(activation);  // (NAT12: a UNARY key's tt-metal defines, unpriced too)
            return prim::hw::is_unary_key(k) ? prim::hw::unary_act_defines(*k, prim::Dt::BF16)
                                             : prim::hw::act_defines(k, half);
        },
        nb::arg("activation"),
        nb::arg("half") = 0,
        R"doc([(name, value)]: the compute-kernel defines of the activation (kernels/amm_act.h; hw::act_defines); half:
        the rows covered on part of a tile (0: whole tiles).)doc");

    // ---- the registered ops (ttnn.experimental.automatmul_*): the package ttnn.experimental.automatmul calls these
    namespace ops = ttnn::operations::experimental;
    ttnn::bind_function<"automatmul_prepare_weight", "ttnn.experimental.">(
        mod,
        R"doc(A host float32 [K, N] weight -> (device weight in automatmul's strip layout, AutomatmulWeightLayout).)doc",
        &ops::automatmul_prepare_weight, nb::arg("device"), nb::arg("host"), nb::arg("dtype"),
        nb::arg("fidelity") = "LoFi");
    ttnn::bind_function<"automatmul_prepare_swiglu_weight", "ttnn.experimental.">(
        mod, R"doc(Host float32 gate / up [K, n] -> (paired device weight, layout) for activation="swiglu".)doc",
        &ops::automatmul_prepare_swiglu_weight, nb::arg("device"), nb::arg("gate"), nb::arg("up"), nb::arg("dtype"),
        nb::arg("fidelity") = "LoFi");
    ttnn::bind_function<"automatmul_prepare_weight_dies", "ttnn.experimental.">(
        mod,
        R"doc(One host float32 [K, N] weight per die (a paired SwiGLU weight: pairs, n_half) -> (device weight, layout).)doc",
        &ops::automatmul_prepare_weight_dies, nb::arg("mesh"), nb::arg("per_die"), nb::arg("dtype"),
        nb::arg("fidelity") = "LoFi", nb::arg("pairs") = false, nb::arg("n_half") = 0);
    ttnn::bind_function<"automatmul_wrap_weight", "ttnn.experimental.">(
        mod,
        R"doc(The layout of a ttnn weight read in place (DRAM interleaved or WIDTH_SHARDED, [N, K] with transposed=True, transposed 32x32 tiles, L1 interleaved / WIDTH / BLOCK_SHARDED, fp32, batched DRAM or L1-interleaved; sparse=True: sparse_matmul's experts [1, E, K, N], also L1-sharded in any layout; README "Inputs and outputs").)doc",
        &ops::automatmul_wrap_weight, nb::arg("weight"), nb::arg("fidelity") = "HiFi2", nb::arg("transposed") = false,
        nb::arg("sparse") = false);
    mod.def(
        "automatmul_layout_dst",
        [](const std::shared_ptr<const prim::WeightLayout>& layout, bool dst_fp32) {
            // ISR-7: a copy of a weight's layout whose programs accumulate in a bf16 (dst_fp32 false) or fp32 Dst (the
            // caller's compute_kernel_config fp32_dest_acc_en); its own plans and program-cache key
            auto c = std::make_shared<prim::WeightLayout>(*layout);
            c->dst_fp32 = dst_fp32;
            c->cached_hash_ = 0;
            c->call_cache.reset();
            return std::shared_ptr<const prim::WeightLayout>(c);
        },
        nb::arg("layout"), nb::arg("dst_fp32"),
        R"doc(ISR-7: the layout with the Dst accumulation format the caller asked for (compute_kernel_config).)doc");
    mod.def(
        "automatmul_layout_numerics",
        [](const std::shared_ptr<const prim::WeightLayout>& layout, bool dst_fp32, bool act_exact) {
            // ISR-7 + CLK task 2: a copy of a weight's layout with the caller's compute_kernel_config numerics:
            // fp32_dest_acc_en (dst_fp32) and math_approx_mode=False (act_exact: tt-metal's fp32-accurate activation
            // forms); its own plans
            auto c = std::make_shared<prim::WeightLayout>(*layout);
            c->dst_fp32 = dst_fp32;
            c->act_exact = act_exact;
            c->cached_hash_ = 0;
            c->call_cache.reset();
            return std::shared_ptr<const prim::WeightLayout>(c);
        },
        nb::arg("layout"), nb::arg("dst_fp32"), nb::arg("act_exact"),
        R"doc(The layout with the numerics the caller asked for (compute_kernel_config fp32_dest_acc_en and
        math_approx_mode).)doc");
    ttnn::bind_function<"automatmul_matmul", "ttnn.experimental.">(
        mod,
        R"doc(y = act(a @ W), planned by the C++ planner (cost models, the clock contour, CB room from the allocator) and
        run by the C++ program factories; the plan of a call signature is cached on the weight. activation: a name or
        "KEY:op:p0:p1:p2"; dtype: None / bfloat16 / float32 / bfloat8_b / bfloat4_b; plan: None, "2D", "BANDS", "1D", "ROWS",
        "P<P>c<cs>k<ks>", a band count, or "gather[:P=..,cs=..,ks=..,S=..]". Inputs and outputs the kernels do not read or
        write as given are converted (one ttnn op each) or refused: SUPPORT_MATRIX.md. dtype None = the input's dtype;
        bias: act(a @ W + bias) as ttnn.linear, fused into the kernels (BANDS, GATHER, 2D, 1D, ROWS; NAT / NAT5), added by
        one ttnn op after the call otherwise (SwiGLU, a full [M, N] bias); transpose_a: read in place (1D / 2D) for an
        interleaved 32x32-tile input of one batch with an interleaved output, else transposed first; sub_device_id: the
        plan and programs on that sub-device's worker rectangle (NAT-4); in0_column_offset: a's K columns start at this
        tile-aligned column of a wider interleaved TILE a (ttnn.linear's argument), read in place (NAT5); a2 (GCL4): a
        two-tensor input's K suffix (a the K prefix, whole tiles; tt-metal's two-tensor reduce-scatter x), both read in
        place by the 2D program's own in0 sender (no concat). A call signature first seen inside a trace
        capture raises ValueError (warm it up first: tt-metal cannot load a new program while capturing; USE). The
        plan is cached per weight on whole input tiles (M 33 and M 64 share one), at most PLAN_CACHE_MAX signatures
        per weight (least recently used dropped).)doc",
        &ops::automatmul_matmul, nb::arg("a"), nb::arg("w"), nb::arg("layout"), nb::arg("activation") = nb::none(),
        nb::arg("dtype") = nb::none(), nb::arg("memory_config") = nb::none(), nb::arg("output_tensor") = nb::none(),
        nb::arg("plan") = nb::none(), nb::arg("kernel_dir") = "", nb::arg("arg_tables") = true,
        nb::arg("bias") = nb::none(), nb::arg("transpose_a") = false, nb::arg("sub_device_id") = nb::none(),
        nb::arg("in0_column_offset") = nb::none(), nb::arg("untilize_out") = false, nb::arg("a2") = nb::none());
    ttnn::bind_function<"automatmul_sparse_matmul", "ttnn.experimental.">(
        mod,
        R"doc(NWT R1 / SPM: ttnn.sparse_matmul's semantics, native (b-sparse, a-sparse, both, indexed; the expanded
        output's inactive slots written as zeros by the program; a compact [1, nnz, M, N] output_tensor with nnz). b is
        read in place through its batched layout (automatmul_wrap_weight of a [1, E, K, N] weight). sub_device_id:
        planned and run on that sub-device's worker rectangle; bias: the indexed mode's per-group bias [E, 32, N].)doc",
        &ops::automatmul_sparse_matmul, nb::arg("a"), nb::arg("b"), nb::arg("layout"),
        nb::arg("sparsity") = nb::none(), nb::arg("indices") = nb::none(), nb::arg("nnz") = nb::none(),
        nb::arg("is_input_a_sparse") = false, nb::arg("is_input_b_sparse") = true, nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(), nb::arg("output_tensor") = nb::none(), nb::arg("kernel_dir") = "",
        nb::arg("arg_tables") = true, nb::arg("sub_device_id") = nb::none(), nb::arg("bias") = nb::none());
    ttnn::bind_function<"automatmul_mlp_call", "ttnn.experimental.">(
        mod, R"doc(The decode MLP: the fused program with plan="fused", else the split pair (SwiGLU into L1, then down).)doc",
        &ops::automatmul_mlp_call, nb::arg("a"), nb::arg("w_gu"), nb::arg("layout_gu"), nb::arg("w_dn"),
        nb::arg("layout_dn"), nb::arg("memory_config") = nb::none(), nb::arg("plan") = nb::none(),
        nb::arg("kernel_dir") = "", nb::arg("arg_tables") = true);
    ttnn::bind_function<"automatmul_prepare_ag_weight", "ttnn.experimental.">(
        mod, R"doc(all_gather_matmul's weight: per_die host float32 [K, N'] (K = n x the slice), natural K order: one per rank of the cluster_axis group (the same on every group) or one per mesh die, row-major.)doc",
        &ops::automatmul_prepare_ag_weight, nb::arg("mesh"), nb::arg("per_die"), nb::arg("dtype"),
        nb::arg("fidelity") = "LoFi", nb::arg("kbw") = 0, nb::arg("ilv") = 2, nb::arg("cluster_axis") = nb::none());
    ttnn::bind_function<"automatmul_prepare_ag_swiglu_weight", "ttnn.experimental.">(
        mod, R"doc(all_gather_matmul's paired SwiGLU weight: per-die gates and ups, host float32 [K, n'].)doc",
        &ops::automatmul_prepare_ag_swiglu_weight, nb::arg("mesh"), nb::arg("gates"), nb::arg("ups"), nb::arg("dtype"),
        nb::arg("fidelity") = "LoFi", nb::arg("kbw") = 0, nb::arg("ilv") = 2, nb::arg("cluster_axis") = nb::none());
    ttnn::bind_function<"automatmul_prepare_rs_weight", "ttnn.experimental.">(
        mod, R"doc(matmul_reduce_scatter's weight: per_die[r] the row-parallel shard, host float32 [K_r, N].)doc",
        &ops::automatmul_prepare_rs_weight, nb::arg("mesh"), nb::arg("per_die"), nb::arg("dtype"),
        nb::arg("fidelity") = "LoFi", nb::arg("cluster_axis") = nb::none());
    ttnn::bind_function<"automatmul_all_gather_matmul", "ttnn.experimental.">(
        mod, R"doc(y_r = act(gather(x) @ W_r) on every group of the weight's mesh axis (QB2 (1, 4), or either axis of a Galaxy 8 x 4; ring or line); x bf16 TILE [1, 1, S, K / n], S % 32 == 0; path: None (priced), "fused" or "split".)doc",
        &ops::automatmul_all_gather_matmul, nb::arg("x"), nb::arg("w"), nb::arg("activation") = nb::none(),
        nb::arg("path") = nb::none(), nb::arg("kernel_dir") = "", nb::arg("dtype") = nb::none(), nb::arg("memory_config") = nb::none(), nb::arg("bias") = nb::none(),
        nb::arg("output_tensor") = nb::none(), nb::arg("gather_buffer") = nb::none(), nb::arg("w_tensor") = nb::none(),
        nb::arg("addcmul_a") = nb::none(), nb::arg("addcmul_b") = nb::none(), nb::arg("scalar") = nb::none());
    mod.def(
        "automatmul_all_gather_matmul_chunks",
        [](const Tensor& x, const ops::AutomatmulCollectiveWeight& w, uint32_t chunks,
           const std::optional<std::string>& activation, const std::optional<std::string>& path,
           const std::string& kernel_dir, const std::optional<tt::tt_metal::DataType>& dtype,
           const std::optional<tt::tt_metal::MemoryConfig>& memory_config, const std::optional<Tensor>& bias,
           const std::optional<Tensor>& gather_buffer, const std::optional<Tensor>& w_tensor,
           const std::optional<Tensor>& addcmul_a, const std::optional<Tensor>& addcmul_b, std::optional<float> scalar) {
            return ops::automatmul_all_gather_matmul_chunks(x, w, chunks, activation, path, kernel_dir, dtype,
                                                           memory_config, bias, gather_buffer, w_tensor, addcmul_a,
                                                           addcmul_b, scalar);
        },
        nb::arg("x"), nb::arg("w"), nb::arg("chunks"), nb::arg("activation") = nb::none(), nb::arg("path") = nb::none(),
        nb::arg("kernel_dir") = "", nb::arg("dtype") = nb::none(), nb::arg("memory_config") = nb::none(),
        nb::arg("bias") = nb::none(), nb::arg("gather_buffer") = nb::none(), nb::arg("w_tensor") = nb::none(),
        nb::arg("addcmul_a") = nb::none(), nb::arg("addcmul_b") = nb::none(), nb::arg("scalar") = nb::none(),
        R"doc(GCL4 (C8): all_gather_matmul whose output is `chunks` equal column chunks, each its own tensor (tt-metal's chunks): written by the split path's 2D program, else sliced (last_info io). GCL5 (C9): with tt-metal's fused addcmul (addcmul_a / addcmul_b / scalar) applied in the 2D programs.)doc");
    ttnn::bind_function<"automatmul_wrap_ag_weight", "ttnn.experimental.">(
        mod, R"doc(GCL2: all_gather_matmul's weight read in place: a ttnn mesh tensor [K, N'] per die (natural K order).)doc",
        &ops::automatmul_wrap_ag_weight, nb::arg("w"), nb::arg("fidelity") = "HiFi2", nb::arg("kbw") = 0,
        nb::arg("cluster_axis") = nb::none(), nb::arg("swiglu") = false);
    ttnn::bind_function<"automatmul_wrap_rs_weight", "ttnn.experimental.">(
        mod, R"doc(GCL2: matmul_reduce_scatter's weight read in place: a ttnn mesh tensor [K_r, N] per die.)doc",
        &ops::automatmul_wrap_rs_weight, nb::arg("w"), nb::arg("fidelity") = "HiFi2", nb::arg("cluster_axis") = nb::none());
    ttnn::bind_function<"automatmul_matmul_reduce_scatter", "ttnn.experimental.">(
        mod,
        R"doc(out_r = columns r of sum_q x_q @ W_q on every group of the weight's mesh axis (QB2 (1, 4), or either axis of a Galaxy 8 x 4); x bf16 TILE [1, 1, S, K_r], S % 32 == 0; path: None (priced), "decoupled", "fused" or "split".)doc",
        &ops::automatmul_matmul_reduce_scatter, nb::arg("x"), nb::arg("w"), nb::arg("path") = nb::none(),
        nb::arg("kernel_dir") = "", nb::arg("dtype") = nb::none(), nb::arg("memory_config") = nb::none(), nb::arg("bias") = nb::none(),
        nb::arg("output_tensor") = nb::none(), nb::arg("gather_buffer") = nb::none(), nb::arg("w_tensor") = nb::none());

    // ---- introspection and experiment hooks (the package's weight objects, _debug, _ccl)
    mod.def(
        "automatmul_debug_set",
        [](const std::map<std::string, std::string>& hooks) { prim::debug::set(hooks); }, nb::arg("hooks"),
        R"doc(Replace the C++ op's debug hook table (automatmul._debug.force); bump the generation after it.)doc");
    mod.def("automatmul_debug_get", [](const std::string& n) { return prim::debug::get(n); }, nb::arg("name"));
    mod.def(
        "automatmul_last_info",
        [](const std::shared_ptr<prim::WeightLayout>& layout) -> nb::object {
            const auto ci = amm::last_info(*layout);
            if (!ci) {
                return nb::none();
            }
            nb::dict d;
            d["mode"] = ci->mode;
            if (ci->t_us > 0) {
                d["t_us"] = ci->t_us;
            }
            auto put = [&d](const char* k, const auto& v) {
                if (v.has_value()) {
                    d[k] = *v;
                }
            };
            put("P", ci->P);
            put("cs", ci->cs);
            put("ks", ci->ks);
            put("tile_h", ci->tile_h);
            put("wslot", ci->wslot);
            put("m_r", ci->m_r);
            put("kb", ci->kb);
            put("NB", ci->NB);
            put("chunks", ci->chunks);
            put("pcn", ci->pcn);
            put("ibw", ci->ibw);
            put("cores", ci->cores);
            put("S", ci->s_force);
            put("spill", ci->spill);
            put("half32", ci->half32);
            put("corner", ci->corner);
            put("swap", ci->swap);
            put("compact", ci->compact);
            put("in0", ci->in0);
            put("place", ci->place);
            put("w_read", ci->w_read);
            put("fence", ci->fence);
            put("act_groups", ci->act_groups);
            if (ci->sub) {
                d["sub"] = nb::make_tuple(ci->sub->first, ci->sub->second);
            }
            d["io"] = ci->io;
            nb::dict terms;  // USE2: the price's terms (DESIGN §2.51; README "Logging, stats and last_info")
            for (const auto& [n, v] : ci->terms) {
                terms[n.c_str()] = v;
            }
            d["terms"] = terms;
            return d;
        },
        nb::arg("layout"), R"doc(What the last call on this weight ran (mode and configuration), or None.)doc");
    mod.def(
        "automatmul_plan",
        [](const std::shared_ptr<prim::WeightLayout>& layout, uint32_t M, std::optional<uint32_t> th,
           const std::optional<std::string>& force, bool in_l1, bool out_l1, const std::optional<std::string>& activation,
           bool fp32_out, std::optional<uint32_t> cb_room) {
            const auto [pick, cands] = amm::plan_info(*layout, M, th, force, in_l1, out_l1, activation, fp32_out, cb_room);
            auto dict = [](const amm::PlanInfo& p) {
                nb::dict d;
                d["mode"] = p.mode;
                d["t_us"] = p.t_us;
                d["tile_h"] = p.tile_h;
                d["Mt"] = p.Mt;
                d["blocks"] = p.blocks;
                d["P"] = p.P;
                d["s"] = p.P;
                d["cs"] = p.cs;
                d["ks"] = p.ks;
                return d;
            };
            nb::list cs;
            for (const auto& c : cands) {
                cs.append(dict(c));
            }
            return nb::make_tuple(dict(pick), cs);
        },
        nb::arg("layout"), nb::arg("M"), nb::arg("th") = 32, nb::arg("force") = nb::none(), nb::arg("in_l1") = false,
        nb::arg("out_l1") = false, nb::arg("activation") = nb::none(), nb::arg("fp32_out") = false,
        nb::arg("cb_room") = nb::none(),
        R"doc(The planner on one weight: -> (pick, candidates) as dicts (mode, t_us, tile_h, P / cs / ks); ValueError
        where no config exists.)doc");
    mod.def(
        "automatmul_ccl_choose",
        [](amm::CollectiveWeight& w, uint32_t S, const std::optional<std::string>& activation) {
            return amm::ccl_choose(w, S, activation);
        },
        nb::arg("w"), nb::arg("S"), nb::arg("activation") = nb::none());
    // GCB (DESIGN.md 2.64): tt-metal's gather_in0 + global_cb call (the DRAM prefetcher's weight), automatmul's program
    mod.def(
        "automatmul_gcb_matmul",
        [](const Tensor& a, const Tensor& w, const tt::tt_metal::experimental::GlobalCircularBuffer& global_cb,
           const std::optional<std::string>& activation, const std::optional<tt::tt_metal::DataType>& dtype,
           const std::optional<tt::tt_metal::MemoryConfig>& memory_config, const std::optional<Tensor>& output_tensor,
           const std::string& fidelity, bool dst_fp32, bool act_exact, const std::string& kernel_dir,
           std::optional<tt::tt_metal::SubDeviceId> sub_device_id) {
            namespace g = ttnn::experimental::prim::automatmul::gcb;
            g::GcbInfo info;
            Tensor y = g::gcb_matmul(a, w, global_cb, activation, dtype, memory_config, output_tensor, fidelity,
                                     dst_fp32, act_exact, kernel_dir, sub_device_id, &info);
            nb::dict d;
            d["mode"] = "GCB";
            d["R"] = info.shape.R;
            d["MR"] = info.shape.MR;
            d["KB"] = info.shape.KB;
            d["KV"] = info.shape.KV;
            d["W"] = info.shape.W;
            d["gcb_pages"] = info.shape.gcb_pages;
            d["rpb"] = info.shape.rpb;
            d["spill"] = info.plan.spill;
            d["sbh"] = info.plan.sbh;
            d["sbw"] = info.plan.sbw;
            d["kcb"] = info.plan.kcb;
            d["ahead"] = info.plan.ahead;
            d["f_ghz"] = info.plan.f_ghz;
            d["t_gather_us"] = info.plan.t_gather_us;
            d["t_compute_us"] = info.plan.t_compute_us;
            d["t_resident_us"] = info.plan.t_resident_us;
            d["t_stream_us"] = info.plan.t_stream_us;
            d["t_us"] = info.plan.price_us;
            return nb::make_tuple(y, d);
        },
        nb::arg("a"), nb::arg("w"), nb::arg("global_cb"), nb::arg("activation") = nb::none(),
        nb::arg("dtype") = nb::none(), nb::arg("memory_config") = nb::none(), nb::arg("output_tensor") = nb::none(),
        nb::arg("fidelity") = "HiFi2", nb::arg("dst_fp32") = true, nb::arg("act_exact") = false,
        nb::arg("kernel_dir") = "", nb::arg("sub_device_id") = nb::none(),
        R"doc(y = act(a @ W) for tt-metal's gather_in0 + global_cb call: the activation L1 width-sharded on the ring
        cores (the global CB's receivers), the weight delivered into the global CB by ttnn.dram_prefetcher, the output L1
        width-sharded on the ring. -> (y, info): the plan and its price (DESIGN.md 2.64).)doc");
    // PIPE (GCB3, DESIGN.md 2.74): tt-metal's matmul with prefetcher_pipes (gather_in0 or mcast_in0), automatmul's program
    mod.def(
        "automatmul_pipe_matmul",
        [](const Tensor& a, const Tensor& w, const ttnn::PrefetcherPipeList& prefetcher_pipes, bool gather,
           bool stream_in1, uint32_t in0_block_w, uint32_t per_core_M, uint32_t per_core_N, uint32_t grid_x,
           uint32_t grid_y, const std::optional<std::string>& activation, const std::optional<tt::tt_metal::DataType>& dtype,
           const std::optional<tt::tt_metal::MemoryConfig>& memory_config, const std::optional<Tensor>& output_tensor,
           const std::optional<Tensor>& bias, const std::string& fidelity, bool dst_fp32, bool act_exact,
           const std::string& kernel_dir, std::optional<tt::tt_metal::SubDeviceId> sub_device_id, bool untilize_out,
           bool transpose_a) {
            namespace pp = ttnn::experimental::prim::automatmul::pipe;
            pp::PipeCall call{.gather = gather,
                              .stream_in1 = stream_in1,
                              .in0_block_w = in0_block_w,
                              .per_core_M = per_core_M,
                              .per_core_N = per_core_N,
                              .grid_x = grid_x,
                              .grid_y = grid_y,
                              .transpose_a = transpose_a,
                              .untilize_out = untilize_out};
            pp::PipeInfo info;
            Tensor y = pp::pipe_matmul(a, w, prefetcher_pipes, call, activation, dtype, memory_config, output_tensor,
                                       bias, fidelity, dst_fp32, act_exact, kernel_dir, sub_device_id, &info);
            nb::dict d;
            d["mode"] = "PIPE";
            d["form"] = info.shape.form == pp::PipeForm::Gather ? "gather_in0" : "mcast_in0";
            d["R"] = info.shape.R;
            d["MR"] = info.shape.MR;
            d["KB"] = info.shape.KB;
            d["NB"] = info.shape.NB;
            d["KV"] = info.shape.KV;
            d["W"] = info.shape.W;
            d["ring_blocks"] = info.shape.ring_blocks;
            d["ring_order"] = info.shape.ring_order;
            d["dram_sender"] = info.shape.dram_sender;
            d["in0"] = info.shape.form == pp::PipeForm::Gather ? "ring shards"
                       : info.shape.in0 == pp::In0Src::Shards  ? "L1 width shards"
                       : info.shape.in0_dram                    ? "DRAM interleaved"
                                                                : "L1 interleaved";
            d["bias"] = info.shape.bias;
            d["untilize"] = info.shape.untilize;
            d["in0_stream"] = info.shape.in0_stream;
            d["out"] = info.shape.out_sharded ? "L1 width shards" : (info.shape.out_dram ? "DRAM interleaved" : "L1 interleaved");
            d["spill"] = info.plan.spill;
            d["sbh"] = info.plan.sbh;
            d["sbw"] = info.plan.sbw;
            d["win"] = info.plan.win;
            d["rpb"] = info.shape.rpb;
            d["turn_cyc"] = info.plan.turn_cyc;
            d["period_cyc"] = info.plan.period_cyc;
            d["in0_direct"] = info.plan.in0_direct;
            d["in0_win"] = info.plan.in0_win;
            d["mc_hops"] = info.shape.mc_hops;
            d["in0_mcg"] = info.plan.in0_mcg;
            d["in0_gmc"] = info.plan.in0_gmc;
            d["in0_ring"] = info.plan.in0_ring;
            d["in1_rko"] = info.plan.in1_rko;
            d["in1_avo"] = info.plan.in1_avo;  // GCB10: availability order (avo_mode: 0 by availability, 1 / 2 forced)
            d["avo_mode"] = info.plan.avo_mode;
            d["in0_own"] = info.plan.in0_own;
            d["g_link_kb"] = info.shape.g_link_b / 1024.0;
            d["snd_link_kb"] = info.shape.snd_link_b / 1024.0;
            d["dram_spb"] = info.shape.dram_spb;  // GCB7: DRISC senders per bank, receivers of the busiest DRISC,
            d["dram_nps"] = info.shape.dram_nps;  // its round (one block per receiver) and WIN 1's blocks per round
            d["drisc_round_cyc"] = info.plan.drisc_round_cyc;
            d["drisc_b1"] = info.plan.drisc_b1;
            d["in0_pace"] = info.plan.in0_pace;  // GCB7: the paced gather's lookahead (0: the burst)
            d["t_a0_us"] = info.plan.t_a0_cyc / (info.plan.f_ghz * 1e3);
            d["n_rects"] = info.shape.n_rects;
            d["t_disp_us"] = info.plan.t_disp_us;
            d["f_ghz"] = info.plan.f_ghz;
            d["t_in0_us"] = info.plan.t_in0_us;
            d["t_compute_us"] = info.plan.t_compute_us;
            d["t_resident_us"] = info.plan.t_resident_us;
            d["t_stream_us"] = info.plan.t_stream_us;
            d["t_out_us"] = info.plan.t_out_us;
            d["t_us"] = info.plan.price_us;
            return nb::make_tuple(y, d);
        },
        nb::arg("a"), nb::arg("w"), nb::arg("prefetcher_pipes"), nb::arg("gather"), nb::arg("stream_in1") = false,
        nb::arg("in0_block_w") = 1, nb::arg("per_core_M") = 1, nb::arg("per_core_N") = 1, nb::arg("grid_x") = 1,
        nb::arg("grid_y") = 1, nb::arg("activation") = nb::none(), nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(), nb::arg("output_tensor") = nb::none(), nb::arg("bias") = nb::none(),
        nb::arg("fidelity") = "HiFi2", nb::arg("dst_fp32") = true, nb::arg("act_exact") = false,
        nb::arg("kernel_dir") = "", nb::arg("sub_device_id") = nb::none(), nb::arg("untilize_out") = false, nb::arg("transpose_a") = false,
        R"doc(y = act(a @ W + bias) for tt-metal's matmul / linear with prefetcher_pipes: the weight's K blocks delivered over the pipes
        (gather_in0: the activation's ring; mcast_in0: the config grid's first workers), automatmul's Metal 2.0 program.
        -> (y, info): the plan and its price (DESIGN.md 2.74).)doc");
    mod.def("automatmul_ccl_bufs", &amm::ccl_bufs, R"doc([(mesh, name, shape, tensor)]: the collectives' buffers.)doc");
    mod.def("automatmul_ccl_drop_buf", &amm::ccl_drop_buf, nb::arg("mesh"), nb::arg("name"), nb::arg("shape"));
}

}  // namespace ttnn::operations::experimental::automatmul::detail
