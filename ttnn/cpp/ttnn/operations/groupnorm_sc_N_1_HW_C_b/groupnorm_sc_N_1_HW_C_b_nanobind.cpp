// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm_sc_N_1_HW_C_b_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include <cstdint>
#include <optional>
#include <string_view>

#include "device/groupnorm_sc_N_1_HW_C_b_device_operation.hpp"
#include "device/groupnorm_sc_N_1_HW_C_b_device_operation_types.hpp"
#include "device/groupnorm_sc_N_1_HW_C_b_planner.hpp"
#include "device/groupnorm_sc_N_1_HW_C_b_program_factory.hpp"
#include "groupnorm_sc_N_1_HW_C_b.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::groupnorm_sc_N_1_HW_C_b {

namespace {

// A support refusal reaches Python as the ttnn.operations._op_contract exception of the same name, the
// NotImplementedError subclasses the eval harness recognizes as a deliberate refusal. Any other exception
// falls through to the next translator.
void translate_support_refusal(const std::exception_ptr& exception, void* /*payload*/) {
    try {
        std::rethrow_exception(exception);
    } catch (const UnsupportedAxisValue& refusal) {
        const nb::object type = nb::module_::import_("ttnn.operations._op_contract").attr("UnsupportedAxisValue");
        PyErr_SetString(type.ptr(), refusal.what());
    } catch (const ExcludedCell& refusal) {
        const nb::object type = nb::module_::import_("ttnn.operations._op_contract").attr("ExcludedCell");
        PyErr_SetString(type.ptr(), refusal.what());
    } catch (const PlanNotImplemented& refusal) {
        // The planner's NotImplementedError: the builtin, as the Python planner raised it.
        PyErr_SetString(PyExc_NotImplementedError, refusal.what());
    } catch (...) {
        throw;  // not a refusal: the next translator takes it
    }
}

// The Python package, imported on the first call (it is not importable while the extension module initializes) and
// kept for the process: the import machinery runs once, not on every call. A raw handle under the GIL, never released
// (no destructor runs after the interpreter has gone); a second import racing the first only adds a reference.
nb::handle op_package() {
    static nb::handle package;
    if (!package.is_valid()) {
        package = nb::module_::import_("ttnn.operations.groupnorm_sc_N_1_HW_C_b").release();
    }
    return package;
}

// The package's TUNING_OVERRIDES as they are now (tests monkeypatch the dict in place), read on every call. One pass
// over the dict's own entries: a None value (the default of every key) is skipped before its key is looked at, so a
// call with no override builds and hashes no key string.
TuningOverrides read_tuning_overrides() {
    const nb::gil_scoped_acquire gil;
    const nb::dict overrides = nb::cast<nb::dict>(op_package().attr("TUNING_OVERRIDES"));
    TuningOverrides tuning;
    for (const auto [key, item] : overrides) {
        if (item.is_none() || !nb::isinstance<nb::str>(key)) {
            continue;
        }
        const std::string_view name = nb::borrow<nb::str>(key).c_str();
        const nb::object value = nb::borrow(item);
        if (name == "max_resident_chunks") {
            tuning.max_resident_chunks = nb::cast<int64_t>(nb::int_(value));
        } else if (name == "chunk_tiles_target") {
            tuning.chunk_tiles_target = nb::cast<int64_t>(nb::int_(value));
        } else if (name == "max_cores") {
            tuning.max_cores = nb::cast<int64_t>(nb::int_(value));
        } else if (name == "exact_moments") {
            tuning.exact_moments = PyObject_IsTrue(value.ptr()) == 1;
        } else if (name == "gather_rows") {
            tuning.gather_rows = nb::cast<int64_t>(nb::int_(value));
        } else if (name == "chunk_zones") {
            tuning.chunk_zones = PyObject_IsTrue(value.ptr()) == 1;
        }
    }
    return tuning;
}

// validate()'s shape-class gate: the planner the op runs, without a launch. Raises the op's refusals; returns the
// solved plan's scalars.
nb::dict plan_groupnorm(
    const Tensor& input_tensor,
    int64_t num_groups,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    double eps,
    bool in_place,
    const std::optional<MemoryConfig>& memory_config) {
    GroupnormScN1HwCbParams params =
        check_support(input_tensor, num_groups, gamma, beta, eps, in_place, memory_config);
    const std::optional<Tensor> no_output;
    params.l1_budget = l1_budget_before_output(input_tensor, no_output);
    const GroupnormScN1HwCbInputs tensors{.input = input_tensor, .gamma = gamma, .beta = beta, .output = no_output};
    const planner::Plan& plan = planner::solve_plan(plan_inputs(params, tensors));

    nb::dict out;
    out["N"] = plan.N;
    out["HW"] = plan.HW;
    out["C"] = plan.C;
    out["G"] = plan.G;
    out["Ht"] = plan.Ht;
    out["Wt"] = plan.Wt;
    out["Cg"] = plan.Cg;
    out["span_tiles"] = plan.span_tiles;
    out["gps"] = plan.gps;
    out["S"] = plan.S;
    out["gx"] = plan.gx;
    out["W"] = plan.W;
    out["G_core"] = plan.G_core;
    out["U"] = plan.U;
    out["P"] = plan.P;
    out["cpi"] = plan.cpi;
    out["h"] = plan.h;
    out["T"] = plan.T;
    out["R"] = plan.R;
    out["rows_core_max"] = plan.rows_core_max;
    out["B_max"] = plan.B_max;
    out["K_max"] = plan.K_max;
    out["K_alloc"] = plan.K_alloc;
    out["stream"] = plan.stream;
    out["is_rm"] = plan.is_rm;
    out["has_gamma"] = plan.has_gamma;
    out["has_beta"] = plan.has_beta;
    out["grid_x"] = plan.grid_x;
    out["grid_y"] = plan.grid_y;
    out["l1_budget"] = plan.l1_budget;
    out["footprint"] = plan.footprint;
    out["out_writer_chunks"] = plan.out_writer_chunks;
    out["out_l1"] = plan.out_l1;
    out["sharded"] = plan.sharded;
    out["in_place"] = plan.in_place;
    out["map_period"] = plan.map_period;
    out["vc_last"] = plan.vc_last;
    out["NU"] = plan.NU;
    out["NSEG"] = plan.NSEG;
    out["ops_path"] = plan.ops_path;
    out["stage_pages"] = plan.stage_pages;
    out["col_mask"] = plan.col_mask;
    out["mcast_row_major"] = plan.mcast_row_major;
    out["ring_pages"] = plan.ring_pages;
    out["pilot_cols"] = plan.pilot_cols;
    out["gather_rows"] = plan.gather_rows;
    out["exact_moments"] = plan.exact_moments;
    return out;
}

}  // namespace

void bind_groupnorm_sc_N_1_HW_C_b_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);
    set_tuning_provider(&read_tuning_overrides);

    ttnn::bind_function<"groupnorm_sc_N_1_HW_C_b">(
        mod,
        R"doc(
        GroupNorm over an (N, 1, HW, C) channels-last activation.

        Two-pass shifted-moment statistics on a row-split multi-core grid; per-core partials are gathered to a
        per-unit root, finalized to [rstd, mean], multicast back, expanded per channel and applied as
        y = x * a - b' (a = rstd * gamma, b' = mean * a - beta).

        Args:
            input_tensor (ttnn.Tensor): (N, 1, HW, C); bfloat16 / float32 / bfloat8_b, TILE or ROW_MAJOR;
                DRAM / L1 interleaved, or L1 BLOCK_SHARDED / HEIGHT_SHARDED.
            num_groups (int): groups; must divide C.

        Keyword Args:
            gamma (ttnn.Tensor, optional): (1, 1, 1, C) scale.
            beta (ttnn.Tensor, optional): (1, 1, 1, C) shift (needs gamma).
            eps (float): > 0. Defaults to 1e-5.
            in_place (bool): sharded input only: write the result over the input shard and return the input.
            memory_config (ttnn.MemoryConfig, optional): interleaved input: DRAM (default) or L1 interleaved
                output; sharded input: None or the input's own config.
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op would allocate.

        Returns:
            ttnn.Tensor: the normalized tensor, the input's dtype; TILE interleaved for an interleaved input,
            the input's layout and shard spec for a sharded one.

        Raises:
            ValueError: structural errors (rank, shape[1], num_groups, gamma / beta shape, eps, in_place,
                memory_config).
            UnsupportedAxisValue, ExcludedCell: inputs outside the support contract.
            NotImplementedError: no feasible plan (L1 fit, sparse shard grid, ...).
        )doc",
        &ttnn::groupnorm_sc_N_1_HW_C_b,
        nb::arg("input_tensor"),
        nb::arg("num_groups"),
        nb::kw_only(),
        nb::arg("gamma") = nb::none(),
        nb::arg("beta") = nb::none(),
        nb::arg("eps") = 1e-5,
        nb::arg("in_place") = false,
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());

    mod.def(
        "plan",
        &plan_groupnorm,
        "The planner's solve for these inputs without a launch (validate()'s shape-class gate). Raises the op's "
        "refusals; returns the plan's scalars as a dict.",
        nb::arg("input_tensor"),
        nb::arg("num_groups"),
        nb::kw_only(),
        nb::arg("gamma") = nb::none(),
        nb::arg("beta") = nb::none(),
        nb::arg("eps") = 1e-5,
        nb::arg("in_place") = false,
        nb::arg("memory_config") = nb::none());
}

}  // namespace ttnn::operations::groupnorm_sc_N_1_HW_C_b
