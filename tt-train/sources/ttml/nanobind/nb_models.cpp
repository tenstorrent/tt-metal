// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include "autograd/tensor.hpp"
#include "models/common/transformer_common.hpp"
#include "models/linear_regression.hpp"
#include "models/mlp.hpp"
#include "modules/linear_module.hpp"
#include "modules/module_base.hpp"
#include "modules/multi_layer_perceptron.hpp"
#include "nb_export_enum.hpp"
#include "nb_fwd.hpp"
#include "nb_modules.hpp"

namespace ttml::nanobind::models {
using namespace ttml::models;

void py_module_types(nb::module_& m, nb::module_& m_modules) {
    ttml::nanobind::modules::py_module_types(m_modules);

    ttml::nanobind::util::export_enum<models::common::transformer::RunnerType>(m).def_static(
        "from_string", [](const std::string& s) { return models::common::transformer::read_runner_type(s); });
    ttml::nanobind::util::export_enum<models::common::transformer::WeightTyingType>(m).def_static(
        "from_string", [](const std::string& s) { return models::common::transformer::read_weight_tying_type(s); });

    // Export KvCacheConfig class
    {
        auto py_kv_cache_config = nb::class_<models::common::transformer::KvCacheConfig>(m, "KvCacheConfig");
        py_kv_cache_config.def(
            nb::init<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>(),
            nb::arg("num_layers"),
            nb::arg("batch_size"),
            nb::arg("num_groups"),
            nb::arg("max_seq_len"),
            nb::arg("head_dim"),
            "KV Cache configuration");
        py_kv_cache_config.def_rw("num_layers", &models::common::transformer::KvCacheConfig::num_layers);
        py_kv_cache_config.def_rw("batch_size", &models::common::transformer::KvCacheConfig::batch_size);
        py_kv_cache_config.def_rw("num_groups", &models::common::transformer::KvCacheConfig::num_groups);
        py_kv_cache_config.def_rw("max_seq_len", &models::common::transformer::KvCacheConfig::max_seq_len);
        py_kv_cache_config.def_rw("head_dim", &models::common::transformer::KvCacheConfig::head_dim);
    }

    // Export KvCache class
    {
        auto py_kv_cache = nb::class_<models::common::transformer::KvCache>(m, "KvCache");
        py_kv_cache.def(
            nb::init<const models::common::transformer::KvCacheConfig&>(),
            nb::arg("config"),
            "Construct KV cache from config");
        py_kv_cache.def(
            nb::init<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>(),
            nb::arg("num_layers"),
            nb::arg("batch_size"),
            nb::arg("num_groups"),
            nb::arg("max_seq_len"),
            nb::arg("head_dim"),
            "Construct KV cache (convenience constructor)");
        py_kv_cache.def(
            "update",
            &models::common::transformer::KvCache::update,
            nb::arg("layer_idx"),
            nb::arg("key_states"),
            nb::arg("value_states"),
            nb::arg("new_tokens"),
            "Update KV cache with new key and value states");
        py_kv_cache.def(
            "get_k_cache",
            &models::common::transformer::KvCache::get_k_cache,
            nb::arg("layer_idx"),
            "Get K cache tensor for a layer");
        py_kv_cache.def(
            "get_v_cache",
            &models::common::transformer::KvCache::get_v_cache,
            nb::arg("layer_idx"),
            "Get V cache tensor for a layer");
        py_kv_cache.def(
            "get_cache_position",
            &models::common::transformer::KvCache::get_cache_position,
            "Get current cache position");
        py_kv_cache.def("reset", &models::common::transformer::KvCache::reset, "Reset cache position for new sequence");
        py_kv_cache.def("clear", &models::common::transformer::KvCache::clear, "Clear all cache data");
        py_kv_cache.def("num_layers", &models::common::transformer::KvCache::num_layers, "Get number of layers");
        py_kv_cache.def("empty", &models::common::transformer::KvCache::empty, "Check if cache is empty");
    }

    {
        auto py_linear_regression_module = m.def_submodule("linear_regression");
        nb::class_<ttml::modules::LinearLayer, ttml::modules::ModuleBase>(py_linear_regression_module, "LinearLayer");
    }

    {
        auto py_mlp_module = m.def_submodule("mlp");
        nb::class_<ttml::modules::MultiLayerPerceptronParameters>(py_mlp_module, "MultiLayerPerceptronParameters");
        nb::class_<ttml::modules::MultiLayerPerceptron, ttml::modules::ModuleBase>(
            py_mlp_module, "MultiLayerPerceptron");
    }
}

void py_module(nb::module_& m, nb::module_& m_modules) {
    ttml::nanobind::modules::py_module(m_modules);

    m.def(
        "memory_efficient_runner",
        [](nb::callable fw_callable,
           const ttml::autograd::TensorPtr& input,
           const ttml::autograd::TensorPtr& mask,
           nb::args args,
           nb::kwargs kwargs) {
            std::optional<ttml::autograd::TensorPtr> mask_opt;
            if (mask) {
                mask_opt = mask;
            }
            auto fw_impl = [fw_callable, args, kwargs](
                               const ttml::autograd::TensorPtr& model_input,
                               const std::optional<ttml::autograd::TensorPtr>& model_mask) {
                nb::gil_scoped_acquire guard;
                nb::object tensor_obj = fw_callable(model_input, model_mask, *args, **kwargs);
                return nb::cast<autograd::TensorPtr>(tensor_obj);
            };
            return models::common::transformer::memory_efficient_runner(fw_impl, input, mask_opt);
        },
        nb::arg("forward_impl"),
        nb::arg("input"),
        nb::arg("mask").none(),
        nb::arg("args") = nb::tuple(),
        nb::arg("kwargs") = nb::dict(),
        "Memory-efficient forward/backward runner with gradient checkpointing.");

    {
        auto py_linear_regression_module = static_cast<nb::module_>(m.attr("linear_regression"));
        py_linear_regression_module.def(
            "create_linear_regression_model", &models::linear_regression::create, "Create linear regression model");
    }

    {
        auto py_mlp_module = static_cast<nb::module_>(m.attr("mlp"));
        py_mlp_module.def("create_mlp_model", [](const ttml::modules::MultiLayerPerceptronParameters& config) {
            return models::mlp::create(config);
        });

        auto py_mlp_params = static_cast<nb::class_<ttml::modules::MultiLayerPerceptronParameters>>(
            py_mlp_module.attr("MultiLayerPerceptronParameters"));
        py_mlp_params.def(nb::init<>());
        py_mlp_params.def_static(
            "create",
            [](uint32_t input_features, const std::vector<uint32_t>& hidden_features, uint32_t output_features) {
                return ttml::modules::MultiLayerPerceptronParameters{
                    .input_features = input_features,
                    .hidden_features = hidden_features,
                    .output_features = output_features};
            },
            nb::arg("input_features"),
            nb::arg("hidden_features"),
            nb::arg("output_features"),
            "Create multilayer perceptron parameters");
        py_mlp_params.def_rw("input_features", &ttml::modules::MultiLayerPerceptronParameters::input_features);
        py_mlp_params.def_rw("hidden_features", &ttml::modules::MultiLayerPerceptronParameters::hidden_features);
        py_mlp_params.def_rw("output_features", &ttml::modules::MultiLayerPerceptronParameters::output_features);

        auto py_mlp = static_cast<nb::class_<ttml::modules::MultiLayerPerceptron, ttml::modules::ModuleBase>>(
            py_mlp_module.attr("MultiLayerPerceptron"));
        py_mlp.def(nb::init<const ttml::modules::MultiLayerPerceptronParameters&>());
    }
}

}  // namespace ttml::nanobind::models
