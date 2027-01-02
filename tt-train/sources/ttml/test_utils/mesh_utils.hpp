// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <tt-metalium/discovery/system_mesh.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-umd-workload/cluster.hpp>

#include "autograd/auto_context.hpp"
#include "ttnn_fixed/distributed/tt_metal.hpp"

namespace ttml::test_utils {

// Global device capacity of the system mesh which spans all hosts in a multi-host run.
inline size_t system_mesh_size() {
    return tt::tt_metal::distributed::SystemMesh::instance().shape().mesh_size();
}

inline bool system_supports_mesh(const tt::tt_metal::distributed::MeshShape& shape) {
    return system_mesh_size() >= shape.mesh_size();
}

// The multi-device CI jobs select suites by name prefix (Mesh<rows>x<cols> on QuietBox 2, Galaxy on Galaxy) and the
// single-device jobs skip them, so a multi-device suite named otherwise runs nowhere.
inline ::testing::AssertionResult check_mesh_suite_name(const tt::tt_metal::distributed::MeshShape& shape) {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    if (shape.mesh_size() <= 1 || info == nullptr) {  // nullptr outside a test, e.g. from SetUpTestSuite
        return ::testing::AssertionSuccess();
    }
    const std::string suite = info->test_suite_name();
    if (suite.starts_with("Galaxy")) {
        return ::testing::AssertionSuccess();
    }
    // Only a 2D mesh has a Mesh<rows>x<cols> name, so any other mesh can run only on Galaxy.
    if (shape.dims() != 2) {
        return ::testing::AssertionFailure() << fmt::format(
                   "Suite {} opens a {} mesh, which is not 2D, so its name must start with Galaxy for a multi-device CI "
                   "job to run it",
                   suite,
                   shape);
    }
    const std::string expected = fmt::format("Mesh{}x{}", shape[0], shape[1]);
    if (suite.starts_with(expected)) {
        return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure() << fmt::format(
               "Suite {} opens a {} mesh, so its name must start with {} or Galaxy for a multi-device CI job to run it",
               suite,
               shape,
               expected);
}

// A suite on SystemMeshSuiteFixture opens whatever mesh the runner has, so its name cannot carry a shape. The
// QuietBox 2 1x2 job and the Galaxy job both select SystemMesh*, so such a suite must be named SystemMesh... (or
// Galaxy... to run on Galaxy only). Checked on every runner, single device included, so a misnamed suite fails
// everywhere.
inline ::testing::AssertionResult check_system_mesh_suite_name() {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    if (info == nullptr) {  // nullptr outside a test, e.g. from SetUpTestSuite
        return ::testing::AssertionSuccess();
    }
    const std::string suite = info->test_suite_name();
    if (suite.starts_with("SystemMesh") || suite.starts_with("Galaxy")) {
        return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure() << fmt::format(
               "Suite {} opens the system mesh, so its name must start with SystemMesh or Galaxy for a multi-device "
               "CI job to run it",
               suite);
}

}  // namespace ttml::test_utils

// A macro because ASSERT_TRUE() and GTEST_SKIP() expand into return statements.
// Skips only if the system has too few devices for the mesh. The suite name is
// asserted before the skip, so a misnamed suite fails on every runner.
#define SKIP_UNLESS_MESH_SUPPORTED(shape)                                       \
    do {                                                                        \
        const auto& s = (shape);                                                \
        ASSERT_TRUE(ttml::test_utils::check_mesh_suite_name(s));                \
        if (!ttml::test_utils::system_supports_mesh(s)) {                       \
            GTEST_SKIP() << fmt::format(                                        \
                "Skipping test: a {} mesh needs {} devices, the system has {}", \
                s,                                                              \
                s.mesh_size(),                                                  \
                ttml::test_utils::system_mesh_size());                          \
        }                                                                       \
    } while (0)

namespace ttml::test_utils {

// Opens a fabric-enabled mesh of the given shape for each test, skipping if the system is too small.
class MeshFixture : public ::testing::Test {
protected:
    explicit MeshFixture(
        const tt::tt_metal::distributed::MeshShape& mesh_shape, std::optional<uint32_t> seed = std::nullopt) :
        m_mesh_shape(mesh_shape), m_seed(seed) {
    }

    void SetUp() override {
        SKIP_UNLESS_MESH_SUPPORTED(m_mesh_shape);

        ttml::ttnn_fixed::distributed::enable_fabric(static_cast<uint32_t>(m_mesh_shape.mesh_size()));
        ttml::autograd::ctx().open_device(m_mesh_shape);
        if (m_seed.has_value()) {
            ttml::autograd::ctx().set_seed(*m_seed);
        }
    }

    void TearDown() override {
        ttml::autograd::ctx().close_device();
    }

    tt::tt_metal::distributed::MeshShape m_mesh_shape;
    std::optional<uint32_t> m_seed;
};

class Mesh1x2Fixture : public MeshFixture {
protected:
    explicit Mesh1x2Fixture(std::optional<uint32_t> seed = std::nullopt) :
        MeshFixture(tt::tt_metal::distributed::MeshShape(1, 2), seed) {
    }
};

// A 1x2 mesh opened once for the whole suite instead of once per test. Each test still starts on an empty program
// cache, as on a freshly opened mesh. GTEST_SKIP() in SetUpTestSuite does not skip the tests, so the suite opens the
// mesh only if the system can hold it, and SetUp skips each test otherwise.
class Mesh1x2SuiteFixture : public ::testing::Test {
protected:
    static tt::tt_metal::distributed::MeshShape mesh_shape() {
        return tt::tt_metal::distributed::MeshShape(1, 2);
    }

    static void SetUpTestSuite() {
        if (system_supports_mesh(mesh_shape())) {
            ttml::ttnn_fixed::distributed::enable_fabric(static_cast<uint32_t>(mesh_shape().mesh_size()));
            ttml::autograd::ctx().open_device(mesh_shape());
        }
    }

    static void TearDownTestSuite() {
        if (system_supports_mesh(mesh_shape())) {
            ttml::autograd::ctx().close_device();
        }
    }

    void SetUp() override {
        SKIP_UNLESS_MESH_SUPPORTED(mesh_shape());
        ttml::autograd::ctx().get_device().clear_program_cache();
    }
};

// The system mesh (the cluster, or the submesh TT_MESH_GRAPH_DESC_PATH describes) opened once for the whole suite.
// Each test starts on an empty program cache and is skipped on a single device. The suite name must start with
// SystemMesh or Galaxy (see check_system_mesh_suite_name).
class SystemMeshSuiteFixture : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        if (system_mesh_size() > 1U) {
            const auto shape = tt::tt_metal::distributed::SystemMesh::instance().shape();
            ttml::ttnn_fixed::distributed::enable_fabric(static_cast<uint32_t>(shape.mesh_size()));
            ttml::autograd::ctx().open_device(shape);
        }
    }

    static void TearDownTestSuite() {
        if (system_mesh_size() > 1U) {
            ttml::autograd::ctx().close_device();
        }
    }

    void SetUp() override {
        ASSERT_TRUE(check_system_mesh_suite_name());
        if (system_mesh_size() <= 1U) {
            GTEST_SKIP() << "Skipping test: needs a multi-device system mesh";
        }
        ttml::autograd::ctx().get_device().clear_program_cache();
    }
};

// 4x1 Blackhole ring fixture shared by the distributed matmul tests.
class Mesh4x1RingFixture : public MeshFixture {
protected:
    static constexpr uint32_t kRingSize = 4;

    Mesh4x1RingFixture() : MeshFixture(tt::tt_metal::distributed::MeshShape(kRingSize, 1)) {
    }

    void SetUp() override {
        const char* root = std::getenv("TT_METAL_RUNTIME_ROOT");
        const auto cluster = tt::umd::Cluster::create_cluster_descriptor();
        // Metal reads the descriptor once per process: on a box too small for the ring it would break later tests.
        if (std::getenv(kMgdEnv) == nullptr && root != nullptr && cluster->get_arch() == tt::ARCH::BLACKHOLE &&
            cluster->get_number_of_chips() >= kRingSize) {
            const auto mgd = std::filesystem::path(root) / "tt-train/configs/mgd/bh_4_1_ring_ring.textproto";
            if (std::filesystem::exists(mgd)) {
                setenv(kMgdEnv, mgd.c_str(), 1);
                m_set_mgd = true;
            }
        }
        MeshFixture::SetUp();
    }

    void TearDown() override {
        MeshFixture::TearDown();
        if (m_set_mgd) {
            unsetenv(kMgdEnv);
        }
    }

    static constexpr const char* kMgdEnv = "TT_MESH_GRAPH_DESC_PATH";
    bool m_set_mgd = false;
};

}  // namespace ttml::test_utils
