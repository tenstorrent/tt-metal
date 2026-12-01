// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "die_contour.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <regex>
#include <sstream>

#if __has_include(<tt-metalium/mesh/mesh_device.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/mesh/mesh_device.hpp>
#else
#include <tt-metalium/mesh_device.hpp>
#endif

#include "automatmul.hpp"
#include "device/arg_tables.hpp"
#include "device/model/clock.hpp"
#include "device/model/cost_bands.hpp"
#include "native_matmul.hpp"
#include "ttnn/cluster.hpp"
#if __has_include(<tt-metalium/discovery/cluster.hpp>)  // tt-metal main (the old path is deprecated there)
#include <tt-metalium/discovery/cluster.hpp>
#define AMM_HAVE_CLUSTER_TYPE 1
#elif __has_include(<tt-metalium/cluster.hpp>)
#include <tt-metalium/cluster.hpp>
#define AMM_HAVE_CLUSTER_TYPE 1
#endif

namespace ttnn::experimental::automatmul {

namespace prim = ttnn::experimental::prim::automatmul;
namespace clk = prim::clk;

namespace {
std::mutex g_die_mu;
std::map<const tt::tt_metal::distributed::MeshDevice*, std::pair<std::optional<std::string>, std::optional<clk::Contour>>>
    g_seen;

std::optional<std::string> cluster_descriptor() {
    try {
        std::ifstream f(ttnn::cluster::serialize_cluster_descriptor());
        if (!f) {
            return std::nullopt;
        }
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

// 'name:\n  0: 1234\n  1: 0x..' (UMD cluster descriptor YAML) -> {int: str} (_clockcal._parse_map)
std::map<int, std::string> parse_map(const std::string& text, const std::string& name) {
    std::map<int, std::string> out;
    bool on = false;
    std::istringstream in(text);
    std::string line;
    static const std::regex row(R"(^\s+(\d+)\s*:\s*(\S+)\s*$)");
    while (std::getline(in, line)) {
        if (!on) {
            const auto p = line.find_first_not_of(" \t");
            on = p != std::string::npos && line.compare(p, name.size() + 1, name + ":") == 0;
            continue;
        }
        std::smatch m;
        if (!std::regex_match(line, m, row)) {
            const bool blank = line.find_first_not_of(" \t\r") == std::string::npos;
            if (!blank && line[0] != ' ') {
                break;
            }
            continue;
        }
        std::string v = m[2];
        v.erase(std::remove_if(v.begin(), v.end(), [](char c) { return c == '\'' || c == '"'; }), v.end());
        out[std::stoi(m[1])] = v;
    }
    return out;
}

std::vector<int> device_ids(tt::tt_metal::distributed::MeshDevice* device) {
    std::vector<int> ids;
    for (auto id : device->get_device_ids()) {
        ids.push_back(int(id));
    }
    return ids;
}
}  // namespace

std::optional<std::vector<uint64_t>> chip_ids(tt::tt_metal::distributed::MeshDevice* device) {
    const auto text = cluster_descriptor();
    if (!text) {
        return std::nullopt;
    }
    try {
        const auto uid = parse_map(*text, "chip_unique_ids");
        std::vector<uint64_t> ids;
        for (int d : device_ids(device)) {
            const uint64_t v = std::stoull(uid.at(d), nullptr, 0);
            if (v == 0) {
                return std::nullopt;
            }
            ids.push_back(v);
        }
        return ids;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

namespace {
// sysfs PCI directories of the first die (by its bus id in the cluster descriptor) (_clockcal._pci_dirs)
std::vector<std::filesystem::path> pci_dirs(tt::tt_metal::distributed::MeshDevice* device) {
    std::vector<std::filesystem::path> out;
    const auto text = cluster_descriptor();
    if (!text) {
        return out;
    }
    try {
        const auto bus = parse_map(*text, "chip_to_bus_id");
        auto it = bus.find(device_ids(device).at(0));
        if (it == bus.end()) {
            return out;
        }
        const int b = std::stoi(it->second, nullptr, 0);
        for (const auto& d : std::filesystem::directory_iterator("/sys/bus/pci/devices")) {
            const std::string bdf = d.path().filename().string();
            const auto p1 = bdf.find(':'), p2 = bdf.find(':', p1 + 1);
            if (p1 != std::string::npos && p2 != std::string::npos &&
                std::stoi(bdf.substr(p1 + 1, p2 - p1 - 1), nullptr, 16) == b) {
                out.push_back(d.path());
            }
        }
    } catch (const std::exception&) {
        out.clear();
    }
    return out;
}

// GLX (2026-11-27): measured Galaxy contour records by chip TDP limit (W), the default for a Galaxy chip with no cache
// entry (_clockcal.GLX_DEFAULT: calibrate_clock on bh-glx-110-a07u02 chip 0, exabox job 239665, fw 19.16)
const std::map<double, std::string>& glx_default() {
    static const std::map<double, std::string> m{{75.0, R"glx({"fw":"19.16.0.0","chip":"bh-glx-110-a08u08 chip 0 (8408672282204985157)","probe":"1.0 / 2.0 s runs, equal start","points":{"bf8|LoFi":[[16,1.34986,20.1883],[32,1.15504,20.1884],[55,0.87109,20.1886],[88,0.79984,20.1888],[99,0.79996,20.1889],[110,0.79951,20.189],[120,0.79952,20.1892]],"bf8|HiFi2":[[16,1.34827,36.1609],[32,1.17523,36.1611],[55,0.90025,36.1614],[88,0.80024,36.1616],[99,0.8001,36.1618],[110,0.80047,36.1618],[120,0.80031,36.1619]],"bf8|HiFi4":[[16,1.35027,68.1529],[32,1.2008,68.1531],[55,0.9323,68.1536],[88,0.80035,68.1542],[99,0.80021,68.1543],[110,0.8003,68.1546],[120,0.80002,68.1547]],"bf16|HiFi2":[[16,1.34672,36.097],[32,1.11793,36.1002],[55,0.82694,36.0977],[88,0.80032,36.101],[99,0.79939,36.0983],[110,0.80068,36.1012],[120,0.79973,36.0985]],"bf16|HiFi4":[[16,1.34907,68.0931],[32,1.1562,68.0932],[55,0.87858,68.0944],[88,0.79959,68.0947],[99,0.79575,68.0955],[110,0.80024,68.0952],[120,0.79974,68.0959]],"bf4|LoFi":[[16,1.34967,20.1115],[32,1.19312,20.1156],[55,0.92452,20.1116],[88,0.79915,20.1137],[99,0.7998,20.1117],[110,0.80019,20.1156],[120,0.80043,20.1119]]}})glx"}};
    return m;
}

bool is_galaxy() {
#if defined(AMM_HAVE_CLUSTER_TYPE)
    try {
        const auto t = tt::tt_metal::GetClusterType();
        return t == tt::tt_metal::ClusterType::GALAXY || t == tt::tt_metal::ClusterType::BLACKHOLE_GALAXY;
    } catch (const std::exception&) {
        return false;
    }
#else
    return false;
#endif
}
}  // namespace

bool galaxy() { return is_galaxy(); }

// the first die's chip (vcore) TDP limit in W from tt-kmd's hwmon power1_max (read once per device, before any
// kernel), or nullopt (_clockcal.tdp_limit_w)
std::optional<double> tdp_limit_w(tt::tt_metal::distributed::MeshDevice* device) {
    try {
        for (const auto& d : pci_dirs(device)) {
            const auto hw = d / "hwmon";
            if (!std::filesystem::exists(hw)) {
                continue;
            }
            for (const auto& h : std::filesystem::directory_iterator(hw)) {
                std::ifstream f(h.path() / "power1_max");
                double v = 0;
                if (f >> v) {
                    v /= 1e6;
                    return v > 0 ? std::optional<double>(v) : std::nullopt;
                }
            }
        }
    } catch (const std::exception&) {
        return std::nullopt;
    }
    return std::nullopt;
}

// the contour of a die with no cache entry: a Galaxy chip under a cap with a measured record (_clockcal.default_contour)
std::optional<clk::Contour> default_contour(std::optional<double> tdp) {
    if (!tdp || !is_galaxy()) {
        return std::nullopt;
    }
    for (const auto& [cap, rec] : glx_default()) {
        if (std::abs(cap - *tdp) <= 0.5) {
            auto c = clk::contour_from_record_json(rec);
            return c.empty() ? std::nullopt : std::optional<clk::Contour>(c);
        }
    }
    return std::nullopt;
}

std::optional<std::string> firmware_version(tt::tt_metal::distributed::MeshDevice* device) {
    const auto text = cluster_descriptor();
    if (!text) {
        return std::nullopt;
    }
    try {
        const auto bus = parse_map(*text, "chip_to_bus_id");
        auto it = bus.find(device_ids(device).at(0));
        if (it == bus.end()) {
            return std::nullopt;
        }
        const int b = std::stoi(it->second, nullptr, 0);
        namespace fs = std::filesystem;
        for (const auto& d : fs::directory_iterator("/sys/bus/pci/devices")) {
            const std::string bdf = d.path().filename().string();
            const auto p1 = bdf.find(':'), p2 = bdf.find(':', p1 + 1);
            if (p1 == std::string::npos || p2 == std::string::npos) {
                continue;
            }
            if (std::stoi(bdf.substr(p1 + 1, p2 - p1 - 1), nullptr, 16) != b) {
                continue;
            }
            const fs::path tt = d.path() / "tenstorrent";
            if (!fs::exists(tt)) {
                continue;
            }
            for (const auto& e : fs::directory_iterator(tt)) {
                std::ifstream f(e.path() / "tt_fw_bundle_ver");
                std::string v;
                if (f && std::getline(f, v)) {
                    v.erase(v.find_last_not_of(" \t\r\n") + 1);
                    if (!v.empty()) {
                        return v;
                    }
                }
            }
        }
    } catch (const std::exception&) {
        return std::nullopt;
    }
    return std::nullopt;
}

std::pair<std::optional<std::string>, bool> new_device(tt::tt_metal::distributed::MeshDevice* device, uint32_t store_kb) {
    bool installed = false;
    std::pair<std::optional<std::string>, bool> out;
    {
        std::lock_guard<std::mutex> lock(g_die_mu);
        auto it = g_seen.find(device);
        if (it == g_seen.end()) {
            const char* ov = std::getenv("AMM_DIE_CONTOUR");
            const auto ids = (ov && *ov) ? std::nullopt : chip_ids(device);
            std::optional<std::string> key;
            if (ids) {
                key = clk::key_of(*ids);
            }
            const auto fw = key ? firmware_version(device) : std::nullopt;
            const auto tdp = (ov && *ov) ? std::nullopt : tdp_limit_w(device);
            auto c = clk::resolve(key, fw, tdp);
            if (!c && !(ov && *ov)) {
                c = default_contour(tdp);  // GLX: a Galaxy chip's site cap
            }
            it = g_seen.emplace(device, std::make_pair(key, c)).first;
            const char* wl = std::getenv("AMM_GLX_WLAT");
            if (is_galaxy() && !(wl && std::string(wl) == "0")) {
                // GLX: the BANDS first fill's door wait at busy fraction 1 (DESIGN.md 2.21; AMM_GLX_WLAT=0: off)
                prim::cost::set_wlat_start(true);
            }
            std::vector<clk::Contour> cs;
            for (const auto& [d, kc] : g_seen) {
                if (kc.second) {
                    cs.push_back(*kc.second);
                }
            }
            clk::apply(cs);
            installed = true;
        }
        out = {it->second.first, it->second.second.has_value()};
    }
    if (installed) {  // a contour installed for a new die changes later plans: no cached call plan survives it
        bump_generation();
        clear_plans();
    }
    prim::argtab::Store::of(device).reserve(store_kb);
    return out;
}

}  // namespace ttnn::experimental::automatmul
