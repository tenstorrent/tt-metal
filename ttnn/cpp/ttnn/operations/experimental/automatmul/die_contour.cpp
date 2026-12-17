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
#include <stdexcept>

#include <tt-logger/tt-logger.hpp>

#if __has_include(<tt-metalium/mesh/mesh_device.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/mesh/mesh_device.hpp>
#else
#include <tt-metalium/mesh_device.hpp>
#endif

#if __has_include(<tt-metalium/mesh/allocator.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/mesh/allocator.hpp>
#else
#include <tt-metalium/allocator.hpp>
#endif

#include "automatmul.hpp"
#include "device/amm_hw.hpp"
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
struct Seen {
    std::optional<std::string> key;
    std::optional<clk::Contour> contour;
    std::optional<double> api_pin, env_pin;  // CLK: GHz (amm.set_clock; AMM_AICLK_MHZ read on first sight)
};
std::map<const tt::tt_metal::distributed::MeshDevice*, Seen> g_seen;

// CLK: the process's pin from every seen device's (set_clock first, then AMM_AICLK_MHZ): none pinned -> the contour;
// all pinned -> flat at the lowest; some -> the lowest pin caps the contour (the slowest die). -> changed (g_die_mu held)
bool update_pin() {
    std::optional<double> f;
    bool all = true;
    for (const auto& [d, e] : g_seen) {
        const auto p = e.api_pin ? e.api_pin : e.env_pin;
        if (p) {
            f = f ? std::min(*f, *p) : *p;
        } else {
            all = false;
        }
    }
    const auto old = clk::pin();
    const std::optional<clk::Pin> now = f ? std::optional<clk::Pin>(clk::Pin{*f, all}) : std::nullopt;
    if (old.has_value() == now.has_value() && (!old || (old->f == now->f && old->all == now->all))) {
        return false;
    }
    clk::set_pin(now);
    return true;
}

std::string mhz_str(double ghz) {
    std::ostringstream o;
    o << ghz * 1e3;
    return o.str();
}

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
// entry (_clockcal.GLX_DEFAULT: calibrate_clock on bh-glx-110-a08u02 chip 0, exabox job 257468, fw 19.17.1.0, 66 / 77 cores)
// ISR-7: + the "dtype|fid|d16" points (bf16 Dst probe, _clockcal.PRECISIONS_D16) on the same chip, exabox job 257942
const std::map<double, std::string>& glx_default() {
    static const std::map<double, std::string> m{{75.0, R"glx({"fw":"19.17.1.0","chip":"bh-glx-110-a08u02 chip 0 (6655572297407282638)","probe":"1.0 / 2.0 s runs, equal start","points":{"bf8|LoFi":[[16,1.34733,20.1883],[32,1.14806,20.1885],[55,0.83604,20.1886],[66,0.80026,20.1887],[77,0.80015,20.1888],[88,0.80001,20.1889],[99,0.79992,20.1891],[110,0.79975,20.189],[120,0.80041,20.1892]],"bf8|HiFi2":[[16,1.34745,36.1609],[32,1.16288,36.1611],[55,0.86356,36.1614],[66,0.79912,36.1614],[77,0.79929,36.1616],[88,0.80016,36.1616],[99,0.79591,36.1618],[110,0.80019,36.1618],[120,0.79965,36.1619]],"bf8|HiFi4":[[16,1.34806,68.1529],[32,1.18105,68.1531],[55,0.90012,68.1536],[66,0.80004,68.1537],[77,0.79992,68.1539],[88,0.79946,68.1542],[99,0.79941,68.1543],[110,0.79954,68.1546],[120,0.80068,68.1547]],"bf16|HiFi2":[[16,1.32938,36.097],[32,1.10684,36.1002],[55,0.8001,36.0977],[66,0.80025,36.1006],[77,0.7991,36.098],[88,0.79951,36.101],[99,0.80006,36.0983],[110,0.79932,36.1012],[120,0.79947,36.0985]],"bf16|HiFi4":[[16,1.34495,68.0931],[32,1.14382,68.0932],[55,0.83366,68.0944],[66,0.79992,68.094],[77,0.79992,68.0948],[88,0.79997,68.0947],[99,0.80007,68.0954],[110,0.80074,68.0952],[120,0.79931,68.0958]],"bf4|LoFi":[[16,1.34716,20.1081],[32,1.17794,20.1137],[55,0.89854,20.1116],[66,0.80342,20.1156],[77,0.79947,20.1117],[88,0.80006,20.1156],[99,0.79957,20.1118],[110,0.8,20.1157],[120,0.79988,20.1119]],"bf8|LoFi|d16":[[16,1.34894,18.4722],[32,1.15032,18.4724],[55,0.8383,18.4725],[66,0.80093,18.4725],[77,0.79985,18.4726],[88,0.80006,18.4726],[99,0.80099,18.4727],[110,0.80006,18.4727],[120,0.80038,18.4728]],"bf8|HiFi2|d16":[[16,1.34898,34.3291],[32,1.18842,34.3171],[55,0.91553,34.3269],[66,0.79962,34.3173],[77,0.79994,34.3233],[88,0.80012,34.3175],[99,0.79606,34.3231],[110,0.79944,34.3177],[120,0.80057,34.3186]],"bf8|HiFi4|d16":[[16,1.34974,66.244],[32,1.19806,66.2443],[55,0.98276,66.2442],[66,0.85507,66.2448],[77,0.79929,66.2447],[88,0.80039,66.2454],[99,0.80018,66.2453],[110,0.79995,66.2458],[120,0.80017,66.2458]],"bf16|HiFi2|d16":[[16,1.34495,34.2351],[32,1.13759,34.2355],[55,0.81886,34.236],[66,0.80014,34.2358],[77,0.8,34.2361],[88,0.80406,34.2362],[99,0.79975,34.2365],[110,0.80011,34.2364],[120,0.79899,34.2366]],"bf16|HiFi4|d16":[[16,1.34878,66.2309],[32,1.19012,66.2314],[55,0.92006,66.232],[66,0.79988,66.2322],[77,0.80008,66.2325],[88,0.80032,66.2329],[99,0.79969,66.2331],[110,0.79979,66.2334],[120,0.79985,66.2335]],"bf4|LoFi|d16":[[16,1.34811,18.3856],[32,1.1828,18.3857],[55,0.9057,18.3858],[66,0.79638,18.3859],[77,0.80028,18.3858],[88,0.80037,18.386],[99,0.80008,18.3858],[110,0.80011,18.386],[120,0.79975,18.3859]]}})glx"}};
    return m;
}

bool is_galaxy() {
#if defined(AMM_HAVE_CLUSTER_TYPE)
    try {
        // USE (DESIGN §2.40): a Blackhole Galaxy only (ClusterType::GALAXY is the Wormhole Galaxy)
        const auto t = tt::tt_metal::GetClusterType();
        return t == tt::tt_metal::ClusterType::BLACKHOLE_GALAXY;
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

void check_supported(tt::tt_metal::distributed::MeshDevice* device) {
    // USE (DESIGN §2.40): what the cost model and the kernels were built and measured on: Blackhole dies with the 8 GDDR
    // banks (hw::NUM_BANKS, bank-id addressing p % 8 in the kernels) and a QB2 (p300c, 11 x 10) or Galaxy (12 x 10)
    // worker grid. Anything else gets a ValueError instead of wrong addresses or a hang.
    const auto arch = device->arch();
    const auto g = device->compute_with_storage_grid_size();
    const uint32_t banks = device->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    const bool grid_ok = g.y == 10 && (g.x == 11 || g.x == 12);
    if (arch == tt::ARCH::BLACKHOLE && banks == prim::hw::NUM_BANKS && grid_ok) {
        return;
    }
    const std::string what = arch == tt::ARCH::BLACKHOLE ? "Blackhole" : (arch == tt::ARCH::WORMHOLE_B0 ? "Wormhole" : "this architecture");
    throw std::invalid_argument(
        "automatmul: unsupported device: " + what + " with " + std::to_string(banks) + " DRAM banks and a " +
        std::to_string(g.x) + " x " + std::to_string(g.y) +
        " worker grid. automatmul supports Blackhole dies with 8 DRAM banks and an 11 x 10 (QB2 / p300c) or 12 x 10 "
        "(Galaxy) worker grid; use ttnn.linear / ttnn.matmul here (or pass fallback=True to "
        "ttnn.experimental.automatmul.matmul / linear with a ttnn weight, which then calls them)");
}

double pin_ghz(double mhz, const std::string& what) {
    if (!std::isfinite(mhz) || mhz < clk::F_MIN * 1e3 - 1e-9 || mhz > clk::F_MAX * 1e3 + 1e-9) {
        std::ostringstream o;
        o << "automatmul: " << what << " = " << mhz << " MHz is outside the AICLK range " << clk::F_MIN * 1e3 << ".."
          << clk::F_MAX * 1e3 << " MHz (the firmware floor and cap)";
        throw std::invalid_argument(o.str());
    }
    return std::min(clk::F_MAX, std::max(clk::F_MIN, mhz / 1e3));
}

namespace {
// AMM_AICLK_MHZ (CLK): nullopt if unset or empty; std::invalid_argument for a value that is not a number in range
std::optional<double> env_pin() {
    const char* v = std::getenv("AMM_AICLK_MHZ");
    if (!v || !*v) {
        return std::nullopt;
    }
    double mhz = 0.0;
    size_t used = 0;
    try {
        mhz = std::stod(v, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    std::string rest(v + used);
    rest.erase(0, rest.find_first_not_of(" \t"));
    if (used == 0 || !rest.empty()) {
        throw std::invalid_argument(std::string("automatmul: AMM_AICLK_MHZ=") + v +
                                    " is not a clock in MHz (e.g. AMM_AICLK_MHZ=1000)");
    }
    return pin_ghz(mhz, "AMM_AICLK_MHZ");
}
}  // namespace

std::pair<std::optional<std::string>, bool> new_device(tt::tt_metal::distributed::MeshDevice* device, uint32_t store_kb) {
    bool installed = false;
    std::pair<std::optional<std::string>, bool> out;
    {
        std::lock_guard<std::mutex> lock(g_die_mu);
        auto it = g_seen.find(device);
        if (it == g_seen.end()) {
            check_supported(device);  // USE: refused before anything is set up on the device
            const auto epin = env_pin();  // CLK: a bad AMM_AICLK_MHZ is refused before anything is set up
            const char* ov = std::getenv("AMM_DIE_CONTOUR");
            const auto ids = (ov && *ov) ? std::nullopt : chip_ids(device);
            std::optional<std::string> key;
            if (ids) {
                key = clk::key_of(*ids);
            }
            const auto fw = key ? firmware_version(device) : std::nullopt;
            const auto tdp = (ov && *ov) ? std::nullopt : tdp_limit_w(device);
            auto c = clk::resolve(key, fw, tdp);
            // DROPIN_AUDIT 17: the contour's source, said once per device below
            std::string src;
            if (ov && *ov) {
                src = std::string("AMM_DIE_CONTOUR=") + ov;
            } else if (c) {
                src = "the die's cache record " + clk::cache_path(*key);
            } else {
                std::error_code ec;  // CALFIX: never throws (a path the filesystem refuses is not a record)
                const bool rejected = key && std::filesystem::exists(clk::cache_path(*key), ec);
                c = default_contour(tdp);  // GLX: a Galaxy chip's site cap
                src = c ? "the measured Galaxy default for its TDP" : "the default contour (die qb2-120-p03t08)";
                if (rejected) {
                    src += " (cache record " + clk::cache_path(*key) +
                           " not used: unreadable, or measured under another firmware bundle or TDP limit)";
                }
            }
            it = g_seen.emplace(device, Seen{key, c, std::nullopt, epin}).first;
            const std::string who = key ? *key : "mesh " + std::to_string(device->id());
            std::ostringstream tdps;
            if (tdp) {
                tdps << *tdp << " W";
            } else {
                tdps << "not read";
            }
            if (epin) {
                log_info(tt::LogOp, "automatmul: device {} clock: pinned at {} MHz (AMM_AICLK_MHZ; the contour, {}, is not used); chip TDP limit {}",
                         who, mhz_str(*epin), src, tdps.str());
            } else {
                log_info(tt::LogOp, "automatmul: device {} clock: {}; chip TDP limit {}", who, src, tdps.str());
            }
            const char* wl = std::getenv("AMM_GLX_WLAT");
            if (is_galaxy() && !(wl && std::string(wl) == "0")) {
                // GLX: the BANDS first fill's door wait at busy fraction 1 (DESIGN.md 2.21; AMM_GLX_WLAT=0: off)
                prim::cost::set_wlat_start(true);
            }
            std::vector<clk::Contour> cs;
            for (const auto& [d, kc] : g_seen) {
                if (kc.contour) {
                    cs.push_back(*kc.contour);
                }
            }
            clk::apply(cs);
            update_pin();  // CLK: the new device's pin (or its absence) joins the process's
            installed = true;
        }
        out = {it->second.key, it->second.contour.has_value()};
    }
    if (installed) {  // a contour installed for a new die changes later plans: no cached call plan survives it
        bump_generation();
        clear_plans();
    }
    prim::argtab::Store::of(device).reserve(store_kb);
    return out;
}

void set_clock(tt::tt_metal::distributed::MeshDevice* device, std::optional<double> mhz) {
    const std::optional<double> g = mhz ? std::optional<double>(pin_ghz(*mhz, "set_clock")) : std::nullopt;
    new_device(device);  // the device's contour and its AMM_AICLK_MHZ first (logged once there)
    {
        std::lock_guard<std::mutex> lock(g_die_mu);
        auto& e = g_seen.at(device);
        e.api_pin = g;
        // the pin is in the plan-cache keys (native_matmul Key, ccl call_key): plans of the new pin are derived on their
        // next call, and those of an earlier pin stay cached for a switch back (no new generation)
        update_pin();
        if (g) {
            log_info(tt::LogOp, "automatmul: device {} clock: pinned at {} MHz (amm.set_clock)", (e.key ? *e.key : "mesh " + std::to_string(device->id())),
                     mhz_str(*g));
        } else if (e.env_pin) {
            log_info(tt::LogOp, "automatmul: device {} clock: amm.set_clock pin cleared; pinned at {} MHz (AMM_AICLK_MHZ)",
                     (e.key ? *e.key : "mesh " + std::to_string(device->id())), mhz_str(*e.env_pin));
        } else {
            log_info(tt::LogOp, "automatmul: device {} clock: amm.set_clock pin cleared; the contour", (e.key ? *e.key : "mesh " + std::to_string(device->id())));
        }
    }
}

std::optional<std::pair<double, std::string>> clock_pin(tt::tt_metal::distributed::MeshDevice* device) {
    std::lock_guard<std::mutex> lock(g_die_mu);
    auto it = g_seen.find(device);
    if (it == g_seen.end()) {
        return std::nullopt;
    }
    if (it->second.api_pin) {
        return std::make_pair(*it->second.api_pin * 1e3, std::string("amm.set_clock"));
    }
    if (it->second.env_pin) {
        return std::make_pair(*it->second.env_pin * 1e3, std::string("AMM_AICLK_MHZ"));
    }
    return std::nullopt;
}

}  // namespace ttnn::experimental::automatmul
