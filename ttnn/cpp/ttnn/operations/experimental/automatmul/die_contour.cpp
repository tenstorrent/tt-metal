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
#include <unordered_map>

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
using CoreCoord = tt::tt_metal::CoreCoord;

namespace {
std::mutex g_die_mu;
// CAL (DESIGN §2.57): one entry per MeshDevice seen, each with its own clock model (no process-wide minimum)
struct Seen {
    int mesh_id = -1;  // MeshDevice::id(): an entry whose address is reused by a later device is a new device
    std::optional<std::string> key;
    std::optional<clk::Contour> contour;     // the device's own contour (nullopt: the default)
    std::optional<double> api_pin, env_pin;  // CLK: GHz (amm.set_clock; AMM_AICLK_MHZ read on first sight)
    std::optional<double> tdp;               // CAL: the lowest chip TDP limit over the mesh's dies (W)
    std::vector<std::optional<double>> tdps;  // every die's (logical device id order)
    std::string src;                          // where the contour came from (the log line, amm.clock)
    uint64_t cid = 0;                         // the contour's content hash (clk::Model::cid)
    std::shared_ptr<clk::ModelSlot> slot;
};
std::map<const tt::tt_metal::distributed::MeshDevice*, Seen> g_seen;

std::string mhz_str(double ghz) {
    std::ostringstream o;
    o << ghz * 1e3;
    return o.str();
}

// the cluster descriptor's text (UMD YAML), read once per process (it does not change while the process runs)
std::optional<std::string> cluster_descriptor() {
    static std::mutex mu;
    static std::optional<std::string> text;
    static bool done = false;
    std::lock_guard<std::mutex> lock(mu);
    if (done) {
        return text;
    }
    try {
        std::ifstream f(ttnn::cluster::serialize_cluster_descriptor());
        if (f) {
            std::stringstream ss;
            ss << f.rdbuf();
            text = ss.str();
        }
    } catch (const std::exception&) {
        text.reset();
    }
    done = true;
    return text;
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
// sysfs PCI directories of the mesh's i-th die (logical device id order; by its bus id in the cluster descriptor)
// (_clockcal._pci_dirs, CAL: any die, not only the first)
std::vector<std::filesystem::path> pci_dirs(tt::tt_metal::distributed::MeshDevice* device, size_t i) {
    std::vector<std::filesystem::path> out;
    const auto text = cluster_descriptor();
    if (!text) {
        return out;
    }
    try {
        const auto bus = parse_map(*text, "chip_to_bus_id");
        auto it = bus.find(device_ids(device).at(i));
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

// one die's chip (vcore) TDP limit in W from tt-kmd's hwmon power1_max (a static attribute: read once per device,
// before any kernel; not telemetry polling), or nullopt
std::optional<double> die_tdp_w(tt::tt_metal::distributed::MeshDevice* device, size_t i) {
    try {
        for (const auto& d : pci_dirs(device, i)) {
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

std::vector<std::optional<double>> tdp_limits_w(tt::tt_metal::distributed::MeshDevice* device) {
    std::vector<std::optional<double>> out;
    const size_t n = device_ids(device).size();
    for (size_t i = 0; i < n; ++i) {
        out.push_back(die_tdp_w(device, i));
    }
    return out;
}

// CAL task 2 (DESIGN §2.57): the lowest cap over the mesh's dies (an SPMD program runs at its slowest die, and a lower
// cap gives a lower clock at every activity), or nullopt when no die's cap can be read
std::optional<double> tdp_limit_w(tt::tt_metal::distributed::MeshDevice* device) {
    std::optional<double> m;
    for (const auto& v : tdp_limits_w(device)) {
        if (v) {
            m = m ? std::min(*m, *v) : *v;
        }
    }
    return m;
}

// CAL task 2 (DESIGN §2.57): the contour of a mesh with no cache entry, by its lowest chip TDP cap: the measured record
// with the largest cap at or below it (75 W: the Galaxy record; 125 W: the QB2 default, nullopt here), else the lowest
// record. The model does not move a contour with the cap (the first-principles form P = P_idle(f) + c G V(f)^2 does not
// carry between dies: §2.57), so a cap between records takes the lower one (margin: a lower clock at every activity),
// and a cap above 125 W takes the 125 W record. nullopt: the default contour (no cap read, or a cap >= 124.5 W).
std::optional<clk::Contour> default_contour(std::optional<double> tdp) {
    if (!tdp || *tdp >= 125.0 - 0.5) {
        return std::nullopt;
    }
    for (const auto& [cap, rec] : glx_default()) {  // (75 W only: every cap below 124.5 W takes it)
        (void)cap;
        auto c = clk::contour_from_record_json(rec);
        return c.empty() ? std::nullopt : std::optional<clk::Contour>(c);
    }
    return std::nullopt;
}

namespace {
// the record default_contour picks, said in the log line and amm.clock
std::string default_src(std::optional<double> tdp) {
    if (!tdp) {
        return "the default contour (QB2 die qb2-120-p03t08 at 125 W; no chip TDP limit read)";
    }
    if (*tdp >= 125.0 - 0.5) {
        return *tdp > 125.0 + 0.5 ? "the default contour (QB2 die qb2-120-p03t08 at 125 W: no record above 125 W, a lower "
                                    "bound on the clock at this cap)"
                                  : "the default contour (QB2 die qb2-120-p03t08 at 125 W)";
    }
    if (*tdp >= 75.0 - 0.5) {
        return std::abs(*tdp - 75.0) <= 0.5 ? "the measured Galaxy record (bh-glx-110-a08u02 chip 0 at 75 W)"
                                           : "the measured Galaxy record (bh-glx-110-a08u02 chip 0 at 75 W: the largest "
                                             "record at or below the cap, a lower bound on the clock)";
    }
    return "the measured Galaxy record (bh-glx-110-a08u02 chip 0 at 75 W: no record below 75 W, it over-states the clock "
           "at this cap)";
}
}  // namespace

std::optional<std::string> firmware_version(tt::tt_metal::distributed::MeshDevice* device) {
    try {
        namespace fs = std::filesystem;
        for (const auto& d : pci_dirs(device, 0)) {
            const fs::path tt = d / "tenstorrent";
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

namespace {
// CAL task 4 (DESIGN §2.57): one SPMD program is built for every die of a mesh from the first die's tables: the
// translated worker coordinates (kernel NoC coordinates, multicast rectangles) and the DRAM bank table (bank-id
// addresses resolve on each die through its own dram_bank_to_noc_xy, but the planner's doors, placements and the
// fabric's DRAM addresses (X7-3) are die 0's). Every die must have die 0's: else the program would address other cores
// or doors there (a hang or wrong data, not a price error). Checked once per MeshDevice, before anything is set up.
std::string xy(const CoreCoord& c) { return "(" + std::to_string(c.x) + ", " + std::to_string(c.y) + ")"; }

struct DieTables {
    CoreCoord grid;
    std::vector<CoreCoord> workers;  // translated coordinates of logical (x, y), row-major over the mesh's grid
    int banks = 0;
    std::vector<std::vector<CoreCoord>> dram;  // [bank][endpoint]: tt-metal's role-ordered DRAM endpoints
};

DieTables tables_of(tt::tt_metal::IDevice* d, const CoreCoord& g) {
    DieTables t;
    t.grid = d->compute_with_storage_grid_size();
    for (uint32_t y = 0; y < g.y; ++y) {
        for (uint32_t x = 0; x < g.x; ++x) {
            t.workers.push_back(d->worker_core_from_logical_core(CoreCoord{x, y}));
        }
    }
    t.banks = d->num_dram_channels();
    for (int b = 0; b < t.banks; ++b) {
        std::vector<CoreCoord> eps;
        // endpoint 0: the bank's NoC0 worker endpoint, 1: its NoC1 one, 2: the third subchannel (metal_SocDescriptor
        // dram_bank_endpoint_coords: the relocated table moves them, tt-metal #56272)
        for (uint32_t e = 0; e < 3; ++e) {
            eps.push_back(d->virtual_core_from_logical_core(CoreCoord{uint32_t(b), e}, tt::CoreType::DRAM));
        }
        t.dram.push_back(eps);
    }
    return t;
}
}  // namespace

void check_dies(tt::tt_metal::distributed::MeshDevice* device) {
    std::vector<tt::tt_metal::IDevice*> devs;
    try {
        devs = device->get_devices();
    } catch (const std::exception&) {
        return;
    }
    if (devs.size() < 2) {
        return;
    }
    const auto g = device->compute_with_storage_grid_size();
    const DieTables t0 = tables_of(devs[0], g);
    auto fail = [&](size_t i, const std::string& what) {
        throw std::invalid_argument(
            "automatmul: die " + std::to_string(i) + " (device id " + std::to_string(devs[i]->id()) +
            ") of this mesh has a different " + what + " than die 0 (device id " + std::to_string(devs[0]->id()) +
            "). automatmul builds one program for every die of a mesh from die 0's tables, which would address other "
            "cores or DRAM doors on that die. Open the dies as separate MeshDevices (submeshes), or use ttnn.matmul / "
            "ttnn.linear on this mesh");
    };
    for (size_t i = 1; i < devs.size(); ++i) {
        const DieTables t = tables_of(devs[i], g);
        if (t.grid != t0.grid) {
            fail(i, "worker grid: " + xy(t.grid) + " vs " + xy(t0.grid));
        }
        for (size_t k = 0; k < t0.workers.size(); ++k) {
            if (t.workers[k] != t0.workers[k]) {
                const CoreCoord l{uint32_t(k % g.x), uint32_t(k / g.x)};
                fail(i, "translated worker map: logical " + xy(l) + " is " + xy(t.workers[k]) + " there, " +
                            xy(t0.workers[k]) + " on die 0");
            }
        }
        if (t.banks != t0.banks) {
            fail(i, "DRAM bank count: " + std::to_string(t.banks) + " vs " + std::to_string(t0.banks));
        }
        for (int b = 0; b < t0.banks; ++b) {
            for (size_t e = 0; e < t0.dram[b].size(); ++e) {
                if (t.dram[b][e] != t0.dram[b][e]) {
                    fail(i, "DRAM bank table (relocated vs pre-relocation endpoints, X7-3): bank " + std::to_string(b) +
                                " endpoint " + std::to_string(e) + " is " + xy(t.dram[b][e]) + " there, " +
                                xy(t0.dram[b][e]) + " on die 0");
                }
            }
        }
    }
}

namespace {
// g_die_mu held: the device's model from its entry (CAL: its own contour and pin; the pin covers every die of the mesh)
void rebuild(Seen& e) {
    const auto p = e.api_pin ? e.api_pin : e.env_pin;
    auto m = clk::make_model(e.contour, p ? std::optional<clk::Pin>(clk::Pin{*p, true}) : std::nullopt, e.cid);
    e.cid = m->cid;  // the contour's content hash
    if (e.slot) {
        e.slot->set(std::move(m));
    } else {
        e.slot = std::make_shared<clk::ModelSlot>(std::move(m));
    }
}

std::string who(const Seen& e, const tt::tt_metal::distributed::MeshDevice* d) {
    return e.key ? *e.key : "mesh " + std::to_string(d->id());
}

std::string tdp_str(const Seen& e) {
    if (!e.tdp) {
        return "not read";
    }
    std::ostringstream o;
    o << *e.tdp << " W";
    bool differ = false;
    size_t unread = 0;
    for (const auto& v : e.tdps) {
        differ = differ || (v && std::abs(*v - *e.tdp) > 0.5);
        unread += v ? 0 : 1;
    }
    if (differ) {
        o << " (the lowest over the mesh's dies:";
        for (const auto& v : e.tdps) {
            if (v) {
                o << " " << *v;
            } else {
                o << " ?";
            }
        }
        o << " W)";
    } else if (e.tdps.size() > 1) {
        o << " (every die" << (unread ? ", " + std::to_string(unread) + " not read" : std::string()) << ")";
    }
    return o.str();
}

// g_die_mu held: the device's contour from its sources, in order: AMM_DIE_CONTOUR, the mesh's cache record (checked
// against the firmware bundle and the TDP cap), the record for its lowest TDP cap (default_contour)
void resolve_contour(Seen& e, tt::tt_metal::distributed::MeshDevice* device) {
    const char* ov = std::getenv("AMM_DIE_CONTOUR");
    const bool env = ov && *ov;
    const auto ids = env ? std::nullopt : chip_ids(device);
    e.key = ids ? std::optional<std::string>(clk::key_of(*ids)) : std::nullopt;
    const auto fw = e.key ? firmware_version(device) : std::nullopt;
    e.tdps = tdp_limits_w(device);
    e.tdp.reset();
    for (const auto& v : e.tdps) {
        if (v) {
            e.tdp = e.tdp ? std::min(*e.tdp, *v) : *v;
        }
    }
    auto c = clk::resolve(e.key, fw, env ? std::nullopt : e.tdp);
    if (env) {
        e.src = std::string("AMM_DIE_CONTOUR=") + ov;
    } else if (c) {
        e.src = "the mesh's cache record " + clk::cache_path(*e.key);
    } else {
        std::error_code ec;
        const bool rejected = e.key && std::filesystem::exists(clk::cache_path(*e.key), ec);
        c = default_contour(e.tdp);
        e.src = default_src(e.tdp);
        if (rejected) {
            e.src += " (cache record " + clk::cache_path(*e.key) +
                     " not used: unreadable, or measured under another firmware bundle or TDP limit)";
        }
    }
    e.contour = c;
    e.cid = clk::new_contour_id();
}

void log_model(const Seen& e, const tt::tt_metal::distributed::MeshDevice* device, const std::string& why) {
    if (e.api_pin) {
        log_info(tt::LogOp, "automatmul: device {} clock: pinned at {} MHz (amm.set_clock{}); chip TDP limit {}", who(e, device),
                 mhz_str(*e.api_pin), why, tdp_str(e));
    } else if (e.env_pin) {
        log_info(tt::LogOp,
                 "automatmul: device {} clock: pinned at {} MHz (AMM_AICLK_MHZ{}; the contour, {}, is not used); chip TDP "
                 "limit {}",
                 who(e, device), mhz_str(*e.env_pin), why, e.src, tdp_str(e));
    } else {
        log_info(tt::LogOp, "automatmul: device {} clock: {}{}; chip TDP limit {}", who(e, device), e.src, why, tdp_str(e));
    }
}

// g_die_mu held: the entry of device, or end() (a freed MeshDevice's address reused by a new one is not its entry)
std::map<const tt::tt_metal::distributed::MeshDevice*, Seen>::iterator find_seen(
    tt::tt_metal::distributed::MeshDevice* device) {
    auto it = g_seen.find(device);
    if (it != g_seen.end() && it->second.mesh_id != device->id()) {
        g_seen.erase(it);
        return g_seen.end();
    }
    return it;
}
}  // namespace

std::pair<std::optional<std::string>, bool> new_device(tt::tt_metal::distributed::MeshDevice* device, uint32_t store_kb) {
    std::pair<std::optional<std::string>, bool> out;
    {
        std::lock_guard<std::mutex> lock(g_die_mu);
        auto it = find_seen(device);
        if (it == g_seen.end()) {
            check_supported(device);      // USE: refused before anything is set up on the device
            check_dies(device);           // CAL task 4: every die has die 0's worker map and DRAM bank table
            const auto epin = env_pin();  // CLK: a bad AMM_AICLK_MHZ is refused before anything is set up
            Seen e;
            e.mesh_id = device->id();
            e.env_pin = epin;
            resolve_contour(e, device);
            rebuild(e);
            log_model(e, device, "");
            const char* wl = std::getenv("AMM_GLX_WLAT");
            if (is_galaxy()) {
                prim::cost::set_galaxy(true);  // TINY18 (DESIGN.md 2.97 TINY18): PK_CALL's depth rule is QB2's (TINY18-1)
            }
            if (is_galaxy() && !(wl && std::string(wl) == "0")) {
                // GLX: the BANDS first fill's door wait at busy fraction 1 (DESIGN.md 2.21; AMM_GLX_WLAT=0: off)
                prim::cost::set_wlat_start(true);
            }
            // CAL (DESIGN §2.57): no process-wide contour and no plan-cache clear: the new device's model is its own,
            // and every other device's plans stay as they were
            it = g_seen.emplace(device, std::move(e)).first;
        }
        out = {it->second.key, it->second.contour.has_value()};
    }
    prim::argtab::Store::of(device).reserve(store_kb);
    return out;
}

std::shared_ptr<clk::ModelSlot> model_slot(tt::tt_metal::distributed::MeshDevice* device) {
    {
        std::lock_guard<std::mutex> lock(g_die_mu);
        auto it = find_seen(device);
        if (it != g_seen.end()) {
            return it->second.slot;
        }
    }
    new_device(device);
    std::lock_guard<std::mutex> lock(g_die_mu);
    return g_seen.at(device).slot;
}

clk::ModelPtr model_of(tt::tt_metal::distributed::MeshDevice* device) {
    return device ? model_slot(device)->get() : nullptr;
}

void set_clock(tt::tt_metal::distributed::MeshDevice* device, std::optional<double> mhz) {
    const std::optional<double> g = mhz ? std::optional<double>(pin_ghz(*mhz, "set_clock")) : std::nullopt;
    new_device(device);  // the device's contour and its AMM_AICLK_MHZ first (logged once there)
    std::lock_guard<std::mutex> lock(g_die_mu);
    auto& e = g_seen.at(device);
    e.api_pin = g;
    // CAL: this device's model only. The pin is in the plan-cache keys (native_matmul Key, ccl call_key): plans of the
    // new pin are derived on their next call, and those of an earlier pin stay cached for a switch back
    rebuild(e);
    if (g) {
        log_info(tt::LogOp, "automatmul: device {} clock: pinned at {} MHz (amm.set_clock)", who(e, device), mhz_str(*g));
    } else if (e.env_pin) {
        log_info(tt::LogOp, "automatmul: device {} clock: amm.set_clock pin cleared; pinned at {} MHz (AMM_AICLK_MHZ)",
                 who(e, device), mhz_str(*e.env_pin));
    } else {
        log_info(tt::LogOp, "automatmul: device {} clock: amm.set_clock pin cleared; {}", who(e, device), e.src);
    }
}

std::optional<std::pair<double, std::string>> clock_pin(tt::tt_metal::distributed::MeshDevice* device) {
    std::lock_guard<std::mutex> lock(g_die_mu);
    auto it = find_seen(device);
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

ClockInfo clock_info(tt::tt_metal::distributed::MeshDevice* device) {
    new_device(device);
    std::lock_guard<std::mutex> lock(g_die_mu);
    const auto& e = g_seen.at(device);
    ClockInfo c;
    const auto p = e.api_pin ? e.api_pin : e.env_pin;
    if (p) {
        c.pin_mhz = *p * 1e3;
    }
    c.source = e.api_pin ? "amm.set_clock" : (e.env_pin ? "AMM_AICLK_MHZ" : "contour");
    c.contour = e.src;
    c.measured = e.contour.has_value();
    c.tdp_w = e.tdp;
    c.tdps_w = e.tdps;
    c.key = e.key;
    c.contour_id = e.cid;
    return c;
}

void install_contour(tt::tt_metal::distributed::MeshDevice* device, const std::optional<std::string>& key,
                     const clk::Contour& c, const std::string& src) {
    new_device(device);
    std::lock_guard<std::mutex> lock(g_die_mu);
    auto& e = g_seen.at(device);
    e.key = key ? key : e.key;
    e.contour = c;
    e.src = src;
    e.cid = clk::new_contour_id();  // a new contour: its plans are new (the contour id is in the plan-cache keys)
    rebuild(e);
    log_model(e, device, "");
}

void reload_contour(tt::tt_metal::distributed::MeshDevice* device) {
    new_device(device);
    std::lock_guard<std::mutex> lock(g_die_mu);
    auto& e = g_seen.at(device);
    resolve_contour(e, device);
    rebuild(e);
    log_model(e, device, "");
}

}  // namespace ttnn::experimental::automatmul
