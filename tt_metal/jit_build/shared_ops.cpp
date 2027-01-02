// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "jit_build/shared_ops.hpp"

#include <elf.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <nlohmann/json.hpp>
#include <tt-logger/tt-logger.hpp>

#include "common/stable_hash.hpp"
#include "jit_build/build_cache_telemetry.hpp"
#include "jit_build/depend.hpp"
#include "jit_build/jit_build_utils.hpp"

namespace tt::jit_build::shared_ops {

namespace fs = std::filesystem;

namespace {

// Pieces compiled as one translation unit. The headers cost more to parse than a piece costs to compile, and a kernel
// links every unit that holds one of its variants whole, so neither one nor all of them is right.
constexpr std::size_t kUnitSize = 24;

// The compiler's replay optimization picks slots of the replay buffer one function at a time and does not see that a
// function it calls records over them (tenstorrent/tt-metal#58433). Shared ops stay functions of their own more often
// than ops compiled with their kernel, so these kernels do without it, both when they compile and when LTO generates
// their code.
constexpr std::string_view kNoReplay = "-mno-tt-tensix-optimize-replay";

constexpr std::string_view kUnitHeader = "shared_unit.hpp";
constexpr std::string_view kMainHeader = "shared_ops_generated.h";
constexpr std::string_view kExternDescriptors = "shared_ops_descriptors.h";
constexpr std::string_view kTables = "shared_ops_tables.h";

std::string read_file(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot read " + path.string());
    }
    std::ostringstream text;
    text << file.rdbuf();
    return std::move(text).str();
}

void write_file(const fs::path& path, std::string_view text) {
    utils::FileRenamer renamer(path.string());
    std::ofstream file(renamer.path(), std::ios::binary);
    file << text;
    file.close();
    if (!file) {
        throw std::runtime_error("cannot write " + path.string());
    }
}

template <typename... Parts>
std::string hash(const Parts&... parts) {
    tt::StableHasher hasher;
    ((hasher.update(static_cast<uint64_t>(std::string_view(parts).size())), hasher.update(std::string_view(parts))),
     ...);
    return fmt::format("{:016x}", hasher.digest());
}

std::string replace_all(std::string text, std::string_view from, std::string_view to) {
    for (auto at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) {
        text.replace(at, from.size(), to);
    }
    return text;
}

// -- the op list ------------------------------------------------------------------------------------------------------

struct Op {
    std::string name;  // of its stand-in
    std::string args;  // of its blaze_ct_args struct
    std::string type;
    std::string header;
    std::string declarations;
    std::string active_arg;
    std::vector<std::string> methods;
    std::vector<std::string> predicates;
};

struct Function {
    std::string name;
    bool compute_only = false;
    bool reads_format_tables = false;
};

struct OpList {
    std::string prologue;
    std::vector<Op> ops;
    std::vector<Function> functions;
    std::vector<std::pair<std::string, std::string>> args;
};

std::mutex op_lists_mutex;
std::unordered_map<std::string, std::shared_ptr<const OpList>> op_lists;

std::shared_ptr<const OpList> load_op_list(const std::string& source) {
    std::lock_guard lock(op_lists_mutex);
    auto& list = op_lists[source];
    if (!list) {
        const std::string text = read_file(source);
        const auto start = text.find(OP_LIST_MARKER);
        if (start == std::string::npos) {
            throw std::runtime_error(source + " has no op list");
        }
        const auto end = text.find('\n', start);
        const auto json = nlohmann::json::parse(
            text.begin() + static_cast<std::ptrdiff_t>(start + OP_LIST_MARKER.size()),
            end == std::string::npos ? text.end() : text.begin() + static_cast<std::ptrdiff_t>(end));
        auto parsed = std::make_shared<OpList>();
        parsed->prologue = json.at("prologue");
        for (const auto& op : json.at("ops")) {
            parsed->ops.push_back(
                Op{.name = op.at("name"),
                   .args = op.at("args"),
                   .type = op.at("type"),
                   .header = op.at("header"),
                   .declarations = op.value("declarations", ""),
                   .active_arg = op.value("active_arg", ""),
                   .methods = op.at("methods"),
                   .predicates = op.value("predicates", std::vector<std::string>{})});
        }
        for (const auto& function : json.at("functions")) {
            parsed->functions.push_back(Function{
                .name = function.at("name"),
                .compute_only = function.value("compute_only", false),
                .reads_format_tables = function.value("reads_format_tables", false)});
        }
        for (const auto& arg : json.at("args")) {
            parsed->args.emplace_back(arg.at(0), arg.at(1));
        }
        list = std::move(parsed);
    }
    return list;
}

// -- pieces of shared code --------------------------------------------------------------------------------------------

// Code that is compiled once and called by name. In its text, '@' stands for the key that makes its symbols unique.
struct Piece {
    std::string kind;    // the op type or function it comes from
    std::string header;  // the header its text needs
    std::string text;
    bool entry = false;  // the firmware entry, compiled without a kernel
    // Compiled against the kernel's own format tables, whose contents are then part of the key. Every other piece reads
    // the tables of the kernel it is linked into.
    bool with_tables = false;
    std::string key;

    void set_key(const std::string& tables) { key = hash(kind, header, text, with_tables ? tables : ""); }
};

// What a kernel has to know about a compiled piece to call it.
struct Variant {
    std::string object;  // relative to the store
    std::uint32_t size = 0;
    std::uint32_t alignment = 1;
    bool has_constructor = false;
    bool is_empty = true;
    std::set<std::string> methods;  // those with any code
};

std::string method_symbol(const std::string& key, std::string_view method) {
    return fmt::format("V{}_{}", key, method);
}

Piece op_piece(const Op& op, const std::string& arg_struct) {
    std::string text = fmt::format("namespace blaze_ct_args {{\nstruct S@ {{\n{}}};\n}}\n", arg_struct);
    const auto substitute = [](const std::string& code) {
        return replace_all(replace_all(code, "$ARGS", "blaze_ct_args::S@"), "$KEY", "@");
    };
    text += substitute(op.declarations);
    text += fmt::format("using T@ = {};\n", substitute(op.type));
    text +=
        "static_assert(__has_trivial_destructor(T@), \"a shared op is never destroyed\");\n"
        "extern \"C\" {\n"
        "[[gnu::used, gnu::section(\".shared_ops_info\")]] extern const unsigned char Z@[] = {sizeof(T@) & 255, "
        "sizeof(T@) >> 8, alignof(T@), !__is_trivially_constructible(T@), __is_empty(T@)};\n"
        "void C@(void* self) { new (self) T@; }\n";
    for (const auto& method : op.methods) {
        const auto call = method == "call" ? "(*static_cast<T@*>(self))()" : "static_cast<T@*>(self)->" + method + "()";
        text += fmt::format("void V@_{}(void* self) {{ {}; }}\n", method, call);
    }
    for (const auto& predicate : op.predicates) {
        text += fmt::format("bool V@_{0}(void* self) {{ return static_cast<T@*>(self)->{0}(); }}\n", predicate);
    }
    text += "}\n";
    return {.kind = op.type, .header = op.header, .text = std::move(text)};
}

// (functions, objects) of an ELF32 relocatable: the size of each function, and the contents of each object named
// Z<key>.
std::pair<std::unordered_map<std::string, std::uint32_t>, std::unordered_map<std::string, std::string>> read_symbols(
    const std::string& path) {
    const std::string file = read_file(path);
    const auto at = [&file]<typename T>(std::size_t offset, T) {
        T value;
        if (offset + sizeof(T) > file.size()) {
            throw std::runtime_error("truncated object file");
        }
        std::memcpy(&value, file.data() + offset, sizeof(T));
        return value;
    };
    const auto header = at(0, Elf32_Ehdr{});
    const auto section = [&](std::size_t index) {
        return at(header.e_shoff + (index * header.e_shentsize), Elf32_Shdr{});
    };
    std::unordered_map<std::string, std::uint32_t> functions;
    std::unordered_map<std::string, std::string> objects;
    for (std::size_t i = 0; i < header.e_shnum; ++i) {
        const auto table = section(i);
        if (table.sh_type != SHT_SYMTAB) {
            continue;
        }
        const auto names = section(table.sh_link);
        for (std::size_t offset = 0; offset < table.sh_size; offset += sizeof(Elf32_Sym)) {
            const auto symbol = at(table.sh_offset + offset, Elf32_Sym{});
            if (symbol.st_shndx == SHN_UNDEF || symbol.st_shndx >= header.e_shnum) {
                continue;
            }
            const std::string name = file.data() + names.sh_offset + symbol.st_name;
            if (ELF32_ST_TYPE(symbol.st_info) == STT_FUNC) {
                functions.emplace(name, symbol.st_size);
            } else if (ELF32_ST_TYPE(symbol.st_info) == STT_OBJECT && name.starts_with('Z')) {
                objects.emplace(
                    name, file.substr(section(symbol.st_shndx).sh_offset + symbol.st_value, symbol.st_size));
            }
        }
    }
    return {std::move(functions), std::move(objects)};
}

// -- the store --------------------------------------------------------------------------------------------------------

void lock_file(int fd, int operation) {
    while (flock(fd, operation) != 0) {
        if (errno != EINTR) {
            throw std::runtime_error(
                fmt::format("cannot lock a file of the shared op store: {}", std::strerror(errno)));
        }
    }
}

class FileLock {
public:
    explicit FileLock(int fd) : fd_(fd) { lock_file(fd_, LOCK_EX); }
    ~FileLock() { flock(fd_, LOCK_UN); }
    FileLock(const FileLock&) = delete;
    FileLock& operator=(const FileLock&) = delete;

private:
    int fd_;
};

// Releases a held mutex for a scope and takes it back at the end, also when the scope throws.
class Unlocked {
public:
    explicit Unlocked(std::unique_lock<std::mutex>& lock) : lock_(lock) { lock_.unlock(); }
    ~Unlocked() { lock_.lock(); }
    Unlocked(const Unlocked&) = delete;
    Unlocked& operator=(const Unlocked&) = delete;

private:
    std::unique_lock<std::mutex>& lock_;
};

// Whether the process that claimed a unit still holds the lock on its claim file.
bool builder_is_alive(const fs::path& claim) {
    const int fd = open(claim.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    const bool alive = flock(fd, LOCK_SH | LOCK_NB) != 0 && errno == EWOULDBLOCK;
    close(fd);
    return alive;
}

// What the pieces of a kernel are compiled with.
struct Source {
    const Kernel& kernel;
    const std::string& prologue;
    const std::string& tables;  // the kernel's own format tables
};

// The pieces compiled for one processor with one set of flags and generated headers.
//
// Threads share one Store per directory; processes share the directory. An append-only index says which pieces are
// claimed, built or known not to build, and it is only written under a lock. The builder of a unit holds a lock on the
// unit's claim file until the index lists the unit, so others can wait for it, and take over if it dies.
class Store {
public:
    // Every kernel that gets the store has the recipe and the generated headers of the kernel that creates it.
    Store(fs::path dir, const Kernel& kernel) : dir_(std::move(dir)) {
        fs::create_directories(dir_);
        const fs::path generated = kernel.generated_dir;
        for (const char* name : {"defines_generated.h", "named_ct_arg_map_generated.h"}) {
            if (fs::exists(generated / name)) {
                write_file(dir_ / name, read_file(generated / name));
            }
        }
        write_file(dir_ / "chlkc_descriptors.h", read_file(generated / kExternDescriptors));
        // The firmware entry includes the kernel under the name that genfiles.cpp gives it.
        if (kernel.is_compute) {
            for (const auto& [name, define] :
                 {std::pair{"chlkc_unpack.cpp", "TRISC_UNPACK"},
                  std::pair{"chlkc_math.cpp", "TRISC_MATH"},
                  std::pair{"chlkc_pack.cpp", "TRISC_PACK"}}) {
                write_file(
                    dir_ / name,
                    fmt::format(
                        "#define {}\n#include \"defines_generated.h\"\n#include \"{}\"\n", define, kUnitHeader));
            }
        } else {
            write_file(dir_ / "kernel_includes.hpp", fmt::format("#include \"{}\"\n", kUnitHeader));
        }
        index_ = open((dir_ / "index").c_str(), O_RDWR | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (index_ < 0) {
            throw std::runtime_error("cannot open the index of the shared op store " + dir_.string());
        }
        // What did not compile for an earlier process may compile now, because the key of a piece does not cover the
        // contents of its headers.
        refresh();
        failed_.clear();
    }
    ~Store() { close(index_); }
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    const fs::path& dir() const { return dir_; }

    // Compiles the pieces of a kernel that nobody has compiled, and waits for those that others are compiling. Returns
    // why a piece cannot be compiled on its own. Pieces found to read the format tables at compile time change their
    // key.
    std::optional<std::string> build(const std::vector<Piece*>& pieces, const Source& source) {
        std::unique_lock lock(mutex_);
        while (true) {
            refresh();
            std::vector<Piece*> missing;
            for (auto* piece : pieces) {
                if (!piece->with_tables && kinds_with_tables_.contains(piece->kind)) {
                    piece->with_tables = true;
                    piece->set_key(source.tables);
                }
                if (failed_.contains(piece->key)) {
                    return fmt::format("{} does not compile on its own, see {}", piece->kind, failed_.at(piece->key));
                }
                if (!is_built(piece->key)) {
                    missing.push_back(piece);
                }
            }
            if (missing.empty()) {
                return std::nullopt;
            }
            if (auto unit = claim(missing)) {
                std::string lines;
                {
                    Unlocked unlocked(lock);
                    lines = compile_pieces(unit->name, unit->pieces, source);
                }
                publish(*unit, lines);
            } else {
                wait(lock, missing.front()->key);
            }
        }
    }

    Variant variant(const std::string& key) const {
        std::lock_guard lock(mutex_);
        return built_.at(key);
    }

    // The profiler zones in a unit, as the compiler reported them.
    std::string zones(const std::string& object) {
        std::lock_guard lock(mutex_);
        const auto [zones, inserted] = zones_.try_emplace(object);
        if (inserted) {
            std::ifstream file(dir_ / (object + ".log"));
            for (std::string line; std::getline(file, line);) {
                if (line.find("KERNEL_PROFILER") != std::string::npos) {
                    zones->second += line + "\n";
                }
            }
        }
        return zones->second;
    }

    // The dependency hash lines of a unit, without the store's own files.
    std::shared_ptr<const std::vector<std::string>> dependencies(const std::string& object) {
        std::lock_guard lock(mutex_);
        auto& lines = dependencies_[object];
        if (!lines) {
            auto read = std::make_shared<std::vector<std::string>>();
            std::ifstream file(dir_ / (object + ".dephash"));
            const std::string own = "\"" + dir_.string() + "/";
            for (std::string line; std::getline(file, line);) {
                if (!line.starts_with(own)) {
                    read->push_back(std::move(line));
                }
            }
            lines = std::move(read);
        }
        return lines;
    }

private:
    // Releases the claim when it goes out of scope, with mutex_ held, so an exception cannot leave others waiting.
    struct Unit {
        Store& store;
        std::string name;
        std::vector<Piece*> pieces;
        std::vector<std::string> keys;
        int claim;

        ~Unit() {
            close(claim);
            for (const auto& key : keys) {
                store.building_.erase(key);
            }
            store.finished_.notify_all();
        }
    };

    // Reads what was added to the index. Every other method with "mutex_ held" relies on it.
    void refresh() {
        struct stat info{};
        if (fstat(index_, &info) != 0 || info.st_size <= position_) {
            return;
        }
        std::string added(info.st_size - position_, '\0');
        const auto count = pread(index_, added.data(), added.size(), position_);
        if (count <= 0) {
            return;
        }
        added.resize(added.rfind('\n', count - 1) + 1);  // npos + 1 == 0
        position_ += static_cast<off_t>(added.size());
        std::istringstream lines(added);
        for (std::string line; std::getline(lines, line);) {
            std::istringstream fields(line);
            std::string type;
            std::string key;
            fields >> type >> key;
            if (type == "built") {
                Variant variant;
                fields >> variant.object >> variant.size >> variant.alignment >> variant.has_constructor >>
                    variant.is_empty;
                for (std::string method; fields >> method;) {
                    variant.methods.insert(method);
                }
                built_[key] = std::move(variant);
            } else if (type == "claimed") {
                fields >> claims_[key];
            } else if (type == "failed") {
                fields >> failed_[key];
            } else if (type == "tables") {
                kinds_with_tables_.insert(line.substr(type.size() + 1));
            }
        }
    }

    // Whether a usable object holds the piece: one that this process compiled, or whose headers have not changed.
    bool is_built(const std::string& key) {
        const auto it = built_.find(key);
        if (it == built_.end()) {
            return false;
        }
        const auto [usable, inserted] = usable_.try_emplace(it->second.object, false);
        if (inserted) {
            const auto path = dir_ / it->second.object;
            usable->second = fs::exists(path) && dependencies_up_to_date_file(path.string() + ".dephash");
        }
        if (!usable->second) {
            built_.erase(it);
            return false;
        }
        return true;
    }

    std::unique_ptr<Unit> claim(const std::vector<Piece*>& missing) {
        FileLock lock(index_);
        refresh();
        std::unordered_map<std::string, bool> alive;
        std::vector<Piece*> free;
        for (auto* piece : missing) {
            if (building_.contains(piece->key) || is_built(piece->key) || failed_.contains(piece->key)) {
                continue;
            }
            if (const auto claim = claims_.find(piece->key); claim != claims_.end()) {
                const auto [it, inserted] = alive.try_emplace(claim->second, false);
                if (inserted) {
                    it->second = builder_is_alive(dir_ / claim->second / "claim");
                }
                if (it->second) {
                    continue;
                }
            }
            free.push_back(piece);
        }
        if (free.empty()) {
            return nullptr;
        }
        const auto order = [](const Piece* piece) { return std::tie(piece->with_tables, piece->header, piece->key); };
        std::ranges::sort(free, [&](const Piece* a, const Piece* b) {
            return a->entry != b->entry ? a->entry : order(a) < order(b);
        });
        std::vector<Piece*> pieces;
        for (auto* piece : free) {
            const bool fits = piece->entry == free.front()->entry && piece->with_tables == free.front()->with_tables;
            if (fits && pieces.size() < (piece->entry ? 1 : kUnitSize)) {
                pieces.push_back(piece);
            }
        }

        static std::atomic<unsigned> counter{0};
        const auto name = fs::path(utils::FileRenamer::generate_temp_path(fmt::format("unit{}", counter++))).string();
        fs::create_directory(dir_ / name);
        const int fd = open((dir_ / name / "claim").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0) {
            throw std::runtime_error("cannot claim a unit in the shared op store " + dir_.string());
        }
        // Locked before the index names it, so nobody takes it for the claim of a dead process.
        lock_file(fd, LOCK_EX);
        std::string lines;
        std::vector<std::string> keys;
        for (const auto* piece : pieces) {
            lines += fmt::format("claimed {} {}\n", piece->key, name);
            keys.push_back(piece->key);
            building_.insert(piece->key);
        }
        append(lines);
        return std::unique_ptr<Unit>(new Unit{*this, name, std::move(pieces), std::move(keys), fd});
    }

    void publish(const Unit& unit, const std::string& lines) {
        FileLock lock(index_);
        append(lines);
        refresh();
        for (const auto& key : unit.keys) {
            if (const auto it = built_.find(key); it != built_.end() && it->second.object.starts_with(unit.name)) {
                usable_[it->second.object] = true;
            }
        }
    }

    void append(const std::string& lines) {
        if (write(index_, lines.data(), lines.size()) != static_cast<ssize_t>(lines.size())) {
            throw std::runtime_error("cannot write the index of the shared op store " + dir_.string());
        }
    }

    // Waits until the unit that holds the piece is built or abandoned.
    void wait(std::unique_lock<std::mutex>& lock, const std::string& key) {
        if (building_.contains(key)) {
            finished_.wait(lock, [&] { return !building_.contains(key); });
            return;
        }
        const auto claim = claims_.find(key);
        if (claim == claims_.end()) {
            return;
        }
        const auto path = dir_ / claim->second / "claim";
        Unlocked unlocked(lock);
        if (const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC); fd >= 0) {
            lock_file(fd, LOCK_SH);
            close(fd);
        }
    }

    // Compiles the pieces and returns their index lines. A unit that does not compile is split to find the pieces to
    // blame.
    std::string compile_pieces(const std::string& name, std::vector<Piece*> pieces, const Source& source) {
        const auto log = compile_unit(name, pieces, source);
        if (!log) {
            return index_lines(name + "/unit.o", pieces);
        }
        if (pieces.size() == 1) {
            const auto& piece = *pieces.front();
            // The usual reason is an op that reads a format table in a constant expression, which needs the table's
            // contents. Its other variants will as well.
            return !piece.with_tables && !piece.entry
                       ? fmt::format("tables {}\n", piece.kind)
                       : fmt::format("failed {} {}\n", piece.key, (dir_ / name / "unit.o.log").string());
        }
        // Compile the pieces that the errors name one by one and the rest together.
        auto rest = std::stable_partition(pieces.begin(), pieces.end(), [&](const Piece* piece) {
            return log->find(piece->key) != std::string::npos;
        });
        std::vector<std::vector<Piece*>> parts;
        if (rest == pieces.begin()) {
            const auto middle = pieces.begin() + static_cast<std::ptrdiff_t>(pieces.size() / 2);
            parts = {{pieces.begin(), middle}, {middle, pieces.end()}};
        } else {
            for (auto it = pieces.begin(); it != rest; ++it) {
                parts.push_back({*it});
            }
            if (rest != pieces.end()) {
                parts.emplace_back(rest, pieces.end());
            }
        }
        std::string lines;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            lines += compile_pieces(fmt::format("{}_{}", name, i), parts[i], source);
        }
        return lines;
    }

    // Returns the compiler's messages if the unit does not compile.
    std::optional<std::string> compile_unit(
        const std::string& name, const std::vector<Piece*>& pieces, const Source& source) {
        static auto& token =
            tt::tt_metal::BuildCacheTelemetry::inst().get_or_register_metric("shared_ops::compile_unit");
        tt::tt_metal::ScopedTelemetryTimer timer(token);
        const fs::path unit_dir = dir_ / name;
        fs::create_directories(unit_dir);
        const bool entry = pieces.front()->entry;
        write_file(unit_dir / kUnitHeader, entry ? "void kernel_main();\n" : unit_text(pieces, source.prologue));
        if (pieces.front()->with_tables) {
            write_file(unit_dir / "chlkc_descriptors.h", source.tables);
        }

        const Kernel& kernel = source.kernel;
        // Fat objects, because the machine code tells which methods are empty. A unit declares nothing before it
        // defines it.
        std::string cflags = kernel.cflags + " -ffat-lto-objects -Wno-error -Wno-missing-prototypes";
        std::vector<std::string> defines = kernel.defines;
        if (!entry) {
            defines.emplace_back("-DTT_METAL_SHARED_OPS_UNIT");
        }
        const auto pch = kernel.precompiled_header(kernel.cflags);
        if (!pch.path.empty()) {
            defines.insert(defines.begin(), {"-include", pch.path});
        }
        const std::string object = (unit_dir / "unit.o").string();
        const auto args = utils::build_gpp_argv(
            kernel.gpp,
            kernel.opt_level,
            cflags,
            kernel.includes,
            defines,
            kernel.entry_source,
            utils::GppAction::Compile,
            object,
            (unit_dir / "unit.d").string());
        if (!utils::exec_command(args, unit_dir.string() + "/", object + ".log")) {
            return read_file(object + ".log") + " ";
        }
        write_dependency_hashes(unit_dir.string() + "/", object, object + ".dephash", pch.umbrella, pch.header_hashes);
        fs::remove(unit_dir / "unit.d");
        return std::nullopt;
    }

    static std::string unit_text(const std::vector<Piece*>& pieces, const std::string& prologue) {
        std::string text = "#include <new>\n#include \"experimental/blaze_rt_arg.h\"\nvoid kernel_main();\n";
        if (pieces.front()->with_tables) {
            text += "#define TT_METAL_SHARED_OPS_TABLES\n";
        }
        text += prologue;
        std::set<std::string> headers;
        for (const auto* piece : pieces) {
            if (!piece->header.empty() && headers.insert(piece->header).second) {
                text += fmt::format("#include \"{}\"\n", piece->header);
            }
        }
        for (const auto* piece : pieces) {
            text += replace_all(piece->text, "@", piece->key);
        }
        return text;
    }

    std::string index_lines(const std::string& object, const std::vector<Piece*>& pieces) const {
        const auto [functions, objects] = read_symbols((dir_ / object).string());
        std::string lines;
        for (const auto* piece : pieces) {
            Variant variant;
            if (const auto info = objects.find("Z" + piece->key); info != objects.end()) {
                const auto byte = [&](std::size_t i) { return static_cast<std::uint8_t>(info->second.at(i)); };
                variant.size = byte(0) | (byte(1) << 8);
                variant.alignment = byte(2);
                variant.has_constructor = byte(3) != 0;
                variant.is_empty = byte(4) != 0;
            }
            const auto prefix = method_symbol(piece->key, "");
            for (const auto& [name, size] : functions) {
                // An empty function is a lone "ret".
                if (name.starts_with(prefix) && size > 4) {
                    variant.methods.insert(name.substr(prefix.size()));
                }
            }
            lines += fmt::format(
                "built {} {} {} {} {:d} {:d} {}\n",
                piece->key,
                object,
                variant.size,
                variant.alignment,
                variant.has_constructor,
                variant.is_empty,
                fmt::join(variant.methods, " "));
        }
        return lines;
    }

    const fs::path dir_;
    int index_ = -1;

    mutable std::mutex mutex_;  // guards everything below
    std::condition_variable finished_;
    off_t position_ = 0;  // how much of the index has been read
    std::unordered_map<std::string, Variant> built_;
    std::unordered_map<std::string, std::string> claims_;  // the last unit that claimed a piece
    std::unordered_map<std::string, std::string> failed_;  // with the compiler's log
    std::unordered_set<std::string> kinds_with_tables_;
    std::unordered_set<std::string> building_;      // by a thread of this process
    std::unordered_map<std::string, bool> usable_;  // by object
    std::unordered_map<std::string, std::shared_ptr<const std::vector<std::string>>> dependencies_;
    std::unordered_map<std::string, std::string> zones_;  // by object
};

std::mutex stores_mutex;
std::unordered_map<std::string, std::shared_ptr<Store>> stores;

std::shared_ptr<Store> get_store(const Kernel& kernel, const std::string& prologue) {
    std::string recipe = fmt::format(
        "{}\n{}\n{}\n{}\n{}\n", kernel.gpp, kernel.opt_level, kernel.cflags, kernel.includes, kernel.entry_source);
    for (const auto& define : kernel.defines) {
        recipe += define + "\n";
    }
    const fs::path generated = kernel.generated_dir;
    std::string headers;
    for (const auto name :
         {std::string_view("defines_generated.h"), utils::NAMED_CT_ARG_MAP_HEADER, kExternDescriptors}) {
        if (fs::exists(generated / name)) {
            headers += read_file(generated / name) + "\n";
        }
    }
    const std::string dir = fmt::format("{}_{}", kernel.store_dir, hash(recipe, headers, prologue));
    std::lock_guard lock(stores_mutex);
    auto& store = stores[dir];
    if (!store) {
        store = std::make_shared<Store>(dir, kernel);
    }
    return store;
}

// -- the kernel's own object ------------------------------------------------------------------------------------------

// The stand-in for an op: a struct with the op's methods, whose storage the variant's functions work on.
std::string stand_in(const Op& op, const std::string& key, const Variant* variant, std::set<std::string>& functions) {
    const bool has_state = variant != nullptr && (!variant->is_empty || variant->has_constructor);
    std::string text = fmt::format("struct {} {{\n", op.name);
    if (has_state) {
        text += fmt::format("    alignas({}) unsigned char state[{}];\n", variant->alignment, variant->size);
    }
    const std::string_view self = has_state ? "state" : "this";
    if (variant != nullptr && variant->has_constructor) {
        functions.insert(fmt::format("void C{}(void*);", key));
        text += fmt::format("    inline __attribute__((always_inline)) {}() {{ C{}({}); }}\n", op.name, key, self);
    }
    for (const auto& method : op.methods) {
        const auto name = method == "call" ? std::string("operator()") : method;
        std::string body;
        if (variant != nullptr && variant->methods.contains(method)) {
            functions.insert(fmt::format("void {}(void*);", method_symbol(key, method)));
            body = fmt::format("{}({});", method_symbol(key, method), self);
        }
        text += fmt::format("    inline __attribute__((always_inline)) void {}() {{ {} }}\n", name, body);
    }
    for (const auto& predicate : op.predicates) {
        functions.insert(fmt::format("bool {}(void*);", method_symbol(key, predicate)));
        text += fmt::format(
            "    inline __attribute__((always_inline)) bool {}() {{ return {}({}); }}\n",
            predicate,
            method_symbol(key, predicate),
            self);
    }
    return text + "};\n";
}

// The initializer of a field of a generated blaze_ct_args struct, with its type.
std::pair<std::string, std::string> find_arg(const Kernel& kernel, const std::string& ns, const std::string& field) {
    if (const auto it = kernel.arg_structs.find(ns); it != kernel.arg_structs.end()) {
        std::istringstream lines(it->second);
        for (std::string line; std::getline(lines, line);) {
            std::istringstream words(line);
            std::string word;
            std::string type;
            std::string name;
            words >> word >> word >> type >> name;  // static constexpr <type> <name> = <value>;
            if (name == field) {
                const auto value = line.find("= ") + 2;
                return {type, line.substr(value, line.rfind(';') - value)};
            }
        }
    }
    return {};
}

}  // namespace

std::optional<std::string> compile(const Kernel& original) {
    static auto& token = tt::tt_metal::BuildCacheTelemetry::inst().get_or_register_metric("shared_ops::compile");
    tt::tt_metal::ScopedTelemetryTimer timer(token);

    Kernel kernel = original;
    std::erase_if(kernel.defines, [](const std::string& define) { return define.starts_with("-DFULL_KERNEL_NAME="); });
    if (kernel.is_compute && kernel.cflags.find(kNoReplay) == std::string::npos) {
        kernel.cflags += fmt::format(" {} ", kNoReplay);
    }
    const auto list = load_op_list(kernel.source);
    const fs::path generated = kernel.generated_dir;
    const std::string tables = read_file(generated / "chlkc_descriptors.h");
    const auto store = get_store(kernel, list->prologue);

    // What this kernel calls. Two of its ops can be the same variant.
    std::map<std::string, Piece> pieces;
    const auto need = [&](Piece piece) {
        piece.set_key(tables);
        const std::string id = piece.key;
        return &pieces.try_emplace(id, std::move(piece)).first->second;
    };
    Piece* const entry = need({.kind = "entry", .text = "entry", .entry = true});
    std::vector<const Piece*> op_pieces;
    for (const auto& op : list->ops) {
        const auto args = kernel.arg_structs.find(op.args);
        const bool inactive = args != kernel.arg_structs.end() && !op.active_arg.empty() && op.predicates.empty() &&
                              find_arg(kernel, op.args, op.active_arg).second == "0";
        op_pieces.push_back(
            inactive ? nullptr : need(op_piece(op, args == kernel.arg_structs.end() ? "" : args->second)));
    }
    std::vector<const Piece*> function_pieces;
    for (const auto& function : list->functions) {
        const bool skipped = function.compute_only && !kernel.is_compute;
        function_pieces.push_back(
            skipped ? nullptr
                    : need(
                          {.kind = function.name,
                           .text = fmt::format("extern \"C\" void V@_call() {{ ::{}(); }}\n", function.name),
                           .with_tables = function.reads_format_tables}));
    }
    struct Arg {
        std::string value;    // a constant
        const Piece* reader;  // or the function that reads it
    };
    std::vector<Arg> args;
    for (const auto& [ns, field] : list->args) {
        const auto [type, value] = find_arg(kernel, ns, field);
        if (type.empty()) {
            return fmt::format("it reads the arg {}::{}, which this processor does not receive", ns, field);
        }
        args.push_back(
            type == "uint32_t" ? Arg{value + "u", nullptr}
                               : Arg{"",
                                     need(
                                         {.kind = "a runtime arg",
                                          .text = fmt::format(
                                              "extern \"C\" uint32_t V@_call() {{ static constexpr {} arg = {}; return "
                                              "blaze_rt_args::get<arg>(); }}\n",
                                              type,
                                              value)})});
    }

    std::vector<Piece*> all;
    for (auto& [id, piece] : pieces) {
        all.push_back(&piece);
    }
    if (auto reason = store->build(all, {kernel, list->prologue, tables})) {
        return reason;
    }

    // The header that the kernel's source is compiled with.
    const bool is_profiled = std::ranges::any_of(
        kernel.defines, [](const std::string& define) { return define.starts_with("-DPROFILE_KERNEL"); });
    std::set<std::string> functions;
    std::set<std::string> objects;
    std::set<std::string> used;
    const auto use = [&](const Piece& piece) {
        auto variant = store->variant(piece.key);
        used.insert(variant.object);
        objects.insert((store->dir() / variant.object).string());
        return variant;
    };
    std::string stand_ins = "namespace shared_ops {\n";
    for (std::size_t i = 0; i < list->ops.size(); ++i) {
        const auto& op = list->ops[i];
        if (op_pieces[i] == nullptr) {
            stand_ins += stand_in(op, "", nullptr, functions);
            continue;
        }
        const auto variant = store->variant(op_pieces[i]->key);
        if (variant.has_constructor || !variant.methods.empty()) {
            use(*op_pieces[i]);
        }
        stand_ins += stand_in(op, op_pieces[i]->key, &variant, functions);
    }
    for (std::size_t i = 0; i < args.size(); ++i) {
        std::string value = args[i].value;
        if (args[i].reader != nullptr) {
            use(*args[i].reader);
            functions.insert(fmt::format("uint32_t {}();", method_symbol(args[i].reader->key, "call")));
            value = method_symbol(args[i].reader->key, "call") + "()";
        }
        stand_ins += fmt::format(
            "namespace args::{} {{ inline __attribute__((always_inline)) uint32_t {}() {{ return {}; }} }}\n",
            list->args[i].first,
            list->args[i].second,
            value);
    }
    stand_ins += "}  // namespace shared_ops\n";
    for (std::size_t i = 0; i < list->functions.size(); ++i) {
        if (function_pieces[i] == nullptr) {
            continue;
        }
        use(*function_pieces[i]);
        const auto symbol = method_symbol(function_pieces[i]->key, "call");
        functions.insert(fmt::format("void {}();", symbol));
        const std::string& name = list->functions[i].name;
        // A macro, because the profiler's header may already define a function of that name.
        const auto split = name.rfind("::");
        stand_ins += split == std::string::npos
                         ? fmt::format("#define {}() {}()\n", name, symbol)
                         : fmt::format(
                               "namespace {} {{ inline __attribute__((always_inline)) void {}() {{ {}(); }} }}\n",
                               name.substr(0, split),
                               name.substr(split + 2),
                               symbol);
    }
    const std::string header = fmt::format(
        "// AUTO-GENERATED: the ops of {} as calls into the shared op store.\n"
        "#pragma once\n#include <cstdint>\n#include \"internal/risc_attribs.h\"\n{}{}"
        "void kernel_main();\n"
        "extern \"C\" {{\n"
        // The loader expects a data segment, and --gc-sections can drop everything else in it.
        "[[gnu::used]] uint32_t shared_ops_data = 1;\n"
        "{}\n}}\n{}",
        kernel.source,
        is_profiled ? "#include \"api/debug/kernel_profiler.hpp\"\n" : "#define DeviceZoneScopedN(name)\n",
        fmt::format("#include \"{}\"\n", kTables),
        fmt::join(functions, "\n"),
        stand_ins);
    const fs::path out_dir = kernel.out_dir;
    write_file(out_dir / kMainHeader, header);

    std::vector<std::string> defines = {"-include", std::string(kMainHeader), "-DTT_METAL_SHARED_OPS_MAIN"};
    defines.insert(defines.end(), kernel.defines.begin(), kernel.defines.end());
    const std::string depfile = fs::path(kernel.object).replace_extension("d").string();
    const auto command = utils::build_gpp_argv(
        kernel.gpp,
        kernel.opt_level,
        kernel.cflags,
        kernel.includes,
        defines,
        kernel.source,
        utils::GppAction::Compile,
        kernel.object,
        depfile);
    const std::string log = kernel.object + ".log";
    fs::remove(log);
    if (!utils::exec_command(command, kernel.out_dir, log)) {
        // Under another name than the log of the compile that follows.
        const std::string kept = kernel.object + ".shared_ops_failed.log";
        fs::rename(log, kept);
        return "its own source does not compile against the shared ops, see " + kept;
    }
    std::string messages = read_file(log);
    if (is_profiled) {
        // The host reads the names of the kernel's profiler zones from its log.
        messages += store->zones(store->variant(entry->key).object);
        for (const auto& object : used) {
            messages += store->zones(object);
        }
    }
    write_file(kernel.log, messages);
    fs::remove(log);

    // The kernel is stale when a header of any of its variants changes, linked or not.
    std::set<std::string> dependencies;
    for (const auto& [id, piece] : pieces) {
        const auto lines = store->dependencies(store->variant(piece.key).object);
        dependencies.insert(lines->begin(), lines->end());
    }
    std::string dependency_lines;
    for (const auto& line : dependencies) {
        dependency_lines += line + "\n";
    }
    write_dependency_hashes(kernel.out_dir, kernel.object, kernel.object + ".dephash", {}, dependency_lines);
    fs::remove(depfile);

    // The entry comes first, as the file that a normal build compiles would.
    const std::string entry_object = (store->dir() / store->variant(entry->key).object).string();
    objects.erase(entry_object);
    std::ofstream list_file(kernel.object + std::string(OBJECTS_SUFFIX));
    list_file << entry_object << "\n";
    for (const auto& object : objects) {
        list_file << object << "\n";
    }
    list_file.close();
    if (!list_file) {
        throw std::runtime_error("cannot write the list of shared objects of " + kernel.object);
    }
    return std::nullopt;
}

std::string link_arguments(const std::string& object, bool is_compute) {
    std::ifstream file(object + std::string(OBJECTS_SUFFIX));
    if (!file) {
        return "";
    }
    std::string arguments;
    for (std::string line; std::getline(file, line);) {
        arguments += line + " ";
    }
    // Units bring variants that this kernel does not call. A header that defines a variable without "inline" defines it
    // in every unit, and the kernel needs one of it, as when it was compiled whole.
    arguments += "-Wl,--gc-sections -Wl,-z,muldefs -Wl,-u,shared_ops_data ";
    if (is_compute) {
        arguments += fmt::format("{} ", kNoReplay);
    }
    return arguments;
}

bool objects_exist(const std::string& object) {
    std::ifstream file(object + std::string(OBJECTS_SUFFIX));
    for (std::string line; std::getline(file, line);) {
        if (!fs::exists(line)) {
            return false;
        }
    }
    return true;
}

void clear() {
    {
        std::lock_guard lock(op_lists_mutex);
        op_lists.clear();
    }
    std::lock_guard lock(stores_mutex);
    stores.clear();
}

}  // namespace tt::jit_build::shared_ops
