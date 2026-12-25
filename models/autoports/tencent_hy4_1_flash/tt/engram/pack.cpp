// Packs one engram table (bf16 [rows, 96] inside a safetensors file) into e4m3 rows (98 B: 96 codes + the row's bf16
// absolute maximum). HF rounds every looked-up row through e4m3 with scale = amax(|row|) / 448 (_fp8_round_trip, on
// fp32 values), so codes + amax reproduce HF's rows bit for bit at half the memory.
// usage: pack <src.safetensors> <data offset> <rows> <dst> <threads>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

constexpr size_t D = 96, ROW = D + 2, CHUNK = 262144;  // rows per chunk: 48 MB in, 25 MB out

static void die(const char* m) {
    perror(m);
    exit(1);
}

static void pack_row(const uint16_t* __restrict x, uint8_t* __restrict out) {
    alignas(64) uint32_t a[D], s[D];
    uint32_t mx = 0;
    for (size_t i = 0; i < D; i++) {
        a[i] = uint32_t(x[i] & 0x7fff) << 16;
        s[i] = (x[i] >> 8) & 0x80;
        mx = std::max(mx, a[i]);
    }
    float m;
    memcpy(&m, &mx, 4);
    const float scale = std::max(m, 1e-12f) / 448.0f;
    const uint32_t dm = 141u << 23;  // 2^14: adding it aligns a subnormal's lsb (torch fp8e4m3fn_from_fp32_value)
    float dmf;
    memcpy(&dmf, &dm, 4);
    for (size_t i = 0; i < D; i++) {
        float f;
        memcpy(&f, &a[i], 4);
        f = std::min(f / scale, 448.0f);
        uint32_t b, d;
        memcpy(&b, &f, 4);
        const float g = f + dmf;
        memcpy(&d, &g, 4);
        const uint32_t sub = d - dm, nrm = (b + 0x407ffffu + ((b >> 20) & 1)) >> 20;
        out[i] = uint8_t((b < (121u << 23) ? sub : nrm) | s[i]);
    }
    const uint16_t am = uint16_t(mx >> 16);
    memcpy(out + D, &am, 2);
}

int main(int argc, char** argv) {
    if (argc != 6) {
        return 2;
    }
    const size_t off = strtoull(argv[2], 0, 10), rows = strtoull(argv[3], 0, 10);
    const std::string dst = argv[4], tmp = dst + ".tmp";
    const int nt = atoi(argv[5]);
    const int in = open(argv[1], O_RDONLY), out = open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (in < 0 || out < 0 || ftruncate(out, rows * ROW)) {
        die("open");
    }
    std::atomic<size_t> next{0};
    const auto t0 = std::chrono::steady_clock::now();
    auto work = [&] {
        std::vector<uint16_t> src(CHUNK * D);
        std::vector<uint8_t> o(CHUNK * ROW);
        for (size_t c; (c = next++) * CHUNK < rows;) {
            const size_t r0 = c * CHUNK, n = std::min(CHUNK, rows - r0), ib = n * D * 2, ob = n * ROW;
            for (size_t k = 0; k < ib;) {
                const ssize_t g = pread(in, (char*)src.data() + k, ib - k, off + r0 * D * 2 + k);
                if (g <= 0) {
                    die("pread");
                }
                k += g;
            }
            for (size_t r = 0; r < n; r++) {
                pack_row(&src[r * D], &o[r * ROW]);
            }
            for (size_t k = 0; k < ob;) {
                const ssize_t g = pwrite(out, o.data() + k, ob - k, r0 * ROW + k);
                if (g <= 0) {
                    die("pwrite");
                }
                k += g;
            }
            sync_file_range(out, r0 * ROW, ob, SYNC_FILE_RANGE_WRITE);  // keep the dirty pages few
            posix_fadvise(in, off + r0 * D * 2, ib, POSIX_FADV_DONTNEED);
            if (c % 64 == 0) {
                const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("%zu / %zu rows, %.0f s\n", r0, rows, t);
                fflush(stdout);
            }
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < nt; i++) {
        th.emplace_back(work);
    }
    for (auto& t : th) {
        t.join();
    }
    if (fsync(out) || rename(tmp.c_str(), dst.c_str())) {
        die("finish");
    }
    printf("done\n");
}
