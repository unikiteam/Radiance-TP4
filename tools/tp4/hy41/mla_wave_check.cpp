/* GPU differential for Hy4.1 selected MLA prefill. From the source root:
 * g++ -std=c++17 -O2 -D__HIP_PLATFORM_AMD__=1 -Iabi -Itests -Ilibr4d -I/opt/rocm/include \
 *     tools/tp4/hy41/mla_wave_check.cpp -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
 *     -lamdhip64 -ldl -o /tmp/mla_wave_check
 * export ROCR_VISIBLE_DEVICES=0
 * plugin=/opt/radiance/share/radiance/kernels/libr4d.so
 * /tmp/mla_wave_check "$plugin" record /tmp/mla.bin &&
 * /tmp/mla_wave_check "$plugin" compare /tmp/mla.bin
 *
 * Separate processes are necessary because the dispatcher caches the environment.
 * Use the same plugin and physical card in both. Kernel offsets (relative to
 * libr4d, independent of ASLR) verify we actually switched the eligible launches.
 */
#include "rad_plugin.h"
#include "device_test_util.h"
#include "r4d_row_i8_geom.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>

using namespace rad_devtest;

namespace {
constexpr int H = 8, D = 512, R = 64, BS = 4;
constexpr int pitch = r4d_row_i8::row_bytes(D, R);
constexpr int pages = 4096;
constexpr int guard = 64;
constexpr uint16_t poison = 0x7fc1;  // NaN, also detects unwritten outputs
using Record = int (*)(const void**, int);

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Pattern {
    int rows, blocks;
    bool ragged;
};

struct Reference {
    std::fstream f;
    bool compare;

    Reference(const char* path, bool compare, const char* bus)
        : f(path, std::ios::binary | (compare ? std::ios::in : (std::ios::out | std::ios::trunc))),
          compare(compare) {
        f.exceptions(std::ios::failbit | std::ios::badbit);
        std::string header = std::string("Hy4.1 selected MLA v1 ") + bus + "\n";
        if (compare) {
            std::string got;
            std::getline(f, got);
            require(got + "\n" == header, "different PCI bus or reference version");
        } else {
            f << header;
        }
    }

    void check(int rows, uintptr_t offset, const std::vector<uint16_t>& data) {
        const size_t bytes = data.size() * sizeof(uint16_t);
        if (!compare) {
            f.write(reinterpret_cast<const char*>(&offset), sizeof offset);
            f.write(reinterpret_cast<const char*>(data.data()), bytes);
            return;
        }
        uintptr_t original = 0;
        f.read(reinterpret_cast<char*>(&original), sizeof original);
        require((offset != original) == (rows > 32),
                "unexpected dispatch (wrong plugin, geometry or wave switch)");
        std::vector<uint16_t> ref(data.size());
        f.read(reinterpret_cast<char*>(ref.data()), bytes);
        auto mismatch = std::mismatch(data.begin(), data.end(), ref.begin());
        if (mismatch.first != data.end()) {
            const size_t i = mismatch.first - data.begin();
            std::fprintf(stderr, "mismatch row=%zu head=%zu column=%zu expected=%04x got=%04x\n",
                         i/(H*D), (i/D)%H, i%D, unsigned(ref[i]), unsigned(data[i]));
            throw std::runtime_error("different BF16 output");
        }
    }
};

void run(const RadKernelInfo& op, Record record, Reference& reference, Pattern p) {
    const int M = p.rows, B = p.blocks;
    std::mt19937 rng(0x41de0000u + M);
    auto sample = [&]() {
        return rad_f32_to_bf16((int(rng() % 1025) - 512) / 512.f);
    };
    std::vector<uint16_t> q(M*H*D), qr(M*H*R);
    std::generate(q.begin(), q.end(), sample);
    std::generate(qr.begin(), qr.end(), sample);
    std::vector<float> sinks(H);
    for (int h = 0; h < H; ++h) sinks[h] = (h-3)*0.875f;
    std::vector<uint8_t> kv(pages*BS*pitch);
    for (int i = 0; i < pages*BS; ++i) {
        uint8_t* row = kv.data() + i*pitch;
        for (int j = 0; j < D; ++j) row[j] = uint8_t(int(rng()%255)-127);
        for (int b = 0; b < D/128; ++b) {
            float scale = (1 + rng()%31) / 2048.f;
            std::memcpy(row + r4d_row_i8::scales_offset(D) + 4*b, &scale, sizeof scale);
        }
        for (int j = 0; j < R; ++j) {
            uint16_t r = sample();
            std::memcpy(row + r4d_row_i8::rope_offset(D) + 2*j, &r, sizeof r);
        }
    }
    // Include both LDS span cutoffs, partial last groups, masked pages, and
    // disjoint permutations per query. A long row retains its own final page.
    constexpr int lengths[] = {0, 1, 3, 4, 5, 15, 16, 17, 127, 128, 129,
                               639, 640, 641, 2043, 2044, 2045, 2046, 2047, 2048};
    std::vector<int> len(M), table(M*B, -1);
    for (int r = 0; r < M; ++r) {
        len[r] = p.ragged ? lengths[r % std::size(lengths)] : B*BS - (r%BS);
        const int base = rng()%pages, step = (rng()%pages)|1;
        const int n = (len[r]+BS-1)/BS;
        for (int b = 0; b < n; ++b) {
            int id = (base + b*step) % pages;
            if (p.ragged && b > 0 && b+1 < n && b%23 == 0) id = (b%2 ? -1 : pages);
            table[r*B+b] = id;
        }
    }
    Device<uint16_t> dq(q), dr(qr);
    Device<uint8_t> dk(kv);
    Device<float> ds(sinks);
    Device<int> dt(table), dl(len);
    const int count = M*H*D;
    Device<uint16_t> dest(std::vector<uint16_t>(count + 2*guard, poison));
    std::vector<uint16_t> kb1;
    uintptr_t kb1_offset = 0;
    for (int kb : {1, 2}) {
        std::printf("M=%d blocks=%d ragged=%d kb=%d ", M, B, int(p.ragged), kb);
        std::fflush(stdout);
        auto issue = [&]() {
            const int rc = launch(op.launch,
                {tens(dq.p, RAD_BF16, {M,H,D}), tens(dr.p, RAD_BF16, {M,H,R}),
                 tens(dk.p, RAD_I8, {pages,1,BS,pitch}), tens(dt.p, RAD_I32, {M,B}),
                 tens(dl.p, RAD_I32, {M}), tens(ds.p, RAD_F32, {H}),
                 tens(dest.p+guard, RAD_BF16, {M,H,D})},
                {pint("M", M), pint("heads", H), pint("latent_dim", D), pint("rope_dim", R),
                 pint("blocks", B), pint("block_size", BS), pf64("scale", 0.0625),
                 pstr("dtype","bf16"), pstr("kv_dtype","i8"), pstr("kv_rot","wht128"),
                 pint("stable",0), pint("hg",1), pint("kb",kb)});
            require(rc == RAD_OK, "launch failed rc=" + std::to_string(rc));
        };
        // No scratch: force the unsplit form even in the M=32 negative control.
        hipcheck(hipMemset(dest.p+guard, 0xff, count*sizeof(uint16_t)), "poison output");
        const void* fn = nullptr;
        record(&fn, 1);
        issue();
        require(record(nullptr, 0) == 1 && fn, "expected a single GPU dispatch");
        hipcheck(hipDeviceSynchronize(), "selected attention");
        Dl_info info{};
        require(dladdr(fn, &info) && info.dli_fbase, "unable to identify kernel module");
        const auto offset = uintptr_t(fn) - uintptr_t(info.dli_fbase);
        auto read = [&]() {
            auto out = dest.get();
            for (int i = 0; i < guard; ++i)
                require(out[i] == poison && out[count+guard+i] == poison, "output guard overwritten");
            return std::vector<uint16_t>(out.begin()+guard, out.end()-guard);
        };
        const auto out = read();
        bool nonzero = false;
        for (size_t i = 0; i < out.size(); ++i) {
            if ((out[i] & 0x7f80u) == 0x7f80u) throw std::runtime_error("nonfinite or missing output");
            if (out[i] & 0x7fffu) {
                if (!len[i/(H*D)]) throw std::runtime_error("nonzero result for empty selection");
                nonzero = true;
            }
        }
        require(nonzero, "empty outputs");
        reference.check(M, offset, out);
        if (kb == 1) {
            kb1 = out;
            kb1_offset = offset;
        } else {
            require(kb1_offset != offset, "kb did not change the dispatch");
            require(kb1 == out, "kb=1 and kb=2 produced different bytes");
        }
        // Repeat under load to expose nondeterminism. Timing includes host submission.
        constexpr int repeats = 8;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) issue();
        hipcheck(hipDeviceSynchronize(), "repeats");
        const auto elapsed = std::chrono::steady_clock::now() - start;
        require(out == read(), "repeated dispatch changed the output");
        std::printf("offset=%zx mean_us=%.2f OK\n", size_t(offset),
                    std::chrono::duration<double, std::micro>(elapsed).count()/repeats);
    }
}
} // namespace

int main(int argc, char** argv) try {
    require(argc == 4 && (!std::strcmp(argv[2], "record") || !std::strcmp(argv[2], "compare")),
            "usage: mla_wave_check <libr4d.so> record|compare <reference.bin>");
    const bool compare = !std::strcmp(argv[2], "compare");
    require(setenv("RADIANCE_HY4_MLA_WAVE", compare ? "1" : "0", 1) == 0, "setenv failed");
    hipcheck(hipSetDevice(0), "select device");
    char bus[64]{};
    hipcheck(hipDeviceGetPCIBusId(bus, sizeof bus, 0), "PCI bus");
    KernelPlugin plugin;
    plugin.open_or_throw(argv[1], false);
    auto record = plugin.sym<Record>("r4d_record_dispatches");
    require(record != nullptr, "missing dispatch recorder");
    const auto* op = plugin.row_or_throw("mla_attn_sel_sink_bf16", "mla_attn_sel_sink", true);
    std::printf("%s GPU=%s wave=%d\n", argv[2], bus, int(compare));
    Reference reference(argv[3], compare, bus);
    for (auto p : {Pattern{32,512,true}, Pattern{33,512,true}, Pattern{65,513,false},
                   Pattern{256,512,false}})
        run(*op, record, reference, p);
    if (compare) require(reference.f.peek() == EOF, "unconsumed reference samples");
    reference.f.close();
    std::puts(compare ? "PASS: selected MLA byte-exact" : "Reference recorded");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
