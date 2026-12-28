/* Exercise placement and eviction against libref on a GPU. The optional
 * --large cases match the 1,572,864-slot streamed Nano ring. Device mirror
 * timings exclude PCIe and host copy costs. Run each mode in a new process. */
#include "device_test_util.h"
#include <algorithm>
#include <random>
#include <string>

using namespace rad_devtest;
using I = std::vector<int32_t>;
using B = std::vector<uint8_t>;

static int ceil2(int n) { int p = 1; while (p < n) p *= 2; return p; }

template<class T>
static void compare(const char* label, const std::vector<T>& ref, const std::vector<T>& got) {
    auto diff = std::mismatch(ref.begin(), ref.end(), got.begin(), got.end());
    if (diff.first == ref.end() && diff.second == got.end()) return;
    std::fprintf(stderr, "%s[%lld] expected %lld got %lld\n", label,
        (long long)(diff.first - ref.begin()), diff.first == ref.end() ? -1LL : (long long)*diff.first,
        diff.second == got.end() ? -1LL : (long long)*diff.second);
    std::exit(1);
}

static void trial(const RadKernelInfo* gpu, const RadKernelInfo* cpu,
                  int kind, int slots, int M, int pitch, int hand, int ld, bool enabled) {
    const int N = M * pitch, blocks = slots + N + 1, bytes = 528;
    std::mt19937 rng(100 + kind);
    I sel(N), ns(M, pitch), res(blocks, -1), sb(slots, -1), st(slots * ld, 17), ctl(16);
    B host((size_t)blocks * bytes), pool((size_t)slots * bytes, 0xee);
    for (size_t j = 0; j < host.size(); ++j)
        host[j] = (uint8_t)((j * 73 + ((j / bytes) >> (8 * (j % 4)))) & 255);
    ctl[0] = kind == 4 ? INT32_MAX : 100;
    ctl[1] = hand;
    for (int s = 0; s < slots; ++s) {
        st[s*ld + 1] = kind == 5 ? 3 : kind == 10 ? 1 :
                        kind == 11 ? (s == 16367 ? 0 : 3) : (int)(rng() % 4);
        const bool occupied =
            kind == 0 ? false :                      // all identities
            kind == 1 ? s % 3 == 2 :                 // free only, no identity, wrapped hand
            kind == 2 ? s % 31 != 7 :                // sparse holes followed by CLOCK
            kind == 3 ? s % 3 == 0 :                 // mixed identities, permuted residency
            kind == 4 ? s % 127 != 0 :                // mixed identities and CLOCK
            kind == 6 ? s % 19 != 0 :                // next hit points at a free slot
            kind == 10 ? s % 73 != 0 : kind == 7 ? s % 43 != 0 : true;          // few misses, or full and hot
        if (!occupied) continue;
        int b = (kind == 3 || kind == 4) ? (s + slots/2) % slots : s;
        sb[s] = b;
        res[b] = s;
        std::copy_n(host.data() + (size_t)b*bytes, bytes, pool.data() + (size_t)s*bytes);
    }
    for (int i = 0; i < N; ++i) {
        if (kind == 0) sel[i] = i;
        else if (kind == 3 || kind == 4) sel[i] = i < N * 2 / 3 ? i : slots + i;
        else if (kind == 7 && i % 8 != 0) sel[i] = i % 43 ? i : i + 1;
        else if (kind == 8) sel[i] = i;
        else if (kind == 9) sel[i] = slots + i;
        else sel[i] = i % 5 == 0 ? 1 : slots + i;
    }
    if (kind == 6) { res[0] = 0; sel[0] = 0; }
    if (kind == 3 || kind == 4) {
        // Cross both sides of the hand. A prior ordinary miss can take a future identity.
        for (int s = 0; s < N; s += 7) {
            if (sb[s] >= 0) res[sb[s]] = -1;
            sb[s] = -1;
            if (res[s] >= 0) sb[res[s]] = -1;
            res[s] = -1;
        }
    }
    std::shuffle(sel.begin(), sel.end(), rng);
    if (kind == 12) {
        for (int i = 0; i < N; ++i) sel[i] = i;
        sel[N - 1] = slots;
    }
    if (kind == 2) { ns[1] = 0; ns.back() -= 11; }
    auto tensors = [&](void* a, void* b, void* c, void* d, void* e, void* f, void* g, void* h) {
        return std::vector<RadTensor>{
            tens(a, RAD_I32, {M, pitch}), tens(b, RAD_I32, {M}),
            tens(c, RAD_I32, {blocks}), tens(d, RAD_I32, {slots}),
            tens(e, RAD_I32, {slots, 2}, {ld, 1}), tens(f, RAD_I32, {16}),
            tens(g, RAD_U8, {blocks, bytes}), tens(h, RAD_U8, {slots, bytes})};
    };
    Device<int32_t> ds(sel), dn(ns), dr(res), db(sb), dt(st), dc(ctl);
    Device<uint8_t> dh(host), dp(pool);
    auto h = tensors(sel.data(), ns.data(), res.data(), sb.data(), st.data(), ctl.data(), host.data(), pool.data());
    auto d = tensors(ds.p, dn.p, dr.p, db.p, dt.p, dc.p, dh.p, dp.p);
    RadParam params[] = {pint("M", M), pint("blocks", blocks), pint("slots", slots),
                         pint("sel_pitch", pitch), pint("block_bytes", bytes)};
    RadArgs a{};
    a.p = params; a.n_p = 5; a.t = d.data(); a.n_t = 8;
    a.scratch_bytes = gpu->scratch(&a);
    if (a.scratch_bytes != (ceil2(slots) + slots)*4) std::exit(3);
    Device<int32_t> scratch(I((size_t)a.scratch_bytes / 4, -777));
    a.scratch = scratch.p;
    hipEvent_t start{}, end{};
    hipcheck(hipEventCreate(&start));
    hipcheck(hipEventCreate(&end));
    std::printf("kind=%d M=%d pitch=%d slots=%d hand=%d ld=%d", kind, M, pitch, slots, hand, ld);
    std::fflush(stdout);
    const I orig = sel;
    for (int it = 0; it < 2; ++it) {
        std::copy(orig.begin(), orig.end(), sel.begin());
        hipcheck(hipMemcpy(ds.p, sel.data(), N*4, hipMemcpyHostToDevice));
        RadArgs hr = a; hr.t = h.data(); hr.scratch = nullptr; hr.scratch_bytes = 0;
        const int rc = cpu->launch(&hr, nullptr);
        if (rc != RAD_OK) { std::fprintf(stderr, " libref launch %d\n", rc); std::exit(4); }
        hipcheck(hipEventRecord(start, nullptr));
        const int gc = gpu->launch(&a, nullptr);
        if (gc != RAD_OK) { std::fprintf(stderr, " gpu launch %d\n", gc); std::exit(5); }
        hipcheck(hipEventRecord(end, nullptr));
        hipcheck(hipEventSynchronize(end));
        float ms = 0;
        hipcheck(hipEventElapsedTime(&ms, start, end));
        compare("sel", sel, ds.get()); compare("nsel", ns, dn.get());
        compare("res", res, dr.get()); compare("slots", sb, db.get());
        compare("state", st, dt.get()); compare("ctl", ctl, dc.get());
        compare("pool", pool, dp.get());
        if (!it && enabled && slots >= 16384 && M >= 4 && N <= slots / 4) {
            int32_t first = -777;
            hipcheck(hipMemcpy(&first, scratch.p + ceil2(N), sizeof first, hipMemcpyDeviceToHost));
            if (first < 0 || first > 2048) {
                std::fprintf(stderr, " missing prepass (first tile count %d)\n", first);
                std::exit(6);
            }
        }
        std::printf(" misses=%d %.1f us", ctl[2], 1000*ms);
    }
    std::printf(" ok\n"); std::fflush(stdout);
    hipcheck(hipEventDestroy(start)); hipcheck(hipEventDestroy(end));
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    if (const int rc = require_hip_device()) return rc;
    KernelPlugin g, r;
    g.open_or_throw(argv[1], false);
    r.open_or_throw(argv[2], false);
    auto* gpu = g.row("kv_resolve_i32");
    auto* cpu = r.row("ref_kv_resolve");
    if (!gpu || !cpu || !gpu->scratch) {
        std::fprintf(stderr, "missing resolver row or scratch\n"); return 2;
    }
    const char* p = std::getenv("RADIANCE_KV_FREE_INDEX");
    const bool en = p && !std::strcmp(p,"1");
    std::printf("RADIANCE_KV_FREE_INDEX=%d\n", (int)en);
    for (int k = 0; k < 13; ++k)
        trial(gpu, cpu, k, k % 2 ? 16403 : 16384, 4, 513,
              k == 3 ? 17 : k == 4 ? 1 : 16371, 2 + k % 2, en);
    trial(gpu, cpu, 3, 65536, 8, 2048, 5439, 2, en); // both hand segments
    trial(gpu, cpu, 4, 65536, 8, 2048, 257, 3, en);  // mixed, then CLOCK
    trial(gpu, cpu, 9, 65536, 8, 2048, 64000, 2, en); // global claim sort
    trial(gpu, cpu, 3, 16403, 3, 513, 15, 2, en);    // original fallback
    trial(gpu, cpu, 3, 16384, 8, 513, 7, 2, en);     // no scratch tail
    if (argc > 3 && !std::strcmp(argv[3], "--large")) {
        for (int k : {7, 2, 5, 3})
            trial(gpu, cpu, k, 1572864, 8, 2048, 1572839, 2, en);
    }
    return 0;
}
