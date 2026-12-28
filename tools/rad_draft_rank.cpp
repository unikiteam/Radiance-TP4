// Rank a model's draft tokens using the same embedded tokenizer as Radiance.
// Usage: rad-draft-rank model.rad corpus.txt > draft-vocab.txt
#include "iface.h"
#include "format/radfile.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using namespace rad;

static int fail(const char* msg) {
    std::fprintf(stderr, "rad-draft-rank: %s\n", msg);
    return 1;
}

int main(int argc, char** argv) {
    if (argc != 3)
        return fail("usage: rad-draft-rank MODEL.rad CORPUS.txt > draft-vocab.txt");
    log_set_level(Log::Warn);
    RadFile model;
    if (model.open(argv[1]) < 0 || !model.vocab())
        return fail("could not open model or no embedded vocabulary");
    VocabBuild raw;
    if (vocab_deserialize(model.base(), (uint64_t)model.size(), model.vocab().h, raw) < 0)
        return fail("invalid embedded vocabulary");
    auto vocab = std::make_shared<Vocab>();
    Tokenizer tok;
    if (vocab->load(std::move(raw)) < 0 || tok.init(vocab) < 0)
        return fail("could not initialize tokenizer");
    tok.set_segment_cache(false);

    const int n = vocab->n_tokens();
    if (n <= 0) return fail("empty vocabulary");
    std::vector<uint64_t> counts(n);
    std::ifstream input(argv[2], std::ios::binary);
    if (!input) return fail("cannot read corpus");
    std::string line, chunk;
    std::vector<int32_t> ids;
    uint64_t total = 0;
    // Keep multi-line responses intact. A blank line separates the examples.
    auto count = [&]() {
        if (chunk.empty()) return true;
        ids.clear();
        // Corpus contains explicit, synthetic Mistral response markers.
        if (tok.encode(chunk, ids, false, true) < 0) return false;
        for (const int32_t id : ids) {
            if (id < 0 || id >= n) return false;
            ++counts[id];
            ++total;
        }
        chunk.clear();
        return true;
    };
    while (std::getline(input, line)) {
        if (line.empty()) {
            if (!count()) return fail("tokenization failed");
        } else {
            if (!chunk.empty()) chunk += '\n';
            chunk += line;
        }
    }
    if (!input.eof() || !count() || total == 0) return fail("empty or invalid corpus");

    // Tekken IDs order ordinary tokens by merge rank. Use this prior for
    // unseen IDs and break frequency ties by ascending ID for reproducibility.
    std::vector<int32_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return counts[a] > counts[b];
    });
    const auto seen = std::count_if(counts.begin(), counts.end(), [](uint64_t k){ return k != 0; });
    std::fprintf(stderr, "synthetic calibration only: %llu tokens, %lld unique, %d vocabulary rows\n",
                 (unsigned long long)total, (long long)seen, n);
    uint64_t cum = 0;
    for (int i = 0; i < n; ++i) {
        cum += counts[order[i]];
        if (i + 1 == 32768 || i + 1 == 49152 || i + 1 == 65536)
            std::fprintf(stderr, "%d rows: %.3f%% in-sample, %d unseen rows filled by ID\n",
                         i + 1, 100.0 * (double)cum / total, std::max(0, i + 1 - (int)seen));
        if (std::printf("%d\n", order[i]) < 0) return fail("write error");
    }
    return std::fflush(stdout) == 0 ? 0 : fail("flush error");
}
