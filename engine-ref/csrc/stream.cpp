// Single-GPU candidate stream for E01 reference engines (FP32 / UINT8), as a plain C ABI for ctypes.
//
// This is the P=1 bern path of v2 mobiuse-dist/train.cu: the same global std::mt19937 initialisation
// of the UINT8 table in SoA order (full data1 plane, then full data2), the same per-GPU generator
// seeded from it, the same per-epoch pool shuffle + chunk schedule (schedule_epoch) and the same
// Bern sampler (sample_local_bern). Each of the `bern` entities corrupts both sides, (e, r, t) and
// (h, r, e). Consumed in order. Bodies copied from train.cu with multi-GPU parts removed.
//
// Sequence depends on libstdc++ distributions: build with the same g++ as production train_bin
// (see engine-ref/commands/build.sh). Filter set is train-only (matches v2 --filter).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr unsigned long long kTripleSetEmpty = ~0ull;

unsigned long long triple_key(int h, int r, int t) {
    return (static_cast<unsigned long long>(h) << 42) | (static_cast<unsigned long long>(r) << 21) |
        static_cast<unsigned long long>(t);
}

unsigned triple_hash(unsigned long long key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdull;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ull;
    key ^= key >> 33;
    return static_cast<unsigned>(key);
}

struct TripleSet {
    const unsigned long long* keys = nullptr;
    unsigned mask = 0;
};

bool triple_set_contains(const TripleSet& set, unsigned long long key) {
    if (set.keys == nullptr) {
        return false;
    }
    for (unsigned i = triple_hash(key) & set.mask;; i = (i + 1) & set.mask) {
        unsigned long long k = set.keys[i];
        if (k == key) {
            return true;
        }
        if (k == kTripleSetEmpty) {
            return false;
        }
    }
}

int chunk_count(int count, int neg_size) {
    return (count + neg_size - 1) / neg_size;
}

struct Chunk {
    int pool;
    int begin;
    int count;
};

// train.cu schedule_epoch with the tail/head half pools empty (one GPU owns every entity).
std::vector<std::vector<Chunk>> schedule_epoch(std::vector<int> pool[3], int K, int steps, std::mt19937& rng) {
    std::vector<Chunk> full;
    std::vector<Chunk> half;
    std::vector<Chunk> partial;
    for (int p = 0; p < 3; ++p) {
        std::vector<int>& triples = pool[p];
        int count = static_cast<int>(triples.size() / 3);
        for (int i = count - 1; i > 0; --i) {
            int j = std::uniform_int_distribution<int>(0, i)(rng);
            std::swap_ranges(triples.begin() + i * 3, triples.begin() + i * 3 + 3, triples.begin() + j * 3);
        }
        for (int begin = 0; begin < count; begin += K) {
            Chunk c{p, begin, std::min(K, count - begin)};
            (c.count < K ? partial : p == 0 ? full : half).push_back(c);
        }
    }
    std::shuffle(full.begin(), full.end(), rng);
    std::shuffle(half.begin(), half.end(), rng);
    std::vector<std::vector<Chunk>> plan(steps);
    size_t nf = 0;
    size_t nh = 0;
    long long total = static_cast<long long>(2 * full.size() + half.size());
    long long taken = 0;
    for (int s = 0; s < steps; ++s) {
        long long left = total * (s + 1) / steps - taken;
        while (left > 0 && (nf < full.size() || nh < half.size())) {
            size_t full_units = 2 * (full.size() - nf);
            size_t half_units = half.size() - nh;
            bool take_full = nf < full.size() && left >= 2 &&
                (nh >= half.size() ||
                    std::uniform_int_distribution<size_t>(0, full_units + half_units - 1)(rng) < full_units);
            if (take_full) {
                plan[s].push_back(full[nf++]);
                left -= 2;
                taken += 2;
            } else if (nh < half.size()) {
                plan[s].push_back(half[nh++]);
                left -= 1;
                taken += 1;
            } else {
                break;
            }
        }
    }
    while (nf < full.size()) {
        plan[steps - 1].push_back(full[nf++]);
    }
    while (nh < half.size()) {
        plan[steps - 1].push_back(half[nh++]);
    }
    std::vector<int> units(steps, 0);
    for (int s = 0; s < steps; ++s) {
        for (const Chunk& c : plan[s]) {
            units[s] += c.pool == 0 ? 2 : 1;
        }
    }
    for (const Chunk& c : partial) {
        int best = -1;
        for (int s = steps - 1; s >= 0; --s) {
            if (units[s] >= 0 && (best < 0 || units[s] < units[best])) {
                best = s;
            }
        }
        if (best < 0) {
            best = steps - 1;
        }
        plan[best].push_back(c);
        units[best] = -1;
    }
    return plan;
}

struct Stream {
    int E = 0;
    int R = 0;
    int bern = 0;
    int steps = 0;
    int capacity = 0;
    std::vector<int> pool[3];  // local rows (h, E + r, t), as in train.cu
    std::vector<unsigned long long> known_table;
    TripleSet known{};
    std::mt19937 rng;  // train.cu Device::host.rng
    std::vector<std::vector<Chunk>> plan;
    int epoch = 0;
    int step = 0;  // next step of `epoch`
    bool scheduled = false;  // plan holds `epoch`'s schedule
    unsigned long long digest = 1469598103934665603ull;  // FNV-1a over every emitted int32
};

void mix(Stream& s, const int* values, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = static_cast<uint32_t>(values[i]);
        for (int b = 0; b < 4; ++b) {
            s.digest ^= (v >> (8 * b)) & 0xffu;
            s.digest *= 1099511628211ull;
        }
    }
}

void set_error(char* err, int err_len, const char* text) {
    if (err != nullptr && err_len > 0) {
        std::snprintf(err, static_cast<size_t>(err_len), "%s", text);
    }
}

}  // namespace

extern "C" {

// train_hrt / filter_hrt: int32 (h, r, t) rows with r in [0, R). filter_hrt is train-only (v2
// --filter / build_triple_set); used only when filter_on != 0. init_out receives the SoA UINT8
// table matching train.cu: data1 ((E+R) x pairs) then data2 ((E+R) x pairs), with dim = 2*pairs.
void* u11_stream_create(const int32_t* train_hrt, int64_t n_train, const int32_t* filter_hrt, int64_t n_filter,
    int32_t E, int32_t R, int32_t dim, int32_t bern, int32_t batch_size, int32_t seed, int32_t filter_on,
    int32_t init_spread, uint8_t* init_out, char* err, int32_t err_len) {
    if (bern <= 0 || bern > 8191) {
        set_error(err, err_len, "bern must be in [1, 8191]");
        return nullptr;
    }
    if (dim <= 0 || (dim & 1) != 0) {
        set_error(err, err_len, "dim must be positive and even (2 * pairs)");
        return nullptr;
    }
    if (n_train >= (int64_t{1} << 22)) {
        set_error(err, err_len, "pools of >= 2^22 triples use the team shuffle of train.cu, not ported");
        return nullptr;
    }
    if (static_cast<int64_t>(E) + R >= (int64_t{1} << 21)) {
        set_error(err, err_len, "--filter needs < 2^21 rows");
        return nullptr;
    }
    const int32_t pairs = dim / 2;
    const size_t rows = static_cast<size_t>(E + R);
    const size_t plane = rows * static_cast<size_t>(pairs);
    const size_t table = 2 * plane;
    if (table > (size_t{1} << 32)) {
        set_error(err, err_len, "tables above 2^32 bytes use the per-row generator of train.cu, not ported");
        return nullptr;
    }
    Stream* s = new Stream();
    s->E = E;
    s->R = R;
    s->bern = bern;
    s->pool[0].resize(static_cast<size_t>(n_train) * 3);
    for (int64_t i = 0; i < n_train; ++i) {
        s->pool[0][i * 3] = train_hrt[i * 3];
        s->pool[0][i * 3 + 1] = E + train_hrt[i * 3 + 1];
        s->pool[0][i * 3 + 2] = train_hrt[i * 3 + 2];
    }
    int sched_K = bern;
    int units_per_step = 2 * batch_size / std::max(sched_K, 1);
    long long sum_units = static_cast<long long>(chunk_count(static_cast<int>(n_train), sched_K)) * 2;
    s->steps = std::max(1, static_cast<int>((sum_units + units_per_step / 2) / units_per_step));
    s->capacity = (units_per_step + 8) * sched_K;

    // Same fill order as train.cu: serial mt19937 over data1 then data2 (FB15k < 2^32 bytes).
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> uniform(0, 255);
    for (size_t index = 0; index < table; ++index) {
        init_out[index] = static_cast<uint8_t>(uniform(rng));
    }
    // Entities only, both planes: window of init_spread around 128 (relations keep the full ring).
    if (init_spread > 0 && init_spread < 256) {
        for (int plane_i = 0; plane_i < 2; ++plane_i) {
            uint8_t* entities = init_out + static_cast<size_t>(plane_i) * plane;
            for (size_t index = 0; index < static_cast<size_t>(E) * static_cast<size_t>(pairs); ++index) {
                entities[index] = static_cast<uint8_t>(
                    128 - init_spread / 2 + ((entities[index] * init_spread) >> 8));
            }
        }
    }
    if (filter_on) {
        std::vector<unsigned long long> keys;
        keys.reserve(static_cast<size_t>(n_filter));
        for (int64_t i = 0; i < n_filter; ++i) {
            keys.push_back(triple_key(filter_hrt[i * 3], E + filter_hrt[i * 3 + 1], filter_hrt[i * 3 + 2]));
        }
        size_t cap = 1;
        while (cap < 2 * keys.size()) {
            cap *= 2;
        }
        s->known_table.assign(cap, kTripleSetEmpty);
        for (unsigned long long key : keys) {
            size_t i = triple_hash(key) & (cap - 1);
            while (s->known_table[i] != kTripleSetEmpty && s->known_table[i] != key) {
                i = (i + 1) & (cap - 1);
            }
            s->known_table[i] = key;
        }
        s->known = TripleSet{s->known_table.data(), static_cast<unsigned>(cap - 1)};
    }
    s->rng.seed(rng());
    return s;
}

int32_t u11_stream_steps(void* handle) {
    return static_cast<Stream*>(handle)->steps;
}

int32_t u11_stream_capacity(void* handle) {
    return static_cast<Stream*>(handle)->capacity;
}

uint64_t u11_stream_digest(void* handle) {
    return static_cast<Stream*>(handle)->digest;
}

// Next step: pos_out gets count (h, r, t) rows (r in [0, R)). neg_out is count x 2*bern: the bern
// shared entities of sample_local_bern (neg[i*bern + j] = e), duplicated into
// [e_0 .. e_{bern-1}, e_0 .. e_{bern-1}] so the engine scores tail (h, r, e) and head (e, r, t)
// from the same ids. Returns count, or -1 if a step exceeds the capacity. *epoch_out / *step_out
// report the step just produced.
int32_t u11_stream_next(void* handle, int32_t* pos_out, int32_t* neg_out, int32_t* epoch_out, int32_t* step_out) {
    Stream& s = *static_cast<Stream*>(handle);
    if (!s.scheduled) {
        s.plan = schedule_epoch(s.pool, s.bern, s.steps, s.rng);
        s.scheduled = true;
    }
    const std::vector<Chunk>& chunks = s.plan[s.step];
    int bern = s.bern;
    int Kneg = 2 * bern;
    int visible = s.E;
    std::uniform_int_distribution<int> entity(0, std::max(visible, 1) - 1);
    int count = 0;
    for (size_t c = 0; c < chunks.size(); ++c) {
        const Chunk& chunk = chunks[c];
        if (chunk.count < bern && c + 1 != chunks.size()) {
            return -2;
        }
        if (count + chunk.count > s.capacity) {
            return -1;
        }
        std::memcpy(pos_out + count * 3, s.pool[chunk.pool].data() + static_cast<size_t>(chunk.begin) * 3,
            chunk.count * 3 * sizeof(int));
        count += chunk.count;
    }
    // sample_local_bern, both sides enabled (one GPU owns every edge): bern entities e != h.
    // Each e corrupts both (e, r, t) and (h, r, e), redrawn up to 10 times while either corrupted
    // triple is a known train-only triple. The two output halves are the same ids.
    for (int i = 0; i < count; ++i) {
        int h = pos_out[i * 3];
        int r = pos_out[i * 3 + 1];
        int t = pos_out[i * 3 + 2];
        for (int j = 0; j < bern; ++j) {
            int e = h;
            for (int attempt = 0; attempt < 10; ++attempt) {
                e = entity(s.rng);
                if (e == h && visible > 1) {
                    e = (e + 1) % visible;
                }
                bool head_known = triple_set_contains(s.known, triple_key(e, r, t));
                bool tail_known = triple_set_contains(s.known, triple_key(h, r, e));
                if (!head_known && !tail_known) {
                    break;
                }
            }
            neg_out[static_cast<size_t>(i) * Kneg + j] = e;
            neg_out[static_cast<size_t>(i) * Kneg + bern + j] = e;
        }
    }
    for (int i = 0; i < count; ++i) {
        pos_out[i * 3 + 1] -= s.E;
    }
    mix(s, pos_out, static_cast<size_t>(count) * 3);
    mix(s, neg_out, static_cast<size_t>(count) * Kneg);
    *epoch_out = s.epoch;
    *step_out = s.step;
    if (++s.step == s.steps) {
        s.step = 0;
        ++s.epoch;
        s.scheduled = false;
    }
    return count;
}

void u11_stream_destroy(void* handle) {
    delete static_cast<Stream*>(handle);
}

}  // extern "C"
