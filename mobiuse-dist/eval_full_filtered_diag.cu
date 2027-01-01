// DIAGNOSTIC COPY of eval_full_filtered.cu (Task §Wikidata5M 质量诊断 / 基数与假负诊断).
// Scoring / filtering / Average formula unchanged. Extra prints: Head vs Tail Average metrics,
// answer-rank percentiles (P50/P90/P99), and optional per-query rank dump for cardinality scripts.
// Does not replace eval_full_filtered.
//
//   ./eval_full_filtered_diag --data /home/ltt/local/data/Wikidata5M --checkpoint ckpt.bin \
//       --split valid --gpus 1 --query-batch 32 [--dump-ranks ranks.tsv] [--train-entities]
// --train-entities: rank only over entities that appear in train, drop eval triples whose head or
// tail is absent from train, and treat pessimistic as the formal tie rule. Default remains full-entity.
//
// Build: make eval_full_filtered_diag

#include "mobius.cuh"

#include <cuda_runtime.h>
#include <omp.h>
#include <parallel/algorithm>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

// diag: Head/Tail + rank percentiles (see file header)

namespace {

void check_cuda(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(error));
        std::exit(1);
    }
}

std::vector<int> read_triples(const std::string& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(1);
    }
    size_t bytes = static_cast<size_t>(input.tellg());
    if (bytes % (3 * sizeof(int)) != 0) {
        std::fprintf(stderr, "%s is not a multiple of 3 int32\n", path.c_str());
        std::exit(1);
    }
    std::vector<int> triples(bytes / sizeof(int));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(triples.data()), static_cast<std::streamsize>(bytes));
    if (!input) {
        std::fprintf(stderr, "short read on %s\n", path.c_str());
        std::exit(1);
    }
    return triples;
}

// Known (anchor, relation) -> sorted other ends over all splits (same as eval_fb.cu).
struct Known {
    std::vector<uint64_t> keys;
    std::vector<int> other;
    std::pair<const int*, const int*> find(int anchor, int relation, int R) const {
        uint64_t key = static_cast<uint64_t>(anchor) * R + relation;
        auto lo = std::lower_bound(keys.begin(), keys.end(), key);
        auto hi = std::upper_bound(lo, keys.end(), key);
        return {other.data() + (lo - keys.begin()), other.data() + (hi - keys.begin())};
    }
};

Known build_known(const std::vector<const std::vector<int>*>& splits, int R, bool tail_side) {
    size_t total = 0;
    for (auto* s : splits) {
        total += s->size() / 3;
    }
    std::vector<std::pair<uint64_t, int>> pairs(total);
    size_t n = 0;
    for (auto* s : splits) {
        size_t count = s->size() / 3;
#pragma omp parallel for
        for (size_t i = 0; i < count; ++i) {
            int h = (*s)[i * 3];
            int r = (*s)[i * 3 + 1];
            int t = (*s)[i * 3 + 2];
            int anchor = tail_side ? h : t;
            pairs[n + i] = {static_cast<uint64_t>(anchor) * R + r, tail_side ? t : h};
        }
        n += count;
    }
    __gnu_parallel::sort(pairs.begin(), pairs.end());
    Known known;
    known.keys.resize(total);
    known.other.resize(total);
#pragma omp parallel for
    for (size_t i = 0; i < total; ++i) {
        known.keys[i] = pairs[i].first;
        known.other[i] = pairs[i].second;
    }
    return known;
}

struct Metrics {
    double rank = 0, rr = 0, h1 = 0, h3 = 0, h10 = 0;
    long long count = 0;
    void add(double r) {
        rank += r;
        rr += 1.0 / r;
        h1 += r <= 1.0;
        h3 += r <= 3.0;
        h10 += r <= 10.0;
        count += 1;
    }
    void print(const char* tag, const char* rule) const {
        double c = static_cast<double>(std::max(count, 1LL));
        std::printf("%s tie_rule=%s MR=%.3f MRR=%.4f HIT@10=%.4f HIT@3=%.4f HIT@1=%.4f (n=%lld)\n", tag, rule,
            rank / c, rr / c, h10 / c, h3 / c, h1 / c, count);
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::string data = "../data/Wikidata5M";
    std::string checkpoint;
    std::string split = "valid";
    std::string dump_ranks;  // optional TSV: h r t side avg_rank (side 0=tail, 1=head)
    long long max_triples = 0;  // 0 = all triples of the split
    int gpus = 1;
    int seed = 1;
    int query_batch = 32;
    bool train_entities = false;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        auto need = [&]() {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", key.c_str());
                std::exit(1);
            }
            return std::string(argv[++i]);
        };
        if (key == "--data") {
            data = need();
        } else if (key == "--checkpoint") {
            checkpoint = need();
        } else if (key == "--split") {
            split = need();
        } else if (key == "--max-triples") {
            max_triples = std::atoll(need().c_str());
        } else if (key == "--gpus") {
            gpus = std::atoi(need().c_str());
        } else if (key == "--seed") {
            seed = std::atoi(need().c_str());
        } else if (key == "--query-batch") {
            query_batch = std::atoi(need().c_str());
        } else if (key == "--dump-ranks") {
            dump_ranks = need();
        } else if (key == "--train-entities") {
            train_entities = true;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", key.c_str());
            return 1;
        }
    }
    if (checkpoint.empty() || gpus < 1 || query_batch < 1) {
        std::fprintf(stderr,
            "usage: eval_full_filtered_diag --checkpoint PATH --data DIR [--split valid|test] "
            "[--max-triples 0] [--gpus 1] [--seed 1] [--query-batch 32] [--dump-ranks PATH] "
            "[--train-entities]\n");
        return 1;
    }
    if (split != "valid" && split != "test") {
        std::fprintf(stderr, "--split must be valid or test, got %s\n", split.c_str());
        return 1;
    }

    auto begin = std::chrono::steady_clock::now();
    auto elapsed = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(); };

    std::ifstream meta(data + "/meta.txt");
    if (!meta) {
        std::fprintf(stderr, "cannot open %s/meta.txt (this tool needs the binary layout)\n", data.c_str());
        return 1;
    }
    long long meta_entities = 0, meta_relations = 0;
    meta >> meta_entities >> meta_relations;

    Checkpoint loaded = read_checkpoint(checkpoint);
    int rows = loaded.rows, pairs = loaded.pairs, E = loaded.entities, R = loaded.relations;
    unsigned k_alpha = loaded.k_alpha;
    const std::vector<uint8_t>& table = loaded.data;  // data1 (rows, pairs) then data2
    auto table_row = [&](int plane, int row) {
        return table.data() + (static_cast<size_t>(plane) * rows + row) * pairs;
    };
    if (E != meta_entities || R != meta_relations) {
        std::fprintf(stderr, "checkpoint has %d entities / %d relations, meta.txt has %lld / %lld\n", E, R,
            meta_entities, meta_relations);
        return 1;
    }
    std::printf("checkpoint=%s entities=%d relations=%d dim=%d k=%u (%.1fs)\n", checkpoint.c_str(), E, R, 2 * pairs,
        k_alpha, elapsed());
    std::fflush(stdout);

    std::vector<int> train = read_triples(data + "/train.bin");
    std::vector<int> valid = read_triples(data + "/valid.bin");
    std::vector<int> test = read_triples(data + "/test.bin");
    std::vector<char> candidate(static_cast<size_t>(E), train_entities ? 0 : 1);
    int n_cand = E;
    if (train_entities) {
        n_cand = 0;
        size_t n_train = train.size() / 3;
        for (size_t i = 0; i < n_train; ++i) {
            int h = train[i * 3];
            int t = train[i * 3 + 2];
            if (!candidate[static_cast<size_t>(h)]) {
                candidate[static_cast<size_t>(h)] = 1;
                ++n_cand;
            }
            if (!candidate[static_cast<size_t>(t)]) {
                candidate[static_cast<size_t>(t)] = 1;
                ++n_cand;
            }
        }
    }
    const std::vector<int>& split_triples = split == "valid" ? valid : test;
    std::vector<int> eval;
    eval.reserve(split_triples.size());
    long long split_total = static_cast<long long>(split_triples.size() / 3);
    long long dropped = 0;
    for (long long i = 0; i < split_total; ++i) {
        int h = split_triples[static_cast<size_t>(i) * 3];
        int r = split_triples[static_cast<size_t>(i) * 3 + 1];
        int t = split_triples[static_cast<size_t>(i) * 3 + 2];
        if (train_entities && (!candidate[static_cast<size_t>(h)] || !candidate[static_cast<size_t>(t)])) {
            ++dropped;
            continue;
        }
        eval.push_back(h);
        eval.push_back(r);
        eval.push_back(t);
    }
    std::vector<const std::vector<int>*> all{&train, &valid, &test};
    Known known_tails = build_known(all, R, true);   // (h, r) -> tails
    Known known_heads = build_known(all, R, false);  // (t, r) -> heads
    std::printf("filter sets built from train+valid+test triples=%zu (%.1fs)\n",
        (train.size() + valid.size() + test.size()) / 3, elapsed());
    std::fflush(stdout);

    long long total = static_cast<long long>(eval.size() / 3);
    std::vector<long long> order(total);
    std::iota(order.begin(), order.end(), 0);
    if (max_triples > 0 && max_triples < total) {
        std::shuffle(order.begin(), order.end(), std::mt19937_64(seed));
        order.resize(static_cast<size_t>(max_triples));
        std::sort(order.begin(), order.end());
    }
    long long count = static_cast<long long>(order.size());
    if (train_entities) {
        std::printf("train_entity_filtered split=%s triples=%lld / %lld dropped=%lld candidates=%d / %d "
                    "gpus=%d query_batch=%d tie_rule=pessimistic (%.1fs)\n",
            split.c_str(), count, split_total, dropped, n_cand, E, gpus, query_batch, elapsed());
    } else {
        std::printf("full_entity_filtered split=%s triples=%lld / %lld entities=%d gpus=%d query_batch=%d (%.1fs)\n",
            split.c_str(), count, total, E, gpus, query_batch, elapsed());
    }
    std::fflush(stdout);

    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (gpus > device_count) {
        std::fprintf(stderr, "--gpus %d exceeds visible devices %d\n", gpus, device_count);
        return 1;
    }

    std::vector<int> shard_begin(gpus), shard_count(gpus);
    for (int g = 0; g < gpus; ++g) {
        shard_begin[g] = static_cast<int>(static_cast<long long>(E) * g / gpus);
        int end = static_cast<int>(static_cast<long long>(E) * (g + 1) / gpus);
        shard_count[g] = end - shard_begin[g];
    }

    // side 0 = tail prediction, side 1 = head prediction.
    std::vector<std::vector<long long>> lt(2, std::vector<long long>(static_cast<size_t>(count), 0));
    std::vector<std::vector<long long>> eq(2, std::vector<long long>(static_cast<size_t>(count), 0));
    std::vector<std::vector<long long>> lt_raw(2, std::vector<long long>(static_cast<size_t>(count), 0));
    std::vector<std::vector<int32_t>> pos_dist(2, std::vector<int32_t>(static_cast<size_t>(count), 0));
    std::vector<long long> filtered_out(2, 0);

    omp_set_dynamic(0);
#pragma omp parallel num_threads(gpus)
    {
        int g = omp_get_thread_num();
        check_cuda(cudaSetDevice(g), "cudaSetDevice");
        int begin_e = shard_begin[g];
        int n_e = shard_count[g];
        long long my_filtered[2] = {0, 0};

        // Entity shard: contiguous B1 | B2 planes for this GPU's entity range.
        size_t plane_bytes = static_cast<size_t>(n_e) * pairs;
        uint8_t* dev_ent = nullptr;
        check_cuda(cudaMalloc(&dev_ent, 2 * plane_bytes), "dev ent shard");
        for (int plane = 0; plane < 2; ++plane) {
            check_cuda(cudaMemcpy(dev_ent + plane * plane_bytes, table_row(plane, begin_e), plane_bytes,
                           cudaMemcpyHostToDevice),
                "ent H2D");
        }

        // Query anchors A1 | A2 for a batch; distances (query_batch, n_e).
        size_t a_plane = static_cast<size_t>(query_batch) * pairs;
        size_t a_bytes = 2 * a_plane;
        size_t d_cells = static_cast<size_t>(query_batch) * static_cast<size_t>(n_e);
        uint8_t *host_a = nullptr, *dev_a = nullptr;
        int32_t *host_d = nullptr, *dev_d = nullptr;
        check_cuda(cudaMallocHost(&host_a, a_bytes), "pinned a");
        check_cuda(cudaMallocHost(&host_d, d_cells * sizeof(int32_t)), "pinned d");
        check_cuda(cudaMalloc(&dev_a, a_bytes), "dev a");
        check_cuda(cudaMalloc(&dev_d, d_cells * sizeof(int32_t)), "dev d");
        cudaStream_t stream;
        check_cuda(cudaStreamCreate(&stream), "stream");

        for (int side = 0; side < 2; ++side) {
            for (long long base = 0; base < count; base += query_batch) {
                int n = static_cast<int>(std::min<long long>(query_batch, count - base));

                // Query vectors: tail side scores f(h+r, e), head side scores f(e, t-r).
                for (int i = 0; i < n; ++i) {
                    const int* tr = eval.data() + static_cast<size_t>(order[base + i]) * 3;
                    for (int plane = 0; plane < 2; ++plane) {
                        const uint8_t* h = table_row(plane, tr[0]);
                        const uint8_t* r = table_row(plane, E + tr[1]);
                        const uint8_t* t = table_row(plane, tr[2]);
                        uint8_t* a = host_a + plane * a_plane + static_cast<size_t>(i) * pairs;
                        for (int d = 0; d < pairs; ++d) {
                            a[d] = side == 0 ? static_cast<uint8_t>(h[d] + r[d]) : static_cast<uint8_t>(t[d] - r[d]);
                        }
                    }
                }
                check_cuda(cudaMemcpyAsync(dev_a, host_a, a_bytes, cudaMemcpyHostToDevice, stream), "a H2D");
                mobius_cdist(dev_a, dev_a + a_plane, n, dev_ent, dev_ent + plane_bytes, n_e, pairs, k_alpha, side == 1,
                    dev_d, n_e, stream);
                check_cuda(cudaMemcpyAsync(host_d, dev_d, static_cast<size_t>(n) * n_e * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream),
                    "d D2H");
                check_cuda(cudaStreamSynchronize(stream), "sync");

                // Phase 1: the shard that owns the answer publishes its distance.
                for (int i = 0; i < n; ++i) {
                    const int* tr = eval.data() + static_cast<size_t>(order[base + i]) * 3;
                    int answer = side == 0 ? tr[2] : tr[0];
                    if (answer >= begin_e && answer < begin_e + n_e) {
                        pos_dist[side][base + i] = host_d[static_cast<size_t>(i) * n_e + (answer - begin_e)];
                    }
                }
#pragma omp barrier

                // Phase 2: count candidates in this shard, then subtract known-true ones.
                for (int i = 0; i < n; ++i) {
                    const int* tr = eval.data() + static_cast<size_t>(order[base + i]) * 3;
                    int answer = side == 0 ? tr[2] : tr[0];
                    int anchor = side == 0 ? tr[0] : tr[2];
                    int relation = tr[1];
                    int32_t pos = pos_dist[side][base + i];
                    const int32_t* row = host_d + static_cast<size_t>(i) * n_e;
                    long long below = 0;
                    long long equal = 0;
                    for (int j = 0; j < n_e; ++j) {
                        if (!candidate[static_cast<size_t>(begin_e + j)]) {
                            continue;
                        }
                        int32_t v = row[j];
                        below += v < pos;
                        equal += v == pos;
                    }
                    long long raw_below = below;
                    bool owns_answer = answer >= begin_e && answer < begin_e + n_e;
                    if (owns_answer) {
                        --equal;  // the answer itself
                    }
                    const Known& known = side == 0 ? known_tails : known_heads;
                    auto range = known.find(anchor, relation, R);
                    long long removed = 0;
                    for (const int* p = range.first; p != range.second; ++p) {
                        int e = *p;
                        if (e == answer || e < begin_e || e >= begin_e + n_e ||
                            !candidate[static_cast<size_t>(e)]) {
                            continue;
                        }
                        int32_t v = row[e - begin_e];
                        if (v < pos) {
                            --below;
                            ++removed;
                        } else if (v == pos) {
                            --equal;
                            ++removed;
                        }
                    }
                    my_filtered[side] += removed;
#pragma omp atomic
                    lt[side][base + i] += below;
#pragma omp atomic
                    eq[side][base + i] += equal;
#pragma omp atomic
                    lt_raw[side][base + i] += raw_below;
                }
#pragma omp barrier

                if (g == 0 && (base / query_batch) % 20 == 0) {
                    std::printf("  side=%d %lld/%lld (%.1fs)\n", side, base, count, elapsed());
                    std::fflush(stdout);
                }
            }
        }
        for (int side = 0; side < 2; ++side) {
#pragma omp atomic
            filtered_out[side] += my_filtered[side];
        }

        cudaFree(dev_ent);
        cudaFree(dev_a);
        cudaFree(dev_d);
        cudaFreeHost(host_a);
        cudaFreeHost(host_d);
        cudaStreamDestroy(stream);
    }

    Metrics optimistic, pessimistic, average, unfiltered;
    Metrics average_tail, average_head, pessimistic_tail, pessimistic_head;
    std::vector<double> ranks_all;
    std::vector<double> ranks_tail;
    std::vector<double> ranks_head;
    ranks_all.reserve(static_cast<size_t>(count) * 2);
    ranks_tail.reserve(static_cast<size_t>(count));
    ranks_head.reserve(static_cast<size_t>(count));
    long long tie_queries = 0;
    long long tie_mass = 0;
    for (long long i = 0; i < count; ++i) {
        for (int side = 0; side < 2; ++side) {
            double below = static_cast<double>(lt[side][i]);
            double equal = static_cast<double>(eq[side][i]);
            double avg_rank = 1.0 + below + equal / 2.0;
            double pess_rank = 1.0 + below + equal;
            double report_rank = train_entities ? pess_rank : avg_rank;
            optimistic.add(1.0 + below);
            pessimistic.add(pess_rank);
            average.add(avg_rank);
            unfiltered.add(1.0 + static_cast<double>(lt_raw[side][i]));
            ranks_all.push_back(report_rank);
            if (side == 0) {
                average_tail.add(avg_rank);
                pessimistic_tail.add(pess_rank);
                ranks_tail.push_back(report_rank);
            } else {
                average_head.add(avg_rank);
                pessimistic_head.add(pess_rank);
                ranks_head.push_back(report_rank);
            }
            tie_queries += equal > 0;
            tie_mass += eq[side][i];
        }
    }
    auto percentile = [](std::vector<double>& v, double p) {
        if (v.empty()) {
            return 0.0;
        }
        std::sort(v.begin(), v.end());
        double idx = p * (v.size() - 1);
        size_t lo = static_cast<size_t>(idx);
        size_t hi = std::min(lo + 1, v.size() - 1);
        double frac = idx - lo;
        return v[lo] * (1.0 - frac) + v[hi] * frac;
    };
    auto print_pct = [&](const char* tag, std::vector<double> v) {
        double p50 = percentile(v, 0.50);
        double p90 = percentile(v, 0.90);
        double p99 = percentile(v, 0.99);
        std::printf("%s answer_rank_%s P50=%.3f P90=%.3f P99=%.3f (n=%zu)\n", tag,
            train_entities ? "pessimistic" : "avg", p50, p90, p99, v.size());
    };

    double seconds = elapsed();
    std::printf("eval_total_time_sec=%.3f\n", seconds);
    std::printf("tie_queries=%lld / %lld tie_mass=%lld filtered_out_tail=%lld filtered_out_head=%lld\n", tie_queries,
        count * 2, tie_mass, filtered_out[0], filtered_out[1]);
    // Default formal metric remains Average. --train-entities reports pessimistic first.
    if (train_entities) {
        pessimistic.print(split.c_str(), "pessimistic");
        pessimistic_tail.print((std::string(split) + "_tail").c_str(), "pessimistic");
        pessimistic_head.print((std::string(split) + "_head").c_str(), "pessimistic");
    } else {
        average.print(split.c_str(), "average");
        average_tail.print((std::string(split) + "_tail").c_str(), "average");
        average_head.print((std::string(split) + "_head").c_str(), "average");
    }
    print_pct((std::string(split) + "_all").c_str(), ranks_all);
    print_pct((std::string(split) + "_tail").c_str(), ranks_tail);
    print_pct((std::string(split) + "_head").c_str(), ranks_head);
    optimistic.print(split.c_str(), "optimistic");
    if (!train_entities) {
        pessimistic.print(split.c_str(), "pessimistic");
    } else {
        average.print(split.c_str(), "average");
    }
    unfiltered.print(split.c_str(), "unfiltered_optimistic");
    if (!dump_ranks.empty()) {
        std::ofstream out(dump_ranks);
        if (!out) {
            std::fprintf(stderr, "cannot write --dump-ranks %s\n", dump_ranks.c_str());
            return 1;
        }
        out << "h\tr\tt\tside\t" << (train_entities ? "pess_rank" : "avg_rank") << "\n";
        for (long long i = 0; i < count; ++i) {
            long long ti = order[static_cast<size_t>(i)];
            int h = eval[static_cast<size_t>(ti) * 3];
            int r = eval[static_cast<size_t>(ti) * 3 + 1];
            int t = eval[static_cast<size_t>(ti) * 3 + 2];
            for (int side = 0; side < 2; ++side) {
                double below = static_cast<double>(lt[side][static_cast<size_t>(i)]);
                double equal = static_cast<double>(eq[side][static_cast<size_t>(i)]);
                double rank = train_entities ? (1.0 + below + equal) : (1.0 + below + equal / 2.0);
                out << h << '\t' << r << '\t' << t << '\t' << side << '\t' << rank << '\n';
            }
        }
        std::printf("wrote dump_ranks=%s rows=%lld\n", dump_ranks.c_str(), count * 2);
    }
    std::fflush(stdout);
    return 0;
}
