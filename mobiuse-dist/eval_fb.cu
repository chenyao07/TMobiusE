// Link-prediction eval of a gathered mobiuse-dist checkpoint on a meta.txt + *.bin dataset (full
// Freebase, Wikidata5M), DGL-KE protocols.
//
//   ./eval_fb_bin --data ../data/Freebase --checkpoint /path/ckpt.bin [--max-triples N] [--gpus 4]
//   ./eval_fb_bin ... --sample-plan path/to/b2_sample_plan.bin   # B2: fixed order+negs from FP16 eval
//
// The test triples are shuffled (--seed) and cut into chunks of --chunk (1000) triples; every
// chunk shares --neg (1000) entities drawn uniformly from all entities, for head and for tail
// corruption, like DGL-KE's EvalSampler (batch_size_eval = neg_chunk_size = 1000):
// With --sample-plan (B2SMPAN1 .bin from fp16/b2_eval_fb_fp16.py --save-sample-plan), order and
// per-chunk negatives are fixed; --seed/--max-triples shuffle is skipped. Default path unchanged.
//   uniform_filtered  1000 uniform negatives, corrupted triples that are in train/valid/test are
//                     dropped (dglke_train --neg_sample_size_eval 1000, the examples/freebase setup)
//   paper             the same 1000 uniform negatives plus the chunk's other 999 heads (tails),
//                     i.e. degree-proportional ones, unfiltered (--neg_deg_sample_eval; SIGIR'20
//                     sec. 5.3: 1000 uniform + 1000 degree-based, no filtering)
// rank = 1 + #{negatives with dist <= dist of the positive} (DGL-KE counts score >= positive), and
// MR / MRR / HITS@k average over both corrupted sides.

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
#include <vector>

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
    size_t bytes = input.tellg();
    std::vector<int> triples(bytes / sizeof(int));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(triples.data()), bytes);
    return triples;
}

// Known (anchor, relation) -> sorted other ends, over all splits.
struct Known {
    std::vector<uint64_t> keys;  // anchor * R + relation, sorted
    std::vector<int> other;
    // [first, last) of the other ends of (anchor, relation).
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
    void merge(const Metrics& o) {
        rank += o.rank;
        rr += o.rr;
        h1 += o.h1;
        h3 += o.h3;
        h10 += o.h10;
        count += o.count;
    }
    void print(const char* name) const {
        double c = static_cast<double>(std::max(count, 1LL));
        std::printf("%s: MR=%.3f MRR=%.4f HIT@1=%.4f HIT@3=%.4f HIT@10=%.4f (ranks=%lld)\n", name, rank / c, rr / c,
            h1 / c, h3 / c, h10 / c, count);
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::string data = "../data/Freebase";
    std::string checkpoint;
    std::string split = "test";
    long long max_triples = 0;
    int gpus = 4;
    int chunk = 1000;
    int neg = 1000;
    int seed = 1;
    std::string sample_plan;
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
        } else if (key == "--chunk") {
            chunk = std::atoi(need().c_str());
        } else if (key == "--neg") {
            neg = std::atoi(need().c_str());
        } else if (key == "--seed") {
            seed = std::atoi(need().c_str());
        } else if (key == "--sample-plan") {
            sample_plan = need();
        } else {
            std::fprintf(stderr, "unknown argument %s\n", key.c_str());
            return 1;
        }
    }
    auto begin = std::chrono::steady_clock::now();
    auto elapsed = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(); };

    Checkpoint loaded = read_checkpoint(checkpoint);
    int rows = loaded.rows, pairs = loaded.pairs, E = loaded.entities, R = loaded.relations;
    unsigned k_alpha = loaded.k_alpha;
    const std::vector<uint8_t>& table = loaded.data;  // data1 (rows, pairs) then data2 (rows, pairs)
    auto table_row = [&](int plane, int row) {
        return table.data() + (static_cast<size_t>(plane) * rows + row) * pairs;
    };
    std::printf("checkpoint %s entities=%d relations=%d dim=%d k=%u (%.0fs)\n", checkpoint.c_str(), E, R, 2 * pairs,
        k_alpha, elapsed());
    std::fflush(stdout);

    std::vector<int> train = read_triples(data + "/train.bin");
    std::vector<int> valid = read_triples(data + "/valid.bin");
    std::vector<int> test = read_triples(data + "/test.bin");
    Known known_tail = build_known({&train, &valid, &test}, R, true);
    Known known_head = build_known({&train, &valid, &test}, R, false);
    train.clear();
    train.shrink_to_fit();
    const std::vector<int>& eval = split == "valid" ? valid : test;
    long long total = static_cast<long long>(eval.size() / 3);
    std::vector<long long> order;
    std::vector<int> plan_negs;  // row-major [chunks, neg] when --sample-plan is set
    bool use_plan = !sample_plan.empty();
    if (use_plan) {
        std::ifstream in(sample_plan, std::ios::binary);
        if (!in) {
            std::fprintf(stderr, "cannot open --sample-plan %s\n", sample_plan.c_str());
            return 1;
        }
        char magic[8];
        in.read(magic, 8);
        if (in.gcount() != 8 || std::memcmp(magic, "B2SMPAN1", 8) != 0) {
            std::fprintf(stderr, "bad --sample-plan magic (need B2SMPAN1 from b2_eval_fb_fp16.py)\n");
            return 1;
        }
        long long plan_seed = 0;
        int plan_chunk = 0, plan_neg = 0, plan_chunks = 0;
        long long n_triples = 0;
        in.read(reinterpret_cast<char*>(&plan_seed), sizeof(plan_seed));
        in.read(reinterpret_cast<char*>(&plan_chunk), sizeof(plan_chunk));
        in.read(reinterpret_cast<char*>(&plan_neg), sizeof(plan_neg));
        in.read(reinterpret_cast<char*>(&n_triples), sizeof(n_triples));
        in.read(reinterpret_cast<char*>(&plan_chunks), sizeof(plan_chunks));
        if (!in || n_triples <= 0 || plan_chunk <= 0 || plan_neg <= 0 || plan_chunks <= 0) {
            std::fprintf(stderr, "truncated --sample-plan header\n");
            return 1;
        }
        chunk = plan_chunk;
        neg = plan_neg;
        order.resize(static_cast<size_t>(n_triples));
        in.read(reinterpret_cast<char*>(order.data()), static_cast<std::streamsize>(n_triples * sizeof(long long)));
        plan_negs.resize(static_cast<size_t>(plan_chunks) * static_cast<size_t>(neg));
        in.read(reinterpret_cast<char*>(plan_negs.data()),
            static_cast<std::streamsize>(plan_negs.size() * sizeof(int)));
        if (!in) {
            std::fprintf(stderr, "truncated --sample-plan body\n");
            return 1;
        }
        for (long long idx : order) {
            if (idx < 0 || idx >= total) {
                std::fprintf(stderr, "sample-plan order index %lld out of range [0,%lld)\n", idx, total);
                return 1;
            }
        }
        std::printf("sample-plan %s seed=%lld triples=%lld chunks=%d chunk=%d neg=%d\n", sample_plan.c_str(),
            plan_seed, n_triples, plan_chunks, chunk, neg);
    } else {
        order.resize(static_cast<size_t>(total));
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), std::mt19937_64(seed));
        if (max_triples > 0 && max_triples < total) {
            order.resize(static_cast<size_t>(max_triples));
        }
    }
    long long count = static_cast<long long>(order.size());
    int chunks = static_cast<int>((count + chunk - 1) / chunk);
    if (use_plan && static_cast<int>(plan_negs.size() / static_cast<size_t>(neg)) < chunks) {
        std::fprintf(stderr, "sample-plan has fewer chunk rows than needed (%d < %d)\n",
            static_cast<int>(plan_negs.size() / static_cast<size_t>(neg)), chunks);
        return 1;
    }
    std::printf("eval split=%s triples=%lld chunks=%d chunk=%d neg=%d gpus=%d (known built %.0fs)\n", split.c_str(), count,
        chunks, chunk, neg, gpus, elapsed());
    std::fflush(stdout);

    int cols = chunk + neg;
    // Existing paper / uniform_filtered ranks use dist <= pos (pessimistic). Also accumulate
    // optimistic (dist < pos only) and average (1 + lt + eq/2), matching eval_bin tie rules.
    std::vector<Metrics> filtered(gpus), filtered_opt(gpus), filtered_avg(gpus);
    std::vector<Metrics> paper(gpus), paper_strict(gpus), paper_avg(gpus), paper_nocopy(gpus);
    std::vector<double> answer_copies(gpus, 0.0), other_ties(gpus, 0.0);
    omp_set_nested(1);
#pragma omp parallel num_threads(gpus)
    {
        int g = omp_get_thread_num();
        check_cuda(cudaSetDevice(g), "cudaSetDevice");
        // Per side: A = A1 (chunk, pairs) | A2 (chunk, pairs), B = B1 (cols, pairs) | B2 (cols, pairs).
        size_t a_plane = static_cast<size_t>(chunk) * pairs;
        size_t b_plane = static_cast<size_t>(cols) * pairs;
        size_t a_bytes = 2 * a_plane;
        size_t b_bytes = 2 * b_plane;
        uint8_t *host_a = nullptr, *host_b = nullptr, *dev_a = nullptr, *dev_b = nullptr;
        int32_t *host_d = nullptr, *dev_d = nullptr;
        size_t d_cells = static_cast<size_t>(chunk) * cols;
        check_cuda(cudaMallocHost(&host_a, 2 * a_bytes), "pinned a");
        check_cuda(cudaMallocHost(&host_b, 2 * b_bytes), "pinned b");
        check_cuda(cudaMallocHost(&host_d, 2 * d_cells * sizeof(int32_t)), "pinned d");
        check_cuda(cudaMalloc(&dev_a, 2 * a_bytes), "dev a");
        check_cuda(cudaMalloc(&dev_b, 2 * b_bytes), "dev b");
        check_cuda(cudaMalloc(&dev_d, 2 * d_cells * sizeof(int32_t)), "dev d");
        cudaStream_t stream;
        check_cuda(cudaStreamCreate(&stream), "stream");
        std::mt19937_64 rng(seed * 7919 + g);
        std::uniform_int_distribution<int> entity(0, E - 1);
        std::vector<int> negs(neg);
        std::vector<std::pair<int, int>> sorted(neg);
        std::vector<char> drop(static_cast<size_t>(chunk) * neg);
        for (int c = g; c < chunks; c += gpus) {
            int first = c * chunk;
            int n = static_cast<int>(std::min<long long>(chunk, count - first));
            if (use_plan) {
                const int* row = plan_negs.data() + static_cast<size_t>(c) * static_cast<size_t>(neg);
                for (int j = 0; j < neg; ++j) {
                    negs[j] = row[j];
                    sorted[j] = {negs[j], j};
                }
            } else {
                for (int j = 0; j < neg; ++j) {
                    negs[j] = entity(rng);
                    sorted[j] = {negs[j], j};
                }
            }
            std::sort(sorted.begin(), sorted.end());
            // side 0: tail corruption, A = H + R, B = [T_chunk | negs]
            // side 1: head corruption, A = T - R, B = [H_chunk | negs], dist(B_j, A_i)
            for (int side = 0; side < 2; ++side) {
                uint8_t* A = host_a + side * a_bytes;
                uint8_t* B = host_b + side * b_bytes;
#pragma omp parallel for num_threads(8)
                for (int i = 0; i < n; ++i) {
                    const int* tr = eval.data() + static_cast<size_t>(order[first + i]) * 3;
                    for (int plane = 0; plane < 2; ++plane) {
                        const uint8_t* h = table_row(plane, tr[0]);
                        const uint8_t* r = table_row(plane, E + tr[1]);
                        const uint8_t* t = table_row(plane, tr[2]);
                        uint8_t* a = A + plane * a_plane + static_cast<size_t>(i) * pairs;
                        for (int d = 0; d < pairs; ++d) {
                            a[d] = side == 0 ? static_cast<uint8_t>(h[d] + r[d]) : static_cast<uint8_t>(t[d] - r[d]);
                        }
                        std::memcpy(B + plane * b_plane + static_cast<size_t>(i) * pairs, side == 0 ? t : h, pairs);
                    }
                }
#pragma omp parallel for num_threads(8)
                for (int j = 0; j < neg; ++j) {
                    for (int plane = 0; plane < 2; ++plane) {
                        std::memcpy(B + plane * b_plane + static_cast<size_t>(chunk + j) * pairs, table_row(plane, negs[j]),
                            pairs);
                    }
                }
                for (int plane = 0; plane < 2; ++plane) {
                    std::memset(B + plane * b_plane + static_cast<size_t>(n) * pairs, 0,
                        static_cast<size_t>(chunk - n) * pairs);
                }
                uint8_t* dA = dev_a + side * a_bytes;
                uint8_t* dB = dev_b + side * b_bytes;
                check_cuda(cudaMemcpyAsync(dA, A, a_bytes, cudaMemcpyHostToDevice, stream), "a H2D");
                check_cuda(cudaMemcpyAsync(dB, B, b_bytes, cudaMemcpyHostToDevice, stream), "b H2D");
                mobius_cdist(dA, dA + a_plane, n, dB, dB + b_plane, cols, pairs, k_alpha, side == 1,
                    dev_d + side * d_cells, cols, stream);
                check_cuda(cudaMemcpyAsync(host_d + side * d_cells, dev_d + side * d_cells,
                               static_cast<size_t>(n) * cols * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "d D2H");
            }
            check_cuda(cudaStreamSynchronize(stream), "sync");
            for (int side = 0; side < 2; ++side) {
                const Known& known = side == 0 ? known_tail : known_head;
                const int32_t* D = host_d + side * d_cells;
                int answer_column = side == 0 ? 2 : 0;
                double f_rank = 0, f_rr = 0, f_h1 = 0, f_h3 = 0, f_h10 = 0;
                double fo_rank = 0, fo_rr = 0, fo_h1 = 0, fo_h3 = 0, fo_h10 = 0;
                double fa_rank = 0, fa_rr = 0, fa_h1 = 0, fa_h3 = 0, fa_h10 = 0;
                double p_rank = 0, p_rr = 0, p_h1 = 0, p_h3 = 0, p_h10 = 0;
                double s_rank = 0, s_rr = 0, s_h1 = 0, s_h3 = 0, s_h10 = 0;
                double pa_rank = 0, pa_rr = 0, pa_h1 = 0, pa_h3 = 0, pa_h10 = 0;
                double c_rank = 0, c_rr = 0, c_h1 = 0, c_h3 = 0, c_h10 = 0;
                double same = 0, ties = 0;
#pragma omp parallel for num_threads(8) reduction(+ : f_rank, f_rr, f_h1, f_h3, f_h10, fo_rank, fo_rr, fo_h1, fo_h3, \
        fo_h10, fa_rank, fa_rr, fa_h1, fa_h3, fa_h10, p_rank, p_rr, p_h1, p_h3, p_h10, s_rank, s_rr, s_h1, s_h3, \
        s_h10, pa_rank, pa_rr, pa_h1, pa_h3, pa_h10, same, ties, c_rank, c_rr, c_h1, c_h3, c_h10)
                for (int i = 0; i < n; ++i) {
                    const int* tr = eval.data() + static_cast<size_t>(order[first + i]) * 3;
                    int anchor = side == 0 ? tr[0] : tr[2];
                    char* dr = drop.data() + static_cast<size_t>(i) * neg;
                    std::memset(dr, 0, neg);
                    auto range = known.find(anchor, tr[1], R);
                    long long span = range.second - range.first;
                    if (span <= neg) {
                        for (const int* p = range.first; p != range.second; ++p) {
                            auto it = std::lower_bound(sorted.begin(), sorted.end(), std::make_pair(*p, -1));
                            for (; it != sorted.end() && it->first == *p; ++it) {
                                dr[it->second] = 1;
                            }
                        }
                    } else {
                        for (int j = 0; j < neg; ++j) {
                            dr[j] = std::binary_search(range.first, range.second, negs[j]);
                        }
                    }
                    const int32_t* row = D + static_cast<size_t>(i) * cols;
                    int32_t pos = row[i];
                    long long uf_le = 0, uf_lt = 0, uf_eq = 0;
                    long long p_le = 0, p_lt = 0, p_eq = 0, copies = 0;
                    for (int j = 0; j < neg; ++j) {
                        int32_t d = row[chunk + j];
                        bool copy = negs[j] == tr[answer_column];
                        if (d < pos) {
                            ++p_lt;
                            if (!dr[j]) {
                                ++uf_lt;
                            }
                        } else if (d == pos) {
                            ++p_eq;
                            if (!dr[j]) {
                                ++uf_eq;
                            }
                            ties += !copy;
                        }
                        if (d <= pos) {
                            ++p_le;
                            if (!dr[j]) {
                                ++uf_le;
                            }
                        }
                        copies += copy;
                    }
                    for (int j = 0; j < n; ++j) {
                        if (j == i) {
                            continue;
                        }
                        int32_t d = row[j];
                        bool copy = eval[static_cast<size_t>(order[first + j]) * 3 + answer_column] == tr[answer_column];
                        same += copy;
                        copies += copy;
                        if (d < pos) {
                            ++p_lt;
                        } else if (d == pos) {
                            ++p_eq;
                            ties += !copy;
                        }
                        if (d <= pos) {
                            ++p_le;
                        }
                    }
                    long long rf = 1 + uf_le;
                    long long rfo = 1 + uf_lt;
                    double rfa = 1.0 + static_cast<double>(uf_lt) + 0.5 * static_cast<double>(uf_eq);
                    long long rp = 1 + p_le;
                    long long rs = 1 + p_lt;
                    double rpa = 1.0 + static_cast<double>(p_lt) + 0.5 * static_cast<double>(p_eq);
                    long long rc = rp - copies;  // a copy of the answer entity is the positive triple itself
                    f_rank += rf;
                    f_rr += 1.0 / rf;
                    f_h1 += rf <= 1;
                    f_h3 += rf <= 3;
                    f_h10 += rf <= 10;
                    fo_rank += rfo;
                    fo_rr += 1.0 / rfo;
                    fo_h1 += rfo <= 1;
                    fo_h3 += rfo <= 3;
                    fo_h10 += rfo <= 10;
                    fa_rank += rfa;
                    fa_rr += 1.0 / rfa;
                    fa_h1 += rfa <= 1.0;
                    fa_h3 += rfa <= 3.0;
                    fa_h10 += rfa <= 10.0;
                    p_rank += rp;
                    p_rr += 1.0 / rp;
                    p_h1 += rp <= 1;
                    p_h3 += rp <= 3;
                    p_h10 += rp <= 10;
                    s_rank += rs;
                    s_rr += 1.0 / rs;
                    s_h1 += rs <= 1;
                    s_h3 += rs <= 3;
                    s_h10 += rs <= 10;
                    pa_rank += rpa;
                    pa_rr += 1.0 / rpa;
                    pa_h1 += rpa <= 1.0;
                    pa_h3 += rpa <= 3.0;
                    pa_h10 += rpa <= 10.0;
                    c_rank += rc;
                    c_rr += 1.0 / rc;
                    c_h1 += rc <= 1;
                    c_h3 += rc <= 3;
                    c_h10 += rc <= 10;
                }
                filtered[g].merge({f_rank, f_rr, f_h1, f_h3, f_h10, n});
                filtered_opt[g].merge({fo_rank, fo_rr, fo_h1, fo_h3, fo_h10, n});
                filtered_avg[g].merge({fa_rank, fa_rr, fa_h1, fa_h3, fa_h10, n});
                paper[g].merge({p_rank, p_rr, p_h1, p_h3, p_h10, n});
                paper_strict[g].merge({s_rank, s_rr, s_h1, s_h3, s_h10, n});
                paper_avg[g].merge({pa_rank, pa_rr, pa_h1, pa_h3, pa_h10, n});
                paper_nocopy[g].merge({c_rank, c_rr, c_h1, c_h3, c_h10, n});
                answer_copies[g] += same;
                other_ties[g] += ties;
            }
            if (g == 0 && (c / gpus) % 2000 == 0) {
                std::printf("  chunk %d/%d (%.0fs)\n", c, chunks, elapsed());
                std::fflush(stdout);
            }
        }
        cudaFreeHost(host_a);
        cudaFreeHost(host_b);
        cudaFreeHost(host_d);
        cudaFree(dev_a);
        cudaFree(dev_b);
        cudaFree(dev_d);
        cudaStreamDestroy(stream);
    }
    Metrics f, fo, fa, p, s, pa, nc;
    double copies = 0, ties = 0;
    for (int g = 0; g < gpus; ++g) {
        f.merge(filtered[g]);
        fo.merge(filtered_opt[g]);
        fa.merge(filtered_avg[g]);
        p.merge(paper[g]);
        s.merge(paper_strict[g]);
        pa.merge(paper_avg[g]);
        nc.merge(paper_nocopy[g]);
        copies += answer_copies[g];
        ties += other_ties[g];
    }
    // Default lines keep the historical pessimistic (<=) numbers for freeze/compare.
    f.print("uniform_filtered (dglke --neg_sample_size_eval 1000)");
    fo.print("uniform_filtered tie_rule=optimistic");
    fa.print("uniform_filtered tie_rule=average");
    p.print("paper (1000 uniform + chunk entities, unfiltered)");
    s.print("paper tie_rule=optimistic (paper_strict: only strictly closer negatives)");
    pa.print("paper tie_rule=average");
    // Diagnostics: the paper rank counts negatives at the positive's distance (DGL-KE's >=); among
    // those are copies of the answer entity in the chunk and, with integer distances, exact ties.
    nc.print("paper_nocopy (paper, but copies of the answer entity are not negatives)");
    double c = static_cast<double>(std::max(p.count, 1LL));
    std::printf("paper_diag answer_copies_in_chunk=%.3f other_entity_ties=%.3f (per ranked triple)\n", copies / c,
        ties / c);
    std::printf("eval_time_sec=%.1f\n", elapsed());
    return 0;
}
