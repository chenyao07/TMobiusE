// A06: Shared pairwise forward checks. Built with -DMOBIUSE_PAIRWISE_FWD.
// Operand order (Tail dist(P,t') / Head dist(h',Q)), sentinels on disabled/pad rows,
// per-word lanes_total carry safety, then hinge/grad/update vs host.
#include "mobius.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

namespace {

int failures = 0;
constexpr int32_t kSentinel = 0x7f7f7f7f;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::printf("FAIL %s\n", message);
        ++failures;
    } else {
        std::printf("ok %s\n", message);
    }
}

template <typename T>
std::vector<T> download(const T* device, size_t count) {
    std::vector<T> host(count);
    cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost);
    return host;
}

template <typename T>
T* upload(const std::vector<T>& host) {
    T* device = nullptr;
    cudaMalloc(&device, std::max<size_t>(host.size(), 1) * sizeof(T));
    if (!host.empty()) {
        cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice);
    }
    return device;
}

size_t at(int rows, int pairs, int plane, int row, int j) {
    return (static_cast<size_t>(plane) * rows + row) * pairs + j;
}

void* upload_acc(const std::vector<int16_t>& acc, int bytes) {
    if (bytes == 2) {
        return upload(acc);
    }
    return upload(std::vector<uint8_t>(acc.begin(), acc.end()));
}

std::vector<int16_t> download_acc(const void* device, size_t count, int bytes) {
    if (bytes == 2) {
        return download(static_cast<const int16_t*>(device), count);
    }
    auto narrow = download(static_cast<const uint8_t*>(device), count);
    return std::vector<int16_t>(narrow.begin(), narrow.end());
}

int host_score(const std::vector<uint8_t>& data, int rows, int pairs, int head, int relation, int tail, unsigned k) {
    int total = 0;
    for (int j = 0; j < pairs; ++j) {
        uint8_t x1 = static_cast<uint8_t>(data[at(rows, pairs, 0, head, j)] + data[at(rows, pairs, 0, relation, j)]);
        uint8_t x2 = static_cast<uint8_t>(data[at(rows, pairs, 1, head, j)] + data[at(rows, pairs, 1, relation, j)]);
        total += pair_dist_u8(x1, x2, data[at(rows, pairs, 0, tail, j)], data[at(rows, pairs, 1, tail, j)], k);
    }
    return total;
}

// Head corruption uses dist(e, T-R) == dist(e+R? no): f(h',r,t)=dist(h', t-r) with staged Q=t-r.
// Host uses the same embedding equation as host_score on (neg, r, t).
void host_triple_grad(const std::vector<uint8_t>& data, std::vector<int>& grad, int rows, int pairs, unsigned k,
    int head, int relation, int tail, int sign) {
    for (int j = 0; j < pairs; ++j) {
        uint8_t x1 = static_cast<uint8_t>(data[at(rows, pairs, 0, head, j)] + data[at(rows, pairs, 0, relation, j)]);
        uint8_t x2 = static_cast<uint8_t>(data[at(rows, pairs, 1, head, j)] + data[at(rows, pairs, 1, relation, j)]);
        int g[2];
        pair_grad_u8(x1, x2, data[at(rows, pairs, 0, tail, j)], data[at(rows, pairs, 1, tail, j)], k, g[0], g[1]);
        for (int plane = 0; plane < 2; ++plane) {
            grad[at(rows, pairs, plane, head, j)] += sign * g[plane];
            grad[at(rows, pairs, plane, relation, j)] += sign * g[plane];
            grad[at(rows, pairs, plane, tail, j)] -= sign * g[plane];
        }
    }
}

void host_hard_select(int32_t* scores, int width, int hard) {
    std::vector<int> order;
    for (int j = 0; j < width; ++j) {
        if (scores[j] > 0) {
            order.push_back(j);
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    for (size_t x = static_cast<size_t>(hard); x < order.size(); ++x) {
        scores[order[x]] = 0;
    }
}

// Direct packed-sum of pair_dist4 words mixes lanes once low16 exceeds 65535.
// Host expands per torus; device pairwise must match (k=0 maximizes per-word low lane).
void test_highdim_lane_carry() {
    const unsigned k = 0;
    // 130 words * low-lane 512 = 66560 > 65535.
    const int pairs = 130 * 4;
    const int words = pairs / 4;
    int host = 0;
    for (int b = 0; b < pairs; ++b) {
        host += pair_dist_u8(0x80, 0x80, 0, 0, k);  // 256 per torus
    }
    unsigned packed = 0;
    for (int w = 0; w < words; ++w) {
        unsigned d = static_cast<unsigned>(pair_dist_u8(0x80, 0x80, 0, 0, k));
        unsigned lo = d | (d << 16);
        unsigned hi = d | (d << 16);
        packed += lo + hi;  // each add contributes 512 to low16 with carry into high16
    }
    int wrong = static_cast<int>(packed & 0xffffu) + static_cast<int>(packed >> 16);
    expect(host > 65535 && wrong != host, "high-dim setup: packed full-dim sum differs from per-word expand");

    // Tail-only check: P=0x80, t'=0 on every torus via head=rel=0x40, neg=0.
    const int entities = 4;
    const int relations = 2;
    const int rows = entities + relations;
    const int K = 1;
    const int count = 1;
    std::vector<uint8_t> data(2 * static_cast<size_t>(rows) * pairs, 0);
    for (int j = 0; j < pairs; ++j) {
        data[at(rows, pairs, 0, 0, j)] = 0x40;
        data[at(rows, pairs, 1, 0, j)] = 0x40;
        data[at(rows, pairs, 0, entities, j)] = 0x40;
        data[at(rows, pairs, 1, entities, j)] = 0x40;
    }
    std::vector<int> pos{0, entities, 1};
    std::vector<int> neg{2};
    std::vector<int> sides{kSideTail};
    uint8_t* dData = upload(data);
    int* dPos = upload(pos);
    int* dNeg = upload(neg);
    int* dSides = upload(sides);
    int32_t *dPosDist = nullptr, *dHead = nullptr, *dTail = nullptr;
    cudaMalloc(&dPosDist, sizeof(int32_t));
    cudaMalloc(&dHead, sizeof(int32_t));
    cudaMalloc(&dTail, sizeof(int32_t));
    cudaMemset(dHead, 0x7f, sizeof(int32_t));
    Workspace work = workspace_create(count + 2, K, pairs, 0);
    Embeds entrel{dData, dData + static_cast<size_t>(rows) * pairs, rows, pairs};
    Triplets triples{dPos, dNeg, count, K, dSides, 0, nullptr};
    mobius_dist(entrel, triples, k, work, dPosDist, dHead, dTail);
    cudaDeviceSynchronize();
    auto tail = download(dTail, 1);
    auto head = download(dHead, 1);
    expect(tail[0] == host && tail[0] > 65535 && head[0] == kSentinel,
        "pairwise high-dim Tail lanes_total matches host (>65535), Head stays sentinel");
    workspace_destroy(work);
    cudaFree(dData);
    cudaFree(dPos);
    cudaFree(dNeg);
    cudaFree(dSides);
    cudaFree(dPosDist);
    cudaFree(dHead);
    cudaFree(dTail);
}

void test_shared_distances_and_sentinels(unsigned k, std::mt19937& rng) {
    const int entities = 40;
    const int relations = 5;
    const int pairs = 16;
    const int K = 8;
    const int count = 20;  // not a multiple of K: last chunk has na=4
    int rows = entities + relations;
    int chunks = chunk_count(count, K);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> entity(0, entities - 1);
    std::uniform_int_distribution<int> relation(entities, rows - 1);
    std::vector<uint8_t> data(2 * static_cast<size_t>(rows) * pairs);
    for (auto& v : data) {
        v = static_cast<uint8_t>(byte(rng));
    }
    // Make head-side and tail-side distances differ: bias entity embeddings used only as negatives
    // is already random; also bias relation bytes so P and Q differ strongly.
    for (int j = 0; j < pairs; ++j) {
        for (int r = entities; r < rows; ++r) {
            data[at(rows, pairs, 0, r, j)] = static_cast<uint8_t>(data[at(rows, pairs, 0, r, j)] ^ 0x5a);
            data[at(rows, pairs, 1, r, j)] = static_cast<uint8_t>(data[at(rows, pairs, 1, r, j)] ^ 0xa5);
        }
    }
    std::vector<int> pos(static_cast<size_t>(count) * 3);
    std::vector<int> neg(static_cast<size_t>(chunks) * K);
    std::vector<int> sides(chunks, kSideBoth);
    sides[0] = kSideTail;       // head disabled
    sides[chunks - 1] = kSideHead;  // tail disabled on residual chunk
    for (int i = 0; i < count; ++i) {
        pos[i * 3] = entity(rng);
        pos[i * 3 + 1] = relation(rng);
        pos[i * 3 + 2] = entity(rng);
    }
    for (auto& v : neg) {
        v = entity(rng);
    }

    size_t padded_cells = static_cast<size_t>(chunks) * K * K;  // includes pad rows for last chunk
    size_t live_cells = static_cast<size_t>(count) * K;
    std::vector<int32_t> head_init(padded_cells, kSentinel);
    std::vector<int32_t> tail_init(padded_cells, kSentinel);

    uint8_t* dData = upload(data);
    int* dPos = upload(pos);
    int* dNeg = upload(neg);
    int* dSides = upload(sides);
    int32_t* dPosDist = nullptr;
    int32_t* dHead = upload(head_init);
    int32_t* dTail = upload(tail_init);
    cudaMalloc(&dPosDist, count * sizeof(int32_t));
    Workspace work = workspace_create(count + 4, K, pairs, 0);
    Embeds entrel{dData, dData + static_cast<size_t>(rows) * pairs, rows, pairs};
    Triplets triples{dPos, dNeg, count, K, dSides, 0, nullptr};
    mobius_dist(entrel, triples, k, work, dPosDist, dHead, dTail);
    cudaDeviceSynchronize();
    auto pos_dist = download(dPosDist, count);
    auto head_dist = download(dHead, padded_cells);
    auto tail_dist = download(dTail, padded_cells);

    bool dist_ok = true;
    bool sentinel_ok = true;
    bool order_ok = true;
    for (int i = 0; i < count; ++i) {
        int chunk = i / K;
        int s = sides[chunk];
        dist_ok &= pos_dist[i] == host_score(data, rows, pairs, pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2], k);
        for (int j = 0; j < K; ++j) {
            size_t slot = static_cast<size_t>(i) * K + j;
            int n = neg[chunk * K + j];
            int want_tail = host_score(data, rows, pairs, pos[i * 3], pos[i * 3 + 1], n, k);
            int want_head = host_score(data, rows, pairs, n, pos[i * 3 + 1], pos[i * 3 + 2], k);
            if (s & kSideTail) {
                dist_ok &= tail_dist[slot] == want_tail;
            } else {
                sentinel_ok &= tail_dist[slot] == kSentinel;
            }
            if (s & kSideHead) {
                dist_ok &= head_dist[slot] == want_head;
            } else {
                sentinel_ok &= head_dist[slot] == kSentinel;
            }
            if ((s & kSideBoth) == kSideBoth && want_tail != want_head) {
                order_ok &= tail_dist[slot] == want_tail && head_dist[slot] == want_head &&
                    tail_dist[slot] != head_dist[slot];
            }
        }
    }
    for (size_t slot = live_cells; slot < padded_cells; ++slot) {
        sentinel_ok &= head_dist[slot] == kSentinel && tail_dist[slot] == kSentinel;
    }
    char message[192];
    std::snprintf(message, sizeof(message), "pairwise shared dist matches host operand order k=%u", k);
    expect(dist_ok, message);
    std::snprintf(message, sizeof(message), "pairwise keeps sentinels on disabled sides and pad rows k=%u", k);
    expect(sentinel_ok, message);
    std::snprintf(message, sizeof(message), "pairwise Head/Tail differ when inputs differ k=%u", k);
    expect(order_ok, message);

    workspace_destroy(work);
    cudaFree(dData);
    cudaFree(dPos);
    cudaFree(dNeg);
    cudaFree(dSides);
    cudaFree(dPosDist);
    cudaFree(dHead);
    cudaFree(dTail);
}

void test_shared_step(unsigned k, int hard, std::mt19937& rng) {
    const int entities = 80;
    const int relations = 6;
    const int pairs = 16;
    const int K = 8;
    const int count = 16;
    const unsigned lr_shift = 5;
    const int bytes = 1;
    int rows = entities + relations;
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> entity(0, entities - 1);
    std::uniform_int_distribution<int> relation(entities, rows - 1);
    std::uniform_int_distribution<int> residual(0, (1 << lr_shift) - 1);
    std::vector<uint8_t> data(2 * static_cast<size_t>(rows) * pairs);
    std::vector<int16_t> acc(data.size());
    for (auto& v : data) {
        v = static_cast<uint8_t>(byte(rng));
    }
    for (auto& v : acc) {
        v = static_cast<int16_t>(residual(rng));
    }
    int chunks = chunk_count(count, K);
    std::vector<int> pos(static_cast<size_t>(count) * 3);
    std::vector<int> neg(static_cast<size_t>(chunks) * K);
    for (int i = 0; i < count; ++i) {
        pos[i * 3] = entity(rng);
        pos[i * 3 + 1] = relation(rng);
        pos[i * 3 + 2] = entity(rng);
    }
    for (auto& v : neg) {
        v = entity(rng);
    }

    uint8_t* dData = upload(data);
    void* dAcc = upload_acc(acc, bytes);
    int* dPos = upload(pos);
    int* dNeg = upload(neg);
    size_t cells = static_cast<size_t>(count) * K;
    int32_t *dPosDist = nullptr, *dHead = nullptr, *dTail = nullptr, *dScoreHead = nullptr, *dScoreTail = nullptr;
    cudaMalloc(&dPosDist, count * sizeof(int32_t));
    cudaMalloc(&dHead, cells * sizeof(int32_t));
    cudaMalloc(&dTail, cells * sizeof(int32_t));
    cudaMalloc(&dScoreHead, cells * sizeof(int32_t));
    cudaMalloc(&dScoreTail, cells * sizeof(int32_t));
    Workspace work = workspace_create(count + 5, K, pairs, 0);
    Embeds entrel{dData, dData + static_cast<size_t>(rows) * pairs, rows, pairs};
    Accs grad_acc{dAcc, static_cast<uint8_t*>(dAcc) + static_cast<size_t>(rows) * pairs * bytes, rows, pairs, 0, bytes};
    Triplets triples{dPos, dNeg, count, K, nullptr, 0, nullptr};

    mobius_dist(entrel, triples, k, work, dPosDist, dHead, dTail);
    auto pos_dist = download(dPosDist, count);
    auto head_dist = download(dHead, cells);
    auto tail_dist = download(dTail, cells);
    bool dist_ok = true;
    for (int i = 0; i < count; ++i) {
        dist_ok &= pos_dist[i] == host_score(data, rows, pairs, pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2], k);
        for (int j = 0; j < K; ++j) {
            size_t slot = static_cast<size_t>(i) * K + j;
            int n = neg[(i / K) * K + j];
            dist_ok &= head_dist[slot] == host_score(data, rows, pairs, n, pos[i * 3 + 1], pos[i * 3 + 2], k);
            dist_ok &= tail_dist[slot] == host_score(data, rows, pairs, pos[i * 3], pos[i * 3 + 1], n, k);
        }
    }
    char message[160];
    std::snprintf(message, sizeof(message), "pairwise mobius_dist matches host k=%u hard=%d", k, hard);
    expect(dist_ok, message);

    int32_t margin = 80;
    cudaMemset(work.loss, 0, sizeof(unsigned long long));
    mobius_scores(triples, margin, dPosDist, dHead, dTail, dScoreHead, dScoreTail, work, 0, {}, hard, 0, 0);
    auto score_head = download(dScoreHead, cells);
    auto score_tail = download(dScoreTail, cells);
    std::vector<int32_t> expected_head(cells), expected_tail(cells);
    unsigned long long expected_loss = 0;
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < K; ++j) {
            size_t slot = static_cast<size_t>(i) * K + j;
            int n = neg[(i / K) * K + j];
            expected_head[slot] = n == pos[i * 3] ? 0 : std::max(margin + pos_dist[i] - head_dist[slot], 0);
            expected_tail[slot] = n == pos[i * 3 + 2] ? 0 : std::max(margin + pos_dist[i] - tail_dist[slot], 0);
            expected_loss += static_cast<unsigned long long>(expected_head[slot]) + expected_tail[slot];
        }
        if (hard > 0) {
            host_hard_select(expected_head.data() + static_cast<size_t>(i) * K, K, hard);
            host_hard_select(expected_tail.data() + static_cast<size_t>(i) * K, K, hard);
        }
    }
    auto loss = download(work.loss, 1);
    expect(score_head == expected_head && score_tail == expected_tail && loss[0] == expected_loss,
        hard ? "pairwise hard scores match host" : "pairwise scores match host");

    mobius_grad(entrel, triples, k, dScoreHead, dScoreTail, work, 0);
    std::vector<int> plan_rows, plan_offsets, plan_entries, slot_of_row(rows, -1);
    build_scatter_plan(pos.data(), neg.data(), nullptr, count, K, work.layout, slot_of_row, plan_rows, plan_offsets,
        plan_entries, 1, 0, nullptr);
    int* dRows = upload(plan_rows);
    int* dOffsets = upload(plan_offsets);
    int* dEntries = upload(plan_entries);
    ScatterPlan plan{dRows, dOffsets, dEntries, static_cast<int>(plan_rows.size())};
    mobius_add(entrel, grad_acc, plan, work.grad1, work.grad2, lr_shift, 0);
    auto new_data = download(dData, data.size());
    auto new_acc = download_acc(dAcc, acc.size(), bytes);

    std::vector<int> G(data.size(), 0);
    for (int i = 0; i < count; ++i) {
        int h = pos[i * 3], r = pos[i * 3 + 1], t = pos[i * 3 + 2];
        for (int j = 0; j < K; ++j) {
            size_t slot = static_cast<size_t>(i) * K + j;
            int n = neg[(i / K) * K + j];
            if (score_head[slot] > 0) {
                host_triple_grad(data, G, rows, pairs, k, h, r, t, -1);
                host_triple_grad(data, G, rows, pairs, k, n, r, t, +1);
            }
            if (score_tail[slot] > 0) {
                host_triple_grad(data, G, rows, pairs, k, h, r, t, -1);
                host_triple_grad(data, G, rows, pairs, k, h, r, n, +1);
            }
        }
    }
    bool upd_ok = true;
    for (size_t index = 0; index < data.size(); ++index) {
        int sum = acc[index] + G[index];
        uint8_t expected_value = static_cast<uint8_t>(data[index] + (sum >> lr_shift));
        int expected_acc = sum & ((1 << lr_shift) - 1);
        if (new_data[index] != expected_value || new_acc[index] != expected_acc) {
            upd_ok = false;
        }
    }
    std::snprintf(message, sizeof(message), "pairwise grad+update match host SGD k=%u hard=%d", k, hard);
    expect(upd_ok, message);

    workspace_destroy(work);
    for (void* p : {static_cast<void*>(dData), dAcc, static_cast<void*>(dPos), static_cast<void*>(dNeg),
             static_cast<void*>(dPosDist), static_cast<void*>(dHead), static_cast<void*>(dTail),
             static_cast<void*>(dScoreHead), static_cast<void*>(dScoreTail), static_cast<void*>(dRows),
             static_cast<void*>(dOffsets), static_cast<void*>(dEntries)}) {
        cudaFree(p);
    }
}

}  // namespace

int main() {
#ifndef MOBIUSE_PAIRWISE_FWD
    std::fprintf(stderr, "test_pairwise_fwd_bin must be compiled with -DMOBIUSE_PAIRWISE_FWD\n");
    return 1;
#endif
    std::mt19937 rng(11);
    test_highdim_lane_carry();
    for (unsigned k : {0u, 1u, 2u}) {
        test_shared_distances_and_sentinels(k, rng);
        test_shared_step(k, 0, rng);
        test_shared_step(k, 2, rng);
    }
    if (failures != 0) {
        std::printf("%d checks failed\n", failures);
        return 1;
    }
    std::printf("all A06 pairwise forward checks passed\n");
    return 0;
}
