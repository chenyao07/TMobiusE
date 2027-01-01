// A05: scalar pair_dist4 checks. Built with -DMOBIUSE_SCALAR_DIST.
// Boundary diffs 0/127/128/255, fold8, 16-bit lanes, then a shared step with and without --hard.
#include "mobius.cuh"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

namespace {

int failures = 0;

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

unsigned pack4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
    return static_cast<unsigned>(b0) | (static_cast<unsigned>(b1) << 8) | (static_cast<unsigned>(b2) << 16) |
        (static_cast<unsigned>(b3) << 24);
}

__global__ void dump_pair_dist4(const unsigned* in, unsigned* out, int n, unsigned k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    unsigned X1 = in[4 * i];
    unsigned X2 = in[4 * i + 1];
    unsigned Y1 = in[4 * i + 2];
    unsigned Y2 = in[4 * i + 3];
    unsigned value = 0;
    switch (k) {
    case 0: value = pair_dist4<0>(X1, X2, Y1, Y2); break;
    case 1: value = pair_dist4<1>(X1, X2, Y1, Y2); break;
    case 2: value = pair_dist4<2>(X1, X2, Y1, Y2); break;
    default: value = pair_dist4<1>(X1, X2, Y1, Y2); break;
    }
    out[i] = value;
}

void test_fold_and_lanes(unsigned k) {
    const uint8_t diffs[] = {0, 127, 128, 255};
    bool fold_ok = true;
    fold_ok &= fold8(0) == 0;
    fold_ok &= fold8(127) == 127;
    fold_ok &= fold8(128) == 128;
    fold_ok &= fold8(255) == 1;
    char message[160];
    std::snprintf(message, sizeof(message), "fold8 boundary k=%u", k);
    expect(fold_ok, message);

    std::vector<unsigned> input;
    for (uint8_t dx : diffs) {
        for (uint8_t dy : diffs) {
            // X - Y == dx / dy mod 256, including wrap when X < Y.
            uint8_t x1 = static_cast<uint8_t>(40 + dx);
            uint8_t y1 = 40;
            uint8_t x2 = static_cast<uint8_t>(7 + dy);
            uint8_t y2 = 7;
            input.push_back(pack4(x1, static_cast<uint8_t>(x1 + 1), static_cast<uint8_t>(x1 + 2), static_cast<uint8_t>(x1 + 3)));
            input.push_back(pack4(x2, static_cast<uint8_t>(x2 + 3), static_cast<uint8_t>(x2 + 5), static_cast<uint8_t>(x2 + 7)));
            input.push_back(pack4(y1, static_cast<uint8_t>(y1 + 1), static_cast<uint8_t>(y1 + 2), static_cast<uint8_t>(y1 + 3)));
            input.push_back(pack4(y2, static_cast<uint8_t>(y2 + 3), static_cast<uint8_t>(y2 + 5), static_cast<uint8_t>(y2 + 7)));
        }
    }
    int n = static_cast<int>(input.size() / 4);
    unsigned* dIn = upload(input);
    unsigned* dOut = nullptr;
    cudaMalloc(&dOut, n * sizeof(unsigned));
    dump_pair_dist4<<<(n + 31) / 32, 32>>>(dIn, dOut, n, k);
    cudaDeviceSynchronize();
    auto got = download(dOut, n);
    bool ok = cudaGetLastError() == cudaSuccess;
    for (int i = 0; i < n; ++i) {
        unsigned X1 = input[4 * i];
        unsigned X2 = input[4 * i + 1];
        unsigned Y1 = input[4 * i + 2];
        unsigned Y2 = input[4 * i + 3];
        unsigned d0 = static_cast<unsigned>(pair_dist_u8(static_cast<uint8_t>(X1), static_cast<uint8_t>(X2),
            static_cast<uint8_t>(Y1), static_cast<uint8_t>(Y2), k));
        unsigned d1 = static_cast<unsigned>(pair_dist_u8(static_cast<uint8_t>(X1 >> 8), static_cast<uint8_t>(X2 >> 8),
            static_cast<uint8_t>(Y1 >> 8), static_cast<uint8_t>(Y2 >> 8), k));
        unsigned d2 = static_cast<unsigned>(pair_dist_u8(static_cast<uint8_t>(X1 >> 16), static_cast<uint8_t>(X2 >> 16),
            static_cast<uint8_t>(Y1 >> 16), static_cast<uint8_t>(Y2 >> 16), k));
        unsigned d3 = static_cast<unsigned>(pair_dist_u8(static_cast<uint8_t>(X1 >> 24), static_cast<uint8_t>(X2 >> 24),
            static_cast<uint8_t>(Y1 >> 24), static_cast<uint8_t>(Y2 >> 24), k));
        unsigned lo = d0 | (d2 << 16);
        unsigned hi = d1 | (d3 << 16);
        unsigned want = lo + hi;
        if (got[i] != want || (got[i] & 0xffffu) != (d0 + d1) || (got[i] >> 16) != (d2 + d3) ||
            (lo & 0xffffu) != d0 || (lo >> 16) != d2 || (hi & 0xffffu) != d1 || (hi >> 16) != d3) {
            ok = false;
        }
    }
    std::snprintf(message, sizeof(message), "scalar pair_dist4 lanes match pair_dist_u8 diffs 0/127/128/255 k=%u", k);
    expect(ok, message);
    cudaFree(dIn);
    cudaFree(dOut);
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
        if (scores[j] > 0) order.push_back(j);
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    for (size_t x = static_cast<size_t>(hard); x < order.size(); ++x) scores[order[x]] = 0;
}

void* upload_acc(const std::vector<int16_t>& acc, int bytes) {
    if (bytes == 2) return upload(acc);
    return upload(std::vector<uint8_t>(acc.begin(), acc.end()));
}

std::vector<int16_t> download_acc(const void* device, size_t count, int bytes) {
    if (bytes == 2) return download(static_cast<const int16_t*>(device), count);
    auto narrow = download(static_cast<const uint8_t*>(device), count);
    return std::vector<int16_t>(narrow.begin(), narrow.end());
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
    for (auto& v : data) v = static_cast<uint8_t>(byte(rng));
    for (auto& v : acc) v = static_cast<int16_t>(residual(rng));
    int chunks = chunk_count(count, K);
    std::vector<int> pos(static_cast<size_t>(count) * 3);
    std::vector<int> neg(static_cast<size_t>(chunks) * K);
    for (int i = 0; i < count; ++i) {
        pos[i * 3] = entity(rng);
        pos[i * 3 + 1] = relation(rng);
        pos[i * 3 + 2] = entity(rng);
    }
    for (auto& v : neg) v = entity(rng);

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
            dist_ok &= head_dist[slot] == host_score(data, rows, pairs, neg[(i / K) * K + j], pos[i * 3 + 1], pos[i * 3 + 2], k);
            dist_ok &= tail_dist[slot] == host_score(data, rows, pairs, pos[i * 3], pos[i * 3 + 1], neg[(i / K) * K + j], k);
        }
    }
    char message[160];
    std::snprintf(message, sizeof(message), "scalar mobius_dist matches pair_dist_u8 k=%u hard=%d", k, hard);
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
        hard ? "scalar hard scores match host" : "scalar scores match host");

    mobius_grad(entrel, triples, k, dScoreHead, dScoreTail, work, 0);
    std::vector<int> plan_rows, plan_offsets, plan_entries, slot_of_row(rows, -1);
    build_scatter_plan(pos.data(), neg.data(), nullptr, count, K, work.layout, slot_of_row, plan_rows,
        plan_offsets, plan_entries, 1, 0, nullptr);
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
        if (new_data[index] != expected_value || new_acc[index] != expected_acc) upd_ok = false;
    }
    std::snprintf(message, sizeof(message), "scalar grad+update match host SGD k=%u hard=%d", k, hard);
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
#ifndef MOBIUSE_SCALAR_DIST
    std::fprintf(stderr, "test_scalar_bin must be compiled with -DMOBIUSE_SCALAR_DIST\n");
    return 1;
#endif
    std::mt19937 rng(11);
    for (unsigned k : {0u, 1u, 2u}) {
        test_fold_and_lanes(k);
        test_shared_step(k, 0, rng);
        test_shared_step(k, 2, rng);
    }
    if (failures != 0) {
        std::printf("%d checks failed\n", failures);
        return 1;
    }
    std::printf("all A05 scalar distance checks passed\n");
    return 0;
}
