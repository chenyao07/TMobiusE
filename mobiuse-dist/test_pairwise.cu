// A07: Shared pairwise forward+backward checks. Built with -DMOBIUSE_PAIRWISE.
// Grad1/grad2 layout first (Head/Tail, disabled sides, residual, shared-neg accumulate),
// then one full step update vs host SGD.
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

// Expected Shared GradLayout left/right rows from the same hinge actives and operand order.
void host_shared_grad_rows(const std::vector<uint8_t>& data, int rows, int pairs, unsigned k, const std::vector<int>& pos,
    const std::vector<int>& neg, const std::vector<int>& sides, int count, int K, const std::vector<int32_t>& score_head,
    const std::vector<int32_t>& score_tail, const GradLayout& layout, std::vector<int16_t>& g1, std::vector<int16_t>& g2) {
    g1.assign(static_cast<size_t>(layout.rows()) * pairs, 0);
    g2.assign(static_cast<size_t>(layout.rows()) * pairs, 0);
    int chunks = chunk_count(count, K);
    auto add_s = [&](int grad_row, int torus, int plane, int value) {
        (plane == 0 ? g1 : g2)[static_cast<size_t>(grad_row) * pairs + torus] =
            static_cast<int16_t>((plane == 0 ? g1 : g2)[static_cast<size_t>(grad_row) * pairs + torus] + value);
    };
    for (int i = 0; i < count; ++i) {
        int chunk = i / K;
        int s = sides.empty() ? kSideBoth : sides[chunk];
        int h = pos[i * 3], r = pos[i * 3 + 1], t = pos[i * 3 + 2];
        for (int j = 0; j < pairs; ++j) {
            uint8_t P1 = static_cast<uint8_t>(data[at(rows, pairs, 0, h, j)] + data[at(rows, pairs, 0, r, j)]);
            uint8_t P2 = static_cast<uint8_t>(data[at(rows, pairs, 1, h, j)] + data[at(rows, pairs, 1, r, j)]);
            uint8_t Q1 = static_cast<uint8_t>(data[at(rows, pairs, 0, t, j)] - data[at(rows, pairs, 0, r, j)]);
            uint8_t Q2 = static_cast<uint8_t>(data[at(rows, pairs, 1, t, j)] - data[at(rows, pairs, 1, r, j)]);
            int sum_lt[2] = {0, 0};
            int sum_lh[2] = {0, 0};
            for (int b = 0; b < K; ++b) {
                size_t slot = static_cast<size_t>(i) * K + b;
                int e = neg[chunk * K + b];
                if ((s & kSideTail) && score_tail[slot] > 0) {
                    int g[2];
                    pair_grad_u8(P1, P2, data[at(rows, pairs, 0, e, j)], data[at(rows, pairs, 1, e, j)], k, g[0], g[1]);
                    sum_lt[0] += g[0];
                    sum_lt[1] += g[1];
                    int rj = layout.right_tail(chunk * K + b);
                    add_s(rj, j, 0, g[0]);
                    add_s(rj, j, 1, g[1]);
                }
                if ((s & kSideHead) && score_head[slot] > 0) {
                    int g[2];
                    pair_grad_u8(data[at(rows, pairs, 0, e, j)], data[at(rows, pairs, 1, e, j)], Q1, Q2, k, g[0], g[1]);
                    sum_lh[0] += g[0];
                    sum_lh[1] += g[1];
                    int rj = layout.right_head(chunk * K + b);
                    add_s(rj, j, 0, g[0]);
                    add_s(rj, j, 1, g[1]);
                }
            }
            if (s & kSideTail) {
                g1[static_cast<size_t>(layout.left_tail(i)) * pairs + j] = static_cast<int16_t>(sum_lt[0]);
                g2[static_cast<size_t>(layout.left_tail(i)) * pairs + j] = static_cast<int16_t>(sum_lt[1]);
            }
            if (s & kSideHead) {
                g1[static_cast<size_t>(layout.left_head(i)) * pairs + j] = static_cast<int16_t>(sum_lh[0]);
                g2[static_cast<size_t>(layout.left_head(i)) * pairs + j] = static_cast<int16_t>(sum_lh[1]);
            }
        }
    }
    (void)chunks;
}

bool compare_grad_rows(const std::vector<int16_t>& got1, const std::vector<int16_t>& got2,
    const std::vector<int16_t>& want1, const std::vector<int16_t>& want2, const GradLayout& layout, int pairs,
    const std::vector<int>& sides, int count, int K, const char* tag) {
    bool ok = true;
    int reported = 0;
    auto side_of = [&](int chunk) { return sides.empty() ? kSideBoth : sides[chunk]; };
    auto check_row = [&](int row, bool enabled) {
        if (!enabled) {
            return;
        }
        for (int j = 0; j < pairs; ++j) {
            size_t idx = static_cast<size_t>(row) * pairs + j;
            if (got1[idx] != want1[idx] || got2[idx] != want2[idx]) {
                ok = false;
                if (reported++ < 8) {
                    std::printf("%s mismatch row=%d torus=%d got=(%d,%d) want=(%d,%d)\n", tag, row, j, got1[idx],
                        got2[idx], want1[idx], want2[idx]);
                }
            }
        }
    };
    for (int i = 0; i < count; ++i) {
        int s = side_of(i / K);
        check_row(layout.left_tail(i), s & kSideTail);
        check_row(layout.left_head(i), s & kSideHead);
    }
    int negs = chunk_count(count, K) * K;
    for (int j = 0; j < negs; ++j) {
        int s = side_of(j / K);
        check_row(layout.right_tail(j), s & kSideTail);
        check_row(layout.right_head(j), s & kSideHead);
    }
    return ok;
}

void test_grad_layout(unsigned k, std::mt19937& rng) {
    const int entities = 48;
    const int relations = 5;
    const int pairs = 16;
    const int K = 8;
    const int count = 20;  // residual last chunk
    int rows = entities + relations;
    int chunks = chunk_count(count, K);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> entity(0, entities - 1);
    std::uniform_int_distribution<int> relation(entities, rows - 1);
    std::vector<uint8_t> data(2 * static_cast<size_t>(rows) * pairs);
    for (auto& v : data) {
        v = static_cast<uint8_t>(byte(rng));
    }
    std::vector<int> pos(static_cast<size_t>(count) * 3);
    std::vector<int> neg(static_cast<size_t>(chunks) * K);
    std::vector<int> sides(chunks, kSideBoth);
    sides[0] = kSideTail;
    sides[chunks - 1] = kSideHead;
    for (int i = 0; i < count; ++i) {
        pos[i * 3] = entity(rng);
        pos[i * 3 + 1] = relation(rng);
        pos[i * 3 + 2] = entity(rng);
    }
    // Force several positives in chunk 1 to share the same negatives so right rows accumulate.
    for (int j = 0; j < K; ++j) {
        neg[j] = entity(rng);
    }
    for (int c = 1; c < chunks; ++c) {
        for (int j = 0; j < K; ++j) {
            neg[c * K + j] = neg[j];  // identical candidate set across chunks
        }
    }

    uint8_t* dData = upload(data);
    int* dPos = upload(pos);
    int* dNeg = upload(neg);
    int* dSides = upload(sides);
    size_t cells = static_cast<size_t>(count) * K;
    int32_t *dPosDist = nullptr, *dHead = nullptr, *dTail = nullptr, *dScoreHead = nullptr, *dScoreTail = nullptr;
    cudaMalloc(&dPosDist, count * sizeof(int32_t));
    cudaMalloc(&dHead, cells * sizeof(int32_t));
    cudaMalloc(&dTail, cells * sizeof(int32_t));
    cudaMalloc(&dScoreHead, cells * sizeof(int32_t));
    cudaMalloc(&dScoreTail, cells * sizeof(int32_t));
    // Pad distance buffers for residual chunk slots written only by tiled; pairwise skips them.
    size_t padded = static_cast<size_t>(chunks) * K * K;
    std::vector<int32_t> pad(padded, kSentinel);
    // scores use count*K only
    Workspace work = workspace_create(count + 4, K, pairs, 0);
    Embeds entrel{dData, dData + static_cast<size_t>(rows) * pairs, rows, pairs};
    Triplets triples{dPos, dNeg, count, K, dSides, 0, nullptr};

    mobius_dist(entrel, triples, k, work, dPosDist, dHead, dTail);
    int32_t margin = 120;
    cudaMemset(work.loss, 0, sizeof(unsigned long long));
    mobius_scores(triples, margin, dPosDist, dHead, dTail, dScoreHead, dScoreTail, work);
    auto score_head = download(dScoreHead, cells);
    auto score_tail = download(dScoreTail, cells);
    auto row_tail = download(work.row_active_side[0], count);
    auto row_head = download(work.row_active_side[1], count);

    // Ensure at least one multi-positive shared-neg accumulation on an enabled side.
    bool shared_hit = false;
    for (int j = 0; j < K; ++j) {
        int hits = 0;
        for (int i = 0; i < std::min(count, K); ++i) {
            if (score_tail[static_cast<size_t>(i) * K + j] > 0) {
                ++hits;
            }
        }
        shared_hit |= hits >= 2;
    }
    expect(shared_hit, "fixture has multi-positive shared Tail negative");

    mobius_grad_pos(entrel, triples, k, dScoreHead, dScoreTail, work);
    mobius_grad_left(triples, k, dScoreHead, dScoreTail, work);
    mobius_grad_right(triples, work);
    cudaDeviceSynchronize();

    size_t grad_vals = static_cast<size_t>(work.layout.rows()) * pairs;
    auto got1 = download(work.grad1, grad_vals);
    auto got2 = download(work.grad2, grad_vals);
    std::vector<int16_t> want1, want2;
    host_shared_grad_rows(data, rows, pairs, k, pos, neg, sides, count, K, score_head, score_tail, work.layout, want1,
        want2);

    // row_active must match host hinge counts used above.
    bool active_ok = true;
    for (int i = 0; i < count; ++i) {
        int s = sides[i / K];
        int nt = 0, nh = 0;
        for (int j = 0; j < K; ++j) {
            size_t slot = static_cast<size_t>(i) * K + j;
            if ((s & kSideTail) && score_tail[slot] > 0) {
                ++nt;
            }
            if ((s & kSideHead) && score_head[slot] > 0) {
                ++nh;
            }
        }
        active_ok &= ((s & kSideTail) ? row_tail[i] == nt : true);
        active_ok &= ((s & kSideHead) ? row_head[i] == nh : true);
    }
    char message[192];
    std::snprintf(message, sizeof(message), "pairwise row_active matches hinge k=%u", k);
    expect(active_ok, message);

    std::snprintf(message, sizeof(message),
        "pairwise grad1/grad2 match host (Head/Tail, disabled, residual, shared-neg) k=%u", k);
    expect(compare_grad_rows(got1, got2, want1, want2, work.layout, pairs, sides, count, K, "grad"), message);

    workspace_destroy(work);
    for (void* p : {static_cast<void*>(dData), static_cast<void*>(dPos), static_cast<void*>(dNeg),
             static_cast<void*>(dSides), static_cast<void*>(dPosDist), static_cast<void*>(dHead),
             static_cast<void*>(dTail), static_cast<void*>(dScoreHead), static_cast<void*>(dScoreTail)}) {
        cudaFree(p);
    }
    (void)pad;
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
    int32_t margin = 80;
    cudaMemset(work.loss, 0, sizeof(unsigned long long));
    mobius_scores(triples, margin, dPosDist, dHead, dTail, dScoreHead, dScoreTail, work, 0, {}, hard, 0, 0);
    auto score_head = download(dScoreHead, cells);
    auto score_tail = download(dScoreTail, cells);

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
    char message[160];
    std::snprintf(message, sizeof(message), "pairwise full step matches host SGD k=%u hard=%d", k, hard);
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
#ifndef MOBIUSE_PAIRWISE
    std::fprintf(stderr, "test_pairwise_bin must be compiled with -DMOBIUSE_PAIRWISE\n");
    return 1;
#endif
    std::mt19937 rng(11);
    for (unsigned k : {0u, 1u, 2u}) {
        test_grad_layout(k, rng);
        test_shared_step(k, 0, rng);
        test_shared_step(k, 2, rng);
    }
    if (failures != 0) {
        std::printf("%d checks failed\n", failures);
        return 1;
    }
    std::printf("all A07 pairwise forward+backward checks passed\n");
    return 0;
}
