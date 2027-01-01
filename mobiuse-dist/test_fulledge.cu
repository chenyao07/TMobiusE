// A09: Full-edge = bilateral neg distances only; scores/grad keep production chunk_sides.
// Fixed Shared pos/neg/chunk order: extra-side distances written; disabled hinge/actives zero.
#include "mobius.cuh"

#include <cstdint>
#include <cstdio>
#include <tuple>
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

int host_score(const std::vector<uint8_t>& data, int rows, int pairs, int head, int relation, int tail, unsigned k) {
    int total = 0;
    for (int j = 0; j < pairs; ++j) {
        uint8_t x1 = static_cast<uint8_t>(data[at(rows, pairs, 0, head, j)] + data[at(rows, pairs, 0, relation, j)]);
        uint8_t x2 = static_cast<uint8_t>(data[at(rows, pairs, 1, head, j)] + data[at(rows, pairs, 1, relation, j)]);
        total += pair_dist_u8(x1, x2, data[at(rows, pairs, 0, tail, j)], data[at(rows, pairs, 1, tail, j)], k);
    }
    return total;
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

void test_full_edge_shared() {
    constexpr int entities = 8;
    constexpr int relations = 4;
    constexpr int rows = entities + relations;
    constexpr int pairs = 4;
    constexpr int K = 4;
    constexpr int count = 8;
    constexpr unsigned k = 1;
    constexpr unsigned lr_shift = 5;
    constexpr int bytes = 1;
    constexpr int32_t margin = 500;
    constexpr int32_t kSentinel = -123456789;

    std::vector<uint8_t> data(2 * static_cast<size_t>(rows) * pairs);
    std::vector<int16_t> acc(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>((37 * i + 11) & 255);
        acc[i] = static_cast<int16_t>((i * 3) & ((1 << lr_shift) - 1));
    }

    // Fixed order: chunk0 Tail-only, chunk1 Head-only.
    std::vector<int> pos = {
        0, entities + 0, 1, 2, entities + 1, 3, 4, entities + 0, 5, 6, entities + 1, 7, 1, entities + 2, 0,
        3, entities + 3, 2, 5, entities + 2, 4, 7, entities + 3, 6,
    };
    std::vector<int> neg = {1, 2, 3, 4, 0, 5, 6, 7};
    std::vector<int> sides = {kSideTail, kSideHead};
    std::vector<uint32_t> mask((rows + 31) / 32, ~0u);

    uint8_t* dData = upload(data);
    void* dAcc = upload_acc(acc, bytes);
    int* dPos = upload(pos);
    int* dNeg = upload(neg);
    int* dSides = upload(sides);
    uint32_t* dMask = upload(mask);

    size_t cells = static_cast<size_t>(count) * K;
    int32_t *dPosDist = nullptr, *dHead = nullptr, *dTail = nullptr;
    int32_t *dScoreHead = nullptr, *dScoreTail = nullptr;
    cudaMalloc(&dPosDist, count * sizeof(int32_t));
    cudaMalloc(&dHead, cells * sizeof(int32_t));
    cudaMalloc(&dTail, cells * sizeof(int32_t));
    cudaMalloc(&dScoreHead, cells * sizeof(int32_t));
    cudaMalloc(&dScoreTail, cells * sizeof(int32_t));

    Workspace work = workspace_create(count + 8, K, pairs, 0);
    Embeds entrel{dData, dData + static_cast<size_t>(rows) * pairs, rows, pairs};
    Triplets half{dPos, dNeg, count, K, dSides, 0, nullptr, false};
    Triplets full = half;
    full.chunk_sides = nullptr;

    auto fill_sentinel = [&]() {
        std::vector<int32_t> sent(cells, kSentinel);
        cudaMemcpy(dHead, sent.data(), cells * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dTail, sent.data(), cells * sizeof(int32_t), cudaMemcpyHostToDevice);
    };

    fill_sentinel();
    mobius_dist(entrel, half, k, work, dPosDist, dHead, dTail);
    auto half_pos = download(dPosDist, count);
    auto half_head = download(dHead, cells);
    auto half_tail = download(dTail, cells);
    {
        bool ok = true;
        for (int i = 0; i < count && ok; ++i) {
            int h = pos[i * 3], r = pos[i * 3 + 1], t = pos[i * 3 + 2];
            int side = sides[i / K];
            ok &= half_pos[i] == host_score(data, rows, pairs, h, r, t, k);
            for (int j = 0; j < K; ++j) {
                size_t slot = static_cast<size_t>(i) * K + j;
                int e = neg[(i / K) * K + j];
                if (side & kSideTail) {
                    ok &= half_tail[slot] == host_score(data, rows, pairs, h, r, e, k);
                } else {
                    ok &= half_tail[slot] == kSentinel;
                }
                if (side & kSideHead) {
                    ok &= half_head[slot] == host_score(data, rows, pairs, e, r, t, k);
                } else {
                    ok &= half_head[slot] == kSentinel;
                }
            }
        }
        expect(ok, "half-edge dist: enabled match host, disabled stay sentinel");
    }

    fill_sentinel();
    mobius_dist(entrel, full, k, work, dPosDist, dHead, dTail);
    auto full_pos = download(dPosDist, count);
    auto full_head = download(dHead, cells);
    auto full_tail = download(dTail, cells);
    {
        bool ok = true;
        bool extra = false;
        for (int i = 0; i < count && ok; ++i) {
            int h = pos[i * 3], r = pos[i * 3 + 1], t = pos[i * 3 + 2];
            int side = sides[i / K];
            ok &= full_pos[i] == half_pos[i];
            for (int j = 0; j < K; ++j) {
                size_t slot = static_cast<size_t>(i) * K + j;
                int e = neg[(i / K) * K + j];
                ok &= full_tail[slot] == host_score(data, rows, pairs, h, r, e, k);
                ok &= full_head[slot] == host_score(data, rows, pairs, e, r, t, k);
                if (side & kSideTail) {
                    ok &= full_tail[slot] == half_tail[slot];
                } else {
                    extra |= full_tail[slot] != kSentinel;
                }
                if (side & kSideHead) {
                    ok &= full_head[slot] == half_head[slot];
                } else {
                    extra |= full_head[slot] != kSentinel;
                }
            }
        }
        expect(ok && extra, "full-edge dist: both sides computed, enabled equals half");
    }

    cudaMemset(work.loss, 0, sizeof(unsigned long long));
    cudaMemset(dScoreHead, 0x5a, cells * sizeof(int32_t));
    cudaMemset(dScoreTail, 0x5a, cells * sizeof(int32_t));
    mobius_scores(half, margin, dPosDist, dHead, dTail, dScoreHead, dScoreTail, work);
    auto score_head = download(dScoreHead, cells);
    auto score_tail = download(dScoreTail, cells);
    auto act_head = download(work.row_active_side[1], count);
    auto act_tail = download(work.row_active_side[0], count);
    {
        bool ok = true;
        for (int i = 0; i < count; ++i) {
            int side = sides[i / K];
            if (!(side & kSideHead)) {
                ok &= act_head[i] == 0;
                for (int j = 0; j < K; ++j) ok &= score_head[static_cast<size_t>(i) * K + j] == 0;
            }
            if (!(side & kSideTail)) {
                ok &= act_tail[i] == 0;
                for (int j = 0; j < K; ++j) ok &= score_tail[static_cast<size_t>(i) * K + j] == 0;
            }
        }
        expect(ok, "full dist + half scores: disabled hinge and actives are zero");
    }

    // Half-only path scores for enabled-side equality.
    int32_t *dHeadH = nullptr, *dTailH = nullptr, *dSH = nullptr, *dST = nullptr;
    cudaMalloc(&dHeadH, cells * sizeof(int32_t));
    cudaMalloc(&dTailH, cells * sizeof(int32_t));
    cudaMalloc(&dSH, cells * sizeof(int32_t));
    cudaMalloc(&dST, cells * sizeof(int32_t));
    Workspace work_h = workspace_create(count + 8, K, pairs, 0);
    {
        std::vector<int32_t> sent(cells, kSentinel);
        cudaMemcpy(dHeadH, sent.data(), cells * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dTailH, sent.data(), cells * sizeof(int32_t), cudaMemcpyHostToDevice);
    }
    mobius_dist(entrel, half, k, work_h, dPosDist, dHeadH, dTailH);
    cudaMemset(work_h.loss, 0, sizeof(unsigned long long));
    mobius_scores(half, margin, dPosDist, dHeadH, dTailH, dSH, dST, work_h);
    auto sh_half = download(dSH, cells);
    auto st_half = download(dST, cells);
    {
        bool ok = true;
        for (int i = 0; i < count; ++i) {
            int side = sides[i / K];
            for (int j = 0; j < K; ++j) {
                size_t slot = static_cast<size_t>(i) * K + j;
                if (side & kSideHead) ok &= score_head[slot] == sh_half[slot];
                if (side & kSideTail) ok &= score_tail[slot] == st_half[slot];
            }
        }
        expect(ok, "enabled-side scores: half dist == full dist + half scores");
    }

    auto run_path = [&](bool full_dist) {
        std::vector<uint8_t> data2 = data;
        std::vector<int16_t> acc2 = acc;
        uint8_t* dData2 = upload(data2);
        void* dAcc2 = upload_acc(acc2, bytes);
        Embeds e2{dData2, dData2 + static_cast<size_t>(rows) * pairs, rows, pairs};
        Accs a2{dAcc2, static_cast<uint8_t*>(dAcc2) + static_cast<size_t>(rows) * pairs * bytes, rows, pairs, 0, bytes};
        Workspace w2 = workspace_create(count + 8, K, pairs, 0);
        int32_t *dh = nullptr, *dt = nullptr, *sh = nullptr, *st = nullptr;
        cudaMalloc(&dh, cells * sizeof(int32_t));
        cudaMalloc(&dt, cells * sizeof(int32_t));
        cudaMalloc(&sh, cells * sizeof(int32_t));
        cudaMalloc(&st, cells * sizeof(int32_t));
        Triplets dist = full_dist ? full : half;
        dist.pos = dPos;
        dist.neg_ids = dNeg;
        if (!full_dist) dist.chunk_sides = dSides;
        else dist.chunk_sides = nullptr;
        Triplets score = half;
        score.pos = dPos;
        score.neg_ids = dNeg;
        score.chunk_sides = dSides;
        mobius_dist(e2, dist, k, w2, dPosDist, dh, dt);
        cudaMemset(w2.loss, 0, sizeof(unsigned long long));
        mobius_scores(score, margin, dPosDist, dh, dt, sh, st, w2);
        mobius_grad(e2, score, k, sh, st, w2);
        std::vector<int> plan_rows, plan_offsets, plan_entries, slot_of_row(rows, -1);
        build_scatter_plan(pos.data(), neg.data(), sides.data(), count, K, w2.layout, slot_of_row, plan_rows,
            plan_offsets, plan_entries, 1, 0, nullptr);
        int* dRows = upload(plan_rows);
        int* dOffsets = upload(plan_offsets);
        int* dEntries = upload(plan_entries);
        ScatterPlan plan{dRows, dOffsets, dEntries, static_cast<int>(plan_rows.size())};
        mobius_add(e2, a2, plan, w2.grad1, w2.grad2, lr_shift, 0, dMask, nullptr, 0, 0);

        size_t grad_vals = static_cast<size_t>(w2.layout.rows()) * pairs;
        auto emb = download(dData2, data2.size());
        auto ac = download_acc(dAcc2, acc2.size(), bytes);
        auto g1 = download(w2.grad1, grad_vals);
        auto g2 = download(w2.grad2, grad_vals);
        // Relation-region rows in GradLayout: left_tail/left_head include relation contributions.
        // Compare full grad buffers (entity + relation layout rows).
        workspace_destroy(w2);
        for (void* p : {static_cast<void*>(dData2), dAcc2, static_cast<void*>(dh), static_cast<void*>(dt),
                 static_cast<void*>(sh), static_cast<void*>(st), static_cast<void*>(dRows),
                 static_cast<void*>(dOffsets), static_cast<void*>(dEntries)}) {
            cudaFree(p);
        }
        return std::make_tuple(emb, ac, g1, g2);
    };

    auto half_u = run_path(false);
    auto full_u = run_path(true);
    expect(std::get<0>(half_u) == std::get<0>(full_u) && std::get<1>(half_u) == std::get<1>(full_u),
        "entity embeds/Acc: half == full-dist+half-scores");
    expect(std::get<2>(half_u) == std::get<2>(full_u) && std::get<3>(half_u) == std::get<3>(full_u),
        "GradLayout grads (incl. relation rows): half == full-dist+half-scores");

    cudaFree(dData);
    cudaFree(dAcc);
    cudaFree(dPos);
    cudaFree(dNeg);
    cudaFree(dSides);
    cudaFree(dMask);
    cudaFree(dPosDist);
    cudaFree(dHead);
    cudaFree(dTail);
    cudaFree(dScoreHead);
    cudaFree(dScoreTail);
    cudaFree(dHeadH);
    cudaFree(dTailH);
    cudaFree(dSH);
    cudaFree(dST);
    workspace_destroy(work);
    workspace_destroy(work_h);
}

}  // namespace

int main() {
    test_full_edge_shared();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all fulledge checks passed\n");
    return 0;
}
