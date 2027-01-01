// A08: Direct entity aggregation checks. Built with -DMOBIUSE_DIRECT_AGG.
// Merged G first (multi-contrib, signs, cancel, mask, two-step zero), then update vs host.
#include "mobius.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdint>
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

int clip_step(int s, unsigned lr_shift, int max_step) {
    int step = s >> lr_shift;
    if (max_step > 0) {
        step = std::min(std::max(step, -max_step), max_step);
    }
    return step;
}

void host_slot_G(const std::vector<int16_t>& grad, int grad_rows, int pairs, const std::vector<int>& offsets,
    const std::vector<int>& entries, int u, int* g1, int* g2) {
    for (int j = 0; j < pairs; ++j) {
        g1[j] = 0;
        g2[j] = 0;
    }
    for (int e = offsets[u]; e < offsets[u + 1]; ++e) {
        int sign = (entries[e] & 1) ? -1 : 1;
        int grow = entries[e] >> 1;
        for (int j = 0; j < pairs; ++j) {
            g1[j] += sign * grad[at(grad_rows, pairs, 0, grow, j)];
            g2[j] += sign * grad[at(grad_rows, pairs, 1, grow, j)];
        }
    }
}

void test_merged_G_and_mask(std::mt19937& rng) {
    const int pairs = 16;
    const int grad_rows = 6;
    const int slots = 5;
    const int entities = 12;
    std::uniform_int_distribution<int> value(-50, 50);
    std::vector<int16_t> grad(2 * static_cast<size_t>(grad_rows) * pairs);
    for (auto& v : grad) {
        v = static_cast<int16_t>(value(rng));
    }
    // Force a cancel pair on slot 0: +g and -g of the same row.
    std::vector<int> plan_rows = {1, 3, 4, 7, 9};
    std::vector<int> offsets{0};
    std::vector<int> entries;
    entries.push_back((0 << 1) | 0);
    entries.push_back((0 << 1) | 1);  // cancel
    offsets.push_back(static_cast<int>(entries.size()));
    for (int u = 1; u < slots; ++u) {
        entries.push_back(((u % grad_rows) << 1) | 0);
        entries.push_back(((u % grad_rows) << 1) | 1);
        entries.push_back((((u + 1) % grad_rows) << 1) | 0);
        offsets.push_back(static_cast<int>(entries.size()));
    }

    // Mask out entity row 4 (slot 2).
    std::vector<uint32_t> mask((entities + 31) / 32, 0xffffffffu);
    mask[4 >> 5] &= ~(1u << (4 & 31));

    int16_t* dGrad = upload(grad);
    int* dRows = upload(plan_rows);
    int* dOffsets = upload(offsets);
    int* dEntries = upload(entries);
    uint32_t* dMask = upload(mask);
    ScatterPlan plan{dRows, dOffsets, dEntries, slots};

    std::vector<int32_t> got1(static_cast<size_t>(slots) * pairs), got2(got1.size());
    mobius_direct_merged_G(plan, dGrad, dGrad + static_cast<size_t>(grad_rows) * pairs, pairs, dMask, got1.data(),
        got2.data());

    bool ok = true;
    bool cancel_ok = true;
    bool mask_ok = true;
    for (int u = 0; u < slots; ++u) {
        std::vector<int> want1(pairs), want2(pairs);
        host_slot_G(grad, grad_rows, pairs, offsets, entries, u, want1.data(), want2.data());
        bool masked = !mask_bit(mask.data(), plan_rows[u]);
        for (int j = 0; j < pairs; ++j) {
            int32_t g1 = got1[static_cast<size_t>(u) * pairs + j];
            int32_t g2 = got2[static_cast<size_t>(u) * pairs + j];
            if (masked) {
                mask_ok &= g1 == 0 && g2 == 0;
            } else {
                ok &= g1 == want1[j] && g2 == want2[j];
            }
        }
        if (u == 0) {
            for (int j = 0; j < pairs; ++j) {
                cancel_ok &= got1[j] == 0 && got2[j] == 0;
            }
        }
    }
    expect(cancel_ok, "direct merged G: opposing signs cancel");
    expect(mask_ok, "direct merged G: grad_mask zeros masked entity slots");
    expect(ok, "direct merged G matches host multi-contrib signed sum");

    // Two-step reuse: second merge must not see leftover from the first.
    for (auto& v : grad) {
        v = static_cast<int16_t>(value(rng));
    }
    cudaMemcpy(dGrad, grad.data(), grad.size() * sizeof(int16_t), cudaMemcpyHostToDevice);
    std::vector<int32_t> got1b(got1.size()), got2b(got2.size());
    mobius_direct_merged_G(plan, dGrad, dGrad + static_cast<size_t>(grad_rows) * pairs, pairs, nullptr, got1b.data(),
        got2b.data());
    bool reuse_ok = true;
    for (int u = 0; u < slots; ++u) {
        std::vector<int> want1(pairs), want2(pairs);
        host_slot_G(grad, grad_rows, pairs, offsets, entries, u, want1.data(), want2.data());
        for (int j = 0; j < pairs; ++j) {
            reuse_ok &= got1b[static_cast<size_t>(u) * pairs + j] == want1[j];
            reuse_ok &= got2b[static_cast<size_t>(u) * pairs + j] == want2[j];
        }
    }
    expect(reuse_ok, "direct buffer zeroed between steps (no leftover G)");

    for (void* p : {static_cast<void*>(dGrad), static_cast<void*>(dRows), static_cast<void*>(dOffsets),
             static_cast<void*>(dEntries), static_cast<void*>(dMask)}) {
        cudaFree(p);
    }
}

void test_update(unsigned lr_shift, int max_step, std::mt19937& rng) {
    const int rows = 20;
    const int pairs = 16;
    const int bytes = 1;
    const int slots = 8;
    const int grad_rows = 7;
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> residual(0, (1 << lr_shift) - 1);
    std::uniform_int_distribution<int> value(-80, 80);
    std::uniform_int_distribution<int> nent(1, 4);
    std::vector<uint8_t> data(2 * static_cast<size_t>(rows) * pairs);
    std::vector<int16_t> acc(data.size());
    for (auto& v : data) {
        v = static_cast<uint8_t>(byte(rng));
    }
    for (auto& v : acc) {
        v = static_cast<int16_t>(residual(rng));
    }
    std::vector<int16_t> grad(2 * static_cast<size_t>(grad_rows) * pairs);
    for (auto& v : grad) {
        v = static_cast<int16_t>(value(rng));
    }
    std::vector<int> plan_rows, offsets{0}, entries;
    std::vector<char> listed(rows, 0);
    // Scatter plans use unique entity rows (one slot per touched row), matching production.
    for (int u = 0; u < slots; ++u) {
        int row = u + 1;
        plan_rows.push_back(row);
        listed[row] = 1;
        int n = nent(rng);
        for (int e = 0; e < n; ++e) {
            entries.push_back(((byte(rng) % grad_rows) << 1) | (byte(rng) & 1));
        }
        offsets.push_back(static_cast<int>(entries.size()));
    }

    uint8_t* dData = upload(data);
    void* dAcc = upload_acc(acc, bytes);
    int16_t* dGrad = upload(grad);
    int* dRows = upload(plan_rows);
    int* dOffsets = upload(offsets);
    int* dEntries = upload(entries);
    Embeds entrel{dData, dData + static_cast<size_t>(rows) * pairs, rows, pairs};
    Accs grad_acc{dAcc, static_cast<uint8_t*>(dAcc) + static_cast<size_t>(rows) * pairs * bytes, rows, pairs, 0, bytes};
    ScatterPlan plan{dRows, dOffsets, dEntries, slots};
    mobius_add(entrel, grad_acc, plan, dGrad, dGrad + static_cast<size_t>(grad_rows) * pairs, lr_shift, 0, nullptr,
        nullptr, 0, max_step);
    auto new_data = download(dData, data.size());
    auto new_acc = download_acc(dAcc, acc.size(), bytes);

    bool ok = true;
    int keep = (1 << lr_shift) - 1;
    for (int u = 0; u < slots; ++u) {
        std::vector<int> g1(pairs), g2(pairs);
        host_slot_G(grad, grad_rows, pairs, offsets, entries, u, g1.data(), g2.data());
        int row = plan_rows[u];
        for (int plane = 0; plane < 2; ++plane) {
            const int* g = plane == 0 ? g1.data() : g2.data();
            for (int j = 0; j < pairs; ++j) {
                size_t index = at(rows, pairs, plane, row, j);
                int s = acc[index] + g[j];
                uint8_t want_v = static_cast<uint8_t>(data[index] + clip_step(s, lr_shift, max_step));
                int want_a = s & keep;
                if (new_data[index] != want_v || new_acc[index] != want_a) {
                    ok = false;
                }
            }
        }
    }
    for (size_t index = 0; index < data.size(); ++index) {
        int row = static_cast<int>((index / pairs) % rows);
        if (!listed[row]) {
            if (new_data[index] != data[index] || new_acc[index] != acc[index]) {
                ok = false;
            }
        }
    }
    char message[160];
    std::snprintf(message, sizeof(message), "direct update Acc+G matches host lr_shift=%u max_step=%d", lr_shift,
        max_step);
    expect(ok, message);

    for (void* p : {static_cast<void*>(dData), dAcc, static_cast<void*>(dGrad), static_cast<void*>(dRows),
             static_cast<void*>(dOffsets), static_cast<void*>(dEntries)}) {
        cudaFree(p);
    }
}

void test_shared_train_step(unsigned k, int hard, std::mt19937& rng) {
    // End-to-end Shared step through production tiled fwd/bwd + Direct add.
    const int entities = 64;
    const int relations = 5;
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
    cudaMemset(work.loss, 0, sizeof(unsigned long long));
    mobius_scores(triples, 80, dPosDist, dHead, dTail, dScoreHead, dScoreTail, work, 0, {}, hard, 0, 0);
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

    // Merged G vs host gather of GradLayout through the plan.
    size_t grad_vals = static_cast<size_t>(work.layout.rows()) * pairs;
    auto g1 = download(work.grad1, grad_vals);
    auto g2 = download(work.grad2, grad_vals);
    std::vector<int32_t> merged1(static_cast<size_t>(plan.row_count) * pairs), merged2(merged1.size());
    mobius_direct_merged_G(plan, work.grad1, work.grad2, pairs, nullptr, merged1.data(), merged2.data());
    bool g_ok = true;
    for (int u = 0; u < plan.row_count; ++u) {
        std::vector<int> want1(pairs, 0), want2(pairs, 0);
        for (int e = plan_offsets[u]; e < plan_offsets[u + 1]; ++e) {
            int sign = (plan_entries[e] & 1) ? -1 : 1;
            int grow = plan_entries[e] >> 1;
            for (int j = 0; j < pairs; ++j) {
                want1[j] += sign * g1[static_cast<size_t>(grow) * pairs + j];
                want2[j] += sign * g2[static_cast<size_t>(grow) * pairs + j];
            }
        }
        for (int j = 0; j < pairs; ++j) {
            g_ok &= merged1[static_cast<size_t>(u) * pairs + j] == want1[j];
            g_ok &= merged2[static_cast<size_t>(u) * pairs + j] == want2[j];
        }
    }
    char message[160];
    std::snprintf(message, sizeof(message), "direct G from Shared GradLayout plan k=%u hard=%d", k, hard);
    expect(g_ok, message);

    mobius_add(entrel, grad_acc, plan, work.grad1, work.grad2, lr_shift, 0);
    auto new_data = download(dData, data.size());
    auto new_acc = download_acc(dAcc, acc.size(), bytes);

    auto host_triple_grad = [&](std::vector<int>& G, int head, int rel, int tail, int sign) {
        for (int j = 0; j < pairs; ++j) {
            uint8_t x1 = static_cast<uint8_t>(data[at(rows, pairs, 0, head, j)] + data[at(rows, pairs, 0, rel, j)]);
            uint8_t x2 = static_cast<uint8_t>(data[at(rows, pairs, 1, head, j)] + data[at(rows, pairs, 1, rel, j)]);
            int gp[2];
            pair_grad_u8(x1, x2, data[at(rows, pairs, 0, tail, j)], data[at(rows, pairs, 1, tail, j)], k, gp[0], gp[1]);
            for (int plane = 0; plane < 2; ++plane) {
                G[at(rows, pairs, plane, head, j)] += sign * gp[plane];
                G[at(rows, pairs, plane, rel, j)] += sign * gp[plane];
                G[at(rows, pairs, plane, tail, j)] -= sign * gp[plane];
            }
        }
    };
    std::vector<int> G(data.size(), 0);
    for (int i = 0; i < count; ++i) {
        int h = pos[i * 3], r = pos[i * 3 + 1], t = pos[i * 3 + 2];
        for (int j = 0; j < K; ++j) {
            size_t slot = static_cast<size_t>(i) * K + j;
            int n = neg[(i / K) * K + j];
            if (score_head[slot] > 0) {
                host_triple_grad(G, h, r, t, -1);
                host_triple_grad(G, n, r, t, +1);
            }
            if (score_tail[slot] > 0) {
                host_triple_grad(G, h, r, t, -1);
                host_triple_grad(G, h, r, n, +1);
            }
        }
    }
    bool upd_ok = true;
    int keep = (1 << lr_shift) - 1;
    for (size_t index = 0; index < data.size(); ++index) {
        int sum = acc[index] + G[index];
        uint8_t want_v = static_cast<uint8_t>(data[index] + (sum >> lr_shift));
        int want_a = sum & keep;
        if (new_data[index] != want_v || new_acc[index] != want_a) {
            upd_ok = false;
        }
    }
    std::snprintf(message, sizeof(message), "direct Shared step matches host SGD k=%u hard=%d", k, hard);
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
#ifndef MOBIUSE_DIRECT_AGG
    std::fprintf(stderr, "test_direct_bin must be compiled with -DMOBIUSE_DIRECT_AGG\n");
    return 1;
#endif
    std::mt19937 rng(11);
    test_merged_G_and_mask(rng);
    test_update(5, 0, rng);
    test_update(5, 3, rng);
    for (unsigned k : {0u, 1u, 2u}) {
        test_shared_train_step(k, 0, rng);
        test_shared_train_step(k, 2, rng);
    }
    if (failures != 0) {
        std::printf("%d checks failed\n", failures);
        return 1;
    }
    std::printf("all A08 direct aggregation checks passed\n");
    return 0;
}
