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

void expect_eq(int actual, int expected, const char* message) {
    if (actual != expected) {
        std::printf("FAIL %s actual=%d expected=%d\n", message, actual, expected);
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

// Host split table: plane 1 rows, then plane 2 rows, `pairs` values per row.
struct Table {
    int rows;
    int pairs;
    size_t at(int plane, int row, int p) const {
        return (static_cast<size_t>(plane) * rows + row) * pairs + p;
    }
};

int host_row_dist(const std::vector<uint8_t>& a, const Table& ta, int i, const std::vector<uint8_t>& b,
    const Table& tb, int j, unsigned k) {
    int total = 0;
    for (int p = 0; p < ta.pairs; ++p) {
        total += pair_dist_u8(a[ta.at(0, i, p)], a[ta.at(1, i, p)], b[tb.at(0, j, p)], b[tb.at(1, j, p)], k);
    }
    return total;
}

int host_score(const std::vector<uint8_t>& data, const Table& t, int head, int relation, int tail, unsigned k) {
    int total = 0;
    for (int p = 0; p < t.pairs; ++p) {
        uint8_t point1 = static_cast<uint8_t>(data[t.at(0, head, p)] + data[t.at(0, relation, p)]);
        uint8_t point2 = static_cast<uint8_t>(data[t.at(1, head, p)] + data[t.at(1, relation, p)]);
        total += pair_dist_u8(point1, point2, data[t.at(0, tail, p)], data[t.at(1, tail, p)], k);
    }
    return total;
}

// grad += sign * ∇f(h,r,t), f = dist(h+r, t); h,r get +d', t gets -d' (same split layout as data).
void host_triple_grad(const std::vector<uint8_t>& data, std::vector<int>& grad, const Table& t, unsigned k, int head,
    int relation, int tail, int sign) {
    for (int p = 0; p < t.pairs; ++p) {
        uint8_t point1 = static_cast<uint8_t>(data[t.at(0, head, p)] + data[t.at(0, relation, p)]);
        uint8_t point2 = static_cast<uint8_t>(data[t.at(1, head, p)] + data[t.at(1, relation, p)]);
        int g[2];
        pair_grad_u8(point1, point2, data[t.at(0, tail, p)], data[t.at(1, tail, p)], k, g[0], g[1]);
        for (int s = 0; s < 2; ++s) {
            grad[t.at(s, head, p)] += sign * g[s];
            grad[t.at(s, relation, p)] += sign * g[s];
            grad[t.at(s, tail, p)] -= sign * g[s];
        }
    }
}

void test_scalar() {
    const unsigned k = 1;
    expect_eq(pair_dist_u8(0, 0, 0, 0, k), 0, "zero self distance");
    expect_eq(fold8(0), 0, "fold 0");
    expect_eq(fold8(1), 1, "fold 1");
    expect_eq(fold8(128), 128, "fold 128");
    expect_eq(fold8(255), 1, "fold 255");
    expect_eq(pair_dist_u8(0, 0, 10, 20, k), 30, "small displacement j=0");
    expect_eq(pair_dist_u8(0, 0, 200, 200, k), 112, "large displacement picks j=1");
    int g1 = 0;
    int g2 = 0;
    pair_grad_u8(0, 0, 10, 20, k, g1, g2);
    expect(g1 == -1 && g2 == -1, "d' = -1 on the wrap arc");
    pair_grad_u8(10, 20, 0, 0, k, g1, g2);
    expect(g1 == 1 && g2 == 1, "d' = +1 on the short arc");
}

void test_cdist(unsigned k, int rows_a, int rows_b, int pairs, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    Table ta{rows_a, pairs};
    Table tb{rows_b, pairs};
    std::vector<uint8_t> A(2 * static_cast<size_t>(rows_a) * pairs);
    std::vector<uint8_t> B(2 * static_cast<size_t>(rows_b) * pairs);
    for (auto& v : A) v = static_cast<uint8_t>(byte(rng));
    for (auto& v : B) v = static_cast<uint8_t>(byte(rng));
    uint8_t* dA = upload(A);
    uint8_t* dB = upload(B);
    int32_t* dOut = nullptr;
    int ld = rows_b + 3;
    cudaMalloc(&dOut, static_cast<size_t>(rows_a) * ld * sizeof(int32_t));
    for (int swap = 0; swap < 2; ++swap) {
        mobius_cdist(dA, dA + ta.at(1, 0, 0), rows_a, dB, dB + tb.at(1, 0, 0), rows_b, pairs, k, swap != 0, dOut, ld);
        auto out = download(dOut, static_cast<size_t>(rows_a) * ld);
        bool ok = true;
        for (int i = 0; i < rows_a && ok; ++i) {
            for (int j = 0; j < rows_b; ++j) {
                int expected = swap ? host_row_dist(B, tb, j, A, ta, i, k) : host_row_dist(A, ta, i, B, tb, j, k);
                if (out[static_cast<size_t>(i) * ld + j] != expected) {
                    std::printf("cdist mismatch i=%d j=%d actual=%d expected=%d\n", i, j,
                        out[static_cast<size_t>(i) * ld + j], expected);
                    ok = false;
                    break;
                }
            }
        }
        char message[128];
        std::snprintf(message, sizeof(message), "mobius_cdist k=%u %dx%d pairs=%d swap=%d", k, rows_a, rows_b, pairs, swap);
        expect(ok, message);
    }
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dOut);
}

// One full training step on a random batch, compared with the per-triple definition.
// B = 0: chunk-shared negatives (K per chunk of K positives); B > 0: B tail + B head negatives
// per positive (independent), with K only the chunk length.
void test_step(unsigned k, int entities, int relations, int pairs, int K, int count, std::mt19937& rng,
    unsigned lr_shift = 3, int B = 0) {
    int rows = entities + relations;
    Table t{rows, pairs};
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> entity(0, entities - 1);
    std::uniform_int_distribution<int> relation(entities, rows - 1);
    std::uniform_int_distribution<int> residual(0, (1 << lr_shift) - 1);
    std::vector<uint8_t> data(2 * static_cast<size_t>(rows) * pairs);
    std::vector<int16_t> acc(data.size());
    for (auto& v : data) v = static_cast<uint8_t>(byte(rng));
    for (auto& v : acc) v = static_cast<int16_t>(residual(rng));
    int width = B > 0 ? B : K;
    std::vector<int> pos(static_cast<size_t>(count) * 3);
    for (int i = 0; i < count; ++i) {
        pos[i * 3] = entity(rng);
        pos[i * 3 + 1] = relation(rng);
        pos[i * 3 + 2] = entity(rng);
    }
    // Shared: neg = (chunks, K) for both sides. Independent: neg = tail negatives, neg_head = head.
    std::vector<int> neg(B > 0 ? static_cast<size_t>(count) * B : static_cast<size_t>(chunk_count(count, K)) * K);
    std::vector<int> neg_head(B > 0 ? neg.size() : 0);
    for (auto& v : neg) v = entity(rng);
    for (auto& v : neg_head) v = entity(rng);
    if (B > 0) {
        neg_head[0] = pos[0];  // e == h: head corruption masked
        neg[1] = pos[2];       // e == t: tail corruption masked
    } else {
        neg[0] = pos[0];
        neg[1] = pos[2];
    }
    auto tail_neg = [&](int i, int j) { return B > 0 ? neg[static_cast<size_t>(i) * B + j] : neg[(i / K) * K + j]; };
    auto head_neg = [&](int i, int j) {
        return B > 0 ? neg_head[static_cast<size_t>(i) * B + j] : neg[(i / K) * K + j];
    };

    Embeds entrel = embeds_create(rows, pairs);
    cudaMemcpy(entrel.data1, data.data(), data.size(), cudaMemcpyHostToDevice);
    Accs grad = accs_create(rows, pairs, 2);
    cudaMemcpy(grad.acc1, acc.data(), acc.size() * sizeof(int16_t), cudaMemcpyHostToDevice);
    int* dPos = upload(pos);
    int* dNeg = upload(neg);
    int* dNegHead = upload(neg_head);
    int32_t* dPosDist = nullptr;
    int32_t* dHead = nullptr;
    int32_t* dTail = nullptr;
    int32_t* dScoreHead = nullptr;
    int32_t* dScoreTail = nullptr;
    size_t cells = static_cast<size_t>(count) * width;
    cudaMalloc(&dPosDist, count * sizeof(int32_t));
    cudaMalloc(&dHead, cells * sizeof(int32_t));
    cudaMalloc(&dTail, cells * sizeof(int32_t));
    cudaMalloc(&dScoreHead, cells * sizeof(int32_t));
    cudaMalloc(&dScoreTail, cells * sizeof(int32_t));
    Workspace work = workspace_create(count + 5, K, pairs, B);
    Triplets triples{dPos, dNeg, count, K, nullptr, B, B > 0 ? dNegHead : nullptr};
    char message[192];
    const char* mode = B > 0 ? "independent" : "shared";

    // staging
    mobius_stage(entrel, triples, work);
    {
        Table tw{work.capacity, pairs};
        auto P = download(work.left_tail1, 2 * static_cast<size_t>(work.capacity) * pairs);
        auto Q = download(work.left_head1, 2 * static_cast<size_t>(work.capacity) * pairs);
        bool ok = true;
        for (int i = 0; i < count; ++i) {
            for (int s = 0; s < 2; ++s) {
                for (int p = 0; p < pairs; ++p) {
                    uint8_t h = data[t.at(s, pos[i * 3], p)];
                    uint8_t r = data[t.at(s, pos[i * 3 + 1], p)];
                    uint8_t tt = data[t.at(s, pos[i * 3 + 2], p)];
                    ok &= P[tw.at(s, i, p)] == static_cast<uint8_t>(h + r);
                    ok &= Q[tw.at(s, i, p)] == static_cast<uint8_t>(tt - r);
                }
            }
        }
        if (B == 0) {
            Table tr{work.layout.neg_capacity, pairs};
            auto Bv = download(work.right1, 2 * static_cast<size_t>(work.layout.neg_capacity) * pairs);
            for (size_t j = 0; j < neg.size(); ++j) {
                for (int s = 0; s < 2; ++s) {
                    for (int p = 0; p < pairs; ++p) {
                        ok &= Bv[tr.at(s, static_cast<int>(j), p)] == data[t.at(s, neg[j], p)];
                    }
                }
            }
        }
        std::snprintf(message, sizeof(message), "mobius_stage %s k=%u pairs=%d K=%d B=%d N=%d", mode, k, pairs, K, B, count);
        expect(ok, message);
    }

    // distances
    mobius_dist(entrel, triples, k, work, dPosDist, dHead, dTail);
    auto pos_dist = download(dPosDist, count);
    auto head_dist = download(dHead, cells);
    auto tail_dist = download(dTail, cells);
    {
        bool ok = true;
        for (int i = 0; i < count && ok; ++i) {
            int h = pos[i * 3];
            int r = pos[i * 3 + 1];
            int tt = pos[i * 3 + 2];
            ok &= pos_dist[i] == host_score(data, t, h, r, tt, k);
            for (int j = 0; j < width; ++j) {
                size_t slot = static_cast<size_t>(i) * width + j;
                ok &= head_dist[slot] == host_score(data, t, head_neg(i, j), r, tt, k);
                ok &= tail_dist[slot] == host_score(data, t, h, r, tail_neg(i, j), k);
            }
        }
        std::snprintf(message, sizeof(message), "mobius_dist %s f(h,r,t) f(e,r,t) f(h,r,e) k=%u pairs=%d K=%d B=%d N=%d",
            mode, k, pairs, K, B, count);
        expect(ok, message);
    }

    // margin = median of (neg - pos), so about half of the hinge terms are active
    std::vector<int> gaps;
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < width; ++j) {
            gaps.push_back(head_dist[static_cast<size_t>(i) * width + j] - pos_dist[i]);
        }
    }
    std::nth_element(gaps.begin(), gaps.begin() + gaps.size() / 2, gaps.end());
    int32_t margin = std::max(gaps[gaps.size() / 2], 1);

    cudaMemset(work.loss, 0, sizeof(unsigned long long));
    mobius_scores(triples, margin, dPosDist, dHead, dTail, dScoreHead, dScoreTail, work);
    auto score_head = download(dScoreHead, cells);
    auto score_tail = download(dScoreTail, cells);
    auto row_active = download(work.row_active, count);
    auto loss = download(work.loss, 1);
    {
        bool ok = true;
        unsigned long long expected_loss = 0;
        for (int i = 0; i < count; ++i) {
            int expected_active = 0;
            for (int j = 0; j < width; ++j) {
                size_t slot = static_cast<size_t>(i) * width + j;
                int sh = head_neg(i, j) == pos[i * 3] ? 0 : std::max(margin + pos_dist[i] - head_dist[slot], 0);
                int st = tail_neg(i, j) == pos[i * 3 + 2] ? 0 : std::max(margin + pos_dist[i] - tail_dist[slot], 0);
                ok &= score_head[slot] == sh && score_tail[slot] == st;
                expected_active += (sh > 0) + (st > 0);
                expected_loss += static_cast<unsigned long long>(sh) + st;
            }
            ok &= row_active[i] == expected_active;
        }
        ok &= loss[0] == expected_loss;
        std::snprintf(message, sizeof(message), "mobius_scores %s hinge/active/loss k=%u K=%d B=%d N=%d", mode, k, K, B, count);
        expect(ok, message);
    }

    // gradient + scatter/update; the second call checks that backward counters are cleared per batch
    mobius_grad(entrel, triples, k, dScoreHead, dScoreTail, work);
    mobius_grad(entrel, triples, k, dScoreHead, dScoreTail, work);
    std::vector<int> slot_of_row(rows, -1);
    std::vector<int> plan_rows;
    std::vector<int> plan_offsets;
    std::vector<int> plan_entries;
    build_scatter_plan(pos.data(), neg.data(), nullptr, count, K, work.layout, slot_of_row, plan_rows, plan_offsets,
        plan_entries, 1, B, B > 0 ? neg_head.data() : nullptr);
    int* dRows = upload(plan_rows);
    int* dOffsets = upload(plan_offsets);
    int* dEntries = upload(plan_entries);
    ScatterPlan plan{dRows, dOffsets, dEntries, static_cast<int>(plan_rows.size())};
    mobius_add(entrel, grad, plan, work.grad1, work.grad2, lr_shift);
    auto new_data = download(entrel.data1, data.size());
    auto new_acc = download(static_cast<const int16_t*>(grad.acc1), acc.size());

    std::vector<int> G(data.size(), 0);
    std::vector<char> touched(rows, 0);
    for (int i = 0; i < count; ++i) {
        int h = pos[i * 3];
        int r = pos[i * 3 + 1];
        int tt = pos[i * 3 + 2];
        touched[h] = touched[r] = touched[tt] = 1;
        for (int j = 0; j < width; ++j) {
            size_t slot = static_cast<size_t>(i) * width + j;
            int eh = head_neg(i, j);
            int et = tail_neg(i, j);
            touched[eh] = touched[et] = 1;
            if (score_head[slot] > 0) {
                host_triple_grad(data, G, t, k, h, r, tt, -1);
                host_triple_grad(data, G, t, k, eh, r, tt, +1);
            }
            if (score_tail[slot] > 0) {
                host_triple_grad(data, G, t, k, h, r, tt, -1);
                host_triple_grad(data, G, t, k, h, r, et, +1);
            }
        }
    }
    {
        bool ok = true;
        int reported = 0;
        for (int s = 0; s < 2; ++s) {
            for (int row = 0; row < rows; ++row) {
                for (int p = 0; p < pairs; ++p) {
                    size_t index = t.at(s, row, p);
                    int expected_acc = acc[index];
                    uint8_t expected_value = data[index];
                    if (touched[row]) {
                        int sum = acc[index] + G[index];
                        expected_value = static_cast<uint8_t>(data[index] + (sum >> lr_shift));
                        expected_acc = sum & ((1 << lr_shift) - 1);
                    }
                    if (new_data[index] != expected_value || new_acc[index] != expected_acc) {
                        ok = false;
                        if (reported++ < 5) {
                            std::printf("update mismatch plane=%d row=%d pair=%d value=%d/%d acc=%d/%d G=%d\n", s + 1, row,
                                p, new_data[index], expected_value, new_acc[index], expected_acc, G[index]);
                        }
                    }
                }
            }
        }
        std::snprintf(message, sizeof(message),
            "mobius_grad + mobius_add == per-triple SGD %s k=%u pairs=%d K=%d B=%d N=%d lr_shift=%u", mode, k, pairs, K,
            B, count, lr_shift);
        expect(ok, message);
    }

    // D_tail / D_head on the original embeddings
    {
        cudaMemcpy(entrel.data1, data.data(), data.size(), cudaMemcpyHostToDevice);
        std::vector<int> candidates(entities);
        for (int e = 0; e < entities; ++e) candidates[e] = e;
        int* dCandidates = upload(candidates);
        int32_t* dLink = nullptr;
        cudaMalloc(&dLink, entities * sizeof(int32_t));
        int h = pos[0];
        int r = pos[1];
        int tt = pos[2];
        D_tail(entrel, k, h, r, dCandidates, entities, dLink);
        auto tail_link = download(dLink, entities);
        D_head(entrel, k, r, tt, dCandidates, entities, dLink);
        auto head_link = download(dLink, entities);
        bool ok = true;
        for (int e = 0; e < entities; ++e) {
            ok &= tail_link[e] == host_score(data, t, h, r, e, k);
            ok &= head_link[e] == host_score(data, t, e, r, tt, k);
        }
        std::snprintf(message, sizeof(message), "D_tail/D_head k=%u pairs=%d", k, pairs);
        expect(ok, message);
        cudaFree(dCandidates);
        cudaFree(dLink);
    }

    workspace_destroy(work);
    embeds_destroy(entrel);
    accs_destroy(grad);
    for (void* p : {static_cast<void*>(dPos), static_cast<void*>(dNeg), static_cast<void*>(dNegHead),
             static_cast<void*>(dPosDist), static_cast<void*>(dHead), static_cast<void*>(dTail),
             static_cast<void*>(dScoreHead), static_cast<void*>(dScoreTail), static_cast<void*>(dRows),
             static_cast<void*>(dOffsets), static_cast<void*>(dEntries)}) {
        cudaFree(p);
    }
}

// mobius_add with empty contribution lists is the plain (Acc+0)>>3 update on the listed rows.
void test_add_only() {
    const int rows = 6;
    const int pairs = 4;
    Table t{rows, pairs};
    std::vector<uint8_t> data(2 * rows * pairs);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(13 * i + 7);
    std::vector<int16_t> acc(data.size(), 11);  // step = 1, residual = 3
    std::vector<int> plan_rows = {0, 1, 4};
    std::vector<int> offsets = {0, 0, 0, 0};
    std::vector<int> entries;
    Embeds entrel = embeds_create(rows, pairs);
    cudaMemcpy(entrel.data1, data.data(), data.size(), cudaMemcpyHostToDevice);
    Accs grad = accs_create(rows, pairs, 2);
    cudaMemcpy(grad.acc1, acc.data(), acc.size() * sizeof(int16_t), cudaMemcpyHostToDevice);
    int* dRows = upload(plan_rows);
    int* dOffsets = upload(offsets);
    int* dEntries = upload(entries);
    int16_t* dGrad = nullptr;
    cudaMalloc(&dGrad, 2 * pairs * sizeof(int16_t));
    ScatterPlan plan{dRows, dOffsets, dEntries, 3};
    mobius_add(entrel, grad, plan, dGrad, dGrad + pairs, 3);
    auto new_data = download(entrel.data1, data.size());
    auto new_acc = download(static_cast<const int16_t*>(grad.acc1), acc.size());
    bool ok = true;
    for (int s = 0; s < 2; ++s) {
        for (int row = 0; row < rows; ++row) {
            bool listed = row == 0 || row == 1 || row == 4;
            for (int p = 0; p < pairs; ++p) {
                size_t index = t.at(s, row, p);
                ok &= new_data[index] == static_cast<uint8_t>(data[index] + (listed ? 1 : 0));
                ok &= new_acc[index] == (listed ? 3 : 11);
            }
        }
    }
    expect(ok, "mobius_add applies Acc>>3 and keeps Acc&=7 only on listed rows (both planes)");
    embeds_destroy(entrel);
    accs_destroy(grad);
    for (void* p : {static_cast<void*>(dRows), static_cast<void*>(dOffsets), static_cast<void*>(dEntries),
             static_cast<void*>(dGrad)}) {
        cudaFree(p);
    }
}

// Split checkpoints round-trip; interleaved (pre-split) files are converted on load.
void test_checkpoint() {
    Checkpoint c;
    c.rows = 3;
    c.pairs = 4;
    c.entities = 2;
    c.relations = 1;
    c.k_alpha = 1;
    c.data.resize(2 * 3 * 4);
    for (size_t i = 0; i < c.data.size(); ++i) c.data[i] = static_cast<uint8_t>(i * 7 + 1);
    write_checkpoint("/tmp/mobius_test_split.bin", c);
    Checkpoint back = read_checkpoint("/tmp/mobius_test_split.bin");
    bool ok = back.rows == 3 && back.pairs == 4 && back.entities == 2 && back.relations == 1 && back.k_alpha == 1 &&
        back.data == c.data;
    {
        FILE* f = std::fopen("/tmp/mobius_test_interleaved.bin", "wb");
        int header[5] = {3, 8, 2, 1, 1};
        std::fwrite(header, sizeof(int), 5, f);
        Table t{3, 4};
        for (int row = 0; row < 3; ++row) {
            for (int p = 0; p < 4; ++p) {
                std::fputc(c.data[t.at(0, row, p)], f);
                std::fputc(c.data[t.at(1, row, p)], f);
            }
        }
        std::fclose(f);
    }
    Checkpoint old = read_checkpoint("/tmp/mobius_test_interleaved.bin");
    ok &= old.pairs == 4 && old.data == c.data;
    expect(ok, "checkpoint split round trip + interleaved conversion");
}

}  // namespace

int main() {
    std::mt19937 rng(7);
    test_scalar();
    test_checkpoint();
    for (unsigned k : {0u, 1u, 2u, 3u}) {
        test_cdist(k, 37, 45, 136, rng);
        test_step(k, 20, 4, 4, 4, 10, rng);
        test_step(k, 150, 7, 136, 70, 145, rng);
        test_step(k, 150, 7, 136, 70, 145, rng, 3, 5);
    }
    test_cdist(8, 5, 9, 16, rng);
    test_step(1, 700, 12, 256, 256, 600, rng);
    test_step(1, 700, 12, 256, 256, 600, rng, 9);
    test_step(1, 900, 9, 20, 300, 650, rng);
    test_step(2, 900, 9, 20, 300, 650, rng);
    test_step(1, 300, 9, 20, 256, 300, rng, 8, 32);
    test_add_only();
    if (failures != 0) {
        std::printf("%d checks failed\n", failures);
        return 1;
    }
    std::printf("all kernel checks passed\n");
    return 0;
}
