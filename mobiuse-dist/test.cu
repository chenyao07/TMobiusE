// Unit tests of the multi-GPU paths against host references on split (data1 / data2) tables:
// half-edge chunks (chunk_sides), the replica grad_mask, the split grad, ordered/partial mobius_add,
// the relation step + cross-copy sums (rel_add, rel_sum_add, rel_reduce with per-copy row offsets)
// and push, for chunk-shared and independent (per-positive) negatives.
// Everything runs on one device; "copies" of the table stand in for the GPUs.
// Host tables mirror the device allocation: plane 1 (rows, pairs) followed by plane 2.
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

// Coordinate (plane, row, torus j) of a split table with `rows` rows.
size_t at(int rows, int pairs, int plane, int row, int j) {
    return (static_cast<size_t>(plane) * rows + row) * pairs + j;
}

Embeds embeds_view(uint8_t* data, int rows, int pairs) {
    return Embeds{data, data + static_cast<size_t>(rows) * pairs, rows, pairs};
}

Accs accs_view(void* data, int rows, int pairs, int first_row, int bytes) {
    return Accs{data, static_cast<uint8_t*>(data) + static_cast<size_t>(rows) * pairs * bytes, rows, pairs, first_row,
        bytes};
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

// grad += sign * ∇f(h,r,t), f = dist(h+r, t); h,r get +d', t gets -d'.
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

// Acc of `bytes` per coordinate on the device (host reference keeps int16).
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

// Host --hard: keep the `hard` largest positive scores in [begin, width) (ties: lowest index).
void host_hard_select(int32_t* scores, int width, int hard, int begin = 0) {
    std::vector<int> order;
    for (int j = begin; j < width; ++j) {
        if (scores[j] > 0) order.push_back(j);
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    for (size_t x = hard; x < order.size(); ++x) scores[order[x]] = 0;
}

// Host --semi-hard (with optional --hard): hard band s >= margin, semi band 0 < s < margin.
// Only [begin, width) is trimmed (--vis-hard prefix stays).
void host_band_select(int32_t* scores, int width, int keep_hard, int keep_semi, int32_t margin, int begin = 0) {
    std::vector<int> hard_order;
    std::vector<int> semi_order;
    for (int j = begin; j < width; ++j) {
        if (scores[j] >= margin) {
            hard_order.push_back(j);
        } else if (scores[j] > 0) {
            semi_order.push_back(j);
        }
    }
    auto by_score = [&](int a, int b) { return scores[a] > scores[b]; };
    std::stable_sort(hard_order.begin(), hard_order.end(), by_score);
    std::stable_sort(semi_order.begin(), semi_order.end(), by_score);
    if (keep_hard == 0) {
        for (int j : hard_order) scores[j] = 0;
    } else {
        for (size_t x = static_cast<size_t>(keep_hard); x < hard_order.size(); ++x) scores[hard_order[x]] = 0;
    }
    for (size_t x = static_cast<size_t>(keep_semi); x < semi_order.size(); ++x) scores[semi_order[x]] = 0;
}

// One training step with random chunk sides and a random replica mask, compared with per-triple
// SGD in which a disabled side contributes nothing and masked rows (and their Acc) stay unchanged.
// The update runs in two ordered parts, like the trainer's push-first / remaining split.
// B > 0: independent negatives (B tail and B head negatives per positive, chunks of K only carry sides).
// hard / semi_hard: selection in mobius_scores; the gradient check then covers only the kept cells.
void test_masked_step(unsigned k, int entities, int relations, int pairs, int K, int count, std::mt19937& rng,
    unsigned lr_shift, int bytes, int B = 0, int hard = 0, int semi_hard = 0, int select_begin = 0) {
    int rows = entities + relations;
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> entity(0, entities - 1);
    std::uniform_int_distribution<int> relation(entities, rows - 1);
    std::uniform_int_distribution<int> residual(0, (1 << lr_shift) - 1);
    std::uniform_int_distribution<int> side(1, 3);
    std::vector<uint8_t> data(2 * static_cast<size_t>(rows) * pairs);
    std::vector<int16_t> acc(data.size());
    for (auto& v : data) v = static_cast<uint8_t>(byte(rng));
    for (auto& v : acc) v = static_cast<int16_t>(residual(rng));
    int chunks = chunk_count(count, K);
    std::vector<int> pos(static_cast<size_t>(count) * 3);
    int W = B > 0 ? B : K;  // negatives per positive per side
    std::vector<int> neg(B > 0 ? static_cast<size_t>(count) * B : static_cast<size_t>(chunks) * K);
    std::vector<int> neg_head(B > 0 ? static_cast<size_t>(count) * B : 0);
    std::vector<int> sides(chunks);
    auto tail_neg = [&](int i, int j) { return B > 0 ? neg[static_cast<size_t>(i) * B + j] : neg[(i / K) * K + j]; };
    auto head_neg = [&](int i, int j) { return B > 0 ? neg_head[static_cast<size_t>(i) * B + j] : neg[(i / K) * K + j]; };
    for (int i = 0; i < count; ++i) {
        pos[i * 3] = entity(rng);
        pos[i * 3 + 1] = relation(rng);
        pos[i * 3 + 2] = entity(rng);
    }
    for (auto& v : neg) v = entity(rng);
    for (auto& v : neg_head) v = entity(rng);
    for (auto& v : sides) v = side(rng);
    std::vector<uint32_t> mask((rows + 31) / 32, 0);
    std::vector<char> writable(rows);
    for (int row = 0; row < rows; ++row) {
        writable[row] = row >= entities || byte(rng) < 192;  // relations always writable
        if (writable[row]) mask[row >> 5] |= 1u << (row & 31);
    }

    uint8_t* dData = upload(data);
    void* dAcc = upload_acc(acc, bytes);
    int* dPos = upload(pos);
    int* dNeg = upload(neg);
    int* dNegHead = B > 0 ? upload(neg_head) : nullptr;
    int* dSides = upload(sides);
    uint32_t* dMask = upload(mask);
    size_t cells = static_cast<size_t>(count) * W;
    int32_t* dPosDist = nullptr;
    int32_t* dHead = nullptr;
    int32_t* dTail = nullptr;
    int32_t* dScoreHead = nullptr;
    int32_t* dScoreTail = nullptr;
    cudaMalloc(&dPosDist, count * sizeof(int32_t));
    cudaMalloc(&dHead, cells * sizeof(int32_t));
    cudaMalloc(&dTail, cells * sizeof(int32_t));
    cudaMalloc(&dScoreHead, cells * sizeof(int32_t));
    cudaMalloc(&dScoreTail, cells * sizeof(int32_t));
    Workspace work = workspace_create(count + 5, K, pairs, B);
    Embeds entrel = embeds_view(dData, rows, pairs);
    Accs grad = accs_view(dAcc, rows, pairs, 0, bytes);
    Triplets triples{dPos, dNeg, count, K, dSides, B, dNegHead};
    char message[200];

    mobius_dist(entrel, triples, k, work, dPosDist, dHead, dTail);
    auto pos_dist = download(dPosDist, count);
    auto head_dist = download(dHead, cells);
    auto tail_dist = download(dTail, cells);
    {
        bool ok = true;
        for (int i = 0; i < count && ok; ++i) {
            int h = pos[i * 3];
            int r = pos[i * 3 + 1];
            int t = pos[i * 3 + 2];
            int s = sides[i / K];
            ok &= pos_dist[i] == host_score(data, rows, pairs, h, r, t, k);
            for (int j = 0; j < W; ++j) {
                size_t slot = static_cast<size_t>(i) * W + j;
                if (s & kSideHead) ok &= head_dist[slot] == host_score(data, rows, pairs, head_neg(i, j), r, t, k);
                if (s & kSideTail) ok &= tail_dist[slot] == host_score(data, rows, pairs, h, r, tail_neg(i, j), k);
            }
        }
        std::snprintf(message, sizeof(message), "mobius_dist enabled sides k=%u pairs=%d K=%d B=%d N=%d chunks=%d", k,
            pairs, K, B, count, chunks);
        expect(ok, message);
    }

    std::vector<int> gaps;
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < W; ++j) {
            int s = sides[i / K];
            size_t slot = static_cast<size_t>(i) * W + j;
            gaps.push_back((s & kSideHead ? head_dist[slot] : tail_dist[slot]) - pos_dist[i]);
        }
    }
    std::nth_element(gaps.begin(), gaps.begin() + gaps.size() / 2, gaps.end());
    int32_t margin = std::max(gaps[gaps.size() / 2], 1);

    cudaMemset(work.loss, 0, sizeof(unsigned long long));
    mobius_scores(triples, margin, dPosDist, dHead, dTail, dScoreHead, dScoreTail, work, 0, {}, hard, semi_hard,
        select_begin);
    auto score_head = download(dScoreHead, cells);
    auto score_tail = download(dScoreTail, cells);
    auto loss = download(work.loss, 1);
    std::vector<int32_t> raw_head(cells);  // before --hard / --semi-hard selection
    std::vector<int32_t> raw_tail(cells);
    {
        bool ok = true;
        unsigned long long expected_loss = 0;
        std::vector<int32_t> expected_head(cells);
        std::vector<int32_t> expected_tail(cells);
        int dropped = 0;
        for (int i = 0; i < count; ++i) {
            int s = sides[i / K];
            for (int j = 0; j < W; ++j) {
                size_t slot = static_cast<size_t>(i) * W + j;
                int sh = !(s & kSideHead) || head_neg(i, j) == pos[i * 3] ? 0
                                                                          : std::max(margin + pos_dist[i] - head_dist[slot], 0);
                int st = !(s & kSideTail) || tail_neg(i, j) == pos[i * 3 + 2]
                    ? 0
                    : std::max(margin + pos_dist[i] - tail_dist[slot], 0);
                expected_head[slot] = raw_head[slot] = sh;
                expected_tail[slot] = raw_tail[slot] = st;
                expected_loss += static_cast<unsigned long long>(sh) + st;
            }
            if (semi_hard > 0 || hard > 0) {
                for (auto* side_scores : {&expected_head, &expected_tail}) {
                    int before = 0;
                    int after = 0;
                    int32_t* row = side_scores->data() + static_cast<size_t>(i) * W;
                    for (int j = 0; j < W; ++j) before += row[j] > 0;
                    if (semi_hard > 0) {
                        host_band_select(row, W, hard, semi_hard, margin, select_begin);
                    } else {
                        host_hard_select(row, W, hard, select_begin);
                    }
                    for (int j = 0; j < W; ++j) after += row[j] > 0;
                    dropped += before - after;
                }
            }
        }
        ok &= score_head == expected_head && score_tail == expected_tail;
        ok &= loss[0] == expected_loss;
        std::snprintf(message, sizeof(message),
            "mobius_scores disabled sides score 0 k=%u K=%d B=%d N=%d hard=%d semi_hard=%d dropped=%d", k, K, B, count,
            hard, semi_hard, dropped);
        expect(ok, message);
    }
    {
        // A quarter of the corrupted triples are "known": their scores must drop to 0.
        std::vector<unsigned long long> keys;
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < W; ++j) {
                if (byte(rng) < 32) keys.push_back(triple_key(head_neg(i, j), pos[i * 3 + 1], pos[i * 3 + 2]));
                if (byte(rng) < 32) keys.push_back(triple_key(pos[i * 3], pos[i * 3 + 1], tail_neg(i, j)));
            }
        }
        size_t capacity = 1;
        while (capacity < 2 * keys.size() + 2) capacity *= 2;
        std::vector<unsigned long long> table(capacity, kTripleSetEmpty);
        for (unsigned long long key : keys) {
            size_t index = triple_hash(key) & (capacity - 1);
            while (table[index] != kTripleSetEmpty && table[index] != key) index = (index + 1) & (capacity - 1);
            table[index] = key;
        }
        std::sort(keys.begin(), keys.end());
        unsigned long long* dKeys = upload(table);
        int32_t* dFilteredHead = nullptr;
        int32_t* dFilteredTail = nullptr;
        cudaMalloc(&dFilteredHead, cells * sizeof(int32_t));
        cudaMalloc(&dFilteredTail, cells * sizeof(int32_t));
        cudaMemset(work.loss, 0, sizeof(unsigned long long));
        mobius_scores(triples, margin, dPosDist, dHead, dTail, dFilteredHead, dFilteredTail, work, 0,
            TripleSet{dKeys, static_cast<unsigned>(capacity - 1)});
        auto filtered_head = download(dFilteredHead, cells);
        auto filtered_tail = download(dFilteredTail, cells);
        auto filtered_loss = download(work.loss, 1);
        auto known = [&](int h, int r, int t) {
            return std::binary_search(keys.begin(), keys.end(), triple_key(h, r, t));
        };
        bool ok = true;
        unsigned long long expected_loss = 0;
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < W; ++j) {
                size_t slot = static_cast<size_t>(i) * W + j;
                int sh = known(head_neg(i, j), pos[i * 3 + 1], pos[i * 3 + 2]) ? 0 : raw_head[slot];
                int st = known(pos[i * 3], pos[i * 3 + 1], tail_neg(i, j)) ? 0 : raw_tail[slot];
                ok &= filtered_head[slot] == sh && filtered_tail[slot] == st;
                expected_loss += static_cast<unsigned long long>(sh) + st;
            }
        }
        ok &= filtered_loss[0] == expected_loss;
        std::snprintf(message, sizeof(message), "mobius_scores known triples score 0 k=%u K=%d B=%d N=%d", k, K, B, count);
        expect(ok, message);
        cudaFree(dKeys);
        cudaFree(dFilteredHead);
        cudaFree(dFilteredTail);
        // Recompute the unfiltered activity counters the gradient checks below rely on.
        cudaMemset(work.loss, 0, sizeof(unsigned long long));
        mobius_scores(triples, margin, dPosDist, dHead, dTail, dScoreHead, dScoreTail, work, 0, {}, hard, semi_hard,
        select_begin);
    }

    mobius_grad_pos(entrel, triples, k, dScoreHead, dScoreTail, work);
    mobius_grad_left(triples, k, dScoreHead, dScoreTail, work);
    mobius_grad_right(triples, work);
    std::vector<int> slot_of_row(rows, -1);
    std::vector<int> plan_rows;
    std::vector<int> plan_offsets;
    std::vector<int> plan_entries;
    build_scatter_plan(pos.data(), neg.data(), sides.data(), count, K, work.layout, slot_of_row, plan_rows, plan_offsets,
        plan_entries, 1, B, neg_head.data());
    {
        // Threaded plan: same rows, each with the same contribution list, slot_of_row restored.
        std::vector<int> t_rows, t_offsets, t_entries;
        build_scatter_plan(pos.data(), neg.data(), sides.data(), count, K, work.layout, slot_of_row, t_rows, t_offsets,
            t_entries, 4, B, neg_head.data());
        std::vector<std::vector<int>> serial_lists(rows), threaded_lists(rows);
        for (size_t u = 0; u < plan_rows.size(); ++u) {
            serial_lists[plan_rows[u]].assign(plan_entries.begin() + plan_offsets[u], plan_entries.begin() + plan_offsets[u + 1]);
        }
        for (size_t u = 0; u < t_rows.size(); ++u) {
            threaded_lists[t_rows[u]].assign(t_entries.begin() + t_offsets[u], t_entries.begin() + t_offsets[u + 1]);
        }
        bool ok = t_rows.size() == plan_rows.size() && serial_lists == threaded_lists &&
            std::all_of(slot_of_row.begin(), slot_of_row.end(), [](int s) { return s == -1; });
        std::snprintf(message, sizeof(message), "build_scatter_plan threads=4 matches serial k=%u K=%d B=%d N=%d", k, K, B,
            count);
        expect(ok, message);
    }
    int* dRows = upload(plan_rows);
    int* dOffsets = upload(plan_offsets);
    int* dEntries = upload(plan_entries);
    ScatterPlan plan{dRows, dOffsets, dEntries, static_cast<int>(plan_rows.size())};
    std::vector<int> order(plan_rows.size());
    for (size_t u = 0; u < order.size(); ++u) order[u] = static_cast<int>(u);
    std::shuffle(order.begin(), order.end(), rng);
    int* dOrder = upload(order);
    int split = static_cast<int>(order.size() / 3);
    mobius_add(entrel, grad, plan, work.grad1, work.grad2, lr_shift, 0, dMask, dOrder, split);
    mobius_add(entrel, grad, plan, work.grad1, work.grad2, lr_shift, 0, dMask, dOrder + split,
        static_cast<int>(order.size()) - split);
    auto new_data = download(dData, data.size());
    auto new_acc = download_acc(dAcc, acc.size(), bytes);

    // Rows outside the plan have G = 0 and Acc < 2^S, so the update formula leaves them unchanged.
    std::vector<int> G(data.size(), 0);
    for (int i = 0; i < count; ++i) {
        int h = pos[i * 3];
        int r = pos[i * 3 + 1];
        int t = pos[i * 3 + 2];
        for (int j = 0; j < W; ++j) {
            size_t slot = static_cast<size_t>(i) * W + j;
            if (score_head[slot] > 0) {
                host_triple_grad(data, G, rows, pairs, k, h, r, t, -1);
                host_triple_grad(data, G, rows, pairs, k, head_neg(i, j), r, t, +1);
            }
            if (score_tail[slot] > 0) {
                host_triple_grad(data, G, rows, pairs, k, h, r, t, -1);
                host_triple_grad(data, G, rows, pairs, k, h, r, tail_neg(i, j), +1);
            }
        }
    }
    {
        bool ok = true;
        int reported = 0;
        for (size_t index = 0; index < data.size(); ++index) {
            int row = static_cast<int>((index / pairs) % rows);
            int expected_acc = acc[index];
            uint8_t expected_value = data[index];
            if (writable[row]) {
                int sum = acc[index] + G[index];
                expected_value = static_cast<uint8_t>(data[index] + (sum >> lr_shift));
                expected_acc = sum & ((1 << lr_shift) - 1);
            }
            if (new_data[index] != expected_value || new_acc[index] != expected_acc) {
                ok = false;
                if (reported++ < 5) {
                    std::printf("update mismatch plane=%d row=%d torus=%d value=%d/%d acc=%d/%d G=%d writable=%d\n",
                        static_cast<int>(index / (static_cast<size_t>(rows) * pairs)), row, static_cast<int>(index % pairs),
                        new_data[index], expected_value, new_acc[index], expected_acc, G[index], writable[row]);
                }
            }
        }
        std::snprintf(message, sizeof(message),
            "split grad + masked ordered add == per-triple SGD on enabled sides k=%u pairs=%d K=%d B=%d N=%d lr_shift=%u",
            k, pairs, K, B, count, lr_shift);
        expect(ok, message);
    }

    workspace_destroy(work);
    for (void* p : {static_cast<void*>(dData), static_cast<void*>(dAcc), static_cast<void*>(dPos),
             static_cast<void*>(dNeg), static_cast<void*>(dSides), static_cast<void*>(dMask),
             static_cast<void*>(dPosDist), static_cast<void*>(dHead), static_cast<void*>(dTail),
             static_cast<void*>(dScoreHead), static_cast<void*>(dScoreTail), static_cast<void*>(dRows),
             static_cast<void*>(dOffsets), static_cast<void*>(dEntries), static_cast<void*>(dOrder),
             static_cast<void*>(dNegHead)}) {
        cudaFree(p);
    }
}

// Relation update across `gpus` table copies. Copy g has rel_begin[g] filler rows before its
// relation segment, its own Acc residual and its own plan (some slots empty). Reference per plane:
//   s_g = Acc_g + sum of g's entries, step_g = (s_g >> S) mod 256, Acc_g = s_g mod 2^S,
//   H += sum_g step_g (mod 256) on every copy.
// Checked: rel_step + rel_sum_add, rel_step(skip_empty) + rel_reduce over slot ranges, and for one
// copy rel_step + rel_add == mobius_add. Acc (`bytes` per coordinate) covers only the relation
// segment (first_row = rel_begin).
void test_relations(
    int gpus, int relations, int slots, int pairs, unsigned lr_shift, std::mt19937& rng, int max_step, int bytes) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> residual(0, (1 << lr_shift) - 1);
    std::uniform_int_distribution<int> value(-300, 300);
    std::uniform_int_distribution<int> entry_count(0, 4);
    const int grad_rows = 64;
    std::vector<int> slot_relation(relations);
    for (int r = 0; r < relations; ++r) slot_relation[r] = r;
    std::shuffle(slot_relation.begin(), slot_relation.end(), rng);
    slot_relation.resize(slots);
    std::vector<uint8_t> H(2 * static_cast<size_t>(relations) * pairs);  // relation rows, both planes
    for (auto& v : H) v = static_cast<uint8_t>(byte(rng));

    struct Copy {
        int rel_begin;
        int rows;
        std::vector<uint8_t> table;
        std::vector<int16_t> acc, grad;
        std::vector<int> rows_of_slot, offsets, entries;
        uint8_t *d_table, *d_step;
        void* d_acc;
        int16_t* d_grad;
        int *d_rows, *d_offsets, *d_entries;
    };
    std::vector<Copy> copies(gpus);
    std::vector<int> expected_step(2 * static_cast<size_t>(slots) * pairs, 0);  // (slots, 2, pairs)
    for (int g = 0; g < gpus; ++g) {
        Copy& c = copies[g];
        c.rel_begin = 3 + 5 * g;
        c.rows = c.rel_begin + relations;
        c.table.resize(2 * static_cast<size_t>(c.rows) * pairs);
        for (auto& v : c.table) v = static_cast<uint8_t>(byte(rng));
        for (int plane = 0; plane < 2; ++plane) {
            for (int r = 0; r < relations; ++r) {
                for (int j = 0; j < pairs; ++j) {
                    c.table[at(c.rows, pairs, plane, c.rel_begin + r, j)] = H[at(relations, pairs, plane, r, j)];
                }
            }
        }
        c.acc.resize(H.size());
        for (auto& v : c.acc) v = static_cast<int16_t>(residual(rng));
        c.grad.resize(2 * static_cast<size_t>(grad_rows) * pairs);  // grad1 rows, then grad2 rows
        for (auto& v : c.grad) v = static_cast<int16_t>(value(rng));
        c.offsets.push_back(0);
        for (int u = 0; u < slots; ++u) {
            c.rows_of_slot.push_back(c.rel_begin + slot_relation[u]);
            int n = (g + u) % 3 == 0 ? 0 : entry_count(rng);  // guarantee empty slots
            for (int e = 0; e < n; ++e) c.entries.push_back((byte(rng) % grad_rows) << 1 | (byte(rng) & 1));
            c.offsets.push_back(static_cast<int>(c.entries.size()));
        }
    }
    // Host reference.
    std::vector<std::vector<int16_t>> expected_acc(gpus);
    for (int g = 0; g < gpus; ++g) {
        Copy& c = copies[g];
        expected_acc[g] = c.acc;
        for (int u = 0; u < slots; ++u) {
            for (int plane = 0; plane < 2; ++plane) {
                for (int j = 0; j < pairs; ++j) {
                    size_t index = at(relations, pairs, plane, c.rows_of_slot[u] - c.rel_begin, j);
                    int s = c.acc[index];
                    for (int e = c.offsets[u]; e < c.offsets[u + 1]; ++e) {
                        int v = c.grad[at(grad_rows, pairs, plane, c.entries[e] >> 1, j)];
                        s += (c.entries[e] & 1) ? -v : v;
                    }
                    int step = s >> lr_shift;
                    if (max_step > 0) step = std::min(std::max(step, -max_step), max_step);
                    expected_step[(static_cast<size_t>(u) * 2 + plane) * pairs + j] += step & 255;
                    expected_acc[g][index] = static_cast<int16_t>(s & ((1 << lr_shift) - 1));
                }
            }
        }
    }
    std::vector<uint8_t> expected_H = H;
    for (int u = 0; u < slots; ++u) {
        for (int plane = 0; plane < 2; ++plane) {
            for (int j = 0; j < pairs; ++j) {
                size_t index = at(relations, pairs, plane, slot_relation[u], j);
                expected_H[index] =
                    static_cast<uint8_t>(H[index] + expected_step[(static_cast<size_t>(u) * 2 + plane) * pairs + j]);
            }
        }
    }
    auto check = [&](const char* what) {
        bool ok = true;
        for (int g = 0; g < gpus; ++g) {
            Copy& c = copies[g];
            auto table = download(c.d_table, c.table.size());
            auto acc = download_acc(c.d_acc, c.acc.size(), bytes);
            for (int plane = 0; plane < 2; ++plane) {
                for (int row = 0; row < c.rows; ++row) {
                    for (int j = 0; j < pairs; ++j) {
                        uint8_t want = row < c.rel_begin ? c.table[at(c.rows, pairs, plane, row, j)]
                                                         : expected_H[at(relations, pairs, plane, row - c.rel_begin, j)];
                        ok &= table[at(c.rows, pairs, plane, row, j)] == want;
                    }
                }
            }
            ok &= acc == expected_acc[g];
        }
        char message[160];
        std::snprintf(message, sizeof(message),
            "%s gpus=%d relations=%d slots=%d pairs=%d lr_shift=%u max_step=%d acc_bytes=%d", what, gpus, relations,
            slots, pairs, lr_shift, max_step, bytes);
        expect(ok, message);
    };
    auto reset = [&]() {
        for (Copy& c : copies) {
            c.d_table = upload(c.table);
            c.d_acc = upload_acc(c.acc, bytes);
            c.d_grad = upload(c.grad);
            c.d_rows = upload(c.rows_of_slot);
            c.d_offsets = upload(c.offsets);
            c.d_entries = upload(c.entries);
            cudaMalloc(&c.d_step, std::max<size_t>(2 * static_cast<size_t>(slots) * pairs, 1));
        }
    };
    auto release = [&]() {
        for (Copy& c : copies) {
            for (void* p : {static_cast<void*>(c.d_table), c.d_acc, static_cast<void*>(c.d_grad),
                     static_cast<void*>(c.d_rows), static_cast<void*>(c.d_offsets), static_cast<void*>(c.d_entries),
                     static_cast<void*>(c.d_step)}) {
                cudaFree(p);
            }
        }
    };
    auto grad2 = [&](const Copy& c) { return c.d_grad + static_cast<size_t>(grad_rows) * pairs; };

    reset();
    PeerRows steps{};
    PeerRows tables{};
    PeerSlots offsets{};
    PeerOffsets rel_begin{};
    for (int g = 0; g < gpus; ++g) {
        Copy& c = copies[g];
        Accs acc = accs_view(c.d_acc, relations, pairs, c.rel_begin, bytes);
        mobius_rel_step(acc, c.d_rows, c.d_offsets, c.d_entries, slots, c.d_grad, grad2(c), lr_shift, c.d_step, 0,
            false, max_step);
        steps.data[g] = c.d_step;
    }
    for (int g = 0; g < gpus; ++g) {
        Copy& c = copies[g];
        Embeds entrel = embeds_view(c.d_table, c.rows, pairs);
        mobius_rel_sum_add(entrel, c.d_rows, slots, steps, gpus);
    }
    check("rel_step + rel_sum_add");
    release();

    reset();
    for (int g = 0; g < gpus; ++g) {
        Copy& c = copies[g];
        Accs acc = accs_view(c.d_acc, relations, pairs, c.rel_begin, bytes);
        mobius_rel_step(acc, c.d_rows, c.d_offsets, c.d_entries, slots, c.d_grad, grad2(c), lr_shift, c.d_step, 0,
            true, max_step);
        steps.data[g] = c.d_step;
        tables.data[g] = c.d_table;
        tables.plane[g] = static_cast<size_t>(c.rows) * pairs;
        offsets.data[g] = c.d_offsets;
        rel_begin.value[g] = c.rel_begin;
    }
    for (int g = 0; g < gpus; ++g) {
        mobius_rel_reduce(pairs, copies[g].d_rows, slots * g / gpus, slots * (g + 1) / gpus, steps, offsets, tables,
            rel_begin, gpus, g);
    }
    check("rel_step(skip_empty) + rel_reduce");
    release();

    if (gpus == 1) {
        Copy& c = copies[0];
        reset();
        Accs acc = accs_view(c.d_acc, relations, pairs, c.rel_begin, bytes);
        Embeds entrel = embeds_view(c.d_table, c.rows, pairs);
        ScatterPlan plan{c.d_rows, c.d_offsets, c.d_entries, slots};
        mobius_add(entrel, acc, plan, c.d_grad, grad2(c), lr_shift, 0, nullptr, nullptr, 0, max_step);
        check("mobius_add on one copy");
        release();
        reset();
        acc = accs_view(c.d_acc, relations, pairs, c.rel_begin, bytes);
        entrel = embeds_view(c.d_table, c.rows, pairs);
        mobius_rel_step(acc, c.d_rows, c.d_offsets, c.d_entries, slots, c.d_grad, grad2(c), lr_shift, c.d_step, 0,
            false, max_step);
        mobius_rel_add(entrel, c.d_rows, slots, c.d_step);
        check("rel_step + rel_add (== mobius_add)");
        release();
    }
}

// Tables of different row counts per copy, so each peer's plane offset differs.
void test_push(int gpus, int rows, int pairs, int count, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<int> table_rows(gpus);
    std::vector<std::vector<uint8_t>> tables(gpus);
    PeerRows peers{};
    for (int g = 0; g < gpus; ++g) {
        table_rows[g] = rows + 7 * g;
        tables[g].resize(2 * static_cast<size_t>(table_rows[g]) * pairs);
        for (auto& v : tables[g]) v = static_cast<uint8_t>(byte(rng));
        peers.data[g] = upload(tables[g]);
        peers.plane[g] = static_cast<size_t>(table_rows[g]) * pairs;
    }
    std::vector<int> triples;
    std::vector<std::vector<uint8_t>> expected = tables;
    std::vector<std::vector<char>> used(gpus);
    for (int g = 0; g < gpus; ++g) used[g].assign(table_rows[g], 0);
    for (int i = 0; i < count; ++i) {
        int src = byte(rng) % table_rows[0];
        int peer = 1 + byte(rng) % (gpus - 1);
        int dst = byte(rng) % table_rows[peer];
        if (used[peer][dst]) continue;
        used[peer][dst] = 1;
        triples.insert(triples.end(), {src, dst, peer});
        for (int plane = 0; plane < 2; ++plane) {
            for (int j = 0; j < pairs; ++j) {
                expected[peer][at(table_rows[peer], pairs, plane, dst, j)] = tables[0][at(table_rows[0], pairs, plane, src, j)];
            }
        }
    }
    int* dTriples = upload(triples);
    Embeds entrel = embeds_view(peers.data[0], table_rows[0], pairs);
    mobius_push(entrel, dTriples, static_cast<int>(triples.size() / 3), peers);
    bool ok = true;
    for (int g = 0; g < gpus; ++g) {
        ok &= download(peers.data[g], tables[g].size()) == expected[g];
        cudaFree(peers.data[g]);
    }
    cudaFree(dTriples);
    char message[120];
    std::snprintf(message, sizeof(message), "mobius_push gpus=%d rows=%d pairs=%d pushes=%zu", gpus, rows, pairs,
        triples.size() / 3);
    expect(ok, message);
}

void test_vis_hard_select(unsigned k, int entities, int relations, int pairs, int count, int visible, int kv,
    std::mt19937& rng) {
    int rows = entities + relations;
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> entity(0, visible - 1);
    std::uniform_int_distribution<int> relation(entities, rows - 1);
    std::vector<uint8_t> data(2 * static_cast<size_t>(rows) * pairs);
    for (auto& v : data) v = static_cast<uint8_t>(byte(rng));
    std::vector<int> pos(static_cast<size_t>(count) * 3);
    for (int i = 0; i < count; ++i) {
        pos[i * 3] = entity(rng);
        pos[i * 3 + 1] = relation(rng);
        pos[i * 3 + 2] = entity(rng);
        if (pos[i * 3 + 2] == pos[i * 3] && visible > 1) {
            pos[i * 3 + 2] = (pos[i * 3] + 1) % visible;
        }
    }
    auto host_top = [&](bool tail_side, int h, int r, int t) {
        std::vector<std::pair<int, int>> cands;
        for (int e = 0; e < visible; ++e) {
            if (tail_side && e == t) continue;
            if (!tail_side && e == h) continue;
            int dist = tail_side ? host_score(data, rows, pairs, h, r, e, k) : host_score(data, rows, pairs, e, r, t, k);
            cands.push_back({dist, e});
        }
        std::stable_sort(cands.begin(), cands.end(), [](auto a, auto b) {
            return a.first < b.first || (a.first == b.first && a.second < b.second);
        });
        std::vector<int> out(kv, tail_side ? t : h);
        for (int j = 0; j < kv && j < static_cast<int>(cands.size()); ++j) {
            out[j] = cands[j].second;
        }
        return out;
    };
    uint8_t* dData = upload(data);
    int* dPos = upload(pos);
    int* dOutT = nullptr;
    int* dOutH = nullptr;
    cudaMalloc(&dOutT, static_cast<size_t>(count) * kv * sizeof(int));
    cudaMalloc(&dOutH, static_cast<size_t>(count) * kv * sizeof(int));
    Embeds entrel = embeds_view(dData, rows, pairs);
    mobius_vis_hard_select(entrel, dPos, count, visible, kv, k, {}, dOutT, dOutH);
    cudaDeviceSynchronize();
    auto out_t = download(dOutT, static_cast<size_t>(count) * kv);
    auto out_h = download(dOutH, static_cast<size_t>(count) * kv);
    bool ok = true;
    for (int i = 0; i < count; ++i) {
        auto exp_t = host_top(true, pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
        auto exp_h = host_top(false, pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
        for (int j = 0; j < kv; ++j) {
            ok &= out_t[static_cast<size_t>(i) * kv + j] == exp_t[j];
            ok &= out_h[static_cast<size_t>(i) * kv + j] == exp_h[j];
        }
    }
    char message[160];
    std::snprintf(message, sizeof(message), "mobius_vis_hard_select k=%u E=%d visible=%d kv=%d N=%d pairs=%d", k,
        entities, visible, kv, count, pairs);
    expect(ok, message);

    // --vis-hard-cand: top over an explicit candidate list (here: all visible except replaced).
    int m = std::max(visible - 1, 1);
    std::vector<int> cand_t(static_cast<size_t>(count) * m, -1);
    std::vector<int> cand_h(static_cast<size_t>(count) * m, -1);
    for (int i = 0; i < count; ++i) {
        int h = pos[i * 3];
        int t = pos[i * 3 + 2];
        int jt = 0;
        int jh = 0;
        for (int e = 0; e < visible; ++e) {
            if (e != t && jt < m) cand_t[static_cast<size_t>(i) * m + jt++] = e;
            if (e != h && jh < m) cand_h[static_cast<size_t>(i) * m + jh++] = e;
        }
    }
    int* dCandT = upload(cand_t);
    int* dCandH = upload(cand_h);
    mobius_vis_hard_select(entrel, dPos, count, visible, kv, k, {}, dOutT, dOutH, 0, m, dCandT, dCandH);
    cudaDeviceSynchronize();
    out_t = download(dOutT, static_cast<size_t>(count) * kv);
    out_h = download(dOutH, static_cast<size_t>(count) * kv);
    ok = true;
    for (int i = 0; i < count; ++i) {
        auto exp_t = host_top(true, pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
        auto exp_h = host_top(false, pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
        for (int j = 0; j < kv; ++j) {
            ok &= out_t[static_cast<size_t>(i) * kv + j] == exp_t[j];
            ok &= out_h[static_cast<size_t>(i) * kv + j] == exp_h[j];
        }
    }
    std::snprintf(message, sizeof(message), "mobius_vis_hard_select cand_m=%d k=%u visible=%d kv=%d", m, k, visible,
        kv);
    expect(ok, message);
    cudaFree(dCandT);
    cudaFree(dCandH);
    cudaFree(dData);
    cudaFree(dPos);
    cudaFree(dOutT);
    cudaFree(dOutH);
}

}  // namespace

int main() {
    std::mt19937 rng(11);
    for (unsigned k : {0u, 1u, 2u}) {
        test_masked_step(k, 150, 7, 68, 70, 145, rng, 3, 1);
    }
    test_masked_step(1, 700, 12, 256, 256, 600, rng, 8, 1);
    test_masked_step(1, 700, 12, 256, 256, 600, rng, 8, 2);
    test_masked_step(1, 300, 12, 128, 64, 400, rng, 11, 2);
    // 75 chunks: more (chunk, side) pairs than the persistent cdist handles, so the plain grid runs.
    test_masked_step(1, 400, 9, 32, 4, 300, rng, 8, 1);
    // Independent negatives (chunks only carry the sides): small and large B, a partial last chunk.
    for (unsigned k : {0u, 1u, 2u}) {
        test_masked_step(k, 150, 7, 68, 64, 145, rng, 3, 1, 5);
    }
    test_masked_step(1, 700, 12, 256, 256, 600, rng, 8, 2, 37);
    test_masked_step(1, 60, 5, 32, 16, 50, rng, 11, 2, 1);
    // --hard: small dims make equal scores (tie order) common; K = 300 spans two 256-thread tiles.
    test_masked_step(1, 150, 7, 68, 70, 145, rng, 3, 1, 0, 8);
    test_masked_step(0, 400, 9, 16, 300, 600, rng, 8, 1, 0, 17);
    test_masked_step(1, 150, 7, 16, 64, 145, rng, 3, 1, 5, 2);
    test_masked_step(2, 700, 12, 32, 256, 600, rng, 8, 2, 37, 4);
    // --semi-hard alone, and Hard + Semi-hard dual budget.
    test_masked_step(1, 150, 7, 68, 70, 145, rng, 3, 1, 0, 0, 8);
    test_masked_step(1, 150, 7, 16, 64, 145, rng, 3, 1, 5, 0, 2);
    test_masked_step(1, 150, 7, 68, 70, 145, rng, 3, 1, 0, 4, 4);
    test_masked_step(2, 700, 12, 32, 256, 600, rng, 8, 2, 37, 3, 5);
    // --vis-hard: hard/semi only on intimate segment [select_begin, K).
    test_masked_step(1, 150, 7, 16, 64, 145, rng, 3, 1, 5, 2, 0, 1);
    test_masked_step(1, 150, 7, 68, 70, 145, rng, 3, 1, 0, 4, 4, 2);
    test_vis_hard_select(1, 40, 5, 16, 8, 40, 1, rng);
    test_vis_hard_select(0, 40, 5, 16, 8, 40, 3, rng);
    test_vis_hard_select(2, 60, 4, 32, 12, 50, 2, rng);
    // pairs = 80 moves rows as uint4 (pairs % 16 == 0), pairs = 40 as uint2.
    for (int gpus : {1, 2, 3, 4}) {
        test_relations(gpus, 40, 23, 80, 8, rng, 0, 1);
    }
    test_relations(2, 40, 23, 40, 10, rng, 0, 2);
    test_relations(4, 40, 3, 16, 3, rng, 0, 1);  // fewer slots than copies: some copies own no slot
    test_relations(3, 40, 23, 40, 8, rng, 0, 1);
    for (int gpus : {1, 4}) {
        test_relations(gpus, 40, 23, 80, 3, rng, 20, 1);  // steps up to ~150: clamped to +-20
    }
    test_push(4, 50, 80, 120, rng);
    test_push(3, 50, 40, 120, rng);
    if (failures != 0) {
        std::printf("%d checks failed\n", failures);
        return 1;
    }
    std::printf("all mobiuse-dist kernel checks passed\n");
    return 0;
}
