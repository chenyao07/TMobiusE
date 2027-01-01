// A04: host checks for the compile-time no-residual update. Built only with
// -DMOBIUSE_NO_RESIDUAL. Production make test keeps the residual-on reference.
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

Embeds embeds_view(uint8_t* data, int rows, int pairs) {
    return Embeds{data, data + static_cast<size_t>(rows) * pairs, rows, pairs};
}

Accs accs_view(void* data, int rows, int pairs, int first_row, int bytes) {
    return Accs{data, static_cast<uint8_t*>(data) + static_cast<size_t>(rows) * pairs * bytes, rows, pairs, first_row,
        bytes};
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

// Entity path: start from a non-zero Acc, ignore it, apply clip(G>>S), write Acc=0 on listed rows.
void test_entity_add(int rows, int pairs, unsigned lr_shift, int bytes, int max_step, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> residual(1, (1 << lr_shift) - 1);
    std::uniform_int_distribution<int> value(-400, 400);
    std::uniform_int_distribution<int> nent(0, 5);
    const int slots = 9;
    std::vector<uint8_t> data(2 * static_cast<size_t>(rows) * pairs);
    std::vector<int16_t> acc(data.size());
    for (auto& v : data) v = static_cast<uint8_t>(byte(rng));
    for (auto& v : acc) v = static_cast<int16_t>(residual(rng));
    const int grad_rows = 8;
    std::vector<int16_t> grad(2 * static_cast<size_t>(grad_rows) * pairs);
    for (auto& v : grad) v = static_cast<int16_t>(value(rng));
    std::vector<int> plan_rows, offsets{0}, entries;
    for (int u = 0; u < slots; ++u) {
        plan_rows.push_back((u * 3) % rows);
        int n = nent(rng);
        for (int e = 0; e < n; ++e) entries.push_back(((byte(rng) % grad_rows) << 1) | (byte(rng) & 1));
        offsets.push_back(static_cast<int>(entries.size()));
    }
    std::vector<int> G(data.size(), 0);
    for (int u = 0; u < slots; ++u) {
        int row = plan_rows[u];
        for (int plane = 0; plane < 2; ++plane) {
            for (int j = 0; j < pairs; ++j) {
                int g = 0;
                for (int e = offsets[u]; e < offsets[u + 1]; ++e) {
                    int v = grad[at(grad_rows, pairs, plane, entries[e] >> 1, j)];
                    g += (entries[e] & 1) ? -v : v;
                }
                G[at(rows, pairs, plane, row, j)] = g;
            }
        }
    }
    uint8_t* dData = upload(data);
    void* dAcc = upload_acc(acc, bytes);
    int16_t* dGrad = upload(grad);
    int* dRows = upload(plan_rows);
    int* dOffsets = upload(offsets);
    int* dEntries = upload(entries);
    Embeds entrel = embeds_view(dData, rows, pairs);
    Accs grad_acc = accs_view(dAcc, rows, pairs, 0, bytes);
    ScatterPlan plan{dRows, dOffsets, dEntries, slots};
    mobius_add(entrel, grad_acc, plan, dGrad, dGrad + static_cast<size_t>(grad_rows) * pairs, lr_shift, 0, nullptr,
        nullptr, 0, max_step);
    auto new_data = download(dData, data.size());
    auto new_acc = download_acc(dAcc, acc.size(), bytes);
    std::vector<char> listed(rows, 0);
    for (int row : plan_rows) listed[row] = 1;
    bool ok = true;
    for (size_t index = 0; index < data.size(); ++index) {
        int row = static_cast<int>((index / pairs) % rows);
        uint8_t want_v = data[index];
        int want_a = acc[index];
        if (listed[row]) {
            want_v = static_cast<uint8_t>(data[index] + clip_step(G[index], lr_shift, max_step));
            want_a = 0;
        }
        if (new_data[index] != want_v || new_acc[index] != want_a) ok = false;
    }
    char message[160];
    std::snprintf(message, sizeof(message), "noresidual mobius_add rows=%d pairs=%d lr_shift=%u max_step=%d bytes=%d",
        rows, pairs, lr_shift, max_step, bytes);
    expect(ok, message);
    for (void* p : {static_cast<void*>(dData), dAcc, static_cast<void*>(dGrad), static_cast<void*>(dRows),
             static_cast<void*>(dOffsets), static_cast<void*>(dEntries)}) {
        cudaFree(p);
    }
}

// Relation path: rel_step uses G only, writes Acc=0 on processed slots; skip_empty leaves empty Acc.
void test_relation_step(int relations, int slots, int pairs, unsigned lr_shift, int bytes, int max_step, bool skip_empty,
    std::mt19937& rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> residual(1, (1 << lr_shift) - 1);
    std::uniform_int_distribution<int> value(-400, 400);
    std::uniform_int_distribution<int> nent(1, 4);
    const int rel_begin = 5;
    const int rows = rel_begin + relations;
    const int grad_rows = 8;
    std::vector<uint8_t> table(2 * static_cast<size_t>(rows) * pairs);
    std::vector<int16_t> acc(2 * static_cast<size_t>(relations) * pairs);
    for (auto& v : table) v = static_cast<uint8_t>(byte(rng));
    for (auto& v : acc) v = static_cast<int16_t>(residual(rng));
    std::vector<int16_t> grad(2 * static_cast<size_t>(grad_rows) * pairs);
    for (auto& v : grad) v = static_cast<int16_t>(value(rng));
    std::vector<int> plan_rows, offsets{0}, entries;
    for (int u = 0; u < slots; ++u) {
        plan_rows.push_back(rel_begin + (u % relations));
        int n = (u % 4 == 0) ? 0 : nent(rng);
        for (int e = 0; e < n; ++e) entries.push_back(((byte(rng) % grad_rows) << 1) | (byte(rng) & 1));
        offsets.push_back(static_cast<int>(entries.size()));
    }
    std::vector<int> step_ref(2 * static_cast<size_t>(slots) * pairs, 0);
    std::vector<int16_t> acc_ref = acc;
    std::vector<uint8_t> table_ref = table;
    for (int u = 0; u < slots; ++u) {
        bool empty = offsets[u] == offsets[u + 1];
        if (skip_empty && empty) continue;
        for (int plane = 0; plane < 2; ++plane) {
            for (int j = 0; j < pairs; ++j) {
                int g = 0;
                for (int e = offsets[u]; e < offsets[u + 1]; ++e) {
                    int v = grad[at(grad_rows, pairs, plane, entries[e] >> 1, j)];
                    g += (entries[e] & 1) ? -v : v;
                }
                int step = clip_step(g, lr_shift, max_step);
                step_ref[(static_cast<size_t>(u) * 2 + plane) * pairs + j] = step & 255;
                acc_ref[at(relations, pairs, plane, plan_rows[u] - rel_begin, j)] = 0;
                size_t tindex = at(rows, pairs, plane, plan_rows[u], j);
                table_ref[tindex] = static_cast<uint8_t>(table[tindex] + (step & 255));
            }
        }
    }
    uint8_t* dTable = upload(table);
    void* dAcc = upload_acc(acc, bytes);
    int16_t* dGrad = upload(grad);
    int* dRows = upload(plan_rows);
    int* dOffsets = upload(offsets);
    int* dEntries = upload(entries);
    uint8_t* dStep = nullptr;
    cudaMalloc(&dStep, std::max<size_t>(2 * static_cast<size_t>(slots) * pairs, 1));
    Accs rel_acc = accs_view(dAcc, relations, pairs, rel_begin, bytes);
    Embeds entrel = embeds_view(dTable, rows, pairs);
    mobius_rel_step(rel_acc, dRows, dOffsets, dEntries, slots, dGrad, dGrad + static_cast<size_t>(grad_rows) * pairs,
        lr_shift, dStep, 0, skip_empty, max_step);
    mobius_rel_add(entrel, dRows, slots, dStep);
    auto new_table = download(dTable, table.size());
    auto new_acc = download_acc(dAcc, acc.size(), bytes);
    auto new_step = download(dStep, 2 * static_cast<size_t>(slots) * pairs);
    bool ok = new_acc == acc_ref;
    for (int u = 0; u < slots; ++u) {
        if (skip_empty && offsets[u] == offsets[u + 1]) continue;
        for (int plane = 0; plane < 2; ++plane) {
            for (int j = 0; j < pairs; ++j) {
                uint8_t got = new_step[(static_cast<size_t>(u) * 2 + plane) * pairs + j];
                uint8_t want = static_cast<uint8_t>(step_ref[(static_cast<size_t>(u) * 2 + plane) * pairs + j]);
                if (got != want) ok = false;
            }
        }
    }
    for (int plane = 0; plane < 2; ++plane) {
        for (int row = 0; row < rows; ++row) {
            for (int j = 0; j < pairs; ++j) {
                size_t index = at(rows, pairs, plane, row, j);
                if (new_table[index] != table_ref[index]) ok = false;
            }
        }
    }
    char message[192];
    std::snprintf(message, sizeof(message),
        "noresidual rel_step+rel_add relations=%d slots=%d pairs=%d lr_shift=%u max_step=%d bytes=%d skip_empty=%d",
        relations, slots, pairs, lr_shift, max_step, bytes, skip_empty ? 1 : 0);
    expect(ok, message);
    for (void* p : {static_cast<void*>(dTable), dAcc, static_cast<void*>(dGrad), static_cast<void*>(dRows),
             static_cast<void*>(dOffsets), static_cast<void*>(dEntries), static_cast<void*>(dStep)}) {
        cudaFree(p);
    }
}

}  // namespace

int main() {
#ifndef MOBIUSE_NO_RESIDUAL
    std::fprintf(stderr, "test_noresidual_bin must be compiled with -DMOBIUSE_NO_RESIDUAL\n");
    return 1;
#endif
    std::mt19937 rng(11);
    test_entity_add(40, 16, 5, 1, 0, rng);
    test_entity_add(40, 16, 5, 1, 8, rng);
    test_entity_add(36, 32, 11, 2, 4, rng);
    test_relation_step(12, 9, 16, 5, 1, 0, false, rng);
    test_relation_step(12, 9, 16, 5, 1, 8, true, rng);
    test_relation_step(10, 7, 32, 11, 2, 4, true, rng);
    if (failures != 0) {
        std::printf("%d checks failed\n", failures);
        return 1;
    }
    std::printf("all A04 noresidual kernel checks passed\n");
    return 0;
}
