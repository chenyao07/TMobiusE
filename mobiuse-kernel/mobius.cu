#include "mobius.cuh"
#include "mobius_step.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <type_traits>

namespace {

constexpr int kWarp = 32;
constexpr int kTile = 32;       // cdist: 32 x 32 distances per block
constexpr int kTileWords = 32;  // cdist: word positions staged per shared-memory step
[[maybe_unused]] constexpr int kBackRows = 16;   // backward: left rows per block (bit r of a column mask)
[[maybe_unused]] constexpr int kBackCols = 256;  // backward: columns per mask tile (<= 255 * warps per byte counter)

void check_cuda(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(error));
        std::exit(1);
    }
}

void check_pairs(int pairs) {
    if (pairs % 4 != 0) {
        std::fprintf(stderr, "pairs (num_rings) must be a multiple of 4, got %d\n", pairs);
        std::exit(1);
    }
}

template <typename F>
void with_k(unsigned k, F&& f) {
    switch (k) {
    case 0: f(std::integral_constant<unsigned, 0>{}); break;
    case 1: f(std::integral_constant<unsigned, 1>{}); break;
    case 2: f(std::integral_constant<unsigned, 2>{}); break;
    case 3: f(std::integral_constant<unsigned, 3>{}); break;
    case 4: f(std::integral_constant<unsigned, 4>{}); break;
    case 5: f(std::integral_constant<unsigned, 5>{}); break;
    case 6: f(std::integral_constant<unsigned, 6>{}); break;
    case 7: f(std::integral_constant<unsigned, 7>{}); break;
    case 8: f(std::integral_constant<unsigned, 8>{}); break;
    default:
        std::fprintf(stderr, "k must be <= 8\n");
        std::exit(1);
    }
}

template <typename T>
__device__ T block_sum(T value) {
    __shared__ T warp_sums[32];
    int lane = threadIdx.x & (kWarp - 1);
    int warp = threadIdx.x >> 5;
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    if (lane == 0) {
        warp_sums[warp] = value;
    }
    __syncthreads();
    int warp_count = (blockDim.x + kWarp - 1) >> 5;
    value = threadIdx.x < warp_count ? warp_sums[lane] : T(0);
    if (warp == 0) {
        for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffu, value, offset);
        }
        if (lane == 0) {
            warp_sums[0] = value;
        }
    }
    __syncthreads();
    T total = warp_sums[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ int warp_sum(int value) {
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ int lanes_total(unsigned packed) {
    return static_cast<int>(packed & 0xffffu) + static_cast<int>(packed >> 16);
}

// n - 2 s per byte of the sign word (V_i = n_i (1 - 2s) with n = n_i, one pair term with n = 1).
__device__ __forceinline__ uint2 signed_i16x4(int n, unsigned bits) {
    return pack_i16x4(n - 2 * n * static_cast<int>(bits & 1u), n - 2 * n * static_cast<int>((bits >> 8) & 1u),
        n - 2 * n * static_cast<int>((bits >> 16) & 1u), n - 2 * n * static_cast<int>(bits >> 24));
}

// S = n - 2 cnt from byte counts kept as (bytes 0 / 2, bytes 1 / 3) in 16-bit lanes.
__device__ __forceinline__ uint2 count_i16x4(int n, unsigned even, unsigned odd) {
    return pack_i16x4(n - 2 * static_cast<int>(even & 0xffffu), n - 2 * static_cast<int>(odd & 0xffffu),
        n - 2 * static_cast<int>(even >> 16), n - 2 * static_cast<int>(odd >> 16));
}

__device__ __forceinline__ bool side_enabled(const int* chunk_sides, int chunk, int side) {
    return chunk_sides == nullptr || ((chunk_sides[chunk] >> side) & 1);
}

// ---- staging: both planes, a thread per (plane, word) ----

__global__ void stage_kernel(
    const unsigned* __restrict__ d1,
    const unsigned* __restrict__ d2,
    int words,
    const int* __restrict__ pos,
    int count,
    const int* __restrict__ neg_ids,
    unsigned* __restrict__ lt1,
    unsigned* __restrict__ lt2,
    unsigned* __restrict__ lh1,
    unsigned* __restrict__ lh2,
    unsigned* __restrict__ r1,
    unsigned* __restrict__ r2) {
    int row = blockIdx.x;
    for (int v = threadIdx.x; v < 2 * words; v += blockDim.x) {
        bool second = v >= words;
        int w = second ? v - words : v;
        const unsigned* data = second ? d2 : d1;
        if (row < count) {
            unsigned r = data[static_cast<size_t>(pos[row * 3 + 1]) * words + w];
            size_t out = static_cast<size_t>(row) * words + w;
            (second ? lt2 : lt1)[out] = __vadd4(data[static_cast<size_t>(pos[row * 3]) * words + w], r);
            (second ? lh2 : lh1)[out] = __vsub4(data[static_cast<size_t>(pos[row * 3 + 2]) * words + w], r);
        } else {
            int j = row - count;
            (second ? r2 : r1)[static_cast<size_t>(j) * words + w] = data[static_cast<size_t>(neg_ids[j]) * words + w];
        }
    }
}

// ---- positive distance / gradient (one warp per positive) ----

template <unsigned K>
__global__ void pos_dist_kernel(
    const unsigned* __restrict__ d1,
    const unsigned* __restrict__ d2,
    const unsigned* __restrict__ lt1,
    const unsigned* __restrict__ lt2,
    const int* __restrict__ pos,
    int count,
    int words,
    int32_t* __restrict__ pos_dist) {
    int row = blockIdx.x * (blockDim.x / kWarp) + (threadIdx.x >> 5);
    if (row >= count) {
        return;
    }
    int lane = threadIdx.x & (kWarp - 1);
    size_t p = static_cast<size_t>(row) * words;
    size_t t = static_cast<size_t>(pos[row * 3 + 2]) * words;
    int local = 0;
    for (int w = lane; w < words; w += kWarp) {
        local += lanes_total(pair_dist4<K>(lt1[p + w], lt2[p + w], d1[t + w], d2[t + w]));
    }
    local = warp_sum(local);
    if (lane == 0) {
        pos_dist[row] = local;
    }
}

template <unsigned K>
__global__ void pos_grad_kernel(
    const unsigned* __restrict__ d1,
    const unsigned* __restrict__ d2,
    const unsigned* __restrict__ lt1,
    const unsigned* __restrict__ lt2,
    const int* __restrict__ pos,
    const int32_t* __restrict__ row_active,
    int count,
    int words,
    int16_t* __restrict__ grad1,
    int16_t* __restrict__ grad2) {
    int row = blockIdx.x * (blockDim.x / kWarp) + (threadIdx.x >> 5);
    if (row >= count) {
        return;
    }
    int lane = threadIdx.x & (kWarp - 1);
    int n = row_active[row];
    size_t p = static_cast<size_t>(row) * words;
    size_t t = static_cast<size_t>(pos[row * 3 + 2]) * words;
    uint2* out1 = reinterpret_cast<uint2*>(grad1) + p;
    uint2* out2 = reinterpret_cast<uint2*>(grad2) + p;
    for (int w = lane; w < words; w += kWarp) {
        unsigned s1 = 0;
        unsigned s2 = 0;
        if (n != 0) {
            pair_sign4<K>(lt1[p + w], lt2[p + w], d1[t + w], d2[t + w], s1, s2);
        }
        out1[w] = signed_i16x4(n, s1);  // V = n * (1 - 2s) per coordinate
        out2[w] = signed_i16x4(n, s2);
    }
}

// ---- cdist: W_ij = dist_8 over (chunk, side) blocks of 32 x 32 ----

struct CdistBatch {
    const unsigned* A1[2];
    const unsigned* A2[2];
    const unsigned* B1;
    const unsigned* B2;
    int32_t* out[2];
    int swap[2];       // 1: compute dist(B_j, A_i) (head side: h' - Q)
    int sides;
    int rows_a;        // total A rows
    int chunk_rows;    // A rows per chunk
    int rows_b;        // B rows per chunk
    int ld;
    int words;
    const int* chunk_sides;  // bit `side` enables (chunk, side); nullptr = all
};

template <unsigned K, bool SWAP>
__device__ __forceinline__ void cdist_tile(
    const unsigned* __restrict__ A1,
    const unsigned* __restrict__ A2,
    int na,
    const unsigned* __restrict__ B1,
    const unsigned* __restrict__ B2,
    int nb,
    int words,
    int32_t* __restrict__ out,
    int ld,
    int i0,
    int j0) {
    __shared__ unsigned sA1[kTile][kTileWords + 1];
    __shared__ unsigned sA2[kTile][kTileWords + 1];
    __shared__ unsigned sB1[kTile][kTileWords + 1];
    __shared__ unsigned sB2[kTile][kTileWords + 1];
    int tx = threadIdx.x & 15;
    int ty = threadIdx.x >> 4;
    int acc00 = 0;
    int acc01 = 0;
    int acc10 = 0;
    int acc11 = 0;
    for (int w0 = 0; w0 < words; w0 += kTileWords) {
        for (int idx = threadIdx.x; idx < kTile * kTileWords; idx += blockDim.x) {
            int r = idx / kTileWords;
            int c = idx - r * kTileWords;
            int w = w0 + c;
            bool a_ok = i0 + r < na && w < words;
            bool b_ok = j0 + r < nb && w < words;
            size_t a = static_cast<size_t>(i0 + r) * words + w;
            size_t b = static_cast<size_t>(j0 + r) * words + w;
            sA1[r][c] = a_ok ? A1[a] : 0u;
            sA2[r][c] = a_ok ? A2[a] : 0u;
            sB1[r][c] = b_ok ? B1[b] : 0u;
            sB2[r][c] = b_ok ? B2[b] : 0u;
        }
        __syncthreads();
        // Zero padding contributes dist(0,0) = 0; each lane adds <= 512 per word, 32 words < 2^16.
        unsigned p00 = 0;
        unsigned p01 = 0;
        unsigned p10 = 0;
        unsigned p11 = 0;
#pragma unroll 8
        for (int c = 0; c < kTileWords; ++c) {
            unsigned a01 = sA1[ty][c], a02 = sA2[ty][c];
            unsigned a11 = sA1[ty + 16][c], a12 = sA2[ty + 16][c];
            unsigned b01 = sB1[tx][c], b02 = sB2[tx][c];
            unsigned b11 = sB1[tx + 16][c], b12 = sB2[tx + 16][c];
            if (SWAP) {
                p00 += pair_dist4<K>(b01, b02, a01, a02);
                p01 += pair_dist4<K>(b11, b12, a01, a02);
                p10 += pair_dist4<K>(b01, b02, a11, a12);
                p11 += pair_dist4<K>(b11, b12, a11, a12);
            } else {
                p00 += pair_dist4<K>(a01, a02, b01, b02);
                p01 += pair_dist4<K>(a01, a02, b11, b12);
                p10 += pair_dist4<K>(a11, a12, b01, b02);
                p11 += pair_dist4<K>(a11, a12, b11, b12);
            }
        }
        acc00 += lanes_total(p00);
        acc01 += lanes_total(p01);
        acc10 += lanes_total(p10);
        acc11 += lanes_total(p11);
        __syncthreads();
    }
    int i = i0 + ty;
    int j = j0 + tx;
    if (i < na && j < nb) out[static_cast<size_t>(i) * ld + j] = acc00;
    if (i < na && j + 16 < nb) out[static_cast<size_t>(i) * ld + j + 16] = acc01;
    if (i + 16 < na && j < nb) out[static_cast<size_t>(i + 16) * ld + j] = acc10;
    if (i + 16 < na && j + 16 < nb) out[static_cast<size_t>(i + 16) * ld + j + 16] = acc11;
}

template <unsigned K>
__device__ __forceinline__ void cdist_unit(const CdistBatch& batch, int chunk, int side, int i0, int j0) {
    int a_begin = chunk * batch.chunk_rows;
    int na = min(batch.chunk_rows, batch.rows_a - a_begin);
    size_t a = static_cast<size_t>(a_begin) * batch.words;
    size_t b = static_cast<size_t>(chunk) * batch.rows_b * batch.words;
    int32_t* out = batch.out[side] + static_cast<size_t>(a_begin) * batch.ld;
    if (batch.swap[side]) {
        cdist_tile<K, true>(batch.A1[side] + a, batch.A2[side] + a, na, batch.B1 + b, batch.B2 + b, batch.rows_b,
            batch.words, out, batch.ld, i0, j0);
    } else {
        cdist_tile<K, false>(batch.A1[side] + a, batch.A2[side] + a, na, batch.B1 + b, batch.B2 + b, batch.rows_b,
            batch.words, out, batch.ld, i0, j0);
    }
}

template <unsigned K>
__global__ void cdist_kernel(CdistBatch batch) {
    int side = blockIdx.z % batch.sides;
    int chunk = blockIdx.z / batch.sides;
    int na = min(batch.chunk_rows, batch.rows_a - chunk * batch.chunk_rows);
    int i0 = blockIdx.y * kTile;
    int j0 = blockIdx.x * kTile;
    if (i0 >= na || j0 >= batch.rows_b || !side_enabled(batch.chunk_sides, chunk, side)) {
        return;
    }
    cdist_unit<K>(batch, chunk, side, i0, j0);
}

#if defined(MOBIUSE_PAIRWISE_FWD) || defined(MOBIUSE_PAIRWISE)
// A06/A07: Shared pairwise forward. One warp per (positive i, candidate j, side).
// Tail: dist(P, t'); Head: dist(h', Q). Per-word lanes_total avoids packed 16-bit carry across dim.
template <unsigned K>
__global__ void shared_pairwise_fwd_kernel(
    const unsigned* __restrict__ lt1,
    const unsigned* __restrict__ lt2,
    const unsigned* __restrict__ lh1,
    const unsigned* __restrict__ lh2,
    const unsigned* __restrict__ r1,
    const unsigned* __restrict__ r2,
    const int* __restrict__ chunk_sides,
    int count,
    int chunk_rows,
    int rows_b,
    int ld,
    int words,
    int32_t* __restrict__ neg_tail,
    int32_t* __restrict__ neg_head) {
    int unit = blockIdx.x * (blockDim.x / kWarp) + (threadIdx.x >> 5);
    int cells = count * ld;
    if (unit >= 2 * cells) {
        return;
    }
    int side = unit & 1;
    int cell = unit >> 1;
    int i = cell / ld;
    int j = cell - i * ld;
    if (j >= rows_b) {
        return;
    }
    int chunk = i / chunk_rows;
    if (!side_enabled(chunk_sides, chunk, side)) {
        return;
    }
    int lane = threadIdx.x & (kWarp - 1);
    size_t a = static_cast<size_t>(i) * words;
    size_t b = (static_cast<size_t>(chunk) * rows_b + j) * words;
    int local = 0;
    if (side == 0) {
        for (int w = lane; w < words; w += kWarp) {
            local += lanes_total(pair_dist4<K>(lt1[a + w], lt2[a + w], r1[b + w], r2[b + w]));
        }
    } else {
        for (int w = lane; w < words; w += kWarp) {
            local += lanes_total(pair_dist4<K>(r1[b + w], r2[b + w], lh1[a + w], lh2[a + w]));
        }
    }
    local = warp_sum(local);
    if (lane == 0) {
        (side == 0 ? neg_tail : neg_head)[static_cast<size_t>(i) * ld + j] = local;
    }
}
#endif

// Persistent variant for the training batch: exactly one wave of blocks walks the tiles of the
// enabled (chunk, side) pairs with a grid stride. A plain grid leaves ~1.6 waves to the hardware
// dispatcher, whose second wave sometimes piles onto a subset of SMs (up to ~13% slower, and a
// different amount on every GPU, which the per-step barrier turns into max-of-P jitter).
[[maybe_unused]] constexpr int kMaxCdistUnits = 128;

template <unsigned K>
__global__ void __launch_bounds__(256) cdist_persistent_kernel(CdistBatch batch, int chunks, int tiles_x, int tiles_y) {
    __shared__ int units[kMaxCdistUnits];
    __shared__ int unit_count;
    if (threadIdx.x == 0) {
        int n = 0;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            for (int side = 0; side < batch.sides; ++side) {
                if (side_enabled(batch.chunk_sides, chunk, side)) {
                    units[n++] = chunk * batch.sides + side;
                }
            }
        }
        unit_count = n;
    }
    __syncthreads();
    int per_unit = tiles_x * tiles_y;
    int total = unit_count * per_unit;
    for (int t = blockIdx.x; t < total; t += gridDim.x) {
        int unit = units[t / per_unit];
        int tile = t % per_unit;
        int side = unit % batch.sides;
        int chunk = unit / batch.sides;
        int na = min(batch.chunk_rows, batch.rows_a - chunk * batch.chunk_rows);
        int i0 = (tile / tiles_x) * kTile;
        int j0 = (tile % tiles_x) * kTile;
        if (i0 >= na) {
            continue;
        }
        cdist_unit<K>(batch, chunk, side, i0, j0);
    }
}

// ---- hinge scores ----

__device__ __forceinline__ bool triple_set_contains(const TripleSet& set, unsigned long long key) {
    for (unsigned i = triple_hash(key) & set.mask;; i = (i + 1) & set.mask) {
        unsigned long long k = __ldg(set.keys + i);
        if (k == key) {
            return true;
        }
        if (k == kTripleSetEmpty) {
            return false;
        }
    }
}

__global__ void scores_kernel(
    const int* __restrict__ pos,
    const int* __restrict__ neg_ids,
    const int* __restrict__ chunk_sides,
    int neg_size,
    int32_t margin,
    const int32_t* __restrict__ pos_dist,
    const int32_t* __restrict__ neg_head,
    const int32_t* __restrict__ neg_tail,
    int32_t* __restrict__ scores_head,
    int32_t* __restrict__ scores_tail,
    int32_t* __restrict__ row_active,
    int32_t* __restrict__ row_active_tail,
    int32_t* __restrict__ row_active_head,
    unsigned long long* __restrict__ loss,
    TripleSet known,
    int neg_per_pos,
    const int* __restrict__ neg_head_ids) {
    int row = blockIdx.x;
    int head = pos[row * 3];
    int relation = pos[row * 3 + 1];
    int tail = pos[row * 3 + 2];
    int chunk = row / neg_size;
    int width = neg_per_pos > 0 ? neg_per_pos : neg_size;
    const int* negs_tail = neg_per_pos > 0 ? neg_ids + static_cast<size_t>(row) * width
                                           : neg_ids + static_cast<size_t>(chunk) * neg_size;
    const int* negs_head = neg_per_pos > 0 ? neg_head_ids + static_cast<size_t>(row) * width : negs_tail;
    // Disabled sides were never computed by cdist: score 0, so backward and loss skip them.
    bool tail_on = side_enabled(chunk_sides, chunk, 0);
    bool head_on = side_enabled(chunk_sides, chunk, 1);
    int32_t base = margin + pos_dist[row];
    int active = 0;  // tail actives in the low 16 bits, head actives in the high 16 bits
    long long total = 0;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        size_t slot = static_cast<size_t>(row) * width + j;
        int eh = negs_head[j];
        int et = negs_tail[j];
        int32_t sh = (!head_on || eh == head) ? 0 : max(base - neg_head[slot], 0);
        int32_t st = (!tail_on || et == tail) ? 0 : max(base - neg_tail[slot], 0);
        // Only active cells are looked up: late in training most negatives are inactive.
        if (known.keys != nullptr) {
            if (sh > 0 && triple_set_contains(known, triple_key(eh, relation, tail))) {
                sh = 0;
            }
            if (st > 0 && triple_set_contains(known, triple_key(head, relation, et))) {
                st = 0;
            }
        }
        scores_head[slot] = sh;
        scores_tail[slot] = st;
        active += (st > 0 ? 1 : 0) + (sh > 0 ? 0x10000 : 0);
        total += static_cast<long long>(sh) + st;
    }
    active = block_sum<int>(active);
    total = block_sum<long long>(total);
    if (threadIdx.x == 0) {
        row_active_tail[row] = active & 0xffff;
        row_active_head[row] = active >> 16;
        row_active[row] = (active & 0xffff) + (active >> 16);
        atomicAdd(loss, static_cast<unsigned long long>(total));
    }
}

// --hard: one block per (positive, side); keeps the `keep` largest scores in scores[begin, width)
// (ties: lowest index) and zeroes the other active cells in that range. Prefix [0, begin) is left
// alone (--vis-hard forced slots). The keep-th largest value T comes from an MSB-first radix select.
__global__ void hard_select_kernel(
    int32_t* __restrict__ scores_tail,
    int32_t* __restrict__ scores_head,
    const int* __restrict__ chunk_sides,
    int neg_size,
    int width,
    int keep,
    int begin,
    int32_t* __restrict__ row_active_tail,
    int32_t* __restrict__ row_active_head,
    int32_t* __restrict__ row_active) {
    __shared__ int top;
    __shared__ int warp_ties[kWarp];
    int side = blockIdx.x & 1;
    int row = blockIdx.x >> 1;
    if (!side_enabled(chunk_sides, row / neg_size, side)) {
        return;
    }
    if (begin < 0) {
        begin = 0;
    }
    if (begin >= width) {
        return;
    }
    int32_t* active_side = side == 0 ? row_active_tail : row_active_head;
    int32_t* scores = (side == 0 ? scores_tail : scores_head) + static_cast<size_t>(row) * width;
    int n_seg = 0;
    for (int j = threadIdx.x + begin; j < width; j += blockDim.x) {
        n_seg += scores[j] > 0 ? 1 : 0;
    }
    n_seg = block_sum<int>(n_seg);
    if (n_seg <= keep) {
        return;
    }
    int n = active_side[row];
    if (threadIdx.x == 0) {
        top = 0;
    }
    __syncthreads();
    int local_max = 0;
    for (int j = threadIdx.x + begin; j < width; j += blockDim.x) {
        local_max = max(local_max, scores[j]);
    }
    atomicMax(&top, local_max);
    __syncthreads();
    int threshold = 0;  // largest T with count(score >= T) >= keep in [begin, width)
    for (int bit = 31 - __clz(top); bit >= 0; --bit) {
        int candidate = threshold | (1 << bit);
        int c = 0;
        for (int j = threadIdx.x + begin; j < width; j += blockDim.x) {
            c += scores[j] >= candidate ? 1 : 0;
        }
        if (block_sum<int>(c) >= keep) {
            threshold = candidate;
        }
    }
    int greater = 0;
    for (int j = threadIdx.x + begin; j < width; j += blockDim.x) {
        greater += scores[j] > threshold ? 1 : 0;
    }
    int ties = keep - block_sum<int>(greater);  // cells equal to T that stay, lowest index first
    int lane = threadIdx.x & (kWarp - 1);
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int seen = 0;
    for (int base = begin; base < width; base += blockDim.x) {
        int j = base + threadIdx.x;
        int s = j < width ? scores[j] : 0;
        bool tie = j < width && s == threshold;
        unsigned ballot = __ballot_sync(0xffffffffu, tie);
        if (lane == 0) {
            warp_ties[warp] = __popc(ballot);
        }
        __syncthreads();
        int before = seen + __popc(ballot & ((1u << lane) - 1u));
        int tile = 0;
        for (int w = 0; w < warps; ++w) {
            before += w < warp ? warp_ties[w] : 0;
            tile += warp_ties[w];
        }
        if (j < width && s > 0 && (s < threshold || (tie && before >= ties))) {
            scores[j] = 0;
        }
        seen += tile;
        __syncthreads();
    }
    int kept = 0;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        kept += scores[j] > 0 ? 1 : 0;
    }
    kept = block_sum<int>(kept);
    if (threadIdx.x == 0) {
        active_side[row] = kept;
        atomicSub(&row_active[row], n - kept);
    }
}

// --semi-hard (optionally with --hard): one block per (positive, side). Hard band is s >= margin;
// semi-hard band is 0 < s < margin. Keep up to keep_hard / keep_semi largest scores in each band
// (ties: lowest index; short bands keep all; no cross-band fill). keep_semi must be > 0.
// Only scores[begin, width) are trimmed; [0, begin) stay (--vis-hard).
// band_kind 0: hard band (s >= margin); 1: semi band (0 < s < margin).
__device__ void band_radix_trim(int32_t* scores, int begin, int width, int keep, int32_t margin, int band_kind,
    int* top, int* warp_ties) {
    if (threadIdx.x == 0) {
        *top = 0;
    }
    __syncthreads();
    int local_max = 0;
    for (int j = threadIdx.x + begin; j < width; j += blockDim.x) {
        int s = scores[j];
        bool band = band_kind == 0 ? (s >= margin) : (s > 0 && s < margin);
        if (band) {
            local_max = max(local_max, s);
        }
    }
    atomicMax(top, local_max);
    __syncthreads();
    int threshold = 0;
    for (int bit = 31 - __clz(*top); bit >= 0; --bit) {
        int candidate = threshold | (1 << bit);
        int c = 0;
        for (int j = threadIdx.x + begin; j < width; j += blockDim.x) {
            int s = scores[j];
            bool band = band_kind == 0 ? (s >= margin) : (s > 0 && s < margin);
            c += band && s >= candidate ? 1 : 0;
        }
        if (block_sum<int>(c) >= keep) {
            threshold = candidate;
        }
    }
    int greater = 0;
    for (int j = threadIdx.x + begin; j < width; j += blockDim.x) {
        int s = scores[j];
        bool band = band_kind == 0 ? (s >= margin) : (s > 0 && s < margin);
        greater += band && s > threshold ? 1 : 0;
    }
    int ties = keep - block_sum<int>(greater);
    int lane = threadIdx.x & (kWarp - 1);
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int seen = 0;
    for (int base = begin; base < width; base += blockDim.x) {
        int j = base + threadIdx.x;
        int s = j < width ? scores[j] : 0;
        bool band = j < width && (band_kind == 0 ? (s >= margin) : (s > 0 && s < margin));
        bool tie = band && s == threshold;
        unsigned ballot = __ballot_sync(0xffffffffu, tie);
        if (lane == 0) {
            warp_ties[warp] = __popc(ballot);
        }
        __syncthreads();
        int before = seen + __popc(ballot & ((1u << lane) - 1u));
        int tile = 0;
        for (int w = 0; w < warps; ++w) {
            before += w < warp ? warp_ties[w] : 0;
            tile += warp_ties[w];
        }
        if (band && (s < threshold || (tie && before >= ties))) {
            scores[j] = 0;
        }
        seen += tile;
        __syncthreads();
    }
}

__global__ void band_select_kernel(
    int32_t* __restrict__ scores_tail,
    int32_t* __restrict__ scores_head,
    const int* __restrict__ chunk_sides,
    int neg_size,
    int width,
    int keep_hard,
    int keep_semi,
    int32_t margin,
    int begin,
    int32_t* __restrict__ row_active_tail,
    int32_t* __restrict__ row_active_head,
    int32_t* __restrict__ row_active) {
    __shared__ int top;
    __shared__ int warp_ties[kWarp];
    int side = blockIdx.x & 1;
    int row = blockIdx.x >> 1;
    if (!side_enabled(chunk_sides, row / neg_size, side)) {
        return;
    }
    if (begin < 0) {
        begin = 0;
    }
    if (begin >= width) {
        return;
    }
    int32_t* active_side = side == 0 ? row_active_tail : row_active_head;
    int n = active_side[row];
    int32_t* scores = (side == 0 ? scores_tail : scores_head) + static_cast<size_t>(row) * width;

    int n_hard = 0;
    int n_semi = 0;
    for (int j = threadIdx.x + begin; j < width; j += blockDim.x) {
        int s = scores[j];
        n_hard += s >= margin ? 1 : 0;
        n_semi += (s > 0 && s < margin) ? 1 : 0;
    }
    n_hard = block_sum<int>(n_hard);
    n_semi = block_sum<int>(n_semi);
    bool trim_hard = keep_hard == 0 ? n_hard > 0 : n_hard > keep_hard;
    bool trim_semi = n_semi > keep_semi;
    if (!trim_hard && !trim_semi) {
        return;
    }

    if (keep_hard == 0) {
        for (int j = threadIdx.x + begin; j < width; j += blockDim.x) {
            if (scores[j] >= margin) {
                scores[j] = 0;
            }
        }
        __syncthreads();
    } else if (trim_hard) {
        band_radix_trim(scores, begin, width, keep_hard, margin, 0, &top, warp_ties);
    }

    if (trim_semi) {
        band_radix_trim(scores, begin, width, keep_semi, margin, 1, &top, warp_ties);
    }

    int kept = 0;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        kept += scores[j] > 0 ? 1 : 0;
    }
    kept = block_sum<int>(kept);
    if (threadIdx.x == 0) {
        active_side[row] = kept;
        atomicSub(&row_active[row], n - kept);
    }
}

// ---- bern: one staged negative row corrupts both sides ----
// Distance: one warp per slot i*K+j. tail dist(P_i, E), head dist(E, Q_i), E = right[slot].

template <unsigned K>
__global__ void bern_dist_kernel(
    const unsigned* __restrict__ lt1,
    const unsigned* __restrict__ lt2,
    const unsigned* __restrict__ lh1,
    const unsigned* __restrict__ lh2,
    const unsigned* __restrict__ r1,
    const unsigned* __restrict__ r2,
    const int* __restrict__ chunk_sides,
    int chunk_rows,
    int count,
    int per_pos,
    int words,
    int32_t* __restrict__ neg_tail,
    int32_t* __restrict__ neg_head) {
    size_t slot = static_cast<size_t>(blockIdx.x) * (blockDim.x / kWarp) + (threadIdx.x >> 5);
    if (slot >= static_cast<size_t>(count) * per_pos) {
        return;
    }
    int lane = threadIdx.x & (kWarp - 1);
    int row = static_cast<int>(slot / per_pos);
    bool tail_on = side_enabled(chunk_sides, row / chunk_rows, 0);
    bool head_on = side_enabled(chunk_sides, row / chunk_rows, 1);
    const unsigned* P1 = lt1 + static_cast<size_t>(row) * words;
    const unsigned* P2 = lt2 + static_cast<size_t>(row) * words;
    const unsigned* Q1 = lh1 + static_cast<size_t>(row) * words;
    const unsigned* Q2 = lh2 + static_cast<size_t>(row) * words;
    const unsigned* E1 = r1 + slot * words;
    const unsigned* E2 = r2 + slot * words;
    int tail = 0;
    int head = 0;
    for (int w = lane; w < words; w += kWarp) {
        unsigned e1 = E1[w];
        unsigned e2 = E2[w];
        if (tail_on) {
            tail += lanes_total(pair_dist4<K>(P1[w], P2[w], e1, e2));
        }
        if (head_on) {
            head += lanes_total(pair_dist4<K>(e1, e2, Q1[w], Q2[w]));
        }
    }
    tail = warp_sum(tail);
    head = warp_sum(head);
    if (lane == 0) {
        if (tail_on) {
            neg_tail[slot] = tail;
        }
        if (head_on) {
            neg_head[slot] = head;
        }
    }
}

// Backward: one block per (positive, side). The K right rows of a side all read the same staged
// entity (slot i*K+b); left row S_i = n_i - 2 cnt_i, inactive pairs write 0.
template <unsigned K>
__global__ void bern_backward_kernel(
    const unsigned* __restrict__ lt1,
    const unsigned* __restrict__ lt2,
    const unsigned* __restrict__ lh1,
    const unsigned* __restrict__ lh2,
    const unsigned* __restrict__ r1,
    const unsigned* __restrict__ r2,
    const int32_t* __restrict__ scores_tail,
    const int32_t* __restrict__ scores_head,
    const int32_t* __restrict__ row_active_tail,
    const int32_t* __restrict__ row_active_head,
    const int* __restrict__ chunk_sides,
    int chunk_rows,
    int per_pos,
    int words,
    GradLayout layout,
    int16_t* __restrict__ grad1,
    int16_t* __restrict__ grad2) {
    int side = blockIdx.x & 1;
    int i = blockIdx.x >> 1;
    if (!side_enabled(chunk_sides, i / chunk_rows, side)) {
        return;
    }
    size_t first = static_cast<size_t>(i) * per_pos;
    size_t a = static_cast<size_t>(i) * words;
    const unsigned* X1 = side == 0 ? lt1 : lh1;
    const unsigned* X2 = side == 0 ? lt2 : lh2;
    const int32_t* scores = (side == 0 ? scores_tail : scores_head) + first;
    int n = (side == 0 ? row_active_tail : row_active_head)[i];
    int left_row = side == 0 ? layout.left_tail(i) : layout.left_head(i);
    int right_base = side == 0 ? layout.right_tail(static_cast<int>(first)) : layout.right_head(static_cast<int>(first));
    uint2* g1 = reinterpret_cast<uint2*>(grad1);
    uint2* g2 = reinterpret_cast<uint2*>(grad2);
    for (int w = threadIdx.x; w < words; w += blockDim.x) {
        unsigned a1 = X1[a + w];
        unsigned a2 = X2[a + w];
        unsigned even1 = 0, odd1 = 0, even2 = 0, odd2 = 0;
        for (int b = 0; b < per_pos; ++b) {
            size_t out = static_cast<size_t>(right_base + b) * words + w;
            size_t e = (first + static_cast<size_t>(b)) * words + w;
            if (scores[b] > 0) {
                unsigned s1, s2;
                if (side == 0) {
                    pair_sign4<K>(a1, a2, r1[e], r2[e], s1, s2);
                } else {
                    pair_sign4<K>(r1[e], r2[e], a1, a2, s1, s2);
                }
                even1 += s1 & 0x00ff00ffu;
                odd1 += (s1 >> 8) & 0x00ff00ffu;
                even2 += s2 & 0x00ff00ffu;
                odd2 += (s2 >> 8) & 0x00ff00ffu;
                g1[out] = signed_i16x4(1, s1);
                g2[out] = signed_i16x4(1, s2);
            } else {
                g1[out] = make_uint2(0u, 0u);
                g2[out] = make_uint2(0u, 0u);
            }
        }
        size_t left = static_cast<size_t>(left_row) * words + w;
        g1[left] = count_i16x4(n, even1, odd1);
        g2[left] = count_i16x4(n, even2, odd2);
    }
}

// ---- independent negatives: one (positive i, negative b) pair per cell ----
// Distance: one warp per (pair, side); tail dist(P_i, E[t'_ib]), head dist(E[h'_ib], Q_i).
template <unsigned K>
__global__ void pair_dist_kernel(
    const unsigned* __restrict__ d1,
    const unsigned* __restrict__ d2,
    const unsigned* __restrict__ lt1,
    const unsigned* __restrict__ lt2,
    const unsigned* __restrict__ lh1,
    const unsigned* __restrict__ lh2,
    const int* __restrict__ neg_tail_ids,
    const int* __restrict__ neg_head_ids,
    const int* __restrict__ chunk_sides,
    int chunk_rows,
    int per_pos,
    int cells,
    int words,
    int32_t* __restrict__ neg_tail,
    int32_t* __restrict__ neg_head) {
    int unit = blockIdx.x * (blockDim.x / kWarp) + (threadIdx.x >> 5);
    if (unit >= 2 * cells) {
        return;
    }
    int side = unit & 1;
    int j = unit >> 1;
    int i = j / per_pos;
    if (!side_enabled(chunk_sides, i / chunk_rows, side)) {
        return;
    }
    int lane = threadIdx.x & (kWarp - 1);
    size_t a = static_cast<size_t>(i) * words;
    int local = 0;
    if (side == 0) {
        size_t e = static_cast<size_t>(neg_tail_ids[j]) * words;
        for (int w = lane; w < words; w += kWarp) {
            local += lanes_total(pair_dist4<K>(lt1[a + w], lt2[a + w], d1[e + w], d2[e + w]));
        }
    } else {
        size_t e = static_cast<size_t>(neg_head_ids[j]) * words;
        for (int w = lane; w < words; w += kWarp) {
            local += lanes_total(pair_dist4<K>(d1[e + w], d2[e + w], lh1[a + w], lh2[a + w]));
        }
    }
    local = warp_sum(local);
    if (lane == 0) {
        (side == 0 ? neg_tail : neg_head)[j] = local;
    }
}

// Backward: one block per (positive i, side), threads over word positions. Active pair (i, b)
// writes its right row (1 - 2s) and counts s for the left row S_i = n_i - 2 cnt_i; inactive pairs
// write 0.
template <unsigned K>
__global__ void pair_backward_kernel(
    const unsigned* __restrict__ d1,
    const unsigned* __restrict__ d2,
    const unsigned* __restrict__ lt1,
    const unsigned* __restrict__ lt2,
    const unsigned* __restrict__ lh1,
    const unsigned* __restrict__ lh2,
    const int* __restrict__ neg_tail_ids,
    const int* __restrict__ neg_head_ids,
    const int32_t* __restrict__ scores_tail,
    const int32_t* __restrict__ scores_head,
    const int32_t* __restrict__ row_active_tail,
    const int32_t* __restrict__ row_active_head,
    const int* __restrict__ chunk_sides,
    int chunk_rows,
    int per_pos,
    int words,
    GradLayout layout,
    int16_t* __restrict__ grad1,
    int16_t* __restrict__ grad2) {
    int side = blockIdx.x & 1;
    int i = blockIdx.x >> 1;
    if (!side_enabled(chunk_sides, i / chunk_rows, side)) {
        return;
    }
    size_t first = static_cast<size_t>(i) * per_pos;
    size_t a = static_cast<size_t>(i) * words;
    const unsigned* X1 = side == 0 ? lt1 : lh1;
    const unsigned* X2 = side == 0 ? lt2 : lh2;
    const int* ids = (side == 0 ? neg_tail_ids : neg_head_ids) + first;
    const int32_t* scores = (side == 0 ? scores_tail : scores_head) + first;
    int n = (side == 0 ? row_active_tail : row_active_head)[i];
    int left_row = side == 0 ? layout.left_tail(i) : layout.left_head(i);
    int right_base = side == 0 ? layout.right_tail(static_cast<int>(first)) : layout.right_head(static_cast<int>(first));
    uint2* g1 = reinterpret_cast<uint2*>(grad1);
    uint2* g2 = reinterpret_cast<uint2*>(grad2);
    for (int w = threadIdx.x; w < words; w += blockDim.x) {
        unsigned a1 = X1[a + w];
        unsigned a2 = X2[a + w];
        unsigned even1 = 0, odd1 = 0, even2 = 0, odd2 = 0;  // s counts of bytes 0/2 and 1/3, 16-bit lanes
        for (int b = 0; b < per_pos; ++b) {
            size_t out = static_cast<size_t>(right_base + b) * words + w;
            if (scores[b] > 0) {
                size_t e = static_cast<size_t>(ids[b]) * words + w;
                unsigned s1, s2;
                if (side == 0) {
                    pair_sign4<K>(a1, a2, d1[e], d2[e], s1, s2);
                } else {
                    pair_sign4<K>(d1[e], d2[e], a1, a2, s1, s2);
                }
                even1 += s1 & 0x00ff00ffu;
                odd1 += (s1 >> 8) & 0x00ff00ffu;
                even2 += s2 & 0x00ff00ffu;
                odd2 += (s2 >> 8) & 0x00ff00ffu;
                g1[out] = signed_i16x4(1, s1);
                g2[out] = signed_i16x4(1, s2);
            } else {
                g1[out] = make_uint2(0u, 0u);
                g2[out] = make_uint2(0u, 0u);
            }
        }
        size_t left = static_cast<size_t>(left_row) * words + w;
        g1[left] = count_i16x4(n, even1, odd1);
        g2[left] = count_i16x4(n, even2, odd2);
    }
}

// ---- negative gradients: cdist backward, left and right reductions fused ----
// For one (chunk, side) and active (i, j), s_ij comes from U of f's own argument order
// (tail: P_i - e_j, head: e_j - Q_i). Each s is computed once and counted twice:
//   left  S_i = sum_j (1 - 2s) = n_i - 2 cnt_i   -> left_tail / left_head rows
//   right S_j = sum_i (1 - 2s) = m_j - 2 cnt_j   -> right_tail / right_head rows (finalize)

struct BackwardBatch {
    const unsigned* left1[2];     // tail P, head Q (plane 1)
    const unsigned* left2[2];     // (plane 2)
    const unsigned* right1;
    const unsigned* right2;
    const int32_t* scores[2];     // tail, head; (count, neg_size)
    const int32_t* row_active[2]; // n_i per side
    unsigned* right_count;        // (2, neg_capacity, words, 4): plane 1 even/odd, plane 2 even/odd
    int32_t* col_active;          // (2, neg_capacity) m_j
    int16_t* grad1;
    int16_t* grad2;
    GradLayout layout;
    int count;
    int neg_size;
    int words;
    const int* chunk_sides;
};

template <unsigned K, bool LEFT_MINUEND>
__device__ __forceinline__ void backward_side(const BackwardBatch& batch, int side, int chunk) {
    __shared__ unsigned sBits[kBackCols];  // bit r: (x0 + r, j0 + jj) active
    __shared__ unsigned sCount[4][kBackRows][kWarp];  // plane 1 even/odd, plane 2 even/odd
    int lane = threadIdx.x & (kWarp - 1);
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int words = batch.words;
    int w = blockIdx.x * kWarp + lane;
    bool word_ok = w < words;
    int Kn = batch.neg_size;
    int begin = chunk * Kn;
    int x0 = blockIdx.y * kBackRows;
    int rows = min(kBackRows, min(Kn, batch.count - begin) - x0);
    size_t x_base = static_cast<size_t>(begin + x0) * words;
    size_t y_base = static_cast<size_t>(begin) * words;
    const int32_t* scores = batch.scores[side] + static_cast<size_t>(begin + x0) * Kn;
    unsigned* right_count =
        batch.right_count + (static_cast<size_t>(side) * batch.layout.neg_capacity + begin) * words * 4;
    int32_t* col_active = batch.col_active + side * batch.layout.neg_capacity + begin;

    unsigned a1[kBackRows];
    unsigned a2[kBackRows];
#pragma unroll
    for (int r = 0; r < kBackRows; ++r) {
        bool ok = r < rows && word_ok;
        a1[r] = ok ? batch.left1[side][x_base + static_cast<size_t>(r) * words + w] : 0u;
        a2[r] = ok ? batch.left2[side][x_base + static_cast<size_t>(r) * words + w] : 0u;
    }
    for (int idx = threadIdx.x; idx < 4 * kBackRows * kWarp; idx += blockDim.x) {
        (&sCount[0][0][0])[idx] = 0;
    }
    for (int j0 = 0; j0 < Kn; j0 += kBackCols) {
        int cols = min(kBackCols, Kn - j0);
        for (int jj = threadIdx.x; jj < kBackCols; jj += blockDim.x) {
            sBits[jj] = 0;
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < rows * cols; idx += blockDim.x) {
            int r = idx / cols;
            int jj = idx - r * cols;
            if (scores[static_cast<size_t>(r) * Kn + j0 + jj] > 0) {
                atomicOr(&sBits[jj], 1u << r);
            }
        }
        __syncthreads();
        // Byte counters: each warp sees <= kBackCols / warps columns per tile, each column adds <= 1.
        unsigned cnt1[kBackRows];
        unsigned cnt2[kBackRows];
#pragma unroll
        for (int r = 0; r < kBackRows; ++r) {
            cnt1[r] = 0;
            cnt2[r] = 0;
        }
        for (int jj = warp; jj < cols; jj += warps) {
            unsigned mask = sBits[jj];
            if (mask == 0) {
                continue;
            }
            size_t y = y_base + static_cast<size_t>(j0 + jj) * words + w;
            unsigned b1 = word_ok ? batch.right1[y] : 0u;
            unsigned b2 = word_ok ? batch.right2[y] : 0u;
            unsigned col1 = 0;  // <= kBackRows per byte
            unsigned col2 = 0;
#pragma unroll
            for (int r = 0; r < kBackRows; ++r) {
                if ((mask >> r) & 1u) {
                    unsigned s1, s2;
                    if (LEFT_MINUEND) {
                        pair_sign4<K>(a1[r], a2[r], b1, b2, s1, s2);
                    } else {
                        pair_sign4<K>(b1, b2, a1[r], a2[r], s1, s2);
                    }
                    cnt1[r] += s1;
                    cnt2[r] += s2;
                    col1 += s1;
                    col2 += s2;
                }
            }
            if (word_ok && (col1 | col2) != 0) {
                unsigned* slot = right_count + (static_cast<size_t>(j0 + jj) * words + w) * 4;
                atomicAdd(slot, col1 & 0x00ff00ffu);
                atomicAdd(slot + 1, (col1 >> 8) & 0x00ff00ffu);
                atomicAdd(slot + 2, col2 & 0x00ff00ffu);
                atomicAdd(slot + 3, (col2 >> 8) & 0x00ff00ffu);
            }
            if (lane == 0 && blockIdx.x == 0) {
                atomicAdd(&col_active[j0 + jj], __popc(mask));
            }
        }
#pragma unroll
        for (int r = 0; r < kBackRows; ++r) {
            if ((cnt1[r] | cnt2[r]) != 0) {
                atomicAdd(&sCount[0][r][lane], cnt1[r] & 0x00ff00ffu);
                atomicAdd(&sCount[1][r][lane], (cnt1[r] >> 8) & 0x00ff00ffu);
                atomicAdd(&sCount[2][r][lane], cnt2[r] & 0x00ff00ffu);
                atomicAdd(&sCount[3][r][lane], (cnt2[r] >> 8) & 0x00ff00ffu);
            }
        }
        __syncthreads();
    }
    if (!word_ok) {
        return;
    }
    int out_row0 = side == 0 ? batch.layout.left_tail(begin + x0) : batch.layout.left_head(begin + x0);
    const int32_t* row_active = batch.row_active[side] + begin + x0;
    for (int r = warp; r < rows; r += warps) {
        int n = row_active[r];
        size_t out = static_cast<size_t>(out_row0 + r) * words + w;
        reinterpret_cast<uint2*>(batch.grad1)[out] = count_i16x4(n, sCount[0][r][lane], sCount[1][r][lane]);
        reinterpret_cast<uint2*>(batch.grad2)[out] = count_i16x4(n, sCount[2][r][lane], sCount[3][r][lane]);
    }
}

template <unsigned K>
__global__ void backward_kernel(BackwardBatch batch) {
    int side = blockIdx.z & 1;  // 0 tail, 1 head
    int chunk = blockIdx.z >> 1;
    int rows = min(batch.neg_size, batch.count - chunk * batch.neg_size);
    if (static_cast<int>(blockIdx.y) * kBackRows >= rows || !side_enabled(batch.chunk_sides, chunk, side)) {
        return;
    }
    if (side == 0) {
        backward_side<K, true>(batch, 0, chunk);
    } else {
        backward_side<K, false>(batch, 1, chunk);
    }
}

#ifdef MOBIUSE_PAIRWISE
// A07: Shared pairwise backward. One block per (positive i, side); each active (i, j) computes
// pair_sign4 once, counts into the left row, and atomics into right_count / col_active for finalize.
// Operand order matches production: Tail P-e, Head e-Q. Same GradLayout as fused backward_kernel.
template <unsigned K>
__global__ void shared_pairwise_bwd_kernel(BackwardBatch batch) {
    int side = blockIdx.x & 1;
    int i = blockIdx.x >> 1;
    if (i >= batch.count) {
        return;
    }
    int Kn = batch.neg_size;
    int chunk = i / Kn;
    if (!side_enabled(batch.chunk_sides, chunk, side)) {
        return;
    }
    int begin = chunk * Kn;
    size_t a = static_cast<size_t>(i) * batch.words;
    const unsigned* X1 = batch.left1[side];
    const unsigned* X2 = batch.left2[side];
    const int32_t* scores = batch.scores[side] + static_cast<size_t>(i) * Kn;
    int n = batch.row_active[side][i];
    int left_row = side == 0 ? batch.layout.left_tail(i) : batch.layout.left_head(i);
    unsigned* right_count =
        batch.right_count + (static_cast<size_t>(side) * batch.layout.neg_capacity + begin) * batch.words * 4;
    int32_t* col_active = batch.col_active + side * batch.layout.neg_capacity + begin;
    uint2* g1 = reinterpret_cast<uint2*>(batch.grad1);
    uint2* g2 = reinterpret_cast<uint2*>(batch.grad2);
    for (int w = threadIdx.x; w < batch.words; w += blockDim.x) {
        unsigned a1 = X1[a + w];
        unsigned a2 = X2[a + w];
        unsigned even1 = 0, odd1 = 0, even2 = 0, odd2 = 0;
        for (int j = 0; j < Kn; ++j) {
            if (scores[j] <= 0) {
                continue;
            }
            size_t y = (static_cast<size_t>(begin) + j) * batch.words + w;
            unsigned s1, s2;
            if (side == 0) {
                pair_sign4<K>(a1, a2, batch.right1[y], batch.right2[y], s1, s2);
            } else {
                pair_sign4<K>(batch.right1[y], batch.right2[y], a1, a2, s1, s2);
            }
            even1 += s1 & 0x00ff00ffu;
            odd1 += (s1 >> 8) & 0x00ff00ffu;
            even2 += s2 & 0x00ff00ffu;
            odd2 += (s2 >> 8) & 0x00ff00ffu;
            unsigned* slot = right_count + (static_cast<size_t>(j) * batch.words + w) * 4;
            atomicAdd(slot, s1 & 0x00ff00ffu);
            atomicAdd(slot + 1, (s1 >> 8) & 0x00ff00ffu);
            atomicAdd(slot + 2, s2 & 0x00ff00ffu);
            atomicAdd(slot + 3, (s2 >> 8) & 0x00ff00ffu);
        }
        size_t left = static_cast<size_t>(left_row) * batch.words + w;
        g1[left] = count_i16x4(n, even1, odd1);
        g2[left] = count_i16x4(n, even2, odd2);
    }
    if (threadIdx.x == 0) {
        for (int j = 0; j < Kn; ++j) {
            if (scores[j] > 0) {
                atomicAdd(&col_active[j], 1);
            }
        }
    }
}
#endif

// Right side: S_j = m_j - 2 cnt_j into the grad rows, then clear the counters for the next batch.
__global__ void backward_finalize_kernel(BackwardBatch batch, int negs) {
    int side = blockIdx.x / negs;
    int j = blockIdx.x - side * negs;
    if (!side_enabled(batch.chunk_sides, j / batch.neg_size, side)) {
        return;  // nothing counted; mobius_add plans skip these rows
    }
    int words = batch.words;
    size_t slot = static_cast<size_t>(side) * batch.layout.neg_capacity + j;
    int m = batch.col_active[slot];
    uint4* count = reinterpret_cast<uint4*>(batch.right_count) + slot * words;
    size_t out = static_cast<size_t>(side == 0 ? batch.layout.right_tail(j) : batch.layout.right_head(j)) * words;
    for (int w = threadIdx.x; w < words; w += blockDim.x) {
        uint4 c = count[w];
        reinterpret_cast<uint2*>(batch.grad1)[out + w] = count_i16x4(m, c.x, c.y);
        reinterpret_cast<uint2*>(batch.grad2)[out + w] = count_i16x4(m, c.z, c.w);
        count[w] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        batch.col_active[slot] = 0;
    }
}

// ---- scatter + fixed-point SGD (block (row, plane-word range) per touched row, no atomics) ----

// grid (row slot, plane-word block): v in [0, 2 words) is word v % words of plane v / words; hub
// rows with many entries are spread over several blocks.
template <int Bytes>
__global__ void add_kernel(
    uint8_t* __restrict__ data1,
    uint8_t* __restrict__ data2,
    typename Residual<Bytes>::Word* __restrict__ acc1,
    typename Residual<Bytes>::Word* __restrict__ acc2,
    int acc_first_row,
    int words,
    const int16_t* __restrict__ grad1,
    const int16_t* __restrict__ grad2,
    const int* __restrict__ rows,
    const int* __restrict__ offsets,
    const int* __restrict__ entries,
    unsigned lr_shift,
    const uint32_t* __restrict__ grad_mask,
    const int* __restrict__ order,
    int max_step) {
    int u = order != nullptr ? order[blockIdx.x] : blockIdx.x;
    int v = blockIdx.y * blockDim.x + threadIdx.x;
    if (v >= 2 * words || (grad_mask != nullptr && !mask_bit(grad_mask, rows[u]))) {
        return;
    }
    bool second = v >= words;
    int w = second ? v - words : v;
    size_t row = static_cast<size_t>(rows[u]);
    unsigned* value = reinterpret_cast<unsigned*>(second ? data2 : data1) + row * words;
    auto* residual = (second ? acc2 : acc1) + (row - acc_first_row) * words;
    const uint2* grad = reinterpret_cast<const uint2*>(second ? grad2 : grad1);
#ifdef MOBIUSE_NO_RESIDUAL
    // A04: drop the carried remainder; still allocate Acc and write 0 so layout is unchanged.
    int4 s = gather_entries(make_int4(0, 0, 0, 0), grad, entries, offsets[u], offsets[u + 1], words, w);
    value[w] = __vadd4(value[w], step_u8x4(s, lr_shift, max_step));
    residual[w] = Residual<Bytes>::store(0, 0, 0, 0);
#else
    int keep = (1 << lr_shift) - 1;
    int4 s = gather_entries(Residual<Bytes>::load(residual[w]), grad, entries, offsets[u], offsets[u + 1], words, w);
    value[w] = __vadd4(value[w], step_u8x4(s, lr_shift, max_step));
    residual[w] = Residual<Bytes>::store(s.x & keep, s.y & keep, s.z & keep, s.w & keep);
#endif
}

#ifdef MOBIUSE_DIRECT_AGG
// A08 Direct: per scatter slot, threads parallelize over contribution entries and atomicAdd
// signed int16→int32 into buf[u][*]. Not a register gather_entries path.
__global__ void direct_accumulate_kernel(
    const int16_t* __restrict__ grad1,
    const int16_t* __restrict__ grad2,
    const int* __restrict__ rows,
    const int* __restrict__ offsets,
    const int* __restrict__ entries,
    const int* __restrict__ order,
    int pairs,
    int32_t* __restrict__ buf1,
    int32_t* __restrict__ buf2,
    const uint32_t* __restrict__ grad_mask) {
    int u = order != nullptr ? order[blockIdx.x] : blockIdx.x;
    if (grad_mask != nullptr && !mask_bit(grad_mask, rows[u])) {
        return;
    }
    int begin = offsets[u];
    int end = offsets[u + 1];
    size_t out = static_cast<size_t>(u) * pairs;
    for (int e = begin + static_cast<int>(threadIdx.x); e < end; e += static_cast<int>(blockDim.x)) {
        int code = entries[e];
        int sign = (code & 1) ? -1 : 1;
        size_t base = static_cast<size_t>(code >> 1) * pairs;
        for (int j = 0; j < pairs; ++j) {
            atomicAdd(buf1 + out + j, sign * static_cast<int>(grad1[base + j]));
            atomicAdd(buf2 + out + j, sign * static_cast<int>(grad2[base + j]));
        }
    }
}

// After all contributions land in buf, one fixed-point update per selected slot: s = Acc + G.
template <int Bytes>
__global__ void direct_apply_kernel(
    uint8_t* __restrict__ data1,
    uint8_t* __restrict__ data2,
    typename Residual<Bytes>::Word* __restrict__ acc1,
    typename Residual<Bytes>::Word* __restrict__ acc2,
    int acc_first_row,
    int words,
    const int32_t* __restrict__ buf1,
    const int32_t* __restrict__ buf2,
    const int* __restrict__ rows,
    const int* __restrict__ order,
    unsigned lr_shift,
    const uint32_t* __restrict__ grad_mask,
    int max_step) {
    int u = order != nullptr ? order[blockIdx.x] : blockIdx.x;
    int v = blockIdx.y * blockDim.x + threadIdx.x;
    if (v >= 2 * words || (grad_mask != nullptr && !mask_bit(grad_mask, rows[u]))) {
        return;
    }
    bool second = v >= words;
    int w = second ? v - words : v;
    size_t row = static_cast<size_t>(rows[u]);
    unsigned* value = reinterpret_cast<unsigned*>(second ? data2 : data1) + row * words;
    auto* residual = (second ? acc2 : acc1) + (row - acc_first_row) * words;
    const int32_t* b = (second ? buf2 : buf1) + static_cast<size_t>(u) * (words * 4) + static_cast<size_t>(w) * 4;
    int4 G = make_int4(b[0], b[1], b[2], b[3]);
#ifdef MOBIUSE_NO_RESIDUAL
    int4 s = make_int4(G.x, G.y, G.z, G.w);
    value[w] = __vadd4(value[w], step_u8x4(s, lr_shift, max_step));
    residual[w] = Residual<Bytes>::store(0, 0, 0, 0);
#else
    int keep = (1 << lr_shift) - 1;
    int4 a = Residual<Bytes>::load(residual[w]);
    int4 s = make_int4(a.x + G.x, a.y + G.y, a.z + G.z, a.w + G.w);
    value[w] = __vadd4(value[w], step_u8x4(s, lr_shift, max_step));
    residual[w] = Residual<Bytes>::store(s.x & keep, s.y & keep, s.z & keep, s.w & keep);
#endif
}

struct DirectBufs {
    int32_t* g1 = nullptr;
    int32_t* g2 = nullptr;
    size_t cap_slots = 0;
    int pairs = 0;
};

DirectBufs& direct_bufs() {
    static DirectBufs bufs;
    return bufs;
}

void direct_ensure(int slots, int pairs, cudaStream_t stream) {
    DirectBufs& b = direct_bufs();
    size_t need = static_cast<size_t>(slots) * pairs;
    if (need == 0) {
        return;
    }
    if (b.g1 == nullptr || b.cap_slots * static_cast<size_t>(b.pairs) < need) {
        cudaFree(b.g1);
        cudaFree(b.g2);
        check_cuda(cudaMalloc(&b.g1, need * sizeof(int32_t)), "direct buf1");
        check_cuda(cudaMalloc(&b.g2, need * sizeof(int32_t)), "direct buf2");
        b.cap_slots = slots;
        b.pairs = pairs;
    }
    check_cuda(cudaMemsetAsync(b.g1, 0, need * sizeof(int32_t), stream), "direct zero1");
    check_cuda(cudaMemsetAsync(b.g2, 0, need * sizeof(int32_t), stream), "direct zero2");
}

void direct_accumulate(
    const ScatterPlan& plan,
    const int16_t* grad1,
    const int16_t* grad2,
    int pairs,
    const uint32_t* grad_mask,
    const int* order,
    int sel_count,
    cudaStream_t stream) {
    if (sel_count <= 0) {
        return;
    }
    int threads = 128;
    direct_accumulate_kernel<<<sel_count, threads, 0, stream>>>(
        grad1, grad2, plan.rows, plan.offsets, plan.entries, order, pairs, direct_bufs().g1, direct_bufs().g2, grad_mask);
    check_cuda(cudaGetLastError(), "direct_accumulate");
}
#endif

// ---- evaluation ----

template <unsigned K>
__global__ void link_kernel(
    const unsigned* __restrict__ d1,
    const unsigned* __restrict__ d2,
    int words,
    int relation,
    int anchor,
    bool head_mode,
    const int* __restrict__ entities,
    int entity_count,
    int32_t* __restrict__ out) {
    int row = blockIdx.x * (blockDim.x / kWarp) + (threadIdx.x >> 5);
    if (row >= entity_count) {
        return;
    }
    int lane = threadIdx.x & (kWarp - 1);
    size_t e = static_cast<size_t>(entities[row]) * words;
    size_t r = static_cast<size_t>(relation) * words;
    size_t a = static_cast<size_t>(anchor) * words;
    int local = 0;
    for (int w = lane; w < words; w += kWarp) {
        if (head_mode) {
            // dist(e + r, t) = dist(e, t - r)
            local += lanes_total(pair_dist4<K>(d1[e + w], d2[e + w], __vsub4(d1[a + w], d1[r + w]),
                __vsub4(d2[a + w], d2[r + w])));
        } else {
            // dist(h + r, e)
            local += lanes_total(pair_dist4<K>(__vadd4(d1[a + w], d1[r + w]), __vadd4(d2[a + w], d2[r + w]),
                d1[e + w], d2[e + w]));
        }
    }
    local = warp_sum(local);
    if (lane == 0) {
        out[row] = local;
    }
}

void launch_link(
    const Embeds& entrel,
    unsigned k_alpha,
    int relation,
    int anchor,
    bool head_mode,
    const int* entity_ids,
    int entity_count,
    int32_t* distances) {
    check_pairs(entrel.pairs);
    int words = entrel.pairs / 4;
    int threads = 256;
    int blocks = (entity_count + threads / kWarp - 1) / (threads / kWarp);
    with_k(k_alpha, [&](auto kc) {
        constexpr unsigned K = decltype(kc)::value;
        link_kernel<K><<<blocks, threads>>>(reinterpret_cast<const unsigned*>(entrel.data1),
            reinterpret_cast<const unsigned*>(entrel.data2), words, relation, anchor, head_mode, entity_ids,
            entity_count, distances);
    });
    check_cuda(cudaDeviceSynchronize(), head_mode ? "D_head" : "D_tail");
}

const unsigned* words_of(const uint8_t* bytes) {
    return reinterpret_cast<const unsigned*>(bytes);
}

}  // namespace

#ifdef MOBIUSE_DIAG_STEP
void diag_set_stats_device(DiagStepAccum* device_accum) {
    check_cuda(cudaMemcpyToSymbol(g_diag_stats, &device_accum, sizeof(device_accum)), "diag_set_stats_device");
}
#endif

Embeds embeds_create(int size, int pairs) {
    check_pairs(pairs);
    Embeds embeds{nullptr, nullptr, size, pairs};
    size_t plane = static_cast<size_t>(size) * pairs;
    check_cuda(cudaMalloc(&embeds.data1, std::max<size_t>(2 * plane, 1)), "embeds");
    embeds.data2 = embeds.data1 + plane;
    return embeds;
}

void embeds_destroy(Embeds& embeds) {
    cudaFree(embeds.data1);
    embeds = Embeds{};
}

Accs accs_create(int size, int pairs, int bytes, int first_row) {
    check_pairs(pairs);
    Accs accs{nullptr, nullptr, size, pairs, first_row, bytes};
    size_t plane = static_cast<size_t>(size) * pairs * bytes;
    check_cuda(cudaMalloc(&accs.acc1, std::max<size_t>(2 * plane, 1)), "acc");
    check_cuda(cudaMemset(accs.acc1, 0, 2 * plane), "acc zero");
    accs.acc2 = static_cast<uint8_t*>(accs.acc1) + plane;
    return accs;
}

void accs_destroy(Accs& accs) {
    cudaFree(accs.acc1);
    accs = Accs{};
}

void write_checkpoint(const std::string& path, const Checkpoint& checkpoint) {
    auto slash = path.find_last_of('/');
    if (slash != std::string::npos) {
        std::string command = "mkdir -p '" + path.substr(0, slash) + "'";
        if (std::system(command.c_str()) != 0) {
            std::fprintf(stderr, "cannot create checkpoint directory for %s\n", path.c_str());
            std::exit(1);
        }
    }
    std::ofstream output(path, std::ios::binary);
    int header[6] = {kCheckpointMagic, checkpoint.rows, 2 * checkpoint.pairs, checkpoint.entities,
        checkpoint.relations, static_cast<int>(checkpoint.k_alpha)};
    output.write(reinterpret_cast<const char*>(header), sizeof(header));
    output.write(reinterpret_cast<const char*>(checkpoint.data.data()), checkpoint.data.size());
    if (!output) {
        std::fprintf(stderr, "cannot write checkpoint %s\n", path.c_str());
        std::exit(1);
    }
}

Checkpoint read_checkpoint(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        std::fprintf(stderr, "cannot open checkpoint %s\n", path.c_str());
        std::exit(1);
    }
    int first = 0;
    input.read(reinterpret_cast<char*>(&first), sizeof(first));
    bool split = first == kCheckpointMagic;
    int header[5] = {first, 0, 0, 0, 0};
    input.read(reinterpret_cast<char*>(split ? header : header + 1), (split ? 5 : 4) * sizeof(int));
    if (!input) {
        std::fprintf(stderr, "checkpoint header of %s is incomplete\n", path.c_str());
        std::exit(1);
    }
    Checkpoint c;
    c.rows = header[0];
    int dim = header[1];
    c.entities = header[2];
    c.relations = header[3];
    c.k_alpha = static_cast<unsigned>(header[4]);
    if (c.rows <= 0 || dim <= 0 || dim % 2 != 0 || c.k_alpha > 8) {
        std::fprintf(stderr, "invalid checkpoint header in %s\n", path.c_str());
        std::exit(1);
    }
    c.pairs = dim / 2;
    size_t plane = static_cast<size_t>(c.rows) * c.pairs;
    c.data.resize(2 * plane);
    if (split) {
        input.read(reinterpret_cast<char*>(c.data.data()), c.data.size());
    } else {
        std::vector<uint8_t> rows(2 * plane);
        input.read(reinterpret_cast<char*>(rows.data()), rows.size());
        for (size_t i = 0; i < plane; ++i) {
            c.data[i] = rows[2 * i];
            c.data[plane + i] = rows[2 * i + 1];
        }
    }
    if (!input) {
        std::fprintf(stderr, "checkpoint %s ended early\n", path.c_str());
        std::exit(1);
    }
    return c;
}

Workspace workspace_create(int capacity, int neg_size, int pairs, int neg_per_pos, bool bern) {
    check_pairs(pairs);
    Workspace work{};
    work.capacity = capacity;
    work.neg_size = neg_size;
    work.neg_per_pos = neg_per_pos;
    work.pairs = pairs;
    work.layout.capacity = capacity;
    work.layout.neg_capacity =
        neg_per_pos > 0 ? capacity * neg_per_pos : chunk_count(capacity, neg_size) * neg_size;
    size_t left = static_cast<size_t>(capacity) * pairs;
    check_cuda(cudaMalloc(&work.left_tail1, 2 * left), "left_tail");
    check_cuda(cudaMalloc(&work.left_head1, 2 * left), "left_head");
    work.left_tail2 = work.left_tail1 + left;
    work.left_head2 = work.left_head1 + left;
    check_cuda(cudaMalloc(&work.row_active, capacity * sizeof(int32_t)), "row_active");
    check_cuda(cudaMalloc(&work.row_active_side[0], capacity * sizeof(int32_t)), "row_active_tail");
    check_cuda(cudaMalloc(&work.row_active_side[1], capacity * sizeof(int32_t)), "row_active_head");
    if (neg_per_pos == 0 || bern) {
        size_t negs = static_cast<size_t>(work.layout.neg_capacity);
        size_t right = negs * pairs;
        check_cuda(cudaMalloc(&work.right1, 2 * right), "right");
        work.right2 = work.right1 + right;
        // bern_backward writes gradient rows from the staged entity; only the shared tile path
        // reduces through col_active / right_count.
        if (!bern) {
            size_t count_bytes = 2 * negs * (pairs / 4) * 4 * sizeof(unsigned);
            check_cuda(cudaMalloc(&work.col_active, 2 * negs * sizeof(int32_t)), "col_active");
            check_cuda(cudaMalloc(&work.right_count, count_bytes), "right_count");
            check_cuda(cudaMemset(work.col_active, 0, 2 * negs * sizeof(int32_t)), "col_active zero");
            check_cuda(cudaMemset(work.right_count, 0, count_bytes), "right_count zero");
        }
    }
    size_t grad = static_cast<size_t>(work.layout.rows()) * pairs;
    check_cuda(cudaMalloc(&work.grad1, 2 * grad * sizeof(int16_t)), "grad rows");
    work.grad2 = work.grad1 + grad;
    check_cuda(cudaMalloc(&work.loss, sizeof(unsigned long long)), "loss");
    check_cuda(cudaMemset(work.loss, 0, sizeof(unsigned long long)), "loss zero");
    return work;
}

void workspace_destroy(Workspace& work) {
    cudaFree(work.left_tail1);
    cudaFree(work.left_head1);
    cudaFree(work.right1);
    cudaFree(work.row_active);
    cudaFree(work.row_active_side[0]);
    cudaFree(work.row_active_side[1]);
    cudaFree(work.col_active);
    cudaFree(work.right_count);
    cudaFree(work.grad1);
    cudaFree(work.loss);
    work = Workspace{};
}

void ScatterPlanBuilder::collect(const int* pos, const int* neg_ids, const int* chunk_sides, int count, int neg_size,
    const GradLayout& layout, int neg_per_pos, const int* neg_head_ids) {
    input = Input{pos, neg_ids, chunk_sides, count, neg_size, layout, neg_per_pos, neg_head_ids};
    parts.resize(threads);
}

void ScatterPlanBuilder::lookup(int t, int* slot_of_row) {
    std::vector<int>& mine = parts[t].rows;
    std::vector<int>& counts = parts[t].counts;
    std::vector<int>& found = parts[t].pairs;
    mine.clear();
    counts.clear();
    found.clear();
    const Input& in = input;
    const GradLayout& layout = in.layout;
    int mask = threads - 1;
    auto sides_of = [&](int chunk) { return in.chunk_sides == nullptr ? kSideBoth : in.chunk_sides[chunk]; };
    // Contributions in the serial order; this part keeps those of its own rows.
    auto add = [&](int row, int grad_row, bool negate) {
        if ((row & mask) != t) {
            return;
        }
        int slot = slot_of_row[row];
        if (slot < 0) {
            slot = static_cast<int>(mine.size());
            slot_of_row[row] = slot;
            mine.push_back(row);
            counts.push_back(0);
        }
        ++counts[slot];
        found.push_back(slot);
        found.push_back((grad_row << 1) | (negate ? 1 : 0));
    };
    for (int i = 0; i < in.count; ++i) {
        int h = in.pos[i * 3];
        int r = in.pos[i * 3 + 1];
        int tail = in.pos[i * 3 + 2];
        int sides = sides_of(i / in.neg_size);
        add(h, layout.pos(i), true);
        add(r, layout.pos(i), true);
        add(tail, layout.pos(i), false);
        if (sides & kSideTail) {
            add(h, layout.left_tail(i), false);
            add(r, layout.left_tail(i), false);
        }
        if (sides & kSideHead) {
            add(r, layout.left_head(i), false);
            add(tail, layout.left_head(i), true);
        }
    }
    if (in.neg_per_pos > 0) {
        for (int i = 0; i < in.count; ++i) {
            int sides = sides_of(i / in.neg_size);
            for (int j = i * in.neg_per_pos; j < (i + 1) * in.neg_per_pos; ++j) {
                if (sides & kSideTail) {
                    add(in.neg_ids[j], layout.right_tail(j), true);
                }
                if (sides & kSideHead) {
                    add(in.neg_head_ids[j], layout.right_head(j), false);
                }
            }
        }
        return;
    }
    int negs = chunk_count(in.count, in.neg_size) * in.neg_size;
    for (int j = 0; j < negs; ++j) {
        int sides = sides_of(j / in.neg_size);
        if (sides & kSideTail) {
            add(in.neg_ids[j], layout.right_tail(j), true);
        }
        if (sides & kSideHead) {
            add(in.neg_ids[j], layout.right_head(j), false);
        }
    }
}

void ScatterPlanBuilder::allocate(std::vector<int>& rows, std::vector<int>& offsets, std::vector<int>& entries) {
    row_base.assign(threads + 1, 0);
    entry_base.assign(threads + 1, 0);
    for (int u = 0; u < threads; ++u) {
        row_base[u + 1] = row_base[u] + static_cast<int>(parts[u].rows.size());
        int sum = 0;
        for (int c : parts[u].counts) {
            sum += c;
        }
        entry_base[u + 1] = entry_base[u] + sum;
    }
    rows.resize(row_base[threads]);
    offsets.resize(row_base[threads] + 1);
    offsets[row_base[threads]] = entry_base[threads];
    entries.resize(entry_base[threads]);
}

void ScatterPlanBuilder::fill(
    int t, int* slot_of_row, std::vector<int>& rows, std::vector<int>& offsets, std::vector<int>& entries) {
    std::vector<int>& mine = parts[t].rows;
    std::vector<int>& counts = parts[t].counts;
    int base = row_base[t];
    int cursor = entry_base[t];
    for (size_t s = 0; s < mine.size(); ++s) {
        rows[base + s] = mine[s];
        offsets[base + s] = cursor;
        int c = counts[s];
        counts[s] = cursor;  // now the write cursor of slot s
        cursor += c;
        slot_of_row[mine[s]] = -1;
    }
    const std::vector<int>& found = parts[t].pairs;
    for (size_t e = 0; e < found.size(); e += 2) {
        entries[counts[found[e]]++] = found[e + 1];
    }
}

void build_scatter_plan(
    const int* pos,
    const int* neg_ids,
    const int* chunk_sides,
    int count,
    int neg_size,
    const GradLayout& layout,
    std::vector<int>& slot_of_row,
    std::vector<int>& rows,
    std::vector<int>& offsets,
    std::vector<int>& entries,
    int threads,
    int neg_per_pos,
    const int* neg_head_ids) {
    ScatterPlanBuilder builder;
    builder.threads = 1;
    while (builder.threads * 2 <= threads) {
        builder.threads *= 2;
    }
    builder.collect(pos, neg_ids, chunk_sides, count, neg_size, layout, neg_per_pos, neg_head_ids);
    for (int t = 0; t < builder.threads; ++t) {
        builder.lookup(t, slot_of_row.data());
    }
    builder.allocate(rows, offsets, entries);
    for (int t = 0; t < builder.threads; ++t) {
        builder.fill(t, slot_of_row.data(), rows, offsets, entries);
    }
}

void mobius_cdist(
    const uint8_t* A1,
    const uint8_t* A2,
    int rows_a,
    const uint8_t* B1,
    const uint8_t* B2,
    int rows_b,
    int pairs,
    unsigned k_alpha,
    bool b_minus_a,
    int32_t* out,
    int ld,
    cudaStream_t stream) {
    check_pairs(pairs);
    if (rows_a <= 0 || rows_b <= 0) {
        return;
    }
    CdistBatch batch{};
    batch.A1[0] = words_of(A1);
    batch.A2[0] = words_of(A2);
    batch.B1 = words_of(B1);
    batch.B2 = words_of(B2);
    batch.out[0] = out;
    batch.swap[0] = b_minus_a ? 1 : 0;
    batch.sides = 1;
    batch.rows_a = rows_a;
    batch.chunk_rows = rows_a;
    batch.rows_b = rows_b;
    batch.ld = ld;
    batch.words = pairs / 4;
    dim3 grid((rows_b + kTile - 1) / kTile, (rows_a + kTile - 1) / kTile, 1);
    with_k(k_alpha, [&](auto kc) {
        constexpr unsigned K = decltype(kc)::value;
        cdist_kernel<K><<<grid, 256, 0, stream>>>(batch);
    });
    check_cuda(cudaGetLastError(), "mobius_cdist");
}

void mobius_stage(const Embeds& entrel, const Triplets& triples, Workspace& work, cudaStream_t stream) {
    check_pairs(entrel.pairs);
    int negs = triples.bern ? triples.count * triples.neg_per_pos
                            : triples.neg_per_pos > 0 ? 0
                                                      : chunk_count(triples.count, triples.neg_size) * triples.neg_size;
    int words = entrel.pairs / 4;
    int threads = std::min(256, ((2 * words + kWarp - 1) / kWarp) * kWarp);
    stage_kernel<<<triples.count + negs, threads, 0, stream>>>(words_of(entrel.data1), words_of(entrel.data2), words,
        triples.pos, triples.count, triples.neg_ids, reinterpret_cast<unsigned*>(work.left_tail1),
        reinterpret_cast<unsigned*>(work.left_tail2), reinterpret_cast<unsigned*>(work.left_head1),
        reinterpret_cast<unsigned*>(work.left_head2), reinterpret_cast<unsigned*>(work.right1),
        reinterpret_cast<unsigned*>(work.right2));
    check_cuda(cudaGetLastError(), "mobius_stage");
}

void mobius_dist(
    const Embeds& entrel,
    const Triplets& triples,
    unsigned k_alpha,
    Workspace& work,
    int32_t* pos_dist,
    int32_t* neg_dist_head,
    int32_t* neg_dist_tail,
    cudaStream_t stream) {
    if (triples.count <= 0) {
        return;
    }
    if (triples.neg_per_pos != work.neg_per_pos) {
        std::fprintf(stderr, "mobius_dist: Triplets.neg_per_pos %d != Workspace.neg_per_pos %d\n", triples.neg_per_pos,
            work.neg_per_pos);
        std::exit(1);
    }
    mobius_stage(entrel, triples, work, stream);
    int words = entrel.pairs / 4;
    int warps = 8;
    if (triples.bern) {
        int cells = triples.count * triples.neg_per_pos;
        with_k(k_alpha, [&](auto kc) {
            constexpr unsigned KA = decltype(kc)::value;
            pos_dist_kernel<KA><<<(triples.count + warps - 1) / warps, warps * kWarp, 0, stream>>>(
                words_of(entrel.data1), words_of(entrel.data2), words_of(work.left_tail1), words_of(work.left_tail2),
                triples.pos, triples.count, words, pos_dist);
            bern_dist_kernel<KA><<<(cells + warps - 1) / warps, warps * kWarp, 0, stream>>>(words_of(work.left_tail1),
                words_of(work.left_tail2), words_of(work.left_head1), words_of(work.left_head2), words_of(work.right1),
                words_of(work.right2), triples.chunk_sides, triples.neg_size, triples.count, triples.neg_per_pos, words,
                neg_dist_tail, neg_dist_head);
        });
        check_cuda(cudaGetLastError(), "mobius_dist");
        return;
    }
    if (triples.neg_per_pos > 0) {
        int cells = triples.count * triples.neg_per_pos;
        with_k(k_alpha, [&](auto kc) {
            constexpr unsigned KA = decltype(kc)::value;
            pos_dist_kernel<KA><<<(triples.count + warps - 1) / warps, warps * kWarp, 0, stream>>>(
                words_of(entrel.data1), words_of(entrel.data2), words_of(work.left_tail1), words_of(work.left_tail2),
                triples.pos, triples.count, words, pos_dist);
            pair_dist_kernel<KA><<<(2 * cells + warps - 1) / warps, warps * kWarp, 0, stream>>>(words_of(entrel.data1),
                words_of(entrel.data2), words_of(work.left_tail1), words_of(work.left_tail2), words_of(work.left_head1),
                words_of(work.left_head2), triples.neg_ids, triples.neg_head_ids, triples.chunk_sides, triples.neg_size,
                triples.neg_per_pos, cells, words, neg_dist_tail, neg_dist_head);
        });
        check_cuda(cudaGetLastError(), "mobius_dist");
        return;
    }
    int K = triples.neg_size;
    int chunks = chunk_count(triples.count, K);
    CdistBatch batch{};
    batch.A1[0] = words_of(work.left_tail1);
    batch.A2[0] = words_of(work.left_tail2);
    batch.A1[1] = words_of(work.left_head1);
    batch.A2[1] = words_of(work.left_head2);
    batch.B1 = words_of(work.right1);
    batch.B2 = words_of(work.right2);
    batch.out[0] = neg_dist_tail;
    batch.out[1] = neg_dist_head;
    batch.swap[0] = 0;  // f(h,r,t') = dist(P, t')
    batch.swap[1] = 1;  // f(h',r,t) = dist(h', Q)
    batch.sides = 2;
    batch.rows_a = triples.count;
    batch.chunk_rows = K;
    batch.rows_b = K;
    batch.ld = K;
    batch.words = words;
    batch.chunk_sides = triples.chunk_sides;
    with_k(k_alpha, [&](auto kc) {
        constexpr unsigned KA = decltype(kc)::value;
        pos_dist_kernel<KA><<<(triples.count + warps - 1) / warps, warps * kWarp, 0, stream>>>(words_of(entrel.data1),
            words_of(entrel.data2), words_of(work.left_tail1), words_of(work.left_tail2), triples.pos, triples.count,
            words, pos_dist);
#if defined(MOBIUSE_PAIRWISE_FWD) || defined(MOBIUSE_PAIRWISE)
        // A06/A07: Shared pairwise forward. Same staging / operand order / strides as tiled; no shared-memory reuse.
        int cells = triples.count * K;
        shared_pairwise_fwd_kernel<KA><<<(2 * cells + warps - 1) / warps, warps * kWarp, 0, stream>>>(
            batch.A1[0], batch.A2[0], batch.A1[1], batch.A2[1], batch.B1, batch.B2, batch.chunk_sides, batch.rows_a,
            batch.chunk_rows, batch.rows_b, batch.ld, batch.words, batch.out[0], batch.out[1]);
#else
        int tiles = (K + kTile - 1) / kTile;
        dim3 grid(tiles, tiles, chunks * 2);
        if (chunks * 2 > kMaxCdistUnits) {
            cdist_kernel<KA><<<grid, 256, 0, stream>>>(batch);
            return;
        }
        // One full wave per device (cached: the occupancy query is not free).
        static int wave[64][9] = {};
        int device = 0;
        check_cuda(cudaGetDevice(&device), "cudaGetDevice");
        int& blocks = wave[device][KA];
        if (blocks == 0) {
            int per_sm = 0;
            int sms = 0;
            check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, cdist_persistent_kernel<KA>, 256, 0), "occupancy");
            check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "sm count");
            blocks = std::max(1, per_sm * sms);
        }
        cdist_persistent_kernel<KA><<<std::min(blocks, chunks * 2 * tiles * tiles), 256, 0, stream>>>(batch, chunks, tiles, tiles);
#endif
    });
    check_cuda(cudaGetLastError(), "mobius_dist");
}

// --vis-hard: one block per (positive, side). Shared: left (H+R or T-R) then top-kv (dist, id).
// cand_m == 0: scan e in [0, visible). Else only cand_ids[i * cand_m + ·] (per-side pointer).
template <unsigned KA>
__global__ void vis_hard_select_kernel(
    const unsigned* __restrict__ d1,
    const unsigned* __restrict__ d2,
    const int* __restrict__ pos,
    int count,
    int visible,
    int kv,
    int words,
    TripleSet known,
    int cand_m,
    const int* __restrict__ cand_tail,
    const int* __restrict__ cand_head,
    int* __restrict__ out_tail,
    int* __restrict__ out_head) {
    extern __shared__ unsigned smem[];
    unsigned* left1 = smem;
    unsigned* left2 = smem + words;
    int* top_d = reinterpret_cast<int*>(smem + 2 * words);
    int* top_id = top_d + kv;
    int side = blockIdx.x & 1;
    int i = blockIdx.x >> 1;
    if (i >= count || kv < 1 || visible < 1) {
        return;
    }
    int head = pos[i * 3];
    int relation = pos[i * 3 + 1];
    int tail = pos[i * 3 + 2];
    int replaced = side == 0 ? tail : head;
    const int* cands = cand_m > 0 ? ((side == 0 ? cand_tail : cand_head) + static_cast<size_t>(i) * cand_m) : nullptr;
    int n_scan = cand_m > 0 ? cand_m : visible;
    for (int w = threadIdx.x; w < words; w += blockDim.x) {
        unsigned r1 = d1[static_cast<size_t>(relation) * words + w];
        unsigned r2 = d2[static_cast<size_t>(relation) * words + w];
        if (side == 0) {
            left1[w] = __vadd4(d1[static_cast<size_t>(head) * words + w], r1);
            left2[w] = __vadd4(d2[static_cast<size_t>(head) * words + w], r2);
        } else {
            left1[w] = __vsub4(d1[static_cast<size_t>(tail) * words + w], r1);
            left2[w] = __vsub4(d2[static_cast<size_t>(tail) * words + w], r2);
        }
    }
    for (int j = threadIdx.x; j < kv; j += blockDim.x) {
        top_d[j] = 0x7fffffff;
        top_id[j] = replaced;
    }
    __syncthreads();
    for (int idx = 0; idx < n_scan; ++idx) {
        int e = cands != nullptr ? cands[idx] : idx;
        if (e < 0 || e >= visible || e == replaced) {
            continue;
        }
        if (known.keys != nullptr) {
            unsigned long long key =
                side == 0 ? triple_key(head, relation, e) : triple_key(e, relation, tail);
            if (triple_set_contains(known, key)) {
                continue;
            }
        }
        int local = 0;
        for (int w = threadIdx.x; w < words; w += blockDim.x) {
            if (side == 0) {
                local += lanes_total(pair_dist4<KA>(left1[w], left2[w], d1[static_cast<size_t>(e) * words + w],
                    d2[static_cast<size_t>(e) * words + w]));
            } else {
                local += lanes_total(pair_dist4<KA>(d1[static_cast<size_t>(e) * words + w],
                    d2[static_cast<size_t>(e) * words + w], left1[w], left2[w]));
            }
        }
        int dist = block_sum<int>(local);
        if (threadIdx.x == 0) {
            if (dist < top_d[kv - 1] || (dist == top_d[kv - 1] && e < top_id[kv - 1])) {
                int j = kv - 1;
                while (j > 0 && (dist < top_d[j - 1] || (dist == top_d[j - 1] && e < top_id[j - 1]))) {
                    top_d[j] = top_d[j - 1];
                    top_id[j] = top_id[j - 1];
                    --j;
                }
                top_d[j] = dist;
                top_id[j] = e;
            }
        }
        __syncthreads();
    }
    int* out = (side == 0 ? out_tail : out_head) + static_cast<size_t>(i) * kv;
    for (int j = threadIdx.x; j < kv; j += blockDim.x) {
        out[j] = top_d[j] == 0x7fffffff ? replaced : top_id[j];
    }
}

void mobius_vis_hard_select(
    const Embeds& entrel,
    const int* pos,
    int count,
    int visible,
    int kv,
    unsigned k_alpha,
    TripleSet known,
    int* out_tail,
    int* out_head,
    cudaStream_t stream,
    int cand_m,
    const int* cand_tail,
    const int* cand_head) {
    if (count <= 0 || kv < 1 || visible < 1) {
        return;
    }
    if (cand_m < 0) {
        cand_m = 0;
    }
    if (cand_m > 0 && (cand_tail == nullptr || cand_head == nullptr)) {
        std::fprintf(stderr, "mobius_vis_hard_select: cand_m>0 needs cand_tail/cand_head\n");
        std::exit(1);
    }
    int words = entrel.pairs / 4;
    int threads = 256;
    size_t smem = static_cast<size_t>(2 * words) * sizeof(unsigned) + static_cast<size_t>(2 * kv) * sizeof(int);
    with_k(k_alpha, [&](auto kc) {
        constexpr unsigned KA = decltype(kc)::value;
        vis_hard_select_kernel<KA><<<2 * count, threads, smem, stream>>>(words_of(entrel.data1),
            words_of(entrel.data2), pos, count, visible, kv, words, known, cand_m, cand_tail, cand_head, out_tail,
            out_head);
    });
    check_cuda(cudaGetLastError(), "mobius_vis_hard_select");
}

template <unsigned KA>
__global__ void adv_dist_kernel(
    const unsigned* __restrict__ d1,
    const unsigned* __restrict__ d2,
    const int* __restrict__ pos,
    int count,
    int visible,
    int cand_m,
    int words,
    const int* __restrict__ cand_tail,
    const int* __restrict__ cand_head,
    int32_t* __restrict__ dist_tail,
    int32_t* __restrict__ dist_head) {
    extern __shared__ unsigned smem[];
    unsigned* left1 = smem;
    unsigned* left2 = smem + words;
    int side = blockIdx.x & 1;
    int i = blockIdx.x >> 1;
    if (i >= count || cand_m < 1) {
        return;
    }
    int head = pos[i * 3];
    int relation = pos[i * 3 + 1];
    int tail = pos[i * 3 + 2];
    int replaced = side == 0 ? tail : head;
    const int* cands = (side == 0 ? cand_tail : cand_head) + static_cast<size_t>(i) * cand_m;
    int32_t* out = (side == 0 ? dist_tail : dist_head) + static_cast<size_t>(i) * cand_m;
    for (int w = threadIdx.x; w < words; w += blockDim.x) {
        unsigned r1 = d1[static_cast<size_t>(relation) * words + w];
        unsigned r2 = d2[static_cast<size_t>(relation) * words + w];
        if (side == 0) {
            left1[w] = __vadd4(d1[static_cast<size_t>(head) * words + w], r1);
            left2[w] = __vadd4(d2[static_cast<size_t>(head) * words + w], r2);
        } else {
            left1[w] = __vsub4(d1[static_cast<size_t>(tail) * words + w], r1);
            left2[w] = __vsub4(d2[static_cast<size_t>(tail) * words + w], r2);
        }
    }
    __syncthreads();
    for (int j = 0; j < cand_m; ++j) {
        int e = cands[j];
        int32_t dist = 0x7fffffff;
        if (e >= 0 && e < visible && e != replaced) {
            int local = 0;
            for (int w = threadIdx.x; w < words; w += blockDim.x) {
                if (side == 0) {
                    local += lanes_total(pair_dist4<KA>(left1[w], left2[w], d1[static_cast<size_t>(e) * words + w],
                        d2[static_cast<size_t>(e) * words + w]));
                } else {
                    local += lanes_total(pair_dist4<KA>(d1[static_cast<size_t>(e) * words + w],
                        d2[static_cast<size_t>(e) * words + w], left1[w], left2[w]));
                }
            }
            dist = block_sum<int>(local);
        }
        if (threadIdx.x == 0) {
            out[j] = dist;
        }
        __syncthreads();
    }
}

void mobius_adv_dist(
    const Embeds& entrel,
    const int* pos,
    int count,
    int visible,
    int cand_m,
    unsigned k_alpha,
    const int* cand_tail,
    const int* cand_head,
    int32_t* dist_tail,
    int32_t* dist_head,
    cudaStream_t stream) {
    if (count <= 0 || cand_m < 1 || visible < 1) {
        return;
    }
    if (cand_tail == nullptr || cand_head == nullptr || dist_tail == nullptr || dist_head == nullptr) {
        std::fprintf(stderr, "mobius_adv_dist: missing candidate or distance buffers\n");
        std::exit(1);
    }
    int words = entrel.pairs / 4;
    size_t smem = static_cast<size_t>(2 * words) * sizeof(unsigned);
    with_k(k_alpha, [&](auto kc) {
        constexpr unsigned KA = decltype(kc)::value;
        adv_dist_kernel<KA><<<2 * count, 256, smem, stream>>>(words_of(entrel.data1), words_of(entrel.data2), pos,
            count, visible, cand_m, words, cand_tail, cand_head, dist_tail, dist_head);
    });
    check_cuda(cudaGetLastError(), "mobius_adv_dist");
}

void mobius_scores(
    const Triplets& triples,
    int32_t margin,
    const int32_t* pos_dist,
    const int32_t* neg_dist_head,
    const int32_t* neg_dist_tail,
    int32_t* scores_head,
    int32_t* scores_tail,
    Workspace& work,
    cudaStream_t stream,
    TripleSet known,
    int hard,
    int semi_hard,
    int select_begin) {
    if (triples.count <= 0) {
        return;
    }
    int width = neg_width(triples);
    if (select_begin < 0) {
        select_begin = 0;
    }
    if (select_begin > width) {
        select_begin = width;
    }
    int seg = width - select_begin;
    int threads = std::min(256, ((width + kWarp - 1) / kWarp) * kWarp);
    scores_kernel<<<triples.count, threads, 0, stream>>>(triples.pos, triples.neg_ids, triples.chunk_sides,
        triples.neg_size, margin, pos_dist, neg_dist_head, neg_dist_tail, scores_head, scores_tail, work.row_active,
        work.row_active_side[0], work.row_active_side[1], work.loss, known, triples.neg_per_pos, triples.neg_head_ids);
    if (semi_hard > 0 && semi_hard < seg) {
        // Band-split on [select_begin, width); hard may be 0.
        band_select_kernel<<<2 * triples.count, threads, 0, stream>>>(scores_tail, scores_head, triples.chunk_sides,
            triples.neg_size, width, hard, semi_hard, margin, select_begin, work.row_active_side[0],
            work.row_active_side[1], work.row_active);
    } else if (hard > 0 && hard < seg) {
        // Pure --hard on [select_begin, width) (select_begin==0: bit-identical to pre-vis-hard).
        hard_select_kernel<<<2 * triples.count, threads, 0, stream>>>(scores_tail, scores_head, triples.chunk_sides,
            triples.neg_size, width, hard, select_begin, work.row_active_side[0], work.row_active_side[1],
            work.row_active);
    }
    check_cuda(cudaGetLastError(), "mobius_scores");
}

namespace {

BackwardBatch backward_batch(const Triplets& triples, const int32_t* scores_head, const int32_t* scores_tail,
    Workspace& work) {
    BackwardBatch batch{};
    batch.left1[0] = words_of(work.left_tail1);
    batch.left2[0] = words_of(work.left_tail2);
    batch.left1[1] = words_of(work.left_head1);
    batch.left2[1] = words_of(work.left_head2);
    batch.right1 = words_of(work.right1);
    batch.right2 = words_of(work.right2);
    batch.scores[0] = scores_tail;
    batch.scores[1] = scores_head;
    batch.row_active[0] = work.row_active_side[0];
    batch.row_active[1] = work.row_active_side[1];
    batch.right_count = work.right_count;
    batch.col_active = work.col_active;
    batch.grad1 = work.grad1;
    batch.grad2 = work.grad2;
    batch.layout = work.layout;
    batch.count = triples.count;
    batch.neg_size = triples.neg_size;
    batch.words = work.pairs / 4;
    batch.chunk_sides = triples.chunk_sides;
    return batch;
}

}  // namespace

void mobius_grad_pos(
    const Embeds& entrel,
    const Triplets& triples,
    unsigned k_alpha,
    const int32_t* scores_head,
    const int32_t* scores_tail,
    Workspace& work,
    cudaStream_t stream) {
    if (triples.count <= 0) {
        return;
    }
    int words = work.pairs / 4;
    int warps = 8;
    size_t pos_row = static_cast<size_t>(work.layout.pos(0)) * work.pairs;
    with_k(k_alpha, [&](auto kc) {
        constexpr unsigned KA = decltype(kc)::value;
        pos_grad_kernel<KA><<<(triples.count + warps - 1) / warps, warps * kWarp, 0, stream>>>(words_of(entrel.data1),
            words_of(entrel.data2), words_of(work.left_tail1), words_of(work.left_tail2), triples.pos, work.row_active,
            triples.count, words, work.grad1 + pos_row, work.grad2 + pos_row);
        if (triples.bern) {
            int threads = std::min(256, ((words + kWarp - 1) / kWarp) * kWarp);
            bern_backward_kernel<KA><<<2 * triples.count, threads, 0, stream>>>(words_of(work.left_tail1),
                words_of(work.left_tail2), words_of(work.left_head1), words_of(work.left_head2), words_of(work.right1),
                words_of(work.right2), scores_tail, scores_head, work.row_active_side[0], work.row_active_side[1],
                triples.chunk_sides, triples.neg_size, triples.neg_per_pos, words, work.layout, work.grad1, work.grad2);
        } else if (triples.neg_per_pos > 0) {
            int threads = std::min(256, ((words + kWarp - 1) / kWarp) * kWarp);
            pair_backward_kernel<KA><<<2 * triples.count, threads, 0, stream>>>(words_of(entrel.data1),
                words_of(entrel.data2), words_of(work.left_tail1), words_of(work.left_tail2), words_of(work.left_head1),
                words_of(work.left_head2), triples.neg_ids, triples.neg_head_ids, scores_tail, scores_head,
                work.row_active_side[0], work.row_active_side[1], triples.chunk_sides, triples.neg_size,
                triples.neg_per_pos, words, work.layout, work.grad1, work.grad2);
        }
    });
    check_cuda(cudaGetLastError(), "mobius_grad_pos");
}

void mobius_grad_left(
    const Triplets& triples,
    unsigned k_alpha,
    const int32_t* scores_head,
    const int32_t* scores_tail,
    Workspace& work,
    cudaStream_t stream) {
    if (triples.count <= 0 || triples.neg_per_pos > 0 || triples.bern) {
        return;
    }
    int words = work.pairs / 4;
    BackwardBatch batch = backward_batch(triples, scores_head, scores_tail, work);
    with_k(k_alpha, [&](auto kc) {
        constexpr unsigned KA = decltype(kc)::value;
#ifdef MOBIUSE_PAIRWISE
        // A07: per-pair Shared backward into the same left rows + right_count as production.
        int threads = std::min(256, ((words + kWarp - 1) / kWarp) * kWarp);
        shared_pairwise_bwd_kernel<KA><<<2 * triples.count, threads, 0, stream>>>(batch);
#else
        int K = triples.neg_size;
        int chunks = chunk_count(triples.count, K);
        dim3 grid((words + kWarp - 1) / kWarp, (K + kBackRows - 1) / kBackRows, chunks * 2);
        backward_kernel<KA><<<grid, 256, 0, stream>>>(batch);
#endif
    });
    check_cuda(cudaGetLastError(), "mobius_grad_left");
}

void mobius_grad_right(const Triplets& triples, Workspace& work, cudaStream_t stream) {
    if (triples.count <= 0 || triples.neg_per_pos > 0 || triples.bern) {
        return;
    }
    int words = work.pairs / 4;
    int negs = chunk_count(triples.count, triples.neg_size) * triples.neg_size;
    BackwardBatch batch = backward_batch(triples, nullptr, nullptr, work);
    int finalize_threads = std::min(256, ((words + kWarp - 1) / kWarp) * kWarp);
    backward_finalize_kernel<<<2 * negs, finalize_threads, 0, stream>>>(batch, negs);
    check_cuda(cudaGetLastError(), "mobius_grad_right");
}

void mobius_grad(
    const Embeds& entrel,
    const Triplets& triples,
    unsigned k_alpha,
    const int32_t* scores_head,
    const int32_t* scores_tail,
    Workspace& work,
    cudaStream_t stream) {
    mobius_grad_pos(entrel, triples, k_alpha, scores_head, scores_tail, work, stream);
    mobius_grad_left(triples, k_alpha, scores_head, scores_tail, work, stream);
    mobius_grad_right(triples, work, stream);
}

void mobius_add(
    Embeds& entrel,
    Accs& grad,
    const ScatterPlan& plan,
    const int16_t* grad1,
    const int16_t* grad2,
    unsigned lr_shift,
    cudaStream_t stream,
    const uint32_t* grad_mask,
    const int* order,
    int order_count,
    int max_step) {
    check_pairs(entrel.pairs);
    if (lr_shift > kMaxLrShift) {
        std::fprintf(stderr, "lr_shift must be <= %u\n", kMaxLrShift);
        std::exit(1);
    }
    if ((grad.bytes != 1 && grad.bytes != 2) || grad.bytes < acc_bytes(lr_shift)) {
        std::fprintf(stderr, "lr_shift %u needs %d-byte Acc, got %d\n", lr_shift, acc_bytes(lr_shift), grad.bytes);
        std::exit(1);
    }
    int count = order != nullptr ? order_count : plan.row_count;
    if (count <= 0) {
        return;
    }
    int words = entrel.pairs / 4;
    int threads = std::min(256, ((2 * words + kWarp - 1) / kWarp) * kWarp);
    dim3 grid(count, (2 * words + threads - 1) / threads);
#ifdef MOBIUSE_DIRECT_AGG
    // A08: zero slot buffers → entry-parallel atomicAdd into int32 G → one apply per entity slot.
    direct_ensure(plan.row_count, entrel.pairs, stream);
    direct_accumulate(plan, grad1, grad2, entrel.pairs, grad_mask, order, count, stream);
    if (grad.bytes == 1) {
        direct_apply_kernel<1><<<grid, threads, 0, stream>>>(entrel.data1, entrel.data2,
            static_cast<unsigned*>(grad.acc1), static_cast<unsigned*>(grad.acc2), grad.first_row, words,
            direct_bufs().g1, direct_bufs().g2, plan.rows, order, lr_shift, grad_mask, max_step);
    } else {
        direct_apply_kernel<2><<<grid, threads, 0, stream>>>(entrel.data1, entrel.data2,
            static_cast<uint2*>(grad.acc1), static_cast<uint2*>(grad.acc2), grad.first_row, words, direct_bufs().g1,
            direct_bufs().g2, plan.rows, order, lr_shift, grad_mask, max_step);
    }
    check_cuda(cudaGetLastError(), "mobius_add direct");
#else
    if (grad.bytes == 1) {
        add_kernel<1><<<grid, threads, 0, stream>>>(entrel.data1, entrel.data2, static_cast<unsigned*>(grad.acc1),
            static_cast<unsigned*>(grad.acc2), grad.first_row, words, grad1, grad2, plan.rows, plan.offsets,
            plan.entries, lr_shift, grad_mask, order, max_step);
    } else {
        add_kernel<2><<<grid, threads, 0, stream>>>(entrel.data1, entrel.data2, static_cast<uint2*>(grad.acc1),
            static_cast<uint2*>(grad.acc2), grad.first_row, words, grad1, grad2, plan.rows, plan.offsets, plan.entries,
            lr_shift, grad_mask, order, max_step);
    }
    check_cuda(cudaGetLastError(), "mobius_add");
#endif
}

#ifdef MOBIUSE_DIRECT_AGG
void mobius_direct_merged_G(
    const ScatterPlan& plan,
    const int16_t* grad1,
    const int16_t* grad2,
    int pairs,
    const uint32_t* grad_mask,
    int32_t* host_g1,
    int32_t* host_g2) {
    if (plan.row_count <= 0 || pairs <= 0) {
        return;
    }
    direct_ensure(plan.row_count, pairs, 0);
    direct_accumulate(plan, grad1, grad2, pairs, grad_mask, nullptr, plan.row_count, 0);
    check_cuda(cudaDeviceSynchronize(), "direct merge sync");
    size_t n = static_cast<size_t>(plan.row_count) * pairs;
    check_cuda(cudaMemcpy(host_g1, direct_bufs().g1, n * sizeof(int32_t), cudaMemcpyDeviceToHost), "direct g1 D2H");
    check_cuda(cudaMemcpy(host_g2, direct_bufs().g2, n * sizeof(int32_t), cudaMemcpyDeviceToHost), "direct g2 D2H");
}
#endif

void D_tail(
    const Embeds& entrel,
    unsigned k_alpha,
    int head,
    int relation,
    const int* entity_ids,
    int entity_count,
    int32_t* distances) {
    if (entity_count <= 0) {
        return;
    }
    launch_link(entrel, k_alpha, relation, head, false, entity_ids, entity_count, distances);
}

void D_head(
    const Embeds& entrel,
    unsigned k_alpha,
    int relation,
    int tail,
    const int* entity_ids,
    int entity_count,
    int32_t* distances) {
    if (entity_count <= 0) {
        return;
    }
    launch_link(entrel, k_alpha, relation, tail, true, entity_ids, entity_count, distances);
}
