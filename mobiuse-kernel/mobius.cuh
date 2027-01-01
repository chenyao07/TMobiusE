#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

// UINT8 MöbiusE embeddings in split (SoA) tables: data1 holds the first coordinate of every torus,
// data2 the second, each (size, pairs) row-major, both mod 256. A 32-bit word of a plane holds the
// same coordinate of 4 consecutive tori, so the batched kernels need pairs % 4 == 0.
// Acc keeps the fixed-point residual in [0, 2^S); mobius_add applies (Acc+G)>>S then keeps
// &(2^S-1): one byte per coordinate suffices for S <= 8, two bytes (int16_t) for S <= 14.
//
// Single-card training uses the defaults of the optional arguments below; mobiuse-dist sets the
// multi-GPU hooks (chunk_sides, grad_mask, order, max_step, Accs::first_row / bytes).

constexpr unsigned kMaxLrShift = 14;

inline int acc_bytes(unsigned lr_shift) {
    return lr_shift <= 8 ? 1 : 2;
}

struct Embeds {
    uint8_t* data1;  // (size, pairs) first coordinates
    uint8_t* data2;  // (size, pairs) second coordinates
    int size;
    int pairs;
};

// Residual rows (bytes per coordinate each) of embeds rows [first_row, first_row + size).
struct Accs {
    void* acc1;  // same shape as data1
    void* acc2;  // same shape as data2
    int size;
    int pairs;
    int first_row = 0;
    int bytes = 2;
};

// One allocation per table, plane 2 right after plane 1 (data2 = data1 + size * pairs).
Embeds embeds_create(int size, int pairs);
void embeds_destroy(Embeds& embeds);
Accs accs_create(int size, int pairs, int bytes, int first_row = 0);  // zeroed
void accs_destroy(Accs& accs);

// DGL-KE chunk-shared negatives: positives [c*neg_size, (c+1)*neg_size) form chunk c and share the
// neg_size entity ids neg_ids[c*neg_size, (c+1)*neg_size) for both head and tail corruption.
// chunk_sides[c] selects the corrupted sides of chunk c (kSideTail | kSideHead; nullptr = both);
// a disabled side costs neither cdist nor backward work (mobiuse-dist half edges).
constexpr int kSideTail = 1;
constexpr int kSideHead = 2;
constexpr int kSideBoth = kSideTail | kSideHead;

// Independent negatives (neg_per_pos > 0): positive i has its own neg_per_pos tail negatives
// neg_ids[i*neg_per_pos + b] and head negatives neg_head_ids[i*neg_per_pos + b]; neg_size is then
// only the chunk length used by chunk_sides.
struct Triplets {
    int* pos;      // (count, 3) rows (h, r, t)
    int* neg_ids;  // shared: (chunks, neg_size); independent: (count, neg_per_pos) tail negatives
    int count;
    int neg_size;
    const int* chunk_sides = nullptr;  // (chunks,)
    int neg_per_pos = 0;               // 0: chunk-shared negatives
    const int* neg_head_ids = nullptr; // independent: (count, neg_per_pos) head negatives
    // bern: one entity id neg_ids[i*K+b] corrupts both sides. It is staged once into right[i*K+b];
    // bern_dist / bern_backward read that row. neg_per_pos is K, neg_size is the schedule chunk.
    bool bern = false;
};

__host__ __device__ inline int neg_width(const Triplets& triples) {
    return triples.neg_per_pos > 0 ? triples.neg_per_pos : triples.neg_size;
}

// Open-addressing set of known (h, r, t) rows, linear probing, empty slot = ~0ull.
// Keys pack the rows as h << 42 | r << 21 | t, so every row must be < 2^21.
struct TripleSet {
    const unsigned long long* keys = nullptr;  // nullptr: no filtering
    unsigned mask = 0;                         // capacity - 1, capacity a power of two
};

constexpr unsigned long long kTripleSetEmpty = ~0ull;

__host__ __device__ inline unsigned long long triple_key(int h, int r, int t) {
    return (static_cast<unsigned long long>(h) << 42) | (static_cast<unsigned long long>(r) << 21) |
        static_cast<unsigned long long>(t);
}

__host__ __device__ inline unsigned triple_hash(unsigned long long key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdull;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ull;
    key ^= key >> 33;
    return static_cast<unsigned>(key);
}

__host__ __device__ inline int chunk_count(int count, int neg_size) {
    return (count + neg_size - 1) / neg_size;
}

// grad_mask: 1 bit per embeds row, row i at bit (i & 31) of word i >> 5; 0 = read-only replica.
__host__ __device__ inline bool mask_bit(const uint32_t* mask, int row) {
    return (mask[row >> 5] >> (row & 31)) & 1u;
}

// Rows of Workspace::grad1 / grad2 (each pairs int16, plane 1 / plane 2 of the same row):
//   [0, cap)                      V_i  = n_i * d'(h_i+r_i-t_i)       -> h,r: -V   t: +V
//   [cap, 2cap)                   S_Lt = sum_j over tail actives     -> h,r: +S
//   [2cap, 3cap)                  S_Lh = sum_j over head actives     -> t: -S  r: +S
//   [3cap, 3cap+negcap)           S_Rt = sum_i over tail actives     -> t': -S
//   [3cap+negcap, 3cap+2negcap)   S_Rh = sum_i over head actives     -> h': +S
// Right rows: one per shared negative j, or with independent negatives one per pair j = i*B + b
// (negcap = cap * B), whose sum has the single term of that pair.
struct GradLayout {
    int capacity;
    int neg_capacity;
    __host__ __device__ int pos(int i) const { return i; }
    __host__ __device__ int left_tail(int i) const { return capacity + i; }
    __host__ __device__ int left_head(int i) const { return 2 * capacity + i; }
    __host__ __device__ int right_tail(int j) const { return 3 * capacity + j; }
    __host__ __device__ int right_head(int j) const { return 3 * capacity + neg_capacity + j; }
    __host__ __device__ int rows() const { return 3 * capacity + 2 * neg_capacity; }
};

struct Workspace {
    int capacity;           // max positives per batch
    int neg_size;           // K (chunk length)
    int neg_per_pos;        // B, 0: chunk-shared; independent negatives need none of right* / col_active
    int pairs;
    GradLayout layout;
    uint8_t* left_tail1;    // (capacity, pairs)      P = (H + R) mod 256, plane 1
    uint8_t* left_tail2;    //                        plane 2
    uint8_t* left_head1;    // (capacity, pairs)      Q = (T - R) mod 256
    uint8_t* left_head2;
    uint8_t* right1;        // (neg_capacity, pairs)  gathered neg_ids rows
    uint8_t* right2;
    int32_t* row_active;    // (capacity,)            n_i over both sides
    int32_t* row_active_side[2];  // (capacity,)      tail / head actives per positive
    int32_t* col_active;    // (2, neg_capacity)      tail / head actives per shared negative
    unsigned* right_count;  // (2, neg_capacity, pairs/4, 4) backward column sign counts
    int16_t* grad1;         // (layout.rows(), pairs) plane 1 gradient rows
    int16_t* grad2;         // (layout.rows(), pairs) plane 2 gradient rows
    unsigned long long* loss;  // device scalar, sum of hinge scores
};

// Unique touched rows and their grad rows; entry = (grad_row << 1) | negate.
struct ScatterPlan {
    const int* rows;
    const int* offsets;  // (row_count + 1)
    const int* entries;
    int row_count;
};

// Checkpoint: int32 header {kCheckpointMagic, rows, dim, entities, relations, k_alpha}, then the
// data1 table (rows * pairs bytes) and the data2 table. A file without the magic is the older
// interleaved layout (header {rows, dim, entities, relations, k_alpha}, rows of (x1, x2) bytes)
// and is converted on load.
constexpr int kCheckpointMagic = 0x4153424d;  // "MBSA"

struct Checkpoint {
    int rows = 0;
    int pairs = 0;
    int entities = 0;
    int relations = 0;
    unsigned k_alpha = 0;
    std::vector<uint8_t> data;  // data1 table followed by the data2 table
};

void write_checkpoint(const std::string& path, const Checkpoint& checkpoint);
Checkpoint read_checkpoint(const std::string& path);

// Host/device scalar INT8 distance helpers (k = k_alpha, q = 2^k).
__host__ __device__ inline uint8_t fold8(uint8_t u) {
    uint8_t neg = static_cast<uint8_t>(0u - u);
    return u < neg ? u : neg;
}

__host__ __device__ inline int pair_dist_u8(uint8_t x1, uint8_t x2, uint8_t y1, uint8_t y2, unsigned k) {
    unsigned q = 1u << k;
    int best = 512;
    for (unsigned j = 0; j < q; ++j) {
        unsigned shift = j << (8 - k);
        uint8_t t1 = static_cast<uint8_t>(x1 - y1 + shift);
        uint8_t t2 = static_cast<uint8_t>(x2 - y2 + shift);
        int candidate = static_cast<int>(fold8(t1)) + static_cast<int>(fold8(t2));
        if (candidate < best) {
            best = candidate;
        }
    }
    return best;
}

// Gradient of dist(x,y) w.r.t. x (and -grad w.r.t. y). Tie-break: smallest j*.
__host__ __device__ inline void pair_grad_u8(
    uint8_t x1,
    uint8_t x2,
    uint8_t y1,
    uint8_t y2,
    unsigned k,
    int& g1,
    int& g2) {
    unsigned q = 1u << k;
    int best = 512;
    unsigned j_star = 0;
    for (unsigned j = 0; j < q; ++j) {
        unsigned shift = j << (8 - k);
        uint8_t t1 = static_cast<uint8_t>(x1 - y1 + shift);
        uint8_t t2 = static_cast<uint8_t>(x2 - y2 + shift);
        int candidate = static_cast<int>(fold8(t1)) + static_cast<int>(fold8(t2));
        if (candidate < best) {
            best = candidate;
            j_star = j;
        }
    }
    unsigned shift = j_star << (8 - k);
    uint8_t t1 = static_cast<uint8_t>(x1 - y1 + shift);
    uint8_t t2 = static_cast<uint8_t>(x2 - y2 + shift);
    g1 = (t1 < 128) ? 1 : -1;
    g2 = (t2 < 128) ? 1 : -1;
}

#ifdef __CUDACC__
__device__ __forceinline__ unsigned fold8x4(unsigned U) {
    unsigned neg = __vsub4(0u, U);
    return __vminu4(U, neg);
}

__device__ __forceinline__ unsigned d_shift4(unsigned X, unsigned Y, unsigned j, unsigned k) {
    unsigned shift = (j << (8 - k)) * 0x01010101u;
    unsigned t = __vadd4(__vsub4(X, Y), shift);
    return fold8x4(t);
}

__device__ __forceinline__ unsigned pack4msb(unsigned U) {
    unsigned v = (U >> 7) & 0x01010101u;
    v |= v >> 7;
    v |= v >> 14;
    return v & 0xFu;
}

__device__ __forceinline__ uint16_t d_prime16(unsigned a, unsigned b, unsigned c, unsigned d) {
    return static_cast<uint16_t>(
        pack4msb(a) | (pack4msb(b) << 4) | (pack4msb(c) << 8) | (pack4msb(d) << 12));
}

__device__ __forceinline__ uint8_t U_shift(uint8_t H, uint8_t R, uint8_t T, unsigned j_star, unsigned k) {
    return static_cast<uint8_t>(H + R - T + (j_star << (8 - k)));
}

// Byte b of a plane-1 word and byte b of the plane-2 word are the two coordinates of one torus.
// Their folds (each <= 128) are summed into 16-bit lanes: lo = tori 0, 2; hi = tori 1, 3.
__device__ __forceinline__ void lanes2(unsigned d1, unsigned d2, unsigned& lo, unsigned& hi) {
    lo = (d1 & 0x00ff00ffu) + (d2 & 0x00ff00ffu);
    hi = ((d1 >> 8) & 0x00ff00ffu) + ((d2 >> 8) & 0x00ff00ffu);
}

// dist_8 of the 4 tori of one word position, as two 16-bit lanes (each the sum of two tori, <= 512).
// A05: -DMOBIUSE_SCALAR_DIST replaces only this body. pair_sign4 and the callers stay packed.
template <unsigned K>
__device__ __forceinline__ unsigned pair_dist4(unsigned X1, unsigned X2, unsigned Y1, unsigned Y2) {
#ifdef MOBIUSE_SCALAR_DIST
    unsigned d0 = static_cast<unsigned>(pair_dist_u8(static_cast<uint8_t>(X1), static_cast<uint8_t>(X2),
        static_cast<uint8_t>(Y1), static_cast<uint8_t>(Y2), K));
    unsigned d1 = static_cast<unsigned>(pair_dist_u8(static_cast<uint8_t>(X1 >> 8), static_cast<uint8_t>(X2 >> 8),
        static_cast<uint8_t>(Y1 >> 8), static_cast<uint8_t>(Y2 >> 8), K));
    unsigned d2 = static_cast<unsigned>(pair_dist_u8(static_cast<uint8_t>(X1 >> 16), static_cast<uint8_t>(X2 >> 16),
        static_cast<uint8_t>(Y1 >> 16), static_cast<uint8_t>(Y2 >> 16), K));
    unsigned d3 = static_cast<unsigned>(pair_dist_u8(static_cast<uint8_t>(X1 >> 24), static_cast<uint8_t>(X2 >> 24),
        static_cast<uint8_t>(Y1 >> 24), static_cast<uint8_t>(Y2 >> 24), K));
    unsigned lo = d0 | (d2 << 16);
    unsigned hi = d1 | (d3 << 16);
    return lo + hi;
#else
    unsigned lo, hi;
    lanes2(d_shift4(X1, Y1, 0, K), d_shift4(X2, Y2, 0, K), lo, hi);
    if constexpr (K == 1) {
        // fold(U + 128) = 128 - fold(U), so the j=1 candidate is 256 - s0.
        lo = __vminu2(lo, 0x01000100u - lo);
        hi = __vminu2(hi, 0x01000100u - hi);
    } else {
#pragma unroll(K <= 3 ? 8 : 1)
        for (unsigned j = 1; j < (1u << K); ++j) {
            unsigned l, h;
            lanes2(d_shift4(X1, Y1, j, K), d_shift4(X2, Y2, j, K), l, h);
            lo = __vminu2(lo, l);
            hi = __vminu2(hi, h);
        }
    }
    return lo + hi;
#endif
}

// Per byte (at bit 0) of each plane: msb of U = (X - Y + j* 2^{8-K}) mod 256, i.e. s with
// d'(U) = 1 - 2s; j* is the smallest argmin per torus, shared by its two coordinates.
template <unsigned K>
__device__ __forceinline__ void pair_sign4(
    unsigned X1, unsigned X2, unsigned Y1, unsigned Y2, unsigned& s1, unsigned& s2) {
    unsigned e1 = __vsub4(X1, Y1);
    unsigned e2 = __vsub4(X2, Y2);
    unsigned lo, hi;
    lanes2(fold8x4(e1), fold8x4(e2), lo, hi);
    if constexpr (K == 1) {
        unsigned jl = ((lo + 0x007f007fu) >> 8) & 0x00010001u;  // j*=1 iff 256-s < s
        unsigned jh = ((hi + 0x007f007fu) >> 8) & 0x00010001u;
        unsigned jb = jl | (jh << 8);                            // j* per byte
        s1 = ((e1 >> 7) & 0x01010101u) ^ jb;                     // msb(U) = msb(diff) ^ j*
        s2 = ((e2 >> 7) & 0x01010101u) ^ jb;
    } else {
        unsigned jl = 0;
        unsigned jh = 0;
#pragma unroll(K <= 3 ? 8 : 1)
        for (unsigned j = 1; j < (1u << K); ++j) {
            unsigned l, h;
            lanes2(d_shift4(X1, Y1, j, K), d_shift4(X2, Y2, j, K), l, h);
            unsigned ml = __vcmpltu2(l, lo);  // strictly less: ties keep the smallest j
            unsigned mh = __vcmpltu2(h, hi);
            lo = __vminu2(lo, l);
            hi = __vminu2(hi, h);
            jl = (jl & ~ml) | ((j * 0x00010001u) & ml);
            jh = (jh & ~mh) | ((j * 0x00010001u) & mh);
        }
        unsigned shift = (jl | (jh << 8)) << (8 - K);  // U_shift's j* 2^{8-K} per byte
        s1 = (__vadd4(e1, shift) >> 7) & 0x01010101u;
        s2 = (__vadd4(e2, shift) >> 7) & 0x01010101u;
    }
}
#endif

// bern: also allocate the staged right rows (one per positive per K); neg_per_pos is that K.
Workspace workspace_create(int capacity, int neg_size, int pairs, int neg_per_pos = 0, bool bern = false);
void workspace_destroy(Workspace& work);

// CPU: unique touched rows + contribution lists for mobius_add (see GradLayout); contributions of
// sides disabled by chunk_sides (nullptr = both) are left out.
// slot_of_row must have one entry per embeds row, all -1; it is restored to -1 on return.
// threads is rounded down to a power of two; part t owns the rows with row % threads == t: rows come
// grouped by owner (first-touch order within a group), each row's contributions keep their serial order.
//
// ScatterPlanBuilder splits this for a caller-managed thread team (slot_of_row is a random
// access into a table-sized array per contribution, i.e. cache-miss bound on large graphs):
// collect (one thread; keeps pointers to the inputs, which must outlive fill), lookup(t) for
// every t, allocate (one thread), fill(t) for every t, with a barrier between the phases.
// build_scatter_plan runs the same phases on the calling thread.
struct ScatterPlanBuilder {
    int threads = 1;  // a power of two
    struct Input {
        const int* pos = nullptr;
        const int* neg_ids = nullptr;
        const int* chunk_sides = nullptr;
        int count = 0;
        int neg_size = 1;
        GradLayout layout{};
        int neg_per_pos = 0;
        const int* neg_head_ids = nullptr;
    } input;
    // Per part, on its own cache lines (push_back writes the vector headers): its rows
    // (first-touch order), contributions per row, (slot, code) in contribution order.
    struct alignas(64) Part {
        std::vector<int> rows, counts, pairs;
    };
    std::vector<Part> parts;
    std::vector<int> row_base, entry_base;

    void collect(const int* pos, const int* neg_ids, const int* chunk_sides, int count, int neg_size,
        const GradLayout& layout, int neg_per_pos = 0, const int* neg_head_ids = nullptr);
    void lookup(int t, int* slot_of_row);
    void allocate(std::vector<int>& rows, std::vector<int>& offsets, std::vector<int>& entries);
    void fill(
        int t, int* slot_of_row, std::vector<int>& rows, std::vector<int>& offsets, std::vector<int>& entries);
};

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
    int threads = 1,
    int neg_per_pos = 0,
    const int* neg_head_ids = nullptr);

// A1/A2: (rows_a, pairs) planes, B1/B2: (rows_b, pairs) planes; out[i*ld+j] = dist_8(A_i, B_j), or
// dist_8(B_j, A_i) when b_minus_a (same value, matching f's argument order).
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
    cudaStream_t stream = 0);

// Staging: left_tail = H+R, left_head = T-R per positive; right = embeds rows of neg_ids (shared
// negatives only). Both planes.
void mobius_stage(const Embeds& entrel, const Triplets& triples, Workspace& work, cudaStream_t stream = 0);

// Stage + pos_dist[i] = f(h,r,t), neg_dist_tail[i*K+j] = f(h,r,e_j), neg_dist_head[i*K+j] = f(e_j,r,t),
// with e_j = neg_ids[chunk(i)*K + j]. Independent negatives: K = B, tail e_j = neg_ids[i*B + j],
// head e_j = neg_head_ids[i*B + j]; cells of disabled sides are left unwritten.
void mobius_dist(
    const Embeds& entrel,
    const Triplets& triples,
    unsigned k_alpha,
    Workspace& work,
    int32_t* pos_dist,
    int32_t* neg_dist_head,
    int32_t* neg_dist_tail,
    cudaStream_t stream = 0);

// scores = [margin + pos - neg]_+ (0 when e_j equals the replaced entity, or when the corrupted
// triple is in `known`); also fills work.row_active and adds the batch loss to *work.loss.
// hard > 0 and semi_hard == 0: afterwards only the `hard` largest scores of each (positive, side)
// stay active (ties: lower negative index first), the others are set to 0 and row_active follows.
// semi_hard > 0: band-split select — keep up to `hard` scores with s >= margin and up to
// `semi_hard` scores with 0 < s < margin (each band top-k by s, ties: lower index; a band with
// fewer cells keeps all; no cross-band fill). The loss always keeps every sampled negative.
// select_begin > 0 (--vis-hard): hard / semi-hard only trim scores[select_begin, width); prefix slots
// are left unchanged (forced visible hard negatives).
void mobius_scores(
    const Triplets& triples,
    int32_t margin,
    const int32_t* pos_dist,
    const int32_t* neg_dist_head,
    const int32_t* neg_dist_tail,
    int32_t* scores_head,
    int32_t* scores_tail,
    Workspace& work,
    cudaStream_t stream = 0,
    TripleSet known = {},
    int hard = 0,
    int semi_hard = 0,
    int select_begin = 0);

// --vis-hard: for each positive, write up to `kv` nearest visible entities (by current embeds) into
// out_tail / out_head (layout count * kv). Tail uses dist(H+R, e), head uses dist(e, T-R); skip the
// replaced entity and triples in `known`. Ties: smaller entity id. Fewer than kv legal candidates
// leave the remaining slots as the replaced entity. pos / out_* are device pointers.
// cand_m == 0: scan all local rows [0, visible). cand_m > 0: only cand_tail / cand_head
// (count * cand_m), --vis-hard-cand subset; invalid ids (<0 or >= visible) are skipped.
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
    cudaStream_t stream = 0,
    int cand_m = 0,
    const int* cand_tail = nullptr,
    const int* cand_head = nullptr);

// Temperature mix: distance of each candidate. Tail uses dist(H+R, e), head dist(e, T-R).
// Invalid ids or the replaced entity write INT32_MAX. cand_* / out_* are device pointers,
// layout count * cand_m. Does not filter known triples; the host applies --filter after selection.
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
    cudaStream_t stream = 0);

// mobius_grad in three parts: pos = positive rows (last read of embeds), left = left reductions
// (with pos, everything relation rows need), right = negative rows. mobius_grad runs all three.
// With independent negatives the per-pair rows read negative rows of embeds, so pos computes all
// left and right rows as well and left / right are no-ops.
void mobius_grad_pos(
    const Embeds& entrel,
    const Triplets& triples,
    unsigned k_alpha,
    const int32_t* scores_head,
    const int32_t* scores_tail,
    Workspace& work,
    cudaStream_t stream = 0);
void mobius_grad_left(
    const Triplets& triples,
    unsigned k_alpha,
    const int32_t* scores_head,
    const int32_t* scores_tail,
    Workspace& work,
    cudaStream_t stream = 0);
void mobius_grad_right(const Triplets& triples, Workspace& work, cudaStream_t stream = 0);

// Dense per-batch gradients into work.grad1 / grad2 (needs mobius_stage of the same batch).
void mobius_grad(
    const Embeds& entrel,
    const Triplets& triples,
    unsigned k_alpha,
    const int32_t* scores_head,
    const int32_t* scores_tail,
    Workspace& work,
    cudaStream_t stream = 0);

// For each plan row and plane: Acc' = Acc + sum(entries) (int32), H += Acc'>>S, Acc = Acc' & (2^S-1);
// lr = 2^{-8-S}. Rows whose grad_mask bit is 0 are skipped (grad_mask nullptr = all rows writable).
// With order, only plan rows order[0, order_count). max_step > 0 clamps each coordinate's step to
// [-max_step, max_step] before the mod 256 (the excess is dropped, Acc still keeps Acc' & (2^S-1)).
void mobius_add(
    Embeds& entrel,
    Accs& grad,
    const ScatterPlan& plan,
    const int16_t* grad1,
    const int16_t* grad2,
    unsigned lr_shift,
    cudaStream_t stream = 0,
    const uint32_t* grad_mask = nullptr,
    const int* order = nullptr,
    int order_count = 0,
    int max_step = 0);

#ifdef MOBIUSE_DIRECT_AGG
// A08 test helper: per scatter slot, G = sum ±g over plan entries (int16→int32, sign applied).
// host_g1/host_g2 are row_count * pairs. Masked entity rows get G = 0.
void mobius_direct_merged_G(
    const ScatterPlan& plan,
    const int16_t* grad1,
    const int16_t* grad2,
    int pairs,
    const uint32_t* grad_mask,
    int32_t* host_g1,
    int32_t* host_g2);
#endif

void D_tail(
    const Embeds& entrel,
    unsigned k_alpha,
    int head,
    int relation,
    const int* entity_ids,
    int entity_count,
    int32_t* distances);

void D_head(
    const Embeds& entrel,
    unsigned k_alpha,
    int relation,
    int tail,
    const int* entity_ids,
    int entity_count,
    int32_t* distances);
