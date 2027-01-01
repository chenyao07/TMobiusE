#include "mobius_fb.cuh"
#include "../mobiuse-kernel/mobius_step.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kWarp = 32;
constexpr int kChunk = 32;  // entries per partial-sum block

void check_cuda(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(error));
        std::exit(1);
    }
}

int threads_for(int units) {
    return std::min(256, ((units + kWarp - 1) / kWarp) * kWarp);
}

__device__ __forceinline__ void flush(int* acc, int u, int words, int v, int4 s) {
    int* slot = acc + (static_cast<size_t>(u) * 2 * words + v) * 4;
    atomicAdd(slot, s.x);
    atomicAdd(slot + 1, s.y);
    atomicAdd(slot + 2, s.z);
    atomicAdd(slot + 3, s.w);
}

// grid (entry chunk, plane-word block): sums the chunk's entries per slot into acc.
__global__ void rel_partial_kernel(int* __restrict__ acc, int words, const int16_t* __restrict__ grad1,
    const int16_t* __restrict__ grad2, const int* __restrict__ offsets, const int* __restrict__ entries, int slots,
    int total) {
    int v = blockIdx.y * blockDim.x + threadIdx.x;
    if (v >= 2 * words) {
        return;
    }
    int begin = blockIdx.x * kChunk;
    int end = min(begin + kChunk, total);
    // Last slot u with offsets[u] <= begin.
    int lo = 0;
    int hi = slots;
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (offsets[mid] <= begin) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    int u = lo;
    bool second = v >= words;
    int w = second ? v - words : v;
    const uint2* grad = reinterpret_cast<const uint2*>(second ? grad2 : grad1);
    int e = begin;
    while (e < end) {
        int stop = min(end, offsets[u + 1]);
        if (stop > e) {
            flush(acc, u, words, v, gather_entries(make_int4(0, 0, 0, 0), grad, entries, e, stop, words, w));
            e = stop;
        }
        ++u;
    }
}

// grid (slot, plane-word block): rel_step_kernel with the entry sum taken from acc (then cleared).
template <int Bytes>
__global__ void rel_finish_kernel(typename Residual<Bytes>::Word* __restrict__ acc1,
    typename Residual<Bytes>::Word* __restrict__ acc2, int acc_first_row, int words, int* __restrict__ acc,
    const int* __restrict__ rows, const int* __restrict__ offsets, unsigned lr_shift, unsigned* __restrict__ step,
    bool skip_empty, int max_step) {
    int u = blockIdx.x;
    int v = blockIdx.y * blockDim.x + threadIdx.x;
    if (v >= 2 * words || (skip_empty && offsets[u] == offsets[u + 1])) {
        return;
    }
    int4* sum = reinterpret_cast<int4*>(acc) + static_cast<size_t>(u) * 2 * words + v;
    int4 g = *sum;
    *sum = make_int4(0, 0, 0, 0);
    bool second = v >= words;
    int w = second ? v - words : v;
    auto* residual = (second ? acc2 : acc1) + static_cast<size_t>(rows[u] - acc_first_row) * words;
    int4 s = Residual<Bytes>::load(residual[w]);
    s.x += g.x;
    s.y += g.y;
    s.z += g.z;
    s.w += g.w;
    int keep = (1 << lr_shift) - 1;
    step[static_cast<size_t>(u) * 2 * words + v] = step_u8x4(s, lr_shift, max_step);
    residual[w] = Residual<Bytes>::store(s.x & keep, s.y & keep, s.z & keep, s.w & keep);
}

// grid (slot, plane-word block): rel_finish_kernel over the sum of every GPU's acc, the step added
// straight into the relation row (rel_finish_kernel + rel_add_kernel for P = 1).
template <int Bytes>
__global__ void rel_sumgrad_kernel(uint8_t* __restrict__ data1, uint8_t* __restrict__ data2,
    typename Residual<Bytes>::Word* __restrict__ acc1, typename Residual<Bytes>::Word* __restrict__ acc2,
    int acc_first_row, int words, PeerSums sums, int gpus, const int* __restrict__ rows, unsigned lr_shift,
    int max_step, int split_row, unsigned low_lr_shift) {
    int u = blockIdx.x;
    int v = blockIdx.y * blockDim.x + threadIdx.x;
    if (v >= 2 * words) {
        return;
    }
    size_t at = static_cast<size_t>(u) * 2 * words + v;
    int4 g = reinterpret_cast<const int4*>(sums.data[0])[at];
    for (int q = 1; q < gpus; ++q) {
        int4 x = reinterpret_cast<const int4*>(sums.data[q])[at];
        g.x += x.x;
        g.y += x.y;
        g.z += x.z;
        g.w += x.w;
    }
    bool second = v >= words;
    int w = second ? v - words : v;
    size_t row = static_cast<size_t>(rows[u]);
    unsigned* value = reinterpret_cast<unsigned*>(second ? data2 : data1) + row * words;
    auto* residual = (second ? acc2 : acc1) + (row - acc_first_row) * words;
    int4 s = Residual<Bytes>::load(residual[w]);
    s.x += g.x;
    s.y += g.y;
    s.z += g.z;
    s.w += g.w;
    unsigned shift = rows[u] < split_row ? low_lr_shift : lr_shift;
    int keep = (1 << shift) - 1;
    value[w] = __vadd4(value[w], step_u8x4(s, shift, max_step));
    residual[w] = Residual<Bytes>::store(s.x & keep, s.y & keep, s.z & keep, s.w & keep);
}

constexpr int kAddSplit = 32;  // blocks per ordered row in add_partial_kernel

// grid (ordered row k, plane-word block, split s): sums split s of row order[k]'s entries into acc[k].
__global__ void add_partial_kernel(int* __restrict__ acc, int words, const int16_t* __restrict__ grad1,
    const int16_t* __restrict__ grad2, const int* __restrict__ rows, const int* __restrict__ offsets,
    const int* __restrict__ entries, const uint32_t* __restrict__ grad_mask, const int* __restrict__ order) {
    int k = blockIdx.x;
    int u = order[k];
    int v = blockIdx.y * blockDim.x + threadIdx.x;
    if (v >= 2 * words || (grad_mask != nullptr && !mask_bit(grad_mask, rows[u]))) {
        return;
    }
    int begin = offsets[u];
    int length = offsets[u + 1] - begin;
    int s = blockIdx.z;
    int lo = begin + static_cast<int>(1LL * length * s / kAddSplit);
    int hi = begin + static_cast<int>(1LL * length * (s + 1) / kAddSplit);
    if (lo == hi) {
        return;
    }
    bool second = v >= words;
    int w = second ? v - words : v;
    const uint2* grad = reinterpret_cast<const uint2*>(second ? grad2 : grad1);
    flush(acc, k, words, v, gather_entries(make_int4(0, 0, 0, 0), grad, entries, lo, hi, words, w));
}

// grid (ordered row k, plane-word block): add_kernel with the entry sum taken from acc[k] (then cleared).
template <int Bytes>
__global__ void add_finish_kernel(uint8_t* __restrict__ data1, uint8_t* __restrict__ data2,
    typename Residual<Bytes>::Word* __restrict__ acc1, typename Residual<Bytes>::Word* __restrict__ acc2,
    int acc_first_row, int words, int* __restrict__ acc, const int* __restrict__ rows, unsigned lr_shift,
    const uint32_t* __restrict__ grad_mask, const int* __restrict__ order, int max_step) {
    int k = blockIdx.x;
    int u = order[k];
    int v = blockIdx.y * blockDim.x + threadIdx.x;
    if (v >= 2 * words || (grad_mask != nullptr && !mask_bit(grad_mask, rows[u]))) {
        return;
    }
    int4* sum = reinterpret_cast<int4*>(acc) + static_cast<size_t>(k) * 2 * words + v;
    int4 g = *sum;
    *sum = make_int4(0, 0, 0, 0);
    bool second = v >= words;
    int w = second ? v - words : v;
    size_t row = static_cast<size_t>(rows[u]);
    unsigned* value = reinterpret_cast<unsigned*>(second ? data2 : data1) + row * words;
    auto* residual = (second ? acc2 : acc1) + (row - acc_first_row) * words;
    int4 s = Residual<Bytes>::load(residual[w]);
    s.x += g.x;
    s.y += g.y;
    s.z += g.z;
    s.w += g.w;
    int keep = (1 << lr_shift) - 1;
    value[w] = __vadd4(value[w], step_u8x4(s, lr_shift, max_step));
    residual[w] = Residual<Bytes>::store(s.x & keep, s.y & keep, s.z & keep, s.w & keep);
}

}  // namespace

void mobius_add_split(Embeds& entrel, Accs& grad, const ScatterPlan& plan, const int16_t* grad1,
    const int16_t* grad2, unsigned lr_shift, cudaStream_t stream, const uint32_t* grad_mask, const int* order,
    int order_count, int max_step, int* acc, int acc_rows) {
    if (order == nullptr || order_count > acc_rows) {
        mobius_add(entrel, grad, plan, grad1, grad2, lr_shift, stream, grad_mask, order, order_count, max_step);
        return;
    }
    if (entrel.pairs % 4 != 0) {
        std::fprintf(stderr, "pairs (num_rings) must be a multiple of 4, got %d\n", entrel.pairs);
        std::exit(1);
    }
    if (lr_shift > kMaxLrShift || (grad.bytes != 1 && grad.bytes != 2) || grad.bytes < acc_bytes(lr_shift)) {
        std::fprintf(stderr, "mobius_add_split: lr_shift %u with %d-byte Acc\n", lr_shift, grad.bytes);
        std::exit(1);
    }
    if (order_count <= 0) {
        return;
    }
    int words = entrel.pairs / 4;
    int threads = threads_for(2 * words);
    int blocks_y = (2 * words + threads - 1) / threads;
    add_partial_kernel<<<dim3(order_count, blocks_y, kAddSplit), threads, 0, stream>>>(acc, words, grad1, grad2,
        plan.rows, plan.offsets, plan.entries, grad_mask, order);
    dim3 grid(order_count, blocks_y);
    if (grad.bytes == 1) {
        add_finish_kernel<1><<<grid, threads, 0, stream>>>(entrel.data1, entrel.data2,
            static_cast<unsigned*>(grad.acc1), static_cast<unsigned*>(grad.acc2), grad.first_row, words, acc,
            plan.rows, lr_shift, grad_mask, order, max_step);
    } else {
        add_finish_kernel<2><<<grid, threads, 0, stream>>>(entrel.data1, entrel.data2,
            static_cast<uint2*>(grad.acc1), static_cast<uint2*>(grad.acc2), grad.first_row, words, acc, plan.rows,
            lr_shift, grad_mask, order, max_step);
    }
    check_cuda(cudaGetLastError(), "mobius_add_split");
}

void mobius_rel_step_split(Accs& grad, const int* rows, const int* offsets, const int* entries, int slots,
    int total_entries, const int16_t* grad1, const int16_t* grad2, unsigned lr_shift, uint8_t* step, int* acc,
    cudaStream_t stream, bool skip_empty, int max_step) {
    if (grad.pairs % 4 != 0) {
        std::fprintf(stderr, "pairs (num_rings) must be a multiple of 4, got %d\n", grad.pairs);
        std::exit(1);
    }
    if (lr_shift > kMaxLrShift || (grad.bytes != 1 && grad.bytes != 2) || grad.bytes < acc_bytes(lr_shift)) {
        std::fprintf(stderr, "mobius_rel_step_split: lr_shift %u with %d-byte Acc\n", lr_shift, grad.bytes);
        std::exit(1);
    }
    if (slots <= 0) {
        return;
    }
    int words = grad.pairs / 4;
    int threads = threads_for(2 * words);
    int blocks_y = (2 * words + threads - 1) / threads;
    if (total_entries > 0) {
        dim3 partial((total_entries + kChunk - 1) / kChunk, blocks_y);
        rel_partial_kernel<<<partial, threads, 0, stream>>>(acc, words, grad1, grad2, offsets, entries, slots,
            total_entries);
    }
    dim3 grid(slots, blocks_y);
    unsigned* out = reinterpret_cast<unsigned*>(step);
    if (grad.bytes == 1) {
        rel_finish_kernel<1><<<grid, threads, 0, stream>>>(static_cast<unsigned*>(grad.acc1),
            static_cast<unsigned*>(grad.acc2), grad.first_row, words, acc, rows, offsets, lr_shift, out, skip_empty,
            max_step);
    } else {
        rel_finish_kernel<2><<<grid, threads, 0, stream>>>(static_cast<uint2*>(grad.acc1),
            static_cast<uint2*>(grad.acc2), grad.first_row, words, acc, rows, offsets, lr_shift, out, skip_empty,
            max_step);
    }
    check_cuda(cudaGetLastError(), "mobius_rel_step_split");
}

void mobius_rel_partial(int pairs, const int* offsets, const int* entries, int slots, int total_entries,
    const int16_t* grad1, const int16_t* grad2, int* acc, cudaStream_t stream) {
    if (pairs % 4 != 0) {
        std::fprintf(stderr, "pairs (num_rings) must be a multiple of 4, got %d\n", pairs);
        std::exit(1);
    }
    if (slots <= 0 || total_entries <= 0) {
        return;
    }
    int words = pairs / 4;
    int threads = threads_for(2 * words);
    int blocks_y = (2 * words + threads - 1) / threads;
    dim3 partial((total_entries + kChunk - 1) / kChunk, blocks_y);
    rel_partial_kernel<<<partial, threads, 0, stream>>>(acc, words, grad1, grad2, offsets, entries, slots,
        total_entries);
    check_cuda(cudaGetLastError(), "mobius_rel_partial");
}

void mobius_rel_sumgrad_apply(Embeds& entrel, Accs& grad, const int* rows, int slots, PeerSums sums, int gpus,
    unsigned lr_shift, cudaStream_t stream, int max_step, int split_row, unsigned low_lr_shift) {
    if (grad.pairs % 4 != 0 || grad.pairs != entrel.pairs) {
        std::fprintf(stderr, "mobius_rel_sumgrad_apply: pairs %d (Acc) vs %d (embeds), need a multiple of 4\n",
            grad.pairs, entrel.pairs);
        std::exit(1);
    }
    for (unsigned shift : {lr_shift, split_row > 0 ? low_lr_shift : lr_shift}) {
        if (shift > kMaxLrShift || (grad.bytes != 1 && grad.bytes != 2) || grad.bytes < acc_bytes(shift)) {
            std::fprintf(stderr, "mobius_rel_sumgrad_apply: lr_shift %u with %d-byte Acc\n", shift, grad.bytes);
            std::exit(1);
        }
    }
    if (gpus < 1 || gpus > kMaxPeers) {
        std::fprintf(stderr, "mobius_rel_sumgrad_apply supports 1..%d GPUs\n", kMaxPeers);
        std::exit(1);
    }
    if (slots <= 0) {
        return;
    }
    int words = grad.pairs / 4;
    int threads = threads_for(2 * words);
    dim3 grid(slots, (2 * words + threads - 1) / threads);
    if (grad.bytes == 1) {
        rel_sumgrad_kernel<1><<<grid, threads, 0, stream>>>(entrel.data1, entrel.data2,
            static_cast<unsigned*>(grad.acc1), static_cast<unsigned*>(grad.acc2), grad.first_row, words, sums, gpus,
            rows, lr_shift, max_step, split_row, low_lr_shift);
    } else {
        rel_sumgrad_kernel<2><<<grid, threads, 0, stream>>>(entrel.data1, entrel.data2,
            static_cast<uint2*>(grad.acc1), static_cast<uint2*>(grad.acc2), grad.first_row, words, sums, gpus, rows,
            lr_shift, max_step, split_row, low_lr_shift);
    }
    check_cuda(cudaGetLastError(), "mobius_rel_sumgrad_apply");
}
