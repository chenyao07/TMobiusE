#include "mobius.cuh"
#include "../mobiuse-kernel/mobius_step.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace {

constexpr int kWarp = 32;

void check_cuda(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(error));
        std::exit(1);
    }
}

void check_rel_pairs(int pairs, const char* what) {
    if (pairs % 8 != 0) {
        std::fprintf(stderr, "%s needs pairs %% 8 == 0, got %d\n", what, pairs);
        std::exit(1);
    }
}

void check_shift(const Accs& grad, unsigned lr_shift) {
    if (lr_shift > kMaxLrShift) {
        std::fprintf(stderr, "lr_shift must be <= %u\n", kMaxLrShift);
        std::exit(1);
    }
    if ((grad.bytes != 1 && grad.bytes != 2) || grad.bytes < acc_bytes(lr_shift)) {
        std::fprintf(stderr, "lr_shift %u needs %d-byte Acc, got %d\n", lr_shift, acc_bytes(lr_shift), grad.bytes);
        std::exit(1);
    }
}

int threads_for(int units) {
    return std::min(256, ((units + kWarp - 1) / kWarp) * kWarp);
}

__device__ __forceinline__ uint2 vadd(uint2 a, uint2 b) {
    return make_uint2(__vadd4(a.x, b.x), __vadd4(a.y, b.y));
}

__device__ __forceinline__ uint4 vadd(uint4 a, uint4 b) {
    return make_uint4(__vadd4(a.x, b.x), __vadd4(a.y, b.y), __vadd4(a.z, b.z), __vadd4(a.w, b.w));
}

// Row vector v in [0, 2 vecs) of a split table: vector v % vecs of plane v / vecs.
template <typename V>
__device__ __forceinline__ V* plane_vec(uint8_t* data1, size_t plane, size_t row, int vecs, int v) {
    bool second = v >= vecs;
    return reinterpret_cast<V*>(data1 + (second ? plane : 0)) + row * vecs + (second ? v - vecs : v);
}

// gpus in [1, kMaxPeers] and the row vector type (uint4 if pairs % 16 == 0, else uint2).
template <typename F>
void with_gpus_vec(int gpus, int pairs, const char* what, F&& f) {
    auto by_vec = [&](auto g) {
        if (pairs % 16 == 0) {
            f(g, uint4{});
        } else {
            f(g, uint2{});
        }
    };
    switch (gpus) {
    case 1: by_vec(std::integral_constant<int, 1>{}); break;
    case 2: by_vec(std::integral_constant<int, 2>{}); break;
    case 3: by_vec(std::integral_constant<int, 3>{}); break;
    case 4: by_vec(std::integral_constant<int, 4>{}); break;
    case 5: by_vec(std::integral_constant<int, 5>{}); break;
    case 6: by_vec(std::integral_constant<int, 6>{}); break;
    case 7: by_vec(std::integral_constant<int, 7>{}); break;
    case 8: by_vec(std::integral_constant<int, 8>{}); break;
    default:
        std::fprintf(stderr, "%s supports 1..%d GPUs\n", what, kMaxPeers);
        std::exit(1);
    }
}

// ---- relation update across GPUs: local residual + integer step, step summed mod 256 ----

// grid (slot, plane-word block): v in [0, 2 words) is word v % words of plane v / words.
template <int Bytes>
__global__ void rel_step_kernel(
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
    unsigned* __restrict__ step,
    bool skip_empty,
    int max_step) {
    int u = blockIdx.x;
    int v = blockIdx.y * blockDim.x + threadIdx.x;
    if (v >= 2 * words || (skip_empty && offsets[u] == offsets[u + 1])) {
        return;
    }
    bool second = v >= words;
    int w = second ? v - words : v;
    auto* residual = (second ? acc2 : acc1) + static_cast<size_t>(rows[u] - acc_first_row) * words;
    const uint2* grad = reinterpret_cast<const uint2*>(second ? grad2 : grad1);
#ifdef MOBIUSE_NO_RESIDUAL
    // A04: drop the carried remainder; still allocate Acc and write 0 so layout is unchanged.
    int4 s = gather_entries(make_int4(0, 0, 0, 0), grad, entries, offsets[u], offsets[u + 1], words, w);
    step[static_cast<size_t>(u) * 2 * words + v] = step_u8x4(s, lr_shift, max_step);
    residual[w] = Residual<Bytes>::store(0, 0, 0, 0);
#else
    int keep = (1 << lr_shift) - 1;
    int4 s = gather_entries(Residual<Bytes>::load(residual[w]), grad, entries, offsets[u], offsets[u + 1], words, w);
    step[static_cast<size_t>(u) * 2 * words + v] = step_u8x4(s, lr_shift, max_step);
    residual[w] = Residual<Bytes>::store(s.x & keep, s.y & keep, s.z & keep, s.w & keep);
#endif
}

__global__ void rel_add_kernel(uint8_t* __restrict__ data1, size_t plane, int words, const int* __restrict__ rows,
    const unsigned* __restrict__ step) {
    int u = blockIdx.x;
    int v = blockIdx.y * blockDim.x + threadIdx.x;
    if (v >= 2 * words) {
        return;
    }
    unsigned* value = plane_vec<unsigned>(data1, plane, static_cast<size_t>(rows[u]), words, v);
    *value = __vadd4(*value, step[static_cast<size_t>(u) * 2 * words + v]);
}

template <int GPUS, typename V>
__global__ void rel_sum_add_kernel(
    uint8_t* __restrict__ data1, size_t plane, int vecs, const int* __restrict__ rows, PeerRows steps) {
    int u = blockIdx.x;
    int v = blockIdx.y * blockDim.x + threadIdx.x;
    if (v >= 2 * vecs) {
        return;
    }
    size_t slot = static_cast<size_t>(u) * 2 * vecs + v;
    V sum = reinterpret_cast<const V*>(steps.data[0])[slot];
#pragma unroll
    for (int g = 1; g < GPUS; ++g) {
        sum = vadd(sum, reinterpret_cast<const V*>(steps.data[g])[slot]);
    }
    V* value = plane_vec<V>(data1, plane, static_cast<size_t>(rows[u]), vecs, v);
    *value = vadd(*value, sum);
}

template <int GPUS, typename V>
__global__ void rel_reduce_kernel(int vecs, const int* __restrict__ rows, int slot_begin, PeerRows steps,
    PeerSlots offsets, PeerRows embeds, PeerOffsets rel_begin, int self) {
    int u = slot_begin + blockIdx.x;
    int v = blockIdx.y * blockDim.x + threadIdx.x;
    if (v >= 2 * vecs) {
        return;
    }
    size_t slot = static_cast<size_t>(u) * 2 * vecs + v;
    V sum{};
    bool any = false;
#pragma unroll
    for (int g = 0; g < GPUS; ++g) {
        if (offsets.data[g][u] == offsets.data[g][u + 1]) {
            continue;  // no entries on GPU g: its step is zero and was not written
        }
        any = true;
        sum = vadd(sum, reinterpret_cast<const V*>(steps.data[g])[slot]);
    }
    if (!any) {
        return;
    }
    int relation = rows[u] - rel_begin.value[self];
    V h = vadd(*plane_vec<V>(embeds.data[self], embeds.plane[self],
                   static_cast<size_t>(rel_begin.value[self] + relation), vecs, v),
        sum);
#pragma unroll
    for (int g = 0; g < GPUS; ++g) {
        *plane_vec<V>(embeds.data[g], embeds.plane[g], static_cast<size_t>(rel_begin.value[g] + relation), vecs, v) = h;
    }
}

// One block per (src_row, dst_row, peer); stores go straight to the peer over NVLink.
template <typename V>
__global__ void push_kernel(uint8_t* __restrict__ data1, size_t plane, int vecs, const int* __restrict__ triples,
    PeerRows peers) {
    int src = triples[blockIdx.x * 3];
    int dst = triples[blockIdx.x * 3 + 1];
    int peer = triples[blockIdx.x * 3 + 2];
    for (int v = threadIdx.x; v < 2 * vecs; v += blockDim.x) {
        *plane_vec<V>(peers.data[peer], peers.plane[peer], static_cast<size_t>(dst), vecs, v) =
            *plane_vec<V>(data1, plane, static_cast<size_t>(src), vecs, v);
    }
}

size_t plane_offset(const Embeds& entrel) {
    return static_cast<size_t>(entrel.data2 - entrel.data1);
}

}  // namespace

void mobius_rel_step(
    Accs& grad,
    const int* rows,
    const int* offsets,
    const int* entries,
    int slots,
    const int16_t* grad1,
    const int16_t* grad2,
    unsigned lr_shift,
    uint8_t* step,
    cudaStream_t stream,
    bool skip_empty,
    int max_step) {
    if (grad.pairs % 4 != 0) {
        std::fprintf(stderr, "pairs (num_rings) must be a multiple of 4, got %d\n", grad.pairs);
        std::exit(1);
    }
    check_shift(grad, lr_shift);
    if (slots <= 0) {
        return;
    }
    int words = grad.pairs / 4;
    int threads = threads_for(2 * words);
    dim3 grid(slots, (2 * words + threads - 1) / threads);
    unsigned* out = reinterpret_cast<unsigned*>(step);
    if (grad.bytes == 1) {
        rel_step_kernel<1><<<grid, threads, 0, stream>>>(static_cast<unsigned*>(grad.acc1),
            static_cast<unsigned*>(grad.acc2), grad.first_row, words, grad1, grad2, rows, offsets, entries, lr_shift,
            out, skip_empty, max_step);
    } else {
        rel_step_kernel<2><<<grid, threads, 0, stream>>>(static_cast<uint2*>(grad.acc1), static_cast<uint2*>(grad.acc2),
            grad.first_row, words, grad1, grad2, rows, offsets, entries, lr_shift, out, skip_empty, max_step);
    }
    check_cuda(cudaGetLastError(), "mobius_rel_step");
}

void mobius_rel_add(Embeds& entrel, const int* rows, int slots, const uint8_t* step, cudaStream_t stream) {
    if (entrel.pairs % 4 != 0) {
        std::fprintf(stderr, "pairs (num_rings) must be a multiple of 4, got %d\n", entrel.pairs);
        std::exit(1);
    }
    if (slots <= 0) {
        return;
    }
    int words = entrel.pairs / 4;
    int threads = threads_for(2 * words);
    dim3 grid(slots, (2 * words + threads - 1) / threads);
    rel_add_kernel<<<grid, threads, 0, stream>>>(
        entrel.data1, plane_offset(entrel), words, rows, reinterpret_cast<const unsigned*>(step));
    check_cuda(cudaGetLastError(), "mobius_rel_add");
}

void mobius_rel_sum_add(
    Embeds& entrel, const int* rows, int slots, const PeerRows& steps, int gpus, cudaStream_t stream) {
    check_rel_pairs(entrel.pairs, "mobius_rel_sum_add");
    if (slots <= 0) {
        return;
    }
    with_gpus_vec(gpus, entrel.pairs, "mobius_rel_sum_add", [&](auto g, auto vec) {
        using V = decltype(vec);
        int vecs = entrel.pairs / static_cast<int>(sizeof(V));
        int threads = threads_for(2 * vecs);
        dim3 grid(slots, (2 * vecs + threads - 1) / threads);
        rel_sum_add_kernel<decltype(g)::value, V>
            <<<grid, threads, 0, stream>>>(entrel.data1, plane_offset(entrel), vecs, rows, steps);
    });
    check_cuda(cudaGetLastError(), "mobius_rel_sum_add");
}

void mobius_rel_reduce(
    int pairs,
    const int* rows,
    int slot_begin,
    int slot_end,
    const PeerRows& steps,
    const PeerSlots& offsets,
    const PeerRows& embeds,
    const PeerOffsets& rel_begin,
    int gpus,
    int self,
    cudaStream_t stream) {
    check_rel_pairs(pairs, "mobius_rel_reduce");
    if (slot_end <= slot_begin) {
        return;
    }
    with_gpus_vec(gpus, pairs, "mobius_rel_reduce", [&](auto g, auto vec) {
        using V = decltype(vec);
        int vecs = pairs / static_cast<int>(sizeof(V));
        int threads = threads_for(2 * vecs);
        dim3 grid(slot_end - slot_begin, (2 * vecs + threads - 1) / threads);
        rel_reduce_kernel<decltype(g)::value, V><<<grid, threads, 0, stream>>>(
            vecs, rows, slot_begin, steps, offsets, embeds, rel_begin, self);
    });
    check_cuda(cudaGetLastError(), "mobius_rel_reduce");
}

void mobius_push(const Embeds& entrel, const int* triples, int count, const PeerRows& peers, cudaStream_t stream) {
    check_rel_pairs(entrel.pairs, "mobius_push");
    if (count <= 0) {
        return;
    }
    if (entrel.pairs % 16 == 0) {
        int vecs = entrel.pairs / 16;
        push_kernel<uint4><<<count, threads_for(2 * vecs), 0, stream>>>(
            entrel.data1, plane_offset(entrel), vecs, triples, peers);
    } else {
        int vecs = entrel.pairs / 8;
        push_kernel<uint2><<<count, threads_for(2 * vecs), 0, stream>>>(
            entrel.data1, plane_offset(entrel), vecs, triples, peers);
    }
    check_cuda(cudaGetLastError(), "mobius_push");
}
