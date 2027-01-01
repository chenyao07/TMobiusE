#pragma once

// Multi-GPU MöbiusE reuses the single-card kernels of ../mobiuse-kernel (split data1 / data2
// tables, shared or independent negatives, plus the multi-GPU hooks chunk_sides, grad_mask,
// order, max_step, TripleSet and Accs::first_row / bytes). This header adds the cross-GPU relation
// update and the replica refresh; they move whole rows of both planes as uint4 (16 tori) when
// pairs % 16 == 0, else as uint2 (8 tori), so they need pairs % 8 == 0.

#include "../mobiuse-kernel/mobius.cuh"

constexpr int kMaxPeers = 8;

// Embeds tables (or relation step buffers) of every GPU (peer access enabled). For embeds tables,
// plane[g] is the byte offset of g's data2 from data[g] = data1 (size_g * pairs); unused for steps.
struct PeerRows {
    uint8_t* data[kMaxPeers];
    size_t plane[kMaxPeers];
};
struct PeerOffsets {
    int value[kMaxPeers];
};
struct PeerSlots {
    const int* data[kMaxPeers];  // relation plan offsets of every GPU's current batch
};

// Relation half of mobius_add, split around the cross-GPU sum. For slot u (row rows[u]) and each
// plane:
//   Acc' = Acc + sum of plan entries [offsets[u], offsets[u+1]),  step[u] = (Acc'>>S) mod 256,
//   Acc = Acc' & (2^S-1)
// and, after step has been summed over GPUs (uint8 SUM wraps mod 256 like the embeddings),
//   H[rows[u]] += step[u].
// step is (slots, 2, pairs) bytes: slot u holds its data1 step then its data2 step, so one
// allreduce of slots * 2 * pairs bytes sums both planes.
// Each GPU keeps its own sub-LSB residual in Acc, so replicated relations stay bit-identical
// while only one byte per coordinate crosses GPUs. With one GPU this is exactly mobius_add.
// skip_empty: slots without entries are left alone (their step would be 0 and Acc unchanged, since
// |Acc| < 2^S) and their step bytes are NOT written; only for consumers that check the offsets.
// max_step > 0 (as in mobius_add): each coordinate's step (Acc'>>S) is clamped to
// [-max_step, max_step] before the mod 256, the excess is dropped and Acc keeps Acc' & (2^S-1).
// The cross-GPU sum of clamped steps is at most gpus * max_step.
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
    cudaStream_t stream = 0,
    bool skip_empty = false,
    int max_step = 0);

void mobius_rel_add(Embeds& entrel, const int* rows, int slots, const uint8_t* step, cudaStream_t stream = 0);

// Sum-and-apply in one pass over NVLink (replaces the NCCL SUM + mobius_rel_add when all GPUs are
// peers): H[rows[u]] += sum over g < gpus of steps.data[g][u] (mod 256), both planes.
void mobius_rel_sum_add(
    Embeds& entrel, const int* rows, int slots, const PeerRows& steps, int gpus, cudaStream_t stream = 0);

// Reduce-scatter flavour of mobius_rel_sum_add, run by GPU `self` for its slot range
// [slot_begin, slot_end): sums the step bytes of every GPU, applies them once to its own copy of
// the relation and stores the new rows (both planes) into every GPU's copy (embeds.data[g] /
// embeds.plane[g], whose relation segment starts at row rel_begin.value[g]; rows[] holds `self`'s
// local rows). Each GPU reads and writes 1/gpus of what mobius_rel_sum_add reads; the peers must
// not read these relation rows until this kernel is done. Slots without plan entries on GPU g
// (offsets.data[g]) skip g's step, so mobius_rel_step may run with skip_empty.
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
    cudaStream_t stream = 0);

// Replica refresh: for each (src_row, dst_row, peer) triple copy local row src_row of entrel
// (both planes) into row dst_row of peers.data[peer] / peers.plane[peer].
void mobius_push(const Embeds& entrel, const int* triples, int count, const PeerRows& peers, cudaStream_t stream = 0);
