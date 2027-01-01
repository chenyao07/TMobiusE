#pragma once

// Freebase-target kernels (linked only into build/fb/train_bin_fb).

#include "mobius.cuh"

// mobius_rel_step with the per-slot entry sum split into chunks of entries: the chunk sums are
// added into acc with integer atomics, then one pass per slot adds the residual and writes step
// and Acc. Integer sums do not depend on order, so step and Acc are bit-identical to
// mobius_rel_step. total_entries = offsets[slots]; acc holds slots * 2 * pairs ints, all zero, and
// is left zero for the slots it touched (skip_empty slots have no entries, so stay zero).
// mobius_add over order[0, order_count) with each row's entry sum split over several blocks
// (integer atomics into acc[k], then one pass per row as in add_kernel): bit-identical to
// mobius_add for hub rows with many entries. acc holds acc_rows * 2 * pairs ints, all zero, and is
// left zero. Without order, or with more rows than acc_rows, this is mobius_add.
void mobius_add_split(Embeds& entrel, Accs& grad, const ScatterPlan& plan, const int16_t* grad1,
    const int16_t* grad2, unsigned lr_shift, cudaStream_t stream, const uint32_t* grad_mask, const int* order,
    int order_count, int max_step, int* acc, int acc_rows);

void mobius_rel_step_split(Accs& grad, const int* rows, const int* offsets, const int* entries, int slots,
    int total_entries, const int16_t* grad1, const int16_t* grad2, unsigned lr_shift, uint8_t* step, int* acc,
    cudaStream_t stream = 0, bool skip_empty = false, int max_step = 0);

// --rel-sumgrad. mobius_rel_partial is the first half of mobius_rel_step_split: it adds the slots'
// entry sums into acc (slots * 2 * pairs int4, zero on entry). mobius_rel_sumgrad_apply then sums
// every GPU's acc (same slot order on every GPU), s = Acc + sum, step = clip(s >> S), Acc = s mod 2^S,
// and adds step to this GPU's relation rows: the P = 1 update over the union of the GPUs' batches.
// The inputs are identical on every GPU, so their Acc and relation rows stay equal. The sums are
// only read; their owners clear them before the next mobius_rel_partial into the same buffer.
// --shared-hubs: slots whose row is below split_row (the hub rows in front of the relations) use
// low_lr_shift instead of lr_shift; split_row = 0 keeps one shift for every slot.
struct PeerSums {
    const int* data[kMaxPeers];
};

void mobius_rel_partial(int pairs, const int* offsets, const int* entries, int slots, int total_entries,
    const int16_t* grad1, const int16_t* grad2, int* acc, cudaStream_t stream = 0);

void mobius_rel_sumgrad_apply(Embeds& entrel, Accs& grad, const int* rows, int slots, PeerSums sums, int gpus,
    unsigned lr_shift, cudaStream_t stream = 0, int max_step = 0, int split_row = 0, unsigned low_lr_shift = 0);
