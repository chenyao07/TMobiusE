#pragma once

// Optional step-truncation diagnostics for Wikidata5M quality probes (Task §Wikidata5M 质量诊断).
// When g_diag_stats is null (default), step_u8 behavior is unchanged. Host enables a buffer only
// for train_bin_diag sampled steps; entity and relation launches must not overlap while the
// pointer is set (use --no-overlap). Requires -rdc=true so the device symbol is shared across TUs.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

constexpr int kDiagHist = 257;  // abs buckets 0..255, 256 = overflow (>=256)

struct DiagStepAccum {
    unsigned long long zero = 0;      // raw step == 0
    unsigned long long nonzero = 0;   // raw step != 0
    unsigned long long clipped = 0;   // nonzero and |raw| > max_step (would be clipped)
    unsigned long long abs_max = 0;
    unsigned long long hist[kDiagHist] = {};
};

#ifdef __CUDACC__
// Defined once in mobius-kernel/mobius.cu (-DDIAG_STEP_STATS_DEFINE). Other TUs need -rdc=true.
#ifdef DIAG_STEP_STATS_DEFINE
__device__ DiagStepAccum* g_diag_stats = nullptr;
#else
extern __device__ DiagStepAccum* g_diag_stats;
#endif

__device__ __forceinline__ void diag_observe_step(int raw_step, int max_step) {
    DiagStepAccum* a = g_diag_stats;
    if (a == nullptr) {
        return;
    }
    int ab = raw_step >= 0 ? raw_step : -raw_step;
    if (raw_step == 0) {
        atomicAdd(&a->zero, 1ull);
        atomicAdd(&a->hist[0], 1ull);
        return;
    }
    atomicAdd(&a->nonzero, 1ull);
    if (max_step > 0 && ab > max_step) {
        atomicAdd(&a->clipped, 1ull);
    }
    atomicMax(&a->abs_max, static_cast<unsigned long long>(ab));
    int bucket = ab < 256 ? ab : 256;
    atomicAdd(&a->hist[bucket], 1ull);
}
#endif

// Host API (kernel.o): arm/disarm the shared device symbol used by step_u8 in all TUs.
void diag_set_stats_device(DiagStepAccum* device_accum);

inline void diag_step_clear(DiagStepAccum* host) {
    std::memset(host, 0, sizeof(*host));
}

inline void diag_step_add(DiagStepAccum* dst, const DiagStepAccum& src) {
    dst->zero += src.zero;
    dst->nonzero += src.nonzero;
    dst->clipped += src.clipped;
    if (src.abs_max > dst->abs_max) {
        dst->abs_max = src.abs_max;
    }
    for (int b = 0; b < kDiagHist; ++b) {
        dst->hist[b] += src.hist[b];
    }
}

inline double diag_hist_percentile(const DiagStepAccum& a, double p) {
    unsigned long long total = a.zero + a.nonzero;
    if (total == 0) {
        return 0.0;
    }
    unsigned long long need = static_cast<unsigned long long>(p * (total - 1));
    unsigned long long seen = 0;
    for (int b = 0; b < kDiagHist; ++b) {
        seen += a.hist[b];
        if (seen > need) {
            return b == 256 ? 256.0 : static_cast<double>(b);
        }
    }
    return 256.0;
}

inline void diag_step_print(const char* tag, const DiagStepAccum& a, int max_step) {
    unsigned long long total = a.zero + a.nonzero;
    double zero_frac = total ? static_cast<double>(a.zero) / total : 0.0;
    double clip_frac = a.nonzero ? static_cast<double>(a.clipped) / a.nonzero : 0.0;
    std::printf(
        "diag_step %s coords=%llu zero_frac=%.6f nonzero_clip_frac=%.6f "
        "abs_p50=%.1f abs_p99=%.1f abs_max=%llu max_step=%d\n",
        tag, total, zero_frac, clip_frac, diag_hist_percentile(a, 0.50), diag_hist_percentile(a, 0.99), a.abs_max,
        max_step);
}
