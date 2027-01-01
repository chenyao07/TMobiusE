// Multi-GPU UINT8 MöbiusE trainer (single process, NCCL), see ../Task-DistributedMobiusE.md.
// Datasets: FB15k / WN18 (train/valid/test.txt), Wikidata5M / Freebase (meta.txt + train.bin).
//
// Run from mobiuse-dist/ (or via `make train DATASET=...`):
//
//   ./train_bin --data ../data/FB15k --gpus 4 --partition partitions/FB15k_P4.txt
//
// Each GPU p keeps one table embeds_entrel = [owned entities | boundary replicas | all relations]
// as split data1 / data2 planes with the same local row order (local row ids, per-partition
// local_to_global / global_to_local), Acc for the owned and relation rows and a
// grad_mask bitset (replica rows read-only). Intra-partition edges are trained in full; a
// cross-partition edge (h on p, t on q) is trained as its tail half on p and its head half on q,
// so total work equals one pass over the train set. Per step every GPU runs
//   dist -> scores -> grad -> rel_reduce -> [NCCL SUM of relation rows || masked entity add +
//   replica push to peers] -> rel_apply
// and the next step starts only after all pushes into this GPU and its relation update finished.
// The CPU samples and plans step s+1 for all GPUs while they run step s.

#include "mobius_fb.cuh"

#include <cuda_runtime.h>
#include <nccl.h>
#include <omp.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

// independent: positives per chunk (schedule unit and half-edge side granularity).
constexpr int kIndependentChunk = 256;
// bern schedule chunk is min(K, this). K=5 stays 5; not the independent chunk of 256.
constexpr int kBernSchedCap = 32;
// independent / bern with --filter: draws per negative before keeping a known triple.
constexpr int kResampleTries = 10;

struct Arguments {
    std::string data = "../data/FB15k";
    std::string partition;  // default partitions/<data dir name>_P<gpus>.txt
    int gpus = 4;
    int epochs = 1000;
    int batch_size = 1024;  // per GPU per step, in full-edge equivalents
    int neg_size = 256;     // shared: negatives per chunk; independent: per side; bern: shared entity count
    bool independent = false;  // --neg-mode independent / bernoulli: distinct tail and head slots, chunks of 256
    bool bern = false;         // --neg-mode bern: one entity corrupts both sides; chunks of min(K, 32)
    bool bernoulli = false;    // --neg-mode bernoulli: TransH/OpenKE one-sided corruption by p_head[r]
    int num_rings = 5120;
    int32_t margin = 75000;
    unsigned k_alpha = 1;
    unsigned lr_shift = 8;
    unsigned lr_shift_rel = 8;  // --rel-lr-shift; defaults to --lr-shift when unset
    bool lr_shift_rel_set = false;
    // --lr-decay-epoch E (1-based): from epoch E onward use lr_shift_after / lr_shift_rel_after.
    // 0 = off (bit-identical to fixed shifts). Acc residuals are left-shifted on the switch.
    int lr_decay_epoch = 0;
    unsigned lr_shift_after = 0;
    unsigned lr_shift_rel_after = 0;
    bool lr_shift_after_set = false;
    bool lr_shift_rel_after_set = false;
    int seed = 1;
    bool overlap = true;
    bool nccl_rel = false;    // relation SUM via NCCL allreduce + mobius_rel_add
    bool rel_gather = false;  // every GPU sums all relation slots itself (mobius_rel_sum_add)
    // A14: time Phase B (relation sync) with CUDA events; app-layer payload is always counted.
    bool profile_rel = false;
    int save_every = 0;       // also write <checkpoint>.e<epoch> every N epochs
    bool filter = false;      // drop sampled negatives that form a training triple
    bool inv_filter = false;  // --inv-filter: also drop triples implied by inverse relations (needs --filter)
    int max_step = 0;         // clamp each coordinate's step per update to +-max_step (0: off)
    int cpu_threads = 0;      // host threads for step preparation, split over the GPUs (0: auto)
    double deg_neg = 0.0;     // fraction of the negatives drawn by degree (from the step's positives)
    bool intimate = false;    // independent: tail / head negatives among r's tails / heads (type-constrained)
    // --uniformixinti U I: [0,U) uniform, [U,U+I) intimate, [U+I,K) degree; -1 = off (pure intimate / deg).
    int mix_uniform = -1;
    int mix_intimate = 0;
    int hop_neg = 0;          // --hop-neg H: independent, sample in H-hop train neighborhood (0 = off)
    int orphan_neg = 0;       // --orphan-neg B: non-orphan positives keep B of K slots (0 = off)
    int hard = 0;             // keep only the `hard` largest hinge scores per positive per side (0: off)
    int semi_hard = 0;        // keep up to this many 0 < s < margin scores per positive per side (0: off)
    int vis_hard = 0;         // --vis-hard kv: [0,kv) nearest visible by dist, [kv,K) intimate (0: off)
    int vis_hard_cand = 0;    // --vis-hard-cand M: subset size (0 = all visible)
    int vis_hard_every = 1;   // --vis-hard-every N: refresh cache every N steps (0 => 1)
    int adv_cand = 0;         // --adv-cand M: uniform candidate pool per side (0: off)
    int adv_uniform = 1;      // --adv-uniform U: slots kept by uniform draw from the pool
    double adv_temp = 0.0;    // --adv-temp T: remaining slots sampled by exp(-(d-dmin)/T)
    bool adv_with_replace = false;  // --adv-with-replace: probability draws keep the chosen candidate
    // --adv-head-rel R: head candidate pool uses R distinct H_r entities (padded with uniform),
    // then M-R more uniform. Default 0 = both sides fully uniform. Needs --adv-cand + with-replace.
    int adv_head_rel = 0;
    int init_spread = 0;      // entity init values within this window around 128 (0: whole ring)
    bool walk = false;        // batches drawn by random-walk visit probability (see build_walk_plan)
    long long walk_starts = 0;  // walks (start nodes by out-degree); 0: number of entities
    int walk_length = 10;       // steps per walk
    // Controls for --walk: 0 walk counts; 1 counts permuted over the triples (same distribution, no
    // graph structure); 2 no walk, every triple weighs 1 (fixed random blocks drawn uniformly).
    int walk_weights = 0;
    std::string checkpoint;   // default ../checkpoints/mobiuse_dist_<lowercase data dir name>.bin
#ifdef MOBIUSE_TRAIN_ABLATE
    // A09: --edge full only widens mobius_dist to both sides; scores/grad keep chunk_sides.
    bool full_edge = false;
    // A09-grad: --edge full-grad also runs scores/Hard/grad on both sides (relation may double-count).
    // Replica grad_mask still drops far-endpoint writes. Mutually exclusive with --edge full.
    bool full_edge_grad = false;
    // A11: host may prepare/upload the next batch while this step's fwd+bwd runs (default on).
    // --no-cpu-overlap waits on fwd_bwd_done after launch_step; GPU comm/aux overlap stays on.
    bool cpu_overlap = true;
    // A12: relation sync may overlap grad_right, and remaining entity updates may overlap push.
    // --no-comm-overlap merges those onto main; CPU overlap stays on (unlike --no-overlap).
    bool comm_overlap = true;
    // A13: default on-demand push; --replica-push full reuses a prebuilt owner→replica list each step.
    bool full_replica_push = false;
#endif
};

void check_cuda(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(error));
        std::exit(1);
    }
}

void check_nccl(ncclResult_t result, const char* what) {
    if (result != ncclSuccess) {
        std::fprintf(stderr, "NCCL error in %s: %s\n", what, ncclGetErrorString(result));
        std::exit(1);
    }
}

__global__ void acc_shl_u8_kernel(uint8_t* data, size_t n, unsigned delta) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        data[i] = static_cast<uint8_t>(data[i] << delta);
    }
}

__global__ void acc_shl_i16_kernel(int16_t* data, size_t n, unsigned delta) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        data[i] = static_cast<int16_t>(data[i] << delta);
    }
}

// Keep the residual's fraction of one embedding step after S increases by delta.
// accs_create stores plane 2 immediately after plane 1, so one pass covers both.
void accs_shl(Accs& acc, unsigned delta) {
    if (delta == 0 || acc.acc1 == nullptr || acc.size <= 0 || acc.pairs <= 0) {
        return;
    }
    size_t n = static_cast<size_t>(acc.size) * static_cast<size_t>(acc.pairs) * 2;
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    if (acc.bytes == 1) {
        acc_shl_u8_kernel<<<blocks, threads>>>(static_cast<uint8_t*>(acc.acc1), n, delta);
    } else {
        acc_shl_i16_kernel<<<blocks, threads>>>(static_cast<int16_t*>(acc.acc1), n, delta);
    }
    check_cuda(cudaGetLastError(), "acc rescale");
}

std::vector<std::string> read_column(const std::string& path, int column) {
    std::ifstream input(path);
    if (!input) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(1);
    }
    std::vector<std::string> values;
    std::string head;
    std::string relation;
    std::string tail;
    while (input >> head >> relation >> tail) {
        values.push_back(column == 0 ? head : column == 1 ? relation : tail);
    }
    return values;
}

struct Dataset {
    std::string name;
    int num_entities = 0;
    int num_relations = 0;
    std::vector<int> triples;  // global ids (h, num_entities + r, t)
};

std::string base_name(std::string path) {
    while (path.size() > 1 && path.back() == '/') {
        path.pop_back();
    }
    auto slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

// prep_freebase.py layout: meta.txt ("entities relations train valid test") and int32 (h, r, t)
// rows in train.bin; entity / relation ids are used as they are.
bool load_binary(const std::string& directory, Dataset& data) {
    std::ifstream meta(directory + "/meta.txt");
    if (!meta) {
        return false;
    }
    long long train = 0;
    meta >> data.num_entities >> data.num_relations >> train;
    std::ifstream input(directory + "/train.bin", std::ios::binary);
    if (!input) {
        std::fprintf(stderr, "cannot open %s/train.bin\n", directory.c_str());
        std::exit(1);
    }
    data.triples.resize(static_cast<size_t>(train) * 3);
    input.read(reinterpret_cast<char*>(data.triples.data()), data.triples.size() * sizeof(int));
    if (!input) {
        std::fprintf(stderr, "short %s/train.bin\n", directory.c_str());
        std::exit(1);
    }
    int E = data.num_entities;
#pragma omp parallel for
    for (long long i = 0; i < train; ++i) {
        data.triples[i * 3 + 1] += E;
    }
    return true;
}

Dataset load_dataset(const std::string& directory) {
    Dataset data;
    data.name = base_name(directory);
    if (load_binary(directory, data)) {
        return data;
    }
    const char* names[] = {"train", "valid", "test"};
    std::vector<std::vector<std::string>> columns[3];
    std::vector<std::string> entity_names;
    std::vector<std::string> relation_names;
    for (int split = 0; split < 3; ++split) {
        std::string path = directory + "/" + names[split] + ".txt";
        for (int column = 0; column < 3; ++column) {
            columns[split].push_back(read_column(path, column));
        }
        entity_names.insert(entity_names.end(), columns[split][0].begin(), columns[split][0].end());
        entity_names.insert(entity_names.end(), columns[split][2].begin(), columns[split][2].end());
        relation_names.insert(relation_names.end(), columns[split][1].begin(), columns[split][1].end());
    }
    std::sort(entity_names.begin(), entity_names.end());
    entity_names.erase(std::unique(entity_names.begin(), entity_names.end()), entity_names.end());
    std::sort(relation_names.begin(), relation_names.end());
    relation_names.erase(std::unique(relation_names.begin(), relation_names.end()), relation_names.end());
    data.num_entities = static_cast<int>(entity_names.size());
    data.num_relations = static_cast<int>(relation_names.size());
    auto entity_id = [&](const std::string& name) {
        return static_cast<int>(std::lower_bound(entity_names.begin(), entity_names.end(), name) - entity_names.begin());
    };
    auto relation_id = [&](const std::string& name) {
        return static_cast<int>(
            std::lower_bound(relation_names.begin(), relation_names.end(), name) - relation_names.begin());
    };
    for (size_t row = 0; row < columns[0][0].size(); ++row) {
        data.triples.push_back(entity_id(columns[0][0][row]));
        data.triples.push_back(data.num_entities + relation_id(columns[0][1][row]));
        data.triples.push_back(entity_id(columns[0][2][row]));
    }
    return data;
}

// ---- partition: owners, boundary replicas, mapping tables, edge pools ----

// Host arrays indexed by random local rows (tens of millions on Freebase) miss the TLB on every
// access with 4 KiB pages; transparent huge pages are madvise-only here.
template <typename T>
struct HugePageAllocator {
    using value_type = T;
    static constexpr size_t kHuge = size_t{1} << 21;
    HugePageAllocator() = default;
    template <typename U>
    HugePageAllocator(const HugePageAllocator<U>&) {}
    T* allocate(size_t n) {
        size_t bytes = n * sizeof(T);
        if (bytes < kHuge) {
            return static_cast<T*>(::operator new(bytes));
        }
        size_t rounded = (bytes + kHuge - 1) / kHuge * kHuge;
        void* memory = std::aligned_alloc(kHuge, rounded);
        if (memory == nullptr) {
            throw std::bad_alloc();
        }
        madvise(memory, rounded, MADV_HUGEPAGE);
        return static_cast<T*>(memory);
    }
    void deallocate(T* memory, size_t n) {
        if (n * sizeof(T) < kHuge) {
            ::operator delete(memory);
        } else {
            std::free(memory);
        }
    }
};
template <typename T, typename U>
bool operator==(const HugePageAllocator<T>&, const HugePageAllocator<U>&) {
    return true;
}
template <typename T, typename U>
bool operator!=(const HugePageAllocator<T>&, const HugePageAllocator<U>&) {
    return false;
}
template <typename T>
using HugeVector = std::vector<T, HugePageAllocator<T>>;

// --intimate: local rows of relation r in rows[offsets[r], offsets[r+1]), ascending.
struct RelationCandidates {
    std::vector<size_t> offsets;
    HugeVector<int> rows;
};

struct Partition {
    int owned = 0;     // local rows [0, owned)
    int visible = 0;   // owned + replicas: local rows [0, visible), negatives are drawn here
    int rows = 0;      // visible + relations
    std::vector<int> local_to_global;
    std::vector<int> global_to_local;  // -1: not on this GPU
    std::vector<uint32_t> grad_mask;
    // Local triples by corrupted side: full (intra), tail half (owns h), head half (owns t).
    HugeVector<int> pool[3];
    // --walk: visit weight of each pool triple (walk count + 1), until build_walk_plan.
    HugeVector<float> pool_weight[3];
    // Replicas of owned row i on peers: (peer, peer-local row) in [rep_offsets[i], rep_offsets[i+1]).
    HugeVector<int> rep_offsets;
    HugeVector<int> rep_peer;
    HugeVector<int> rep_row;
    // Replica row owned + i: owner GPU and its local row there.
    HugeVector<int> replica_owner;
    HugeVector<int> replica_src;
    // Replica row owned + i changed on its owner since it was last refreshed here.
    HugeVector<char> dirty;
    // --intimate: per relation, the visible entities seen as its tail ([0]) / head ([1]).
    RelationCandidates candidates[2];
    // --hop-neg: per visible entity, other visible entities within H hops on the train undirected graph.
    RelationCandidates hop;
};

constexpr int kPoolSides[3] = {kSideBoth, kSideTail, kSideHead};

// walk_counts: per training triple (empty: no --walk).
std::vector<Partition> build_partitions(
    const Dataset& data, const std::vector<int>& part, int P, const std::vector<uint32_t>& walk_counts) {
    int E = data.num_entities;
    int R = data.num_relations;
    int total = E + R;
    std::vector<Partition> parts(P);
    // replica[p][e]: entity e (owned elsewhere) is adjacent to an entity owned by p.
    std::vector<std::vector<char>> replica(P, std::vector<char>(E, 0));
    size_t train = data.triples.size() / 3;
    for (size_t i = 0; i < train; ++i) {
        int h = data.triples[i * 3];
        int t = data.triples[i * 3 + 2];
        if (part[h] != part[t]) {
            replica[part[h]][t] = 1;
            replica[part[t]][h] = 1;
        }
    }
    for (int p = 0; p < P; ++p) {
        Partition& g = parts[p];
        for (int e = 0; e < E; ++e) {
            if (part[e] == p) {
                g.local_to_global.push_back(e);
            }
        }
        g.owned = static_cast<int>(g.local_to_global.size());
        for (int e = 0; e < E; ++e) {
            if (replica[p][e]) {
                g.local_to_global.push_back(e);
            }
        }
        g.visible = static_cast<int>(g.local_to_global.size());
        for (int r = 0; r < R; ++r) {
            g.local_to_global.push_back(E + r);
        }
        g.rows = static_cast<int>(g.local_to_global.size());
        g.global_to_local.assign(total, -1);
        for (int local = 0; local < g.rows; ++local) {
            g.global_to_local[g.local_to_global[local]] = local;
        }
        g.grad_mask.assign((g.rows + 31) / 32, 0u);
        for (int local = 0; local < g.rows; ++local) {
            if (local < g.owned || local >= g.visible) {
                g.grad_mask[local >> 5] |= 1u << (local & 31);
            }
        }
    }
    for (size_t i = 0; i < train; ++i) {
        int h = data.triples[i * 3];
        int r = data.triples[i * 3 + 1];
        int t = data.triples[i * 3 + 2];
        int ph = part[h];
        int pt = part[t];
        auto put = [&](int p, int pool) {
            const std::vector<int>& g2l = parts[p].global_to_local;
            parts[p].pool[pool].push_back(g2l[h]);
            parts[p].pool[pool].push_back(g2l[r]);
            parts[p].pool[pool].push_back(g2l[t]);
            if (!walk_counts.empty()) {
                parts[p].pool_weight[pool].push_back(static_cast<float>(walk_counts[i]) + 1.0f);
            }
        };
        if (ph == pt) {
            put(ph, 0);
        } else {
            put(ph, 1);
            put(pt, 2);
        }
    }
    for (int p = 0; p < P; ++p) {
        Partition& g = parts[p];
        g.rep_offsets.assign(g.owned + 1, 0);
        for (int local = 0; local < g.owned; ++local) {
            int e = g.local_to_global[local];
            for (int q = 0; q < P; ++q) {
                if (q != p && replica[q][e]) {
                    g.rep_peer.push_back(q);
                    g.rep_row.push_back(parts[q].global_to_local[e]);
                }
            }
            g.rep_offsets[local + 1] = static_cast<int>(g.rep_peer.size());
        }
        for (int local = g.owned; local < g.visible; ++local) {
            int e = g.local_to_global[local];
            g.replica_owner.push_back(part[e]);
            g.replica_src.push_back(parts[part[e]].global_to_local[e]);
        }
        g.dirty.assign(g.visible - g.owned, 0);
    }
    return parts;
}

// --intimate: for every relation, the entities visible on g that are a tail (side 0) / head
// (side 1) of that relation anywhere in the training set, not only in g's own edges.
void build_relation_candidates(const Dataset& data, Partition& g) {
    int E = data.num_entities;
    int R = data.num_relations;
    size_t train = data.triples.size() / 3;
    for (int side = 0; side < 2; ++side) {
        RelationCandidates& c = g.candidates[side];
        int column = side == 0 ? 2 : 0;
        auto local_of = [&](size_t i) {
            int e = g.global_to_local[data.triples[i * 3 + column]];
            return e < g.visible ? e : -1;
        };
        c.offsets.assign(static_cast<size_t>(R) + 1, 0);
        for (size_t i = 0; i < train; ++i) {
            if (local_of(i) >= 0) {
                ++c.offsets[data.triples[i * 3 + 1] - E + 1];
            }
        }
        for (int r = 0; r < R; ++r) {
            c.offsets[r + 1] += c.offsets[r];
        }
        c.rows.resize(c.offsets[R]);
        std::vector<size_t> cursor(c.offsets.begin(), c.offsets.end() - 1);
        for (size_t i = 0; i < train; ++i) {
            int e = local_of(i);
            if (e >= 0) {
                c.rows[cursor[data.triples[i * 3 + 1] - E]++] = e;
            }
        }
        std::vector<size_t> unique_count(R);
#pragma omp parallel for schedule(dynamic)
        for (int r = 0; r < R; ++r) {
            int* begin = c.rows.data() + c.offsets[r];
            int* end = c.rows.data() + c.offsets[r + 1];
            std::sort(begin, end);
            unique_count[r] = static_cast<size_t>(std::unique(begin, end) - begin);
        }
        size_t out = 0;
        for (int r = 0; r < R; ++r) {
            size_t begin = c.offsets[r];
            c.offsets[r] = out;
            std::memmove(c.rows.data() + out, c.rows.data() + begin, unique_count[r] * sizeof(int));
            out += unique_count[r];
        }
        c.offsets[R] = out;
        c.rows.resize(out);
        c.rows.shrink_to_fit();
    }
}

// --hop-neg: undirected train edges with both ends visible on g; for each visible entity, the
// other visible entities within H hops (self excluded). Empty neighborhood => sample_local falls
// back to uniform over visible rows.
void build_hop_neighborhoods(const Dataset& data, Partition& g, int H) {
    int V = g.visible;
    std::vector<std::vector<int>> adj(static_cast<size_t>(V));
    size_t train = data.triples.size() / 3;
    for (size_t i = 0; i < train; ++i) {
        int lh = g.global_to_local[data.triples[i * 3]];
        int lt = g.global_to_local[data.triples[i * 3 + 2]];
        if (lh >= 0 && lh < V && lt >= 0 && lt < V && lh != lt) {
            adj[static_cast<size_t>(lh)].push_back(lt);
            adj[static_cast<size_t>(lt)].push_back(lh);
        }
    }
#pragma omp parallel for schedule(static)
    for (int e = 0; e < V; ++e) {
        auto& row = adj[static_cast<size_t>(e)];
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    }
    std::vector<std::vector<int>> neigh(static_cast<size_t>(V));
#pragma omp parallel
    {
        std::vector<int> dist(static_cast<size_t>(V), -1);
        std::vector<int> queue;
        std::vector<int> seen;
#pragma omp for schedule(dynamic, 32)
        for (int s = 0; s < V; ++s) {
            queue.clear();
            seen.clear();
            dist[static_cast<size_t>(s)] = 0;
            queue.push_back(s);
            seen.push_back(s);
            for (size_t qi = 0; qi < queue.size(); ++qi) {
                int u = queue[qi];
                if (dist[static_cast<size_t>(u)] >= H) {
                    continue;
                }
                for (int v : adj[static_cast<size_t>(u)]) {
                    if (dist[static_cast<size_t>(v)] < 0) {
                        dist[static_cast<size_t>(v)] = dist[static_cast<size_t>(u)] + 1;
                        queue.push_back(v);
                        seen.push_back(v);
                    }
                }
            }
            auto& out = neigh[static_cast<size_t>(s)];
            out.reserve(seen.size() > 0 ? seen.size() - 1 : 0);
            for (int v : seen) {
                if (v != s) {
                    out.push_back(v);
                }
                dist[static_cast<size_t>(v)] = -1;
            }
        }
    }
    RelationCandidates& hop = g.hop;
    hop.offsets.assign(static_cast<size_t>(V) + 1, 0);
    for (int e = 0; e < V; ++e) {
        hop.offsets[static_cast<size_t>(e) + 1] = hop.offsets[static_cast<size_t>(e)] + neigh[static_cast<size_t>(e)].size();
    }
    hop.rows.resize(hop.offsets[static_cast<size_t>(V)]);
    for (int e = 0; e < V; ++e) {
        if (!neigh[static_cast<size_t>(e)].empty()) {
            std::memcpy(hop.rows.data() + hop.offsets[static_cast<size_t>(e)], neigh[static_cast<size_t>(e)].data(),
                neigh[static_cast<size_t>(e)].size() * sizeof(int));
        }
    }
    hop.rows.shrink_to_fit();
}

// ---- per-epoch schedule: homogeneous chunks of K positives spread over S common steps ----

struct Chunk {
    int pool;
    int begin;  // positive index in the pool
    int count;  // K except the last chunk of a pool
};

// Pools of at least kSerialShuffle triples are shuffled by the GPU's helper team instead of in
// schedule_epoch: every triple goes to a uniformly random one of kShuffleBuckets buckets (input
// block b draws with its own generator), each bucket is shuffled on its own and the buckets are
// concatenated, which is a uniform permutation. Blocks and buckets are fixed and their seeds come
// from the GPU's generator, so the result does not depend on the number of helpers.
constexpr int kSerialShuffle = 1 << 22;
constexpr int kShuffleBuckets = 64;

struct PoolShuffle {
    HugeVector<int> temp;
    HugeVector<uint8_t> bucket;
    std::vector<uint64_t> seeds;     // block generators, then bucket generators
    std::vector<long long> counts;   // [block * kShuffleBuckets + bucket]
    std::vector<long long> offsets;  // [bucket * kShuffleBuckets + block]: output position
};

// Fisher-Yates over the 3-int rows [begin, end): for i = end-1 down to begin+1 swap rows i and
// draw(i). The draws are made kAhead rows early, in the same order, so the rows can be prefetched.
template <typename Draw>
void shuffle_rows(int* base, long long begin, long long end, Draw&& draw) {
    constexpr int kAhead = 8;
    long long ahead[kAhead];
    long long next = end - 1;
    auto draw_next = [&]() {
        long long j = draw(next);
        ahead[next % kAhead] = j;
        __builtin_prefetch(base + j * 3, 1);
        --next;
    };
    for (int a = 0; a < kAhead && next > begin; ++a) {
        draw_next();
    }
    for (long long i = end - 1; i > begin; --i) {
        long long j = ahead[i % kAhead];
        if (next > begin) {
            draw_next();
        }
        std::swap_ranges(base + i * 3, base + i * 3 + 3, base + j * 3);
    }
}

bool shuffled_by_team(const HugeVector<int>& triples) {
    return triples.size() / 3 >= static_cast<size_t>(kSerialShuffle);
}

// Helper t of T; every helper of the whole OpenMP team runs it (it contains team barriers).
void shuffle_pool(HugeVector<int>& triples, PoolShuffle& s, std::mt19937& rng, int t, int T) {
    constexpr int B = kShuffleBuckets;
    bool active = shuffled_by_team(triples);
    long long count = static_cast<long long>(triples.size() / 3);
    auto block_begin = [&](int block) { return count * block / B; };
    if (active && t == 0) {
        s.seeds.resize(2 * B);
        for (uint64_t& seed : s.seeds) {
            seed = (static_cast<uint64_t>(rng()) << 32) | rng();
        }
        s.bucket.resize(count);
        s.temp.resize(triples.size());
        s.counts.assign(B * B, 0);
        s.offsets.assign(B * B, 0);
    }
#pragma omp barrier
    for (int block = t; active && block < B; block += T) {
        std::mt19937_64 generator(s.seeds[block]);
        long long* counts = s.counts.data() + static_cast<size_t>(block) * B;
        for (long long i = block_begin(block); i < block_begin(block + 1); ++i) {
            int k = static_cast<int>(generator() >> 58);  // top 6 bits: uniform over 64 buckets
            s.bucket[i] = static_cast<uint8_t>(k);
            ++counts[k];
        }
    }
#pragma omp barrier
    if (active && t == 0) {
        long long running = 0;
        for (int k = 0; k < B; ++k) {
            for (int block = 0; block < B; ++block) {
                s.offsets[k * B + block] = running;
                running += s.counts[block * B + k];
            }
        }
    }
#pragma omp barrier
    for (int block = t; active && block < B; block += T) {
        long long cursor[B];
        for (int k = 0; k < B; ++k) {
            cursor[k] = s.offsets[k * B + block];
        }
        for (long long i = block_begin(block); i < block_begin(block + 1); ++i) {
            long long out = cursor[s.bucket[i]]++;
            std::memcpy(s.temp.data() + out * 3, triples.data() + i * 3, 3 * sizeof(int));
        }
    }
#pragma omp barrier
    for (int k = t; active && k < B; k += T) {
        long long begin = s.offsets[k * B];
        long long end = k + 1 < B ? s.offsets[(k + 1) * B] : count;
        std::mt19937_64 generator(s.seeds[B + k]);
        shuffle_rows(s.temp.data(), begin, end,
            [&](long long i) { return std::uniform_int_distribution<long long>(begin, i)(generator); });
    }
#pragma omp barrier
    if (active && t == 0) {
        triples.swap(s.temp);
    }
}

// Shuffles every pool (unless shuffled_by_team), cuts it into chunks and spreads its side-units
// (full chunk = 2, half chunk = 1; half chunks fill odd slots) evenly over the `steps` common
// steps, so every step of a GPU carries the same work and the per-step barrier waits for nobody
// (with balanced partitions every GPU then has the same units per step). The partial chunks end
// the lightest steps.
std::vector<std::vector<Chunk>> schedule_epoch(Partition& g, int K, int steps, std::mt19937& rng) {
    std::vector<Chunk> full;
    std::vector<Chunk> half;
    std::vector<Chunk> partial;
    for (int pool = 0; pool < 3; ++pool) {
        HugeVector<int>& triples = g.pool[pool];
        int count = static_cast<int>(triples.size() / 3);
        if (!shuffled_by_team(triples)) {
            shuffle_rows(triples.data(), 0, count, [&](long long i) {
                return std::uniform_int_distribution<int>(0, static_cast<int>(i))(rng);
            });
        }
        for (int begin = 0; begin < count; begin += K) {
            Chunk c{pool, begin, std::min(K, count - begin)};
            (c.count < K ? partial : pool == 0 ? full : half).push_back(c);
        }
    }
    std::shuffle(full.begin(), full.end(), rng);
    std::shuffle(half.begin(), half.end(), rng);
    std::vector<std::vector<Chunk>> plan(steps);
    size_t nf = 0;
    size_t nh = 0;
    long long total = static_cast<long long>(2 * full.size() + half.size());
    long long taken = 0;
    for (int s = 0; s < steps; ++s) {
        // Cumulative target: the pool's units spread evenly, so a GPU whose partition was given less
        // (or more) work by the cost-aware partitioner runs proportionally lighter (heavier) steps.
        long long left = total * (s + 1) / steps - taken;
        while (left > 0 && (nf < full.size() || nh < half.size())) {
            // Mix both kinds in proportion to what remains; an odd last slot needs a half chunk.
            size_t full_units = 2 * (full.size() - nf);
            size_t half_units = half.size() - nh;
            bool take_full = nf < full.size() && left >= 2 &&
                (nh >= half.size() ||
                    std::uniform_int_distribution<size_t>(0, full_units + half_units - 1)(rng) < full_units);
            if (take_full) {
                plan[s].push_back(full[nf++]);
                left -= 2;
                taken += 2;
            } else if (nh < half.size()) {
                plan[s].push_back(half[nh++]);
                left -= 1;
                taken += 1;
            } else {
                break;
            }
        }
    }
    while (nf < full.size()) {
        plan[steps - 1].push_back(full[nf++]);
    }
    while (nh < half.size()) {
        plan[steps - 1].push_back(half[nh++]);
    }
    // Each partial chunk ends the lightest step that has none yet (latest first among equals).
    std::vector<int> units(steps, 0);
    for (int s = 0; s < steps; ++s) {
        for (const Chunk& c : plan[s]) {
            units[s] += c.pool == 0 ? 2 : 1;
        }
    }
    for (const Chunk& c : partial) {
        int best = -1;
        for (int s = steps - 1; s >= 0; --s) {
            if (units[s] >= 0 && (best < 0 || units[s] < units[best])) {
                best = s;
            }
        }
        if (best < 0) {
            best = steps - 1;  // more partial chunks than steps: sample_local reports it
        }
        plan[best].push_back(c);
        units[best] = -1;
    }
    return plan;
}

int pool_units(const Partition& g, int K) {
    int units = 0;
    for (int pool = 0; pool < 3; ++pool) {
        int chunks = chunk_count(static_cast<int>(g.pool[pool].size() / 3), K);
        units += chunks * (pool == 0 ? 2 : 1);
    }
    return units;
}

// ---- --walk: batches drawn by random-walk visit probability ----

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Directed walks over the whole training graph (h -> t): `starts` walks, each starting at a node
// drawn proportionally to its out-degree and leaving it by a uniform out-edge (i.e. a uniform
// random triple), then up to length - 1 further uniform out-edges, stopping early at a node
// without out-edges. Returns how often each triple was traversed. Walk w has its own generator,
// so the counts do not depend on the number of threads.
std::vector<uint32_t> random_walk_counts(const Dataset& data, long long starts, int length, uint64_t seed) {
    int E = data.num_entities;
    long long train = static_cast<long long>(data.triples.size() / 3);
    std::vector<long long> offsets(static_cast<size_t>(E) + 1, 0);
    for (long long i = 0; i < train; ++i) {
        ++offsets[data.triples[i * 3] + 1];
    }
    for (int e = 0; e < E; ++e) {
        offsets[e + 1] += offsets[e];
    }
    std::vector<int> out(train);
    {
        std::vector<long long> cursor(offsets.begin(), offsets.end() - 1);
        for (long long i = 0; i < train; ++i) {
            out[cursor[data.triples[i * 3]]++] = static_cast<int>(i);
        }
    }
    std::vector<uint32_t> counts(train, 0);
#pragma omp parallel for schedule(dynamic, 4096)
    for (long long w = 0; w < starts; ++w) {
        uint64_t state = seed ^ (static_cast<uint64_t>(w) * 0xD1B54A32D192ED03ull);
        long long triple = static_cast<long long>(splitmix64(state) % static_cast<uint64_t>(train));
        for (int step = 0;; ++step) {
#pragma omp atomic
            ++counts[triple];
            if (step + 1 == length) {
                break;
            }
            int node = data.triples[triple * 3 + 2];
            long long degree = offsets[node + 1] - offsets[node];
            if (degree == 0) {
                break;
            }
            triple = out[offsets[node] + static_cast<long long>(splitmix64(state) % static_cast<uint64_t>(degree))];
        }
    }
    return counts;
}

// Per partition: every pool sorted by visit weight (descending, ties in random order: most triples
// weigh 1 and would otherwise stay in file order), cut into chunks of C positives;
// the three pools' chunks are merged by rank (weight of their first triple) and packed in that
// order into consecutive blocks of units_per_step side-units (batch_size full-edge equivalents).
// A pool's last, partial chunk closes its block (a step holds at most one partial chunk, at its
// end). Block probability = its weight / the partition's total weight, a half edge weighing half.
struct WalkPlan {
    std::vector<std::vector<Chunk>> blocks;
    std::vector<double> cdf;  // cumulative block probabilities
};

WalkPlan build_walk_plan(Partition& g, int C, int units_per_step, uint64_t seed) {
    std::mt19937_64 rng(seed);
    struct Ranked {
        float key;
        double weight;
        Chunk chunk;
    };
    std::vector<Ranked> chunks;
    double total = 0.0;
    for (int pool = 0; pool < 3; ++pool) {
        HugeVector<int>& triples = g.pool[pool];
        HugeVector<float>& weights = g.pool_weight[pool];
        int count = static_cast<int>(weights.size());
        std::vector<int> order(count);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return weights[a] > weights[b]; });
        HugeVector<int> sorted(triples.size());
        HugeVector<float> sorted_weights(count);
        for (int i = 0; i < count; ++i) {
            std::memcpy(sorted.data() + static_cast<size_t>(i) * 3, triples.data() + static_cast<size_t>(order[i]) * 3,
                3 * sizeof(int));
            sorted_weights[i] = weights[order[i]];
        }
        triples.swap(sorted);
        double scale = pool == 0 ? 1.0 : 0.5;
        for (int begin = 0; begin < count; begin += C) {
            Chunk c{pool, begin, std::min(C, count - begin)};
            double weight = 0.0;
            for (int i = begin; i < begin + c.count; ++i) {
                weight += sorted_weights[i];
            }
            chunks.push_back({sorted_weights[begin], weight * scale, c});
            total += weight * scale;
        }
        HugeVector<float>().swap(weights);
    }
    std::stable_sort(chunks.begin(), chunks.end(), [](const Ranked& a, const Ranked& b) { return a.key > b.key; });
    WalkPlan plan;
    std::vector<double> probability;
    int units = 0;
    double weight = 0.0;
    for (const Ranked& r : chunks) {
        if (units == 0) {
            plan.blocks.emplace_back();
        }
        plan.blocks.back().push_back(r.chunk);
        units += r.chunk.pool == 0 ? 2 : 1;
        weight += r.weight;
        if (units >= units_per_step || r.chunk.count < C) {
            probability.push_back(weight / total);
            units = 0;
            weight = 0.0;
        }
    }
    if (units > 0) {
        probability.push_back(weight / total);
    }
    double running = 0.0;
    for (double p : probability) {
        running += p;
        plan.cdf.push_back(running);
    }
    return plan;
}

// One block per step, drawn with replacement by block probability.
std::vector<std::vector<Chunk>> walk_schedule(const WalkPlan& plan, int steps, std::mt19937& rng) {
    std::uniform_real_distribution<double> uniform(0.0, plan.cdf.back());
    std::vector<std::vector<Chunk>> schedule(steps);
    for (int s = 0; s < steps; ++s) {
        size_t b = std::upper_bound(plan.cdf.begin(), plan.cdf.end(), uniform(rng)) - plan.cdf.begin();
        schedule[s] = plan.blocks[std::min(b, plan.blocks.size() - 1)];
    }
    return schedule;
}

// ---- pinned host batch, copied with one H2D:
// [pos 3cap | neg negcap (independent: tail negcap, head negcap) | sides chunks | ent rows | ent offsets | ent entries |
//  rel rows | rel offsets | rel entries]
// followed by the add order (plan rows to push first) and the replica push triples
// (src, dst, peer), uploaded separately once the next step is known.

struct BatchBuffer {
    int* host = nullptr;
    int* device = nullptr;
    size_t neg_offset = 0, sides_offset = 0;
    size_t ent_rows_offset = 0, ent_offsets_offset = 0, ent_entries_offset = 0;
    size_t rel_rows_offset = 0, rel_offsets_offset = 0, rel_entries_offset = 0;
    size_t order_offset = 0, push_offset = 0, ints = 0;
    int count = 0;
    int ent_rows = 0;
    int rel_slots = 0;
    int push_count = 0;
    int push_rows = 0;  // order[0, push_rows): plan rows that are pushed after this step
    cudaEvent_t copied{};       // batch H2D done: host side may be rewritten, kernels may read
    cudaEvent_t push_copied{};  // push list H2D done
    cudaEvent_t consumed{};     // last kernel reading the device side done: next H2D may start
};

// neg_regions: 1 (shared) or 2 (independent: tail then head negatives).
size_t batch_max_rows(const GradLayout& layout, int neg_regions) {
    return 3 * static_cast<size_t>(layout.capacity) + static_cast<size_t>(neg_regions) * layout.neg_capacity;
}

void batch_buffer_create(BatchBuffer& b, const GradLayout& layout, int neg_regions, int relations, size_t max_pushes) {
    size_t cap = layout.capacity;
    size_t negcap = layout.neg_capacity;
    size_t max_rows = batch_max_rows(layout, neg_regions);
    b.neg_offset = 3 * cap;
    b.sides_offset = b.neg_offset + neg_regions * negcap;
    b.ent_rows_offset = b.sides_offset + negcap;
    b.ent_offsets_offset = b.ent_rows_offset + max_rows;
    b.ent_entries_offset = b.ent_offsets_offset + max_rows + 1;
    b.rel_rows_offset = b.ent_entries_offset + 7 * cap + 2 * negcap;
    b.rel_offsets_offset = b.rel_rows_offset + relations;
    b.rel_entries_offset = b.rel_offsets_offset + relations + 1;
    b.order_offset = b.rel_entries_offset + 3 * cap;
    b.push_offset = b.order_offset + max_rows;
    b.ints = b.push_offset + 3 * std::max<size_t>(max_pushes, 1);
    check_cuda(cudaMallocHost(&b.host, b.ints * sizeof(int)), "pinned batch");
    check_cuda(cudaMalloc(&b.device, b.ints * sizeof(int)), "device batch");
    check_cuda(cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming), "event");
    check_cuda(cudaEventCreateWithFlags(&b.push_copied, cudaEventDisableTiming), "event");
    check_cuda(cudaEventCreateWithFlags(&b.consumed, cudaEventDisableTiming), "event");
}

// Distance (in loop iterations) of the software prefetches on randomly indexed host tables.
constexpr int kPrefetchAhead = 16;

// Reusable spinning barrier for the few launch threads (one per GPU), which meet once per step
// inside an OpenMP region whose other threads do unrelated work.
struct SpinBarrier {
    explicit SpinBarrier(int n) : n(n) {}
    void wait() {
        int gen = generation.load(std::memory_order_acquire);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
            arrived.store(0, std::memory_order_relaxed);
            generation.store(gen + 1, std::memory_order_release);
            return;
        }
        while (generation.load(std::memory_order_acquire) == gen) {
            __builtin_ia32_pause();
        }
    }
    int n;
    std::atomic<int> arrived{0};
    std::atomic<int> generation{0};
};

// ScatterPlanBuilder whose lookup is split in two phases with a barrier between them, so the batch
// is scanned once rather than once per part: scan(t) walks segment t of the positives and of the
// shared negatives and buckets each (row, entry) by owner part; replay(t) walks part t's buckets
// in serial order (positive segments 0..T-1, then negative segments 0..T-1). Parts, rows, counts
// and pairs come out exactly as with lookup(t). Independent negatives fall back to lookup(t) in
// replay.
struct SegmentedPlanBuilder : ScatterPlanBuilder {
    struct alignas(64) Segment {
        std::vector<std::vector<int>> pos, neg;  // per owner part: (row, entry) pairs
    };
    std::vector<Segment> segments;

    void collect(const int* pos, const int* neg_ids, const int* chunk_sides, int count, int neg_size,
        const GradLayout& layout, int neg_per_pos = 0, const int* neg_head_ids = nullptr) {
        ScatterPlanBuilder::collect(pos, neg_ids, chunk_sides, count, neg_size, layout, neg_per_pos, neg_head_ids);
        segments.resize(threads);
        for (Segment& s : segments) {
            s.pos.resize(threads);
            s.neg.resize(threads);
        }
    }

    void scan(int t) {
        const Input& in = input;
        if (in.neg_per_pos > 0) {
            return;
        }
        const GradLayout& layout = in.layout;
        int mask = threads - 1;
        Segment& seg = segments[t];
        for (int o = 0; o < threads; ++o) {
            seg.pos[o].clear();
            seg.neg[o].clear();
        }
        auto sides_of = [&](int chunk) { return in.chunk_sides == nullptr ? kSideBoth : in.chunk_sides[chunk]; };
        auto put = [&](std::vector<std::vector<int>>& bucket, int row, int grad_row, bool negate) {
            std::vector<int>& b = bucket[row & mask];
            b.push_back(row);
            b.push_back((grad_row << 1) | (negate ? 1 : 0));
        };
        int begin = static_cast<int>(1LL * in.count * t / threads);
        int end = static_cast<int>(1LL * in.count * (t + 1) / threads);
        for (int i = begin; i < end; ++i) {
            int h = in.pos[i * 3];
            int r = in.pos[i * 3 + 1];
            int tail = in.pos[i * 3 + 2];
            int sides = sides_of(i / in.neg_size);
            put(seg.pos, h, layout.pos(i), true);
            put(seg.pos, r, layout.pos(i), true);
            put(seg.pos, tail, layout.pos(i), false);
            if (sides & kSideTail) {
                put(seg.pos, h, layout.left_tail(i), false);
                put(seg.pos, r, layout.left_tail(i), false);
            }
            if (sides & kSideHead) {
                put(seg.pos, r, layout.left_head(i), false);
                put(seg.pos, tail, layout.left_head(i), true);
            }
        }
        int negs = chunk_count(in.count, in.neg_size) * in.neg_size;
        begin = static_cast<int>(1LL * negs * t / threads);
        end = static_cast<int>(1LL * negs * (t + 1) / threads);
        for (int j = begin; j < end; ++j) {
            int sides = sides_of(j / in.neg_size);
            if (sides & kSideTail) {
                put(seg.neg, in.neg_ids[j], layout.right_tail(j), true);
            }
            if (sides & kSideHead) {
                put(seg.neg, in.neg_ids[j], layout.right_head(j), false);
            }
        }
    }

    void replay(int t, int* slot_of_row) {
        if (input.neg_per_pos > 0) {
            lookup(t, slot_of_row);
            return;
        }
        std::vector<int>& mine = parts[t].rows;
        std::vector<int>& counts = parts[t].counts;
        std::vector<int>& found = parts[t].pairs;
        mine.clear();
        counts.clear();
        found.clear();
        auto run = [&](const std::vector<int>& bucket) {
            for (size_t k = 0; k < bucket.size(); k += 2) {
                if (k + 2 * kPrefetchAhead < bucket.size()) {
                    __builtin_prefetch(&slot_of_row[bucket[k + 2 * kPrefetchAhead]], 1);
                }
                int row = bucket[k];
                int slot = slot_of_row[row];
                if (slot < 0) {
                    slot = static_cast<int>(mine.size());
                    slot_of_row[row] = slot;
                    mine.push_back(row);
                    counts.push_back(0);
                }
                ++counts[slot];
                found.push_back(slot);
                found.push_back(bucket[k + 1]);
            }
        };
        for (int s = 0; s < threads; ++s) {
            run(segments[s].pos[t]);
        }
        for (int s = 0; s < threads; ++s) {
            run(segments[s].neg[t]);
        }
    }
};

struct HostState {
    std::mt19937 rng;
    HugeVector<int> slot_of_row;
    std::vector<int> rel_slot;  // relation -> plan slot of this batch, -1 if untouched
    std::vector<char> rel_nonempty;  // this step's union slots: 1 if this GPU has entries
    std::vector<int> rel_src;        // this step's union slots: plan row of the relation, -1 if untouched
    std::vector<int> rows, offsets, entries;
    SegmentedPlanBuilder planner;
    HugeVector<int> plan_slot;  // local row -> entity plan row of the current step, -1 if absent
    std::vector<std::vector<int>> peer_push;  // per peer: (src, dst) pairs of the push list
    std::vector<char> pushed;                 // per entity plan row: pushed after this step
    std::vector<std::vector<int>> thread_push;  // per helper thread: (src, dst) pairs found
    int threads = 1;                          // helper threads of this GPU's host work
    std::vector<int> part_rows, part_entries;  // finish_*: entity rows / entries per planner part
    // --vis-hard-every: local (h,r,t) -> (tail ids[kv], head ids[kv]).
    std::unordered_map<unsigned long long, std::pair<std::vector<int>, std::vector<int>>> vis_hard_cache;
};

bool host_triple_set_contains(const std::vector<unsigned long long>& table, unsigned long long key) {
    size_t mask = table.size() - 1;
    for (size_t i = triple_hash(key) & mask;; i = (i + 1) & mask) {
        if (table[i] == key) {
            return true;
        }
        if (table[i] == kTripleSetEmpty) {
            return false;
        }
    }
}

// Global (h, E+r, t) keys of train triples with no inverse support (--orphan-neg).
struct TripleKeyHash {
    size_t operator()(const std::array<int, 3>& x) const {
        size_t h = static_cast<size_t>(static_cast<unsigned>(x[0]));
        h ^= static_cast<size_t>(static_cast<unsigned>(x[1])) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(static_cast<unsigned>(x[2])) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};
using OrphanTripleSet = std::unordered_set<std::array<int, 3>, TripleKeyHash>;

// Negatives of one step: neg_size of them, of which the last deg_neg are drawn by degree.
struct NegSampling {
    int chunk;      // positives per chunk (shared: = neg_size)
    int neg_size;   // shared: per chunk; independent / bern: per positive
    int deg_neg;
    bool independent;
    bool bern;      // one entity id, staged once, corrupts both sides
    bool bernoulli = false;  // TransH/OpenKE: each j corrupts only one side by p_head[r]
    const std::vector<unsigned long long>* known = nullptr;  // independent / bern + --filter: resample known triples
    bool intimate = false;  // independent: non-degree part from Partition::candidates (unless mix_* set)
    int mix_uniform = -1;   // --uniformixinti: [0, mix_uniform) uniform; -1 = off
    int mix_intimate = 0;   // --uniformixinti: [mix_uniform, mix_uniform+mix_intimate) intimate
    int hop_neg = 0;        // --hop-neg H: sample in g.hop of the replaced entity (0 = off)
    int orphan_neg = 0;     // --orphan-neg B: non-orphans use B slots; orphans use neg_size (0 = off)
    int vis_hard = 0;       // --vis-hard kv: [0,kv) filled later from GPU nearest visible; intimate in [kv,K)
    const OrphanTripleSet* orphans = nullptr;  // train triples lacking inverse support
    const std::vector<float>* bernoulli_p_head = nullptr;  // size R; P(corrupt head | r)
    int num_entities = 0;  // local relation row -> global id via local_to_global[r] - num_entities
};

// Positives, negatives (uniform over owned + replica rows) and the plan's contributions; the team
// then runs hs.planner.lookup / allocate / fill and finish_*. Shared: neg = (chunks, K), one set per
// chunk for both sides. Independent: neg = [tail (count, B) | head (count, B)] at stride negcap,
// each excluding the entity it replaces and, with known, redrawn up to kResampleTries times while
// the corrupted triple is a training triple (the GPU filter still drops what remains). bern stores
// one entity e (e != h) per slot, used for both (e, r, t) and (h, r, e); with known, e is redrawn
// while either enabled corruption is a training triple. intimate:
// the uniform negatives of a side come from that side's candidates of the positive's relation
// (uniform over all visible rows when the replaced entity is the only candidate). hop-neg:
// every negative of a side is drawn from the replaced entity's H-hop neighborhood on g
// (uniform over all visible rows when that neighborhood is empty). orphan-neg: orphans keep all
// K slots; non-orphans sample only the first B and set the rest to the replaced entity so
// scores_kernel yields 0 (eh==head / et==tail). bernoulli: each j flips a coin with
// bernoulli_p_head[r] to corrupt only head or only tail; the idle side is the replaced entity.
// bilateral_grad (--edge full-grad): host scatter plan includes both sides even when the
// pool chunk is Tail-only or Head-only; kernels still get chunk_sides=nullptr via launch_step.
void sample_local(Partition& g, const std::vector<Chunk>& chunks, const NegSampling& ns, const GradLayout& layout,
    HostState& hs, BatchBuffer& b, bool bilateral_grad = false) {
    int K = ns.neg_size;
    int deg_neg = ns.deg_neg;
    int* pos = b.host;
    int* neg = b.host + b.neg_offset;
    int* sides = b.host + b.sides_offset;
    std::uniform_int_distribution<int> entity(0, g.visible - 1);
    int count = 0;
    for (size_t c = 0; c < chunks.size(); ++c) {
        const Chunk& chunk = chunks[c];
        if (chunk.count < ns.chunk && c + 1 != chunks.size()) {
            std::fprintf(stderr, "partial chunk must end its step (too few steps per epoch)\n");
            std::exit(1);
        }
        std::memcpy(pos + count * 3, g.pool[chunk.pool].data() + static_cast<size_t>(chunk.begin) * 3,
            chunk.count * 3 * sizeof(int));
        sides[c] = kPoolSides[chunk.pool];
        count += chunk.count;
    }
    // The last deg_neg of each chunk's negatives: head or tail of a random positive of the step,
    // i.e. entities drawn by degree (DGL-KE's chunk negatives); the rest uniform.
    std::uniform_int_distribution<int> positive(0, std::max(count, 1) * 2 - 1);
    if (count > layout.capacity) {
        std::fprintf(stderr, "step has %d positives > capacity %d\n", count, layout.capacity);
        std::exit(1);
    }
    int* neg_head = nullptr;
    if (ns.bern) {
        // One e per (positive, j). Uniform on [0, visible); e == h becomes (h+1) % visible
        // (that successor is twice as likely). e == t is allowed; --filter redraws it on a tail side.
        std::uniform_int_distribution<int> entity(0, std::max(g.visible, 1) - 1);
        int base = 0;
        for (size_t c = 0; c < chunks.size(); ++c) {
            int side = sides[c];
            for (int i = 0; i < chunks[c].count; ++i) {
                int row = base + i;
                int h = pos[row * 3];
                int r = pos[row * 3 + 1];
                int t = pos[row * 3 + 2];
                auto draw = [&](int j) {
                    if (j >= K - deg_neg) {
                        int d = positive(hs.rng);
                        return pos[(d >> 1) * 3 + ((d & 1) ? 2 : 0)];
                    }
                    int e = entity(hs.rng);
                    if (e == h && g.visible > 1) {
                        e = (h + 1) % g.visible;
                    }
                    return e;
                };
                for (int j = 0; j < K; ++j) {
                    int e = draw(j);
                    if (ns.known != nullptr) {
                        auto hit = [&](int entity_id) {
                            return ((side & kSideTail) &&
                                       host_triple_set_contains(*ns.known, triple_key(h, r, entity_id))) ||
                                ((side & kSideHead) &&
                                    host_triple_set_contains(*ns.known, triple_key(entity_id, r, t)));
                        };
                        for (int tries = 1; tries < kResampleTries && hit(e); ++tries) {
                            e = draw(j);
                        }
                    }
                    neg[static_cast<size_t>(row) * K + j] = e;
                }
            }
            base += chunks[c].count;
        }
    } else if (!ns.independent) {
        for (size_t c = 0; c < chunks.size(); ++c) {
            for (int j = 0; j < K; ++j) {
                if (j < K - deg_neg) {
                    neg[c * K + j] = entity(hs.rng);
                } else {
                    int draw = positive(hs.rng);
                    neg[c * K + j] = pos[(draw >> 1) * 3 + ((draw & 1) ? 2 : 0)];
                }
            }
        }
    } else {
        neg_head = neg + layout.neg_capacity;
        std::uniform_int_distribution<int> other(0, std::max(g.visible - 2, 0));
        // Candidates of one side without the replaced entity: cand[0, n) minus index skip.
        struct Pool {
            const int* cand = nullptr;  // nullptr: all visible rows
            int n = 0;
            int skip = 0;
        };
        auto pool_of = [&](int side, int r, int replaced) {
            Pool p;
            if (!ns.intimate) {
                return p;
            }
            const RelationCandidates& c = g.candidates[side];
            const int* begin = c.rows.data() + c.offsets[r - g.visible];
            int n = static_cast<int>(c.offsets[r - g.visible + 1] - c.offsets[r - g.visible]);
            if (n >= 2) {
                p.cand = begin;
                p.n = n;
                p.skip = static_cast<int>(std::lower_bound(begin, begin + n, replaced) - begin);
            }
            return p;
        };
        auto draw_uniform = [&](int replaced) {
            int e = other(hs.rng);
            return e >= replaced ? e + 1 : e;
        };
        auto draw_intimate = [&](int replaced, const Pool& p) {
            if (p.cand != nullptr) {
                int x = std::uniform_int_distribution<int>(0, p.n - 2)(hs.rng);
                return p.cand[x >= p.skip ? x + 1 : x];
            }
            return draw_uniform(replaced);
        };
        auto draw_hop = [&](int replaced) {
            size_t begin = g.hop.offsets[static_cast<size_t>(replaced)];
            int n = static_cast<int>(g.hop.offsets[static_cast<size_t>(replaced) + 1] - begin);
            if (n < 1) {
                return draw_uniform(replaced);
            }
            return g.hop.rows[begin + static_cast<size_t>(std::uniform_int_distribution<int>(0, n - 1)(hs.rng))];
        };
        auto draw_degree = [&]() {
            int d = positive(hs.rng);
            return pos[(d >> 1) * 3 + ((d & 1) ? 2 : 0)];
        };
        // --hop-neg: all K from the replaced entity's H-hop neighborhood.
        // --vis-hard kv: [0,kv) placeholder (= replaced; GPU fills nearest visible), [kv,K) intimate.
        // --uniformixinti U I: [0,U) uniform, [U,U+I) intimate, [U+I,K) degree.
        // Otherwise: [0, K-deg_neg) intimate-or-uniform, [K-deg_neg, K) degree.
        auto draw = [&](int j, int replaced, const Pool& p) {
            if (ns.hop_neg > 0) {
                return draw_hop(replaced);
            }
            if (ns.vis_hard > 0) {
                if (j < ns.vis_hard) {
                    return replaced;  // identity until mobius_vis_hard_select patches the host slots
                }
                return draw_intimate(replaced, p);
            }
            if (ns.mix_uniform >= 0) {
                if (j >= ns.mix_uniform + ns.mix_intimate) {
                    return draw_degree();
                }
                if (j >= ns.mix_uniform) {
                    return draw_intimate(replaced, p);
                }
                return draw_uniform(replaced);
            }
            if (j >= K - deg_neg) {
                return draw_degree();
            }
            if (ns.intimate) {
                return draw_intimate(replaced, p);
            }
            return draw_uniform(replaced);
        };
        for (int i = 0; i < count; ++i) {
            int h = pos[i * 3];
            int r = pos[i * 3 + 1];
            int t = pos[i * 3 + 2];
            if (ns.bernoulli) {
                float p_head = 0.5f;
                if (ns.bernoulli_p_head != nullptr && ns.num_entities > 0) {
                    int rid = g.local_to_global[r] - ns.num_entities;
                    if (rid >= 0 && rid < static_cast<int>(ns.bernoulli_p_head->size())) {
                        p_head = (*ns.bernoulli_p_head)[static_cast<size_t>(rid)];
                    }
                }
                std::bernoulli_distribution coin(p_head);
                for (int j = 0; j < K; ++j) {
                    bool corrupt_head = coin(hs.rng);
                    int et = t;
                    int eh = h;
                    if (corrupt_head) {
                        eh = j >= K - deg_neg ? draw_degree() : draw_uniform(h);
                        if (ns.known != nullptr) {
                            for (int tries = 1;
                                 tries < kResampleTries && host_triple_set_contains(*ns.known, triple_key(eh, r, t));
                                 ++tries) {
                                eh = j >= K - deg_neg ? draw_degree() : draw_uniform(h);
                            }
                        }
                    } else {
                        et = j >= K - deg_neg ? draw_degree() : draw_uniform(t);
                        if (ns.known != nullptr) {
                            for (int tries = 1;
                                 tries < kResampleTries && host_triple_set_contains(*ns.known, triple_key(h, r, et));
                                 ++tries) {
                                et = j >= K - deg_neg ? draw_degree() : draw_uniform(t);
                            }
                        }
                    }
                    neg[static_cast<size_t>(i) * K + j] = et;
                    neg_head[static_cast<size_t>(i) * K + j] = eh;
                }
                continue;
            }
            Pool tails = pool_of(0, r, t);
            Pool heads = pool_of(1, r, h);
            int budget = K;
            if (ns.orphan_neg > 0 && ns.orphans != nullptr) {
                std::array<int, 3> key{g.local_to_global[h], g.local_to_global[r], g.local_to_global[t]};
                if (ns.orphans->find(key) == ns.orphans->end()) {
                    budget = ns.orphan_neg;
                }
            }
            for (int j = 0; j < budget; ++j) {
                int et = draw(j, t, tails);
                int eh = draw(j, h, heads);
                // Placeholder vis-hard slots stay as identity; filter redraw is for intimate/etc only.
                if (ns.known != nullptr && !(ns.vis_hard > 0 && j < ns.vis_hard)) {
                    for (int tries = 1; tries < kResampleTries && host_triple_set_contains(*ns.known, triple_key(h, r, et));
                         ++tries) {
                        et = draw(j, t, tails);
                    }
                    for (int tries = 1; tries < kResampleTries && host_triple_set_contains(*ns.known, triple_key(eh, r, t));
                         ++tries) {
                        eh = draw(j, h, heads);
                    }
                }
                neg[static_cast<size_t>(i) * K + j] = et;
                neg_head[static_cast<size_t>(i) * K + j] = eh;
            }
            // Unused slots: identity corruption => scores_kernel writes 0, no gradient.
            for (int j = budget; j < K; ++j) {
                neg[static_cast<size_t>(i) * K + j] = t;
                neg_head[static_cast<size_t>(i) * K + j] = h;
            }
        }
    }
    b.count = count;
    hs.planner.threads = hs.threads;
    // bern: the same id list is the tail corruption and the head corruption.
    // full-grad: nullptr => both sides for every chunk (relation may double-count).
    const int* plan_sides = bilateral_grad ? nullptr : sides;
    hs.planner.collect(pos, neg, plan_sides, count, ns.chunk, layout, (ns.independent || ns.bern) ? K : 0,
        ns.bern ? neg : neg_head);
    hs.part_rows.resize(hs.threads + 1);
    hs.part_entries.resize(hs.threads + 1);
}

// Entity part of the plan into b; relation slots are recorded for prepare_relations. The plan's
// rows are grouped by planner part, so part t handles [row_base[t], row_base[t+1]): finish_count(t)
// for every t, finish_offsets (one thread), finish_copy(t) for every t, with barriers between.
void finish_count(int t, int rel_begin, HostState& hs, std::vector<char>& rel_used) {
    int rows = 0;
    int entries = 0;
    for (int u = hs.planner.row_base[t]; u < hs.planner.row_base[t + 1]; ++u) {
        int row = hs.rows[u];
        if (row >= rel_begin) {
            hs.rel_slot[row - rel_begin] = u;
            rel_used[row - rel_begin] = 1;
            continue;
        }
        ++rows;
        entries += hs.offsets[u + 1] - hs.offsets[u];
    }
    hs.part_rows[t + 1] = rows;
    hs.part_entries[t + 1] = entries;
}

void finish_offsets(HostState& hs, BatchBuffer& b) {
    hs.part_rows[0] = 0;
    hs.part_entries[0] = 0;
    for (int t = 0; t < hs.planner.threads; ++t) {
        hs.part_rows[t + 1] += hs.part_rows[t];
        hs.part_entries[t + 1] += hs.part_entries[t];
    }
    b.ent_rows = hs.part_rows[hs.planner.threads];
    b.host[b.ent_offsets_offset] = 0;
}

void finish_copy(int t, int rel_begin, HostState& hs, BatchBuffer& b) {
    int* ent_rows = b.host + b.ent_rows_offset;
    int* ent_offsets = b.host + b.ent_offsets_offset;
    int* ent_entries = b.host + b.ent_entries_offset;
    int n = hs.part_rows[t];
    int e = hs.part_entries[t];
    for (int u = hs.planner.row_base[t]; u < hs.planner.row_base[t + 1]; ++u) {
        int row = hs.rows[u];
        if (row >= rel_begin) {
            continue;
        }
        for (int k = hs.offsets[u]; k < hs.offsets[u + 1]; ++k) {
            ent_entries[e++] = hs.entries[k];
        }
        ent_rows[n++] = row;
        ent_offsets[n] = e;
    }
}

// Relation part of the plan over the union of relations touched by any GPU this step (same slot
// order on every GPU, so the dense buffers line up for the NCCL sum).
void prepare_relations(const std::vector<int>& union_rel, int rel_begin, HostState& hs, BatchBuffer& b) {
    int* rows = b.host + b.rel_rows_offset;
    int* offsets = b.host + b.rel_offsets_offset;
    int* entries = b.host + b.rel_entries_offset;
    int e = 0;
    offsets[0] = 0;
    hs.rel_nonempty.assign(union_rel.size(), 0);
    for (size_t i = 0; i < union_rel.size(); ++i) {
        int r = union_rel[i];
        rows[i] = rel_begin + r;
        int u = hs.rel_slot[r];
        int before = e;
        if (u >= 0) {
            for (int k = hs.offsets[u]; k < hs.offsets[u + 1]; ++k) {
                entries[e++] = hs.entries[k];
            }
            hs.rel_slot[r] = -1;
        }
        offsets[i + 1] = e;
        hs.rel_nonempty[i] = static_cast<char>(e != before);
    }
    b.rel_slots = static_cast<int>(union_rel.size());
}

// prepare_relations in two phases with a barrier between them: prepare_relations_offsets (one
// thread per GPU) lays out rows / offsets, then prepare_relations_copy(t) for every t copies
// entry range t of T and clears rel_slot for slot range t of T. Same buffer contents.
void prepare_relations_offsets(const std::vector<int>& union_rel, int rel_begin, HostState& hs, BatchBuffer& b) {
    int* rows = b.host + b.rel_rows_offset;
    int* offsets = b.host + b.rel_offsets_offset;
    int n = static_cast<int>(union_rel.size());
    hs.rel_nonempty.assign(n, 0);
    hs.rel_src.resize(n);
    int e = 0;
    offsets[0] = 0;
    for (int i = 0; i < n; ++i) {
        int r = union_rel[i];
        rows[i] = rel_begin + r;
        int u = hs.rel_slot[r];
        hs.rel_src[i] = u;
        int length = u >= 0 ? hs.offsets[u + 1] - hs.offsets[u] : 0;
        e += length;
        offsets[i + 1] = e;
        hs.rel_nonempty[i] = static_cast<char>(length != 0);
    }
    b.rel_slots = n;
}

void prepare_relations_copy(int t, int T, const std::vector<int>& union_rel, HostState& hs, BatchBuffer& b) {
    const int* offsets = b.host + b.rel_offsets_offset;
    int* entries = b.host + b.rel_entries_offset;
    int n = static_cast<int>(union_rel.size());
    int total = offsets[n];
    int begin = static_cast<int>(1LL * total * t / T);
    int end = static_cast<int>(1LL * total * (t + 1) / T);
    if (begin < end) {
        int i = static_cast<int>(std::upper_bound(offsets, offsets + n + 1, begin) - offsets) - 1;
        for (int e = begin; e < end; ++i) {
            int stop = std::min(end, offsets[i + 1]);
            if (stop > e) {
                const int* src = hs.entries.data() + hs.offsets[hs.rel_src[i]] + (e - offsets[i]);
                std::memcpy(entries + e, src, static_cast<size_t>(stop - e) * sizeof(int));
                e = stop;
            }
        }
    }
    int slot_end = static_cast<int>(1LL * n * (t + 1) / T);
    for (int i = static_cast<int>(1LL * n * t / T); i < slot_end; ++i) {
        hs.rel_slot[union_rel[i]] = -1;
    }
}

// Owned rows updated by batch b of GPU p make their replicas on other GPUs stale.
// Part t of T: plan rows are unique, so every replica flag is written by one thread.
void mark_dirty(int p, const BatchBuffer& b, std::vector<Partition>& parts, int t, int T) {
    const Partition& g = parts[p];
    const int* rows = b.host + b.ent_rows_offset;
    int end = static_cast<int>(1LL * b.ent_rows * (t + 1) / T);
    for (int u = static_cast<int>(1LL * b.ent_rows * t / T); u < end; ++u) {
        if (u + kPrefetchAhead < end && rows[u + kPrefetchAhead] < g.owned) {
            __builtin_prefetch(&g.rep_offsets[rows[u + kPrefetchAhead]]);
        }
        int row = rows[u];
        if (row < g.owned) {
            for (int k = g.rep_offsets[row]; k < g.rep_offsets[row + 1]; ++k) {
                Partition& peer = parts[g.rep_peer[k]];
                peer.dirty[g.rep_row[k] - peer.owned] = 1;
            }
        }
    }
}

// Push list of owner p after the current step: its stale replicas that a peer reads in the next
// step (next[q] = that peer's next batch); none when next is null (flush_replicas follows).
// Each owner only touches the dirty flags of rows it owns, so owners can run in parallel; within
// an owner, a peer's next rows are unique, so the owner's T helpers split them. Phases, with a
// barrier between them: push_index(t) and push_reset_flags (one thread), push_find(t),
// push_merge (one thread). push_merge also orders b's entity plan rows so that the pushed ones are
// updated first. plan_slot is never cleared: entries of older steps are rejected by plan_slot_of.
void push_index(const BatchBuffer& b, HostState& hs, int t, int T) {
    const int* rows = b.host + b.ent_rows_offset;
    int end = static_cast<int>(1LL * b.ent_rows * (t + 1) / T);
    for (int u = static_cast<int>(1LL * b.ent_rows * t / T); u < end; ++u) {
        if (u + kPrefetchAhead < end) {
            __builtin_prefetch(&hs.plan_slot[rows[u + kPrefetchAhead]], 1);
        }
        hs.plan_slot[rows[u]] = u;
    }
}

inline int plan_slot_of(const BatchBuffer& b, const HostState& hs, int src) {
    int slot = hs.plan_slot[src];
    return slot >= 0 && slot < b.ent_rows && b.host[b.ent_rows_offset + slot] == src ? slot : -1;
}

void push_reset_flags(const BatchBuffer& b, HostState& hs, int P, int T) {
    hs.pushed.assign(b.ent_rows, 0);
    hs.thread_push.resize(static_cast<size_t>(P) * T);
}

void push_find(int p, std::vector<Partition>& parts, const std::vector<const BatchBuffer*>* next, const BatchBuffer& b,
    HostState& hs, int t, int T) {
    int P = static_cast<int>(parts.size());
    for (int q = 0; q < P; ++q) {
        std::vector<int>& found = hs.thread_push[static_cast<size_t>(q) * T + t];
        found.clear();
        if (q == p || next == nullptr) {
            continue;
        }
        const BatchBuffer& nb = *(*next)[q];
        const int* next_rows = nb.host + nb.ent_rows_offset;
        Partition& peer = parts[q];
        int end = static_cast<int>(1LL * nb.ent_rows * (t + 1) / T);
        for (int u = static_cast<int>(1LL * nb.ent_rows * t / T); u < end; ++u) {
            if (u + kPrefetchAhead < end) {
                int ahead = next_rows[u + kPrefetchAhead];
                if (ahead >= peer.owned && ahead < peer.visible) {
                    __builtin_prefetch(&peer.replica_owner[ahead - peer.owned]);
                    __builtin_prefetch(&peer.dirty[ahead - peer.owned]);
                }
            }
            int row = next_rows[u];
            int i = row - peer.owned;
            if (i >= 0 && row < peer.visible && peer.replica_owner[i] == p && peer.dirty[i]) {
                peer.dirty[i] = 0;
                int src = peer.replica_src[i];
                found.push_back(src);
                found.push_back(row);
                int slot = plan_slot_of(b, hs, src);
                if (slot >= 0) {
                    __atomic_store_n(&hs.pushed[slot], 1, __ATOMIC_RELAXED);
                }
            }
        }
    }
}

void push_merge(BatchBuffer& b, HostState& hs, int P, int T) {
    int* push = b.host + b.push_offset;
    int* order = b.host + b.order_offset;
    hs.peer_push.resize(P);
    for (int q = 0; q < P; ++q) {
        hs.peer_push[q].clear();
        for (int t = 0; t < T; ++t) {
            const std::vector<int>& found = hs.thread_push[static_cast<size_t>(q) * T + t];
            hs.peer_push[q].insert(hs.peer_push[q].end(), found.begin(), found.end());
        }
    }
    // Round-robin over peers: neighbouring push blocks then write to different NVLinks.
    int count = 0;
    for (size_t k = 0;; ++k) {
        bool any = false;
        for (int q = 0; q < P; ++q) {
            if (2 * k < hs.peer_push[q].size()) {
                push[count * 3] = hs.peer_push[q][2 * k];
                push[count * 3 + 1] = hs.peer_push[q][2 * k + 1];
                push[count * 3 + 2] = q;
                ++count;
                any = true;
            }
        }
        if (!any) {
            break;
        }
    }
    b.push_count = count;
    int first = 0;
    for (int u = 0; u < b.ent_rows; ++u) {
        if (hs.pushed[u]) {
            order[first++] = u;
        }
    }
    b.push_rows = first;
    int n = first;
    for (int u = 0; u < b.ent_rows; ++u) {
        if (!hs.pushed[u]) {
            order[n++] = u;
        }
    }
}

#ifdef MOBIUSE_TRAIN_ABLATE
// A13 full refresh: install a prebuilt (src,dst,peer) list, order this batch's sources first, and
// clear dirty for every replica of owner p (flush_replicas remains end-of-train only).
void plan_full_push(int p, BatchBuffer& b, HostState& hs, std::vector<Partition>& parts,
    const std::vector<int>& full_list) {
    int* push = b.host + b.push_offset;
    int* order = b.host + b.order_offset;
    int count = static_cast<int>(full_list.size() / 3);
    if (static_cast<size_t>(count) * 3 > full_list.size()) {
        std::fprintf(stderr, "plan_full_push: malformed full list\n");
        std::exit(1);
    }
    std::memcpy(push, full_list.data(), static_cast<size_t>(count) * 3 * sizeof(int));
    b.push_count = count;
    hs.pushed.assign(b.ent_rows, 0);
    for (int i = 0; i < count; ++i) {
        int src = push[i * 3];
        int slot = plan_slot_of(b, hs, src);
        if (slot >= 0) {
            hs.pushed[slot] = 1;
        }
    }
    Partition& g = parts[p];
    for (int local = 0; local < g.owned; ++local) {
        for (int k = g.rep_offsets[local]; k < g.rep_offsets[local + 1]; ++k) {
            Partition& peer = parts[g.rep_peer[k]];
            peer.dirty[g.rep_row[k] - peer.owned] = 0;
        }
    }
    int first = 0;
    for (int u = 0; u < b.ent_rows; ++u) {
        if (hs.pushed[u]) {
            order[first++] = u;
        }
    }
    b.push_rows = first;
    int n = first;
    for (int u = 0; u < b.ent_rows; ++u) {
        if (!hs.pushed[u]) {
            order[n++] = u;
        }
    }
}
#endif

// First H2D stops before the reserved add-order region. launch_push uploads that region
// again at its real length (ent_rows), together with the push triples.
size_t used_ints(const BatchBuffer& b) {
    return b.order_offset;
}

struct Device {
    int gpu = 0;
    Partition* part = nullptr;
    Embeds entrel{};  // local table (rows, pairs) per plane: owned | replicas | relations
    Accs acc_ent{};   // residuals of the owned rows [0, owned)
    Accs acc_rel{};   // residuals of the relation rows [visible, rows)
    uint32_t* grad_mask = nullptr;
    int32_t* pos_dist = nullptr;
    int32_t *neg_head = nullptr, *neg_tail = nullptr, *scores_head = nullptr, *scores_tail = nullptr;
    uint8_t* rel_step[2] = {nullptr, nullptr};  // per batch slot: (relations, 2, pairs) relation step bytes
    int* rel_acc = nullptr;                     // (relations, 2, pairs) entry sums of mobius_rel_step_split
    static constexpr int kAddAccRows = 65536;
    int* add_acc = nullptr;                     // (kAddAccRows, 2, pairs) entry sums of mobius_add_split
    Workspace work{};
    TripleSet known{};
    std::vector<unsigned long long> known_host;  // independent negatives + --filter: CPU resampling
    // --vis-hard scratch: device pos / cand subset / top-kv ids.
    int* vis_pos = nullptr;
    int* vis_out_tail = nullptr;
    int* vis_out_head = nullptr;
    int* vis_cand_tail = nullptr;
    int* vis_cand_head = nullptr;
    int* adv_pos = nullptr;
    int* adv_cand_tail = nullptr;
    int* adv_cand_head = nullptr;
    int32_t* adv_dist_tail = nullptr;
    int32_t* adv_dist_head = nullptr;
    cudaStream_t main{}, comm{}, copy{}, aux{};
    cudaEvent_t read_done{}, grad_done{}, rel_ready{}, rel_done{}, push_done{}, pushed_rows_done{}, aux_done{};
    // A14 --profile-rel: Phase B span on the relation stream (timing-enabled).
    cudaEvent_t rel_prof_start{}, rel_prof_end{};
    // mobius_dist span on the main stream (timing-enabled), GPU 0 only. A ring of kDistRing pairs:
    // a pair is read back kDistRing steps later, long after the step has finished.
    static constexpr int kDistRing = 16;
    cudaEvent_t dist_begin[kDistRing]{}, dist_end[kDistRing]{};
    int dist_epoch[kDistRing]{};
    bool dist_pending[kDistRing]{};
    int dist_head = 0;
#ifdef MOBIUSE_TRAIN_ABLATE
    // A11 off only: recorded after mobius_grad_right; grad_done stays after grad_left for rel overlap.
    cudaEvent_t fwd_bwd_done{};
#endif
    BatchBuffer buffers[2];
    HostState host;
};

// Application-layer relation payload for one prepared step (not an NVLink counter).
// Nonempty flags were recorded in prepare_relations. Reduce-scatter: slot u in GPU p's range
// adds `dim` remote-read bytes for every other GPU with entries, and (P-1)*dim remote-write
// bytes when any GPU has entries. Gather: every GPU reads every peer's step for every slot.
void account_relation_traffic(const std::vector<Device>& devices, bool rel_gather, int dim, long long& remote_read,
    long long& remote_write) {
    int P = static_cast<int>(devices.size());
    int slots = static_cast<int>(devices[0].host.rel_nonempty.size());
    remote_read = 0;
    remote_write = 0;
    if (rel_gather) {
        remote_read = static_cast<long long>(P) * slots * (P - 1) * dim;
        return;
    }
    for (int p = 0; p < P; ++p) {
        int begin = static_cast<int>(1LL * slots * p / P);
        int end = static_cast<int>(1LL * slots * (p + 1) / P);
        for (int u = begin; u < end; ++u) {
            bool any = false;
            for (int g = 0; g < P; ++g) {
                if (!devices[g].host.rel_nonempty[static_cast<size_t>(u)]) {
                    continue;
                }
                any = true;
                if (g != p) {
                    remote_read += dim;
                }
            }
            if (any) {
                remote_write += static_cast<long long>(P - 1) * dim;
            }
        }
    }
}

Arguments parse_args(int argc, char** argv) {
    Arguments args;
    for (int index = 1; index < argc; ++index) {
        std::string key = argv[index];
        auto need = [&](const std::string& name) {
            if (index + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name.c_str());
                std::exit(1);
            }
            return std::string(argv[++index]);
        };
        if (key == "--data") {
            args.data = need(key);
        } else if (key == "--partition") {
            args.partition = need(key);
        } else if (key == "--gpus") {
            args.gpus = std::atoi(need(key).c_str());
        } else if (key == "--epochs") {
            args.epochs = std::atoi(need(key).c_str());
        } else if (key == "--batch-size") {
            args.batch_size = std::atoi(need(key).c_str());
        } else if (key == "--neg-sample-size") {
            args.neg_size = std::atoi(need(key).c_str());
        } else if (key == "--neg-mode") {
            std::string mode = need(key);
            if (mode != "shared" && mode != "independent" && mode != "bern" && mode != "bernoulli") {
                std::fprintf(stderr, "neg-mode must be shared, independent, bern or bernoulli\n");
                std::exit(1);
            }
            args.bernoulli = mode == "bernoulli";
            args.independent = mode == "independent" || args.bernoulli;
            args.bern = mode == "bern";
        } else if (key == "--num-rings") {
            args.num_rings = std::atoi(need(key).c_str());
        } else if (key == "--margin") {
            args.margin = static_cast<int32_t>(std::atoi(need(key).c_str()));
        } else if (key == "--k") {
            args.k_alpha = static_cast<unsigned>(std::atoi(need(key).c_str()));
        } else if (key == "--lr-shift") {
            args.lr_shift = static_cast<unsigned>(std::atoi(need(key).c_str()));
        } else if (key == "--rel-lr-shift") {
            args.lr_shift_rel = static_cast<unsigned>(std::atoi(need(key).c_str()));
            args.lr_shift_rel_set = true;
        } else if (key == "--lr-decay-epoch") {
            args.lr_decay_epoch = std::atoi(need(key).c_str());
        } else if (key == "--lr-shift-after") {
            args.lr_shift_after = static_cast<unsigned>(std::atoi(need(key).c_str()));
            args.lr_shift_after_set = true;
        } else if (key == "--rel-lr-shift-after") {
            args.lr_shift_rel_after = static_cast<unsigned>(std::atoi(need(key).c_str()));
            args.lr_shift_rel_after_set = true;
        } else if (key == "--seed") {
            args.seed = std::atoi(need(key).c_str());
        } else if (key == "--no-overlap") {
            args.overlap = false;
        } else if (key == "--nccl-rel") {
            args.nccl_rel = true;
        } else if (key == "--rel-gather") {
            args.rel_gather = true;
        } else if (key == "--profile-rel") {
            // A14: GPU-timed relation-sync phase; same binary/arm comparison.
            args.profile_rel = true;
        } else if (key == "--max-step") {
            args.max_step = std::atoi(need(key).c_str());
        } else if (key == "--init-spread") {
            args.init_spread = std::atoi(need(key).c_str());
        } else if (key == "--deg-neg") {
            args.deg_neg = std::atof(need(key).c_str());
        } else if (key == "--intimate") {
            args.intimate = true;
        } else if (key == "--uniformixinti") {
            args.mix_uniform = std::atoi(need(key).c_str());
            args.mix_intimate = std::atoi(need(key).c_str());
        } else if (key == "--hop-neg") {
            args.hop_neg = std::atoi(need(key).c_str());
        } else if (key == "--orphan-neg") {
            args.orphan_neg = std::atoi(need(key).c_str());
        } else if (key == "--hard") {
            args.hard = std::atoi(need(key).c_str());
        } else if (key == "--semi-hard") {
            args.semi_hard = std::atoi(need(key).c_str());
        } else if (key == "--vis-hard") {
            args.vis_hard = std::atoi(need(key).c_str());
        } else if (key == "--vis-hard-cand") {
            args.vis_hard_cand = std::atoi(need(key).c_str());
        } else if (key == "--vis-hard-every") {
            args.vis_hard_every = std::atoi(need(key).c_str());
        } else if (key == "--adv-cand") {
            args.adv_cand = std::atoi(need(key).c_str());
        } else if (key == "--adv-uniform") {
            args.adv_uniform = std::atoi(need(key).c_str());
        } else if (key == "--adv-temp") {
            args.adv_temp = std::atof(need(key).c_str());
        } else if (key == "--adv-with-replace") {
            args.adv_with_replace = true;
        } else if (key == "--adv-head-rel") {
            args.adv_head_rel = std::atoi(need(key).c_str());
        } else if (key == "--cpu-threads") {
            args.cpu_threads = std::atoi(need(key).c_str());
        } else if (key == "--filter") {
            args.filter = true;
        } else if (key == "--inv-filter") {
            args.inv_filter = true;
        } else if (key == "--walk") {
            args.walk = true;
        } else if (key == "--walk-starts") {
            args.walk_starts = std::atoll(need(key).c_str());
        } else if (key == "--walk-length") {
            args.walk_length = std::atoi(need(key).c_str());
        } else if (key == "--walk-weights") {
            std::string mode = need(key);
            if (mode == "walk") {
                args.walk_weights = 0;
            } else if (mode == "shuffled") {
                args.walk_weights = 1;
            } else if (mode == "uniform") {
                args.walk_weights = 2;
            } else {
                std::fprintf(stderr, "walk-weights must be walk, shuffled or uniform\n");
                std::exit(1);
            }
        } else if (key == "--save-every") {
            args.save_every = std::atoi(need(key).c_str());
        } else if (key == "--checkpoint") {
            args.checkpoint = need(key);
#ifdef MOBIUSE_TRAIN_ABLATE
        } else if (key == "--edge") {
            std::string mode = need(key);
            if (mode == "half") {
                args.full_edge = false;
                args.full_edge_grad = false;
            } else if (mode == "full") {
                args.full_edge = true;
                args.full_edge_grad = false;
            } else if (mode == "full-grad") {
                // Semantic bilateral hinge/grad on cut half-chunks.
                args.full_edge = false;
                args.full_edge_grad = true;
            } else {
                std::fprintf(stderr, "--edge must be half, full, or full-grad\n");
                std::exit(1);
            }
        } else if (key == "--no-cpu-overlap") {
            // A11 off: do not conflate with --no-overlap (that also merges comm/aux onto main).
            args.cpu_overlap = false;
        } else if (key == "--no-comm-overlap") {
            // A12 off: serialize rel∥grad_right and push∥remaining add; keep CPU overlap.
            args.comm_overlap = false;
        } else if (key == "--replica-push") {
            std::string mode = need(key);
            if (mode == "ondemand") {
                args.full_replica_push = false;
            } else if (mode == "full") {
                args.full_replica_push = true;
            } else {
                std::fprintf(stderr, "--replica-push must be ondemand or full\n");
                std::exit(1);
            }
#endif
        } else {
            std::fprintf(stderr, "unknown argument %s\n", key.c_str());
            std::exit(1);
        }
    }
    if (args.gpus < 1 || args.gpus > kMaxPeers) {
        std::fprintf(stderr, "gpus must be in [1, %d]\n", kMaxPeers);
        std::exit(1);
    }
    if (args.num_rings % 8 != 0) {
        std::fprintf(stderr, "num-rings must be a multiple of 8 (relation rows / replicas move as uint2 per plane)\n");
        std::exit(1);
    }
    if (args.neg_size <= 0 || args.neg_size > 16383) {
        std::fprintf(stderr, "neg-sample-size must be in [1, 16383]\n");
        std::exit(1);
    }
    if (args.max_step < 0 || args.max_step * args.gpus > 127) {
        std::fprintf(stderr, "max-step must be in [0, 127 / gpus] (relation steps are summed over GPUs)\n");
        std::exit(1);
    }
    // bern keeps the requested batch (K=5 does not divide 1024; v1 does not round it up to 256).
    if (!args.bern) {
        int chunk = args.independent ? kIndependentChunk : args.neg_size;
        if (args.batch_size % chunk != 0) {
            int adjusted = (args.batch_size + chunk - 1) / chunk * chunk;
            std::printf("batch_size %d -> %d (multiple of chunk length %d)\n", args.batch_size, adjusted, chunk);
            args.batch_size = adjusted;
        }
    }
    if (args.partition.empty()) {
        args.partition = "partitions/" + base_name(args.data) + "_P" + std::to_string(args.gpus) + ".txt";
    }
    if (args.checkpoint.empty()) {
        std::string name = base_name(args.data);
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
        args.checkpoint = "../checkpoints/mobiuse_dist_" + name + ".bin";
    }
    if (args.walk_starts < 0 || args.walk_length < 1) {
        std::fprintf(stderr, "walk-starts must be >= 0 and walk-length >= 1\n");
        std::exit(1);
    }
    if (args.walk_weights != 0 && !args.walk) {
        std::fprintf(stderr, "walk-weights needs --walk\n");
        std::exit(1);
    }
    if (!args.lr_shift_rel_set) {
        args.lr_shift_rel = args.lr_shift;
    }
    if (args.lr_shift > kMaxLrShift || args.lr_shift_rel > kMaxLrShift) {
        std::fprintf(stderr, "lr-shift / rel-lr-shift must be <= %u\n", kMaxLrShift);
        std::exit(1);
    }
    if (args.lr_decay_epoch < 0) {
        std::fprintf(stderr, "--lr-decay-epoch must be >= 0 (0 = off)\n");
        std::exit(1);
    }
    if (args.lr_decay_epoch > 0) {
        if (!args.lr_shift_after_set) {
            std::fprintf(stderr, "--lr-decay-epoch needs --lr-shift-after\n");
            std::exit(1);
        }
        if (!args.lr_shift_rel_after_set) {
            args.lr_shift_rel_after = args.lr_shift_after;
        }
        if (args.lr_decay_epoch > args.epochs) {
            std::fprintf(stderr, "--lr-decay-epoch %d is past --epochs %d\n", args.lr_decay_epoch, args.epochs);
            std::exit(1);
        }
        if (args.lr_shift_after > kMaxLrShift || args.lr_shift_rel_after > kMaxLrShift) {
            std::fprintf(stderr, "lr-shift-after / rel-lr-shift-after must be <= %u\n", kMaxLrShift);
            std::exit(1);
        }
        if (args.lr_shift_after < args.lr_shift || args.lr_shift_rel_after < args.lr_shift_rel) {
            std::fprintf(stderr, "late decay only allows a larger or equal shift (smaller step)\n");
            std::exit(1);
        }
    }
    if (args.intimate && (!args.independent || args.bernoulli)) {
        std::fprintf(stderr,
            "--intimate needs --neg-mode independent (shared/bern/bernoulli incompatible)\n");
        std::exit(1);
    }
    if (args.bernoulli) {
        if (args.mix_uniform >= 0 || args.hop_neg > 0 || args.orphan_neg > 0 || args.vis_hard > 0) {
            std::fprintf(stderr,
                "--neg-mode bernoulli is mutually exclusive with --intimate / --uniformixinti / --hop-neg / --orphan-neg / --vis-hard\n");
            std::exit(1);
        }
    }
    if (args.mix_uniform >= 0) {
        if (!args.intimate || !args.independent) {
            std::fprintf(stderr, "--uniformixinti needs --intimate and --neg-mode independent\n");
            std::exit(1);
        }
        if (args.mix_intimate < 1 || args.mix_uniform + args.mix_intimate > args.neg_size) {
            std::fprintf(stderr, "--uniformixinti U I requires U>=0, I>=1, U+I<=neg-sample-size\n");
            std::exit(1);
        }
    }
    if (args.hop_neg < 0) {
        std::fprintf(stderr, "--hop-neg must be >= 0 (0 = off)\n");
        std::exit(1);
    }
    if (args.hop_neg > 0) {
        if (!args.independent) {
            std::fprintf(stderr, "--hop-neg needs --neg-mode independent\n");
            std::exit(1);
        }
        if (args.intimate || args.mix_uniform >= 0 || args.deg_neg > 0.0 || args.orphan_neg > 0 || args.vis_hard > 0) {
            std::fprintf(stderr,
                "--hop-neg is mutually exclusive with --deg-neg / --intimate / --uniformixinti / --orphan-neg / --vis-hard\n");
            std::exit(1);
        }
    }
    if (args.orphan_neg < 0) {
        std::fprintf(stderr, "--orphan-neg must be >= 0 (0 = off)\n");
        std::exit(1);
    }
    if (args.orphan_neg > 0) {
        if (!args.independent) {
            std::fprintf(stderr, "--orphan-neg needs --neg-mode independent\n");
            std::exit(1);
        }
        if (args.orphan_neg >= args.neg_size) {
            std::fprintf(stderr, "--orphan-neg B requires 1 <= B < neg-sample-size\n");
            std::exit(1);
        }
        if (args.intimate || args.mix_uniform >= 0 || args.deg_neg > 0.0 || args.hop_neg > 0 || args.vis_hard > 0) {
            std::fprintf(stderr,
                "--orphan-neg is mutually exclusive with --deg-neg / --intimate / --uniformixinti / --hop-neg / --vis-hard\n");
            std::exit(1);
        }
    }
    if (args.vis_hard < 0) {
        std::fprintf(stderr, "--vis-hard must be >= 0 (0 = off)\n");
        std::exit(1);
    }
    if (args.vis_hard > 0) {
        if (!args.intimate || !args.independent) {
            std::fprintf(stderr, "--vis-hard needs --intimate and --neg-mode independent\n");
            std::exit(1);
        }
        if (args.vis_hard >= args.neg_size) {
            std::fprintf(stderr, "--vis-hard kv requires 1 <= kv < neg-sample-size\n");
            std::exit(1);
        }
        if (args.mix_uniform >= 0 || args.deg_neg > 0.0 || args.hop_neg > 0 || args.orphan_neg > 0) {
            std::fprintf(stderr,
                "--vis-hard is mutually exclusive with --uniformixinti / --deg-neg / --hop-neg / --orphan-neg\n");
            std::exit(1);
        }
        if (args.vis_hard_cand < 0) {
            std::fprintf(stderr, "--vis-hard-cand must be >= 0 (0 = all visible)\n");
            std::exit(1);
        }
        if (args.vis_hard_every < 0) {
            std::fprintf(stderr, "--vis-hard-every must be >= 0 (0 same as 1)\n");
            std::exit(1);
        }
    }
    if (args.adv_cand < 0) {
        std::fprintf(stderr, "--adv-cand must be >= 0 (0 = off)\n");
        std::exit(1);
    }
    if (args.adv_with_replace && args.adv_cand <= 0) {
        std::fprintf(stderr, "--adv-with-replace needs --adv-cand\n");
        std::exit(1);
    }
    if (args.adv_head_rel < 0) {
        std::fprintf(stderr, "--adv-head-rel must be >= 0 (0 = off)\n");
        std::exit(1);
    }
    if (args.adv_head_rel > 0 && args.adv_cand <= 0) {
        std::fprintf(stderr, "--adv-head-rel needs --adv-cand\n");
        std::exit(1);
    }
    if (args.adv_cand > 0) {
        if (!args.independent || args.bernoulli || args.bern) {
            std::fprintf(stderr, "--adv-cand needs --neg-mode independent\n");
            std::exit(1);
        }
        if (args.adv_with_replace) {
            if (args.adv_cand < args.neg_size) {
                std::fprintf(stderr, "--adv-with-replace requires --adv-cand >= neg-sample-size\n");
                std::exit(1);
            }
        } else if (args.adv_cand <= args.neg_size) {
            std::fprintf(stderr, "--adv-cand must be > neg-sample-size unless --adv-with-replace\n");
            std::exit(1);
        }
        if (args.adv_uniform < 0 || args.adv_uniform >= args.neg_size) {
            std::fprintf(stderr, "--adv-uniform U requires 0 <= U < neg-sample-size\n");
            std::exit(1);
        }
        if (!(args.adv_temp > 0.0)) {
            std::fprintf(stderr, "--adv-temp must be > 0 when --adv-cand is set\n");
            std::exit(1);
        }
        if (args.adv_head_rel > args.adv_cand) {
            std::fprintf(stderr, "--adv-head-rel R requires 0 <= R <= --adv-cand\n");
            std::exit(1);
        }
        if (args.adv_head_rel > 0 && !args.adv_with_replace) {
            std::fprintf(stderr, "--adv-head-rel needs --adv-with-replace\n");
            std::exit(1);
        }
        if (args.intimate || args.mix_uniform >= 0 || args.deg_neg > 0.0 || args.hop_neg > 0 || args.orphan_neg > 0 ||
            args.vis_hard > 0) {
            std::fprintf(stderr,
                "--adv-cand is mutually exclusive with --intimate / --uniformixinti / --deg-neg / --hop-neg / --orphan-neg / --vis-hard\n");
            std::exit(1);
        }
    }
    int hard_span = args.vis_hard > 0 ? args.neg_size - args.vis_hard : args.neg_size;
    if (args.hard < 0 || args.hard >= hard_span) {
        std::fprintf(stderr, "hard must be in [0, %s)\n",
            args.vis_hard > 0 ? "(neg-sample-size - vis-hard)" : "neg-sample-size");
        std::exit(1);
    }
    if (args.semi_hard < 0 || args.semi_hard >= hard_span) {
        std::fprintf(stderr, "semi-hard must be in [0, %s)\n",
            args.vis_hard > 0 ? "(neg-sample-size - vis-hard)" : "neg-sample-size");
        std::exit(1);
    }
    if (args.inv_filter && !args.filter) {
        std::fprintf(stderr, "--inv-filter needs --filter\n");
        std::exit(1);
    }
    return args;
}

// Learn r -> r' from train only: r' maximises |{(h,r,t):(t,r',h) in train}| / |{(h,r,t)}|;
// coverage < 0.5 leaves inv[r] = -1. Symmetric relations may pick r' = r.
struct InverseRelations {
    std::vector<int> inv;  // relation index -> inverse index, or -1
    int mapped = 0;
    long long implied = 0;  // (t, inv[r], h) not already in train
};

InverseRelations learn_inverse_relations(const Dataset& data) {
    const int E = data.num_entities;
    const int R = data.num_relations;
    const size_t train = data.triples.size() / 3;
    auto pack_ht = [](int h, int t) {
        return (static_cast<unsigned long long>(static_cast<unsigned>(h)) << 32) |
            static_cast<unsigned>(t);
    };
    std::unordered_map<unsigned long long, std::vector<int>> fwd;
    fwd.reserve(train);
    std::vector<long long> count(R, 0);
    for (size_t i = 0; i < train; ++i) {
        int h = data.triples[i * 3];
        int r = data.triples[i * 3 + 1] - E;
        int t = data.triples[i * 3 + 2];
        fwd[pack_ht(h, t)].push_back(r);
        ++count[r];
    }
    std::vector<std::vector<long long>> votes(R, std::vector<long long>(R, 0));
    for (size_t i = 0; i < train; ++i) {
        int h = data.triples[i * 3];
        int r = data.triples[i * 3 + 1] - E;
        int t = data.triples[i * 3 + 2];
        auto it = fwd.find(pack_ht(t, h));
        if (it == fwd.end()) {
            continue;
        }
        for (int rp : it->second) {
            ++votes[r][rp];
        }
    }
    InverseRelations out;
    out.inv.assign(R, -1);
    for (int r = 0; r < R; ++r) {
        if (count[r] == 0) {
            continue;
        }
        int best = -1;
        long long best_c = -1;
        for (int rp = 0; rp < R; ++rp) {
            if (votes[r][rp] > best_c) {
                best_c = votes[r][rp];
                best = rp;
            }
        }
        if (best >= 0 && static_cast<double>(best_c) / static_cast<double>(count[r]) >= 0.5) {
            out.inv[r] = best;
            ++out.mapped;
        }
    }
    for (size_t i = 0; i < train; ++i) {
        int h = data.triples[i * 3];
        int r = data.triples[i * 3 + 1] - E;
        int t = data.triples[i * 3 + 2];
        int rp = out.inv[r];
        if (rp < 0) {
            continue;
        }
        auto it = fwd.find(pack_ht(t, h));
        bool present = false;
        if (it != fwd.end()) {
            for (int q : it->second) {
                if (q == rp) {
                    present = true;
                    break;
                }
            }
        }
        if (!present) {
            ++out.implied;
        }
    }
    return out;
}

// Train triples with no inverse support: r unmapped, or (t, r', h) absent from train.
// Keys use global ids as stored in data.triples (relation = E + r).
// TransH/OpenKE: p(corrupt head | r) = tph_r / (tph_r + hpt_r), train triples only.
std::vector<float> build_bernoulli_p_head(const Dataset& data) {
    const int E = data.num_entities;
    const int R = data.num_relations;
    const size_t train = data.triples.size() / 3;
    std::vector<long long> count(static_cast<size_t>(R), 0);
    std::vector<std::unordered_set<int>> heads(static_cast<size_t>(R));
    std::vector<std::unordered_set<int>> tails(static_cast<size_t>(R));
    for (size_t i = 0; i < train; ++i) {
        int h = data.triples[i * 3];
        int r = data.triples[i * 3 + 1] - E;
        int t = data.triples[i * 3 + 2];
        if (r < 0 || r >= R) {
            continue;
        }
        ++count[static_cast<size_t>(r)];
        heads[static_cast<size_t>(r)].insert(h);
        tails[static_cast<size_t>(r)].insert(t);
    }
    std::vector<float> p_head(static_cast<size_t>(R), 0.5f);
    for (int r = 0; r < R; ++r) {
        if (count[static_cast<size_t>(r)] == 0 || heads[static_cast<size_t>(r)].empty() ||
            tails[static_cast<size_t>(r)].empty()) {
            continue;
        }
        double tph = static_cast<double>(count[static_cast<size_t>(r)]) /
            static_cast<double>(heads[static_cast<size_t>(r)].size());
        double hpt = static_cast<double>(count[static_cast<size_t>(r)]) /
            static_cast<double>(tails[static_cast<size_t>(r)].size());
        double den = tph + hpt;
        p_head[static_cast<size_t>(r)] = den > 0.0 ? static_cast<float>(tph / den) : 0.5f;
    }
    return p_head;
}

OrphanTripleSet build_orphan_triple_set(const Dataset& data, const InverseRelations& inv) {
    const int E = data.num_entities;
    const size_t train = data.triples.size() / 3;
    auto pack_ht = [](int h, int t) {
        return (static_cast<unsigned long long>(static_cast<unsigned>(h)) << 32) |
            static_cast<unsigned>(t);
    };
    std::unordered_map<unsigned long long, std::vector<int>> fwd;
    fwd.reserve(train);
    for (size_t i = 0; i < train; ++i) {
        int h = data.triples[i * 3];
        int r = data.triples[i * 3 + 1] - E;
        int t = data.triples[i * 3 + 2];
        fwd[pack_ht(h, t)].push_back(r);
    }
    OrphanTripleSet orphans;
    orphans.reserve(train / 8 + 1);
    for (size_t i = 0; i < train; ++i) {
        int h = data.triples[i * 3];
        int r_id = data.triples[i * 3 + 1];
        int r = r_id - E;
        int t = data.triples[i * 3 + 2];
        int rp = inv.inv[r];
        bool orphan = rp < 0;
        if (!orphan) {
            auto it = fwd.find(pack_ht(t, h));
            bool present = false;
            if (it != fwd.end()) {
                for (int q : it->second) {
                    if (q == rp) {
                        present = true;
                        break;
                    }
                }
            }
            orphan = !present;
        }
        if (orphan) {
            orphans.insert({h, r_id, t});
        }
    }
    return orphans;
}

// Training triples whose head and tail are both visible on partition g, in g's local rows: every
// corrupted triple a negative can form on g is of this shape. With inv, also add (t, r', h) implied
// by each train (h, r, t) where r' = inv[r] (same hash table as --filter).
std::vector<unsigned long long> build_triple_set(
    const Dataset& data, const Partition& g, const InverseRelations* inv) {
    if (g.rows >= (1 << 21)) {
        std::fprintf(stderr, "--filter needs < 2^21 local rows per GPU\n");
        std::exit(1);
    }
    std::vector<unsigned long long> keys;
    size_t train = data.triples.size() / 3;
    int E = data.num_entities;
    for (size_t i = 0; i < train; ++i) {
        int h = g.global_to_local[data.triples[i * 3]];
        int r = g.global_to_local[data.triples[i * 3 + 1]];
        int t = g.global_to_local[data.triples[i * 3 + 2]];
        if (h >= 0 && t >= 0) {
            keys.push_back(triple_key(h, r, t));
        }
        if (inv != nullptr) {
            int rid = data.triples[i * 3 + 1] - E;
            int rp = inv->inv[rid];
            if (rp >= 0) {
                // (h,r,t) in train => (t, r', h) is true under the learned inverse.
                int ih = g.global_to_local[data.triples[i * 3 + 2]];
                int ir = g.global_to_local[E + rp];
                int it = g.global_to_local[data.triples[i * 3]];
                if (ih >= 0 && it >= 0) {
                    keys.push_back(triple_key(ih, ir, it));
                }
            }
        }
    }
    size_t capacity = 1;
    while (capacity < 2 * keys.size()) {
        capacity *= 2;
    }
    std::vector<unsigned long long> table(capacity, kTripleSetEmpty);
    for (unsigned long long key : keys) {
        size_t i = triple_hash(key) & (capacity - 1);
        while (table[i] != kTripleSetEmpty && table[i] != key) {
            i = (i + 1) & (capacity - 1);
        }
        table[i] = key;
    }
    return table;
}

std::vector<int> read_partition(const std::string& path, int entities, int P) {
    std::vector<int> part(entities, 0);
    if (P == 1) {
        return part;
    }
    std::ifstream input(path);
    if (!input) {
        std::fprintf(stderr, "cannot open partition %s (run partition.py)\n", path.c_str());
        std::exit(1);
    }
    for (int e = 0; e < entities; ++e) {
        if (!(input >> part[e]) || part[e] < 0 || part[e] >= P) {
            std::fprintf(stderr, "bad partition file %s at entity %d\n", path.c_str(), e);
            std::exit(1);
        }
    }
    return part;
}

}  // namespace

int main(int argc, char** argv) {
    Arguments args = parse_args(argc, argv);
    int P = args.gpus;
    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count), "device count");
    if (device_count < P) {
        std::fprintf(stderr, "need %d GPUs, found %d\n", P, device_count);
        return 1;
    }
    auto startup = std::chrono::steady_clock::now();
    Dataset data = load_dataset(args.data);
    int E = data.num_entities;
    int R = data.num_relations;
    int train_count = static_cast<int>(data.triples.size() / 3);
    int pairs = args.num_rings;
    int dim = pairs * 2;
    int K = args.neg_size;
    int deg_neg = static_cast<int>(std::lround(std::clamp(args.deg_neg, 0.0, 1.0) * K));
    // C: positives per chunk (schedule unit, chunk_sides). bern: min(K, 32), not 256.
    // B: negatives per positive (independent: per side; bern: one shared entity).
    const bool per_pos = args.independent || args.bern;
    int C = args.bern ? std::min(K, kBernSchedCap) : (args.independent ? kIndependentChunk : K);
    int B = per_pos ? K : 0;
    int neg_regions = args.independent ? 2 : 1;
    std::vector<int> part = read_partition(args.partition, E, P);
    std::vector<uint32_t> walk_counts;
    if (args.walk && args.walk_weights == 2) {
        walk_counts.assign(train_count, 0);
        std::printf("walk weights=uniform\n");
    } else if (args.walk) {
        auto begin = std::chrono::steady_clock::now();
        long long starts = args.walk_starts > 0 ? args.walk_starts : E;
        walk_counts = random_walk_counts(data, starts, args.walk_length, static_cast<uint64_t>(args.seed));
        if (args.walk_weights == 1) {
            std::mt19937_64 permute(static_cast<uint64_t>(args.seed) ^ 0x5DEECE66Dull);
            std::shuffle(walk_counts.begin(), walk_counts.end(), permute);
        }
        long long visits = 0;
        long long visited = 0;
        uint32_t most = 0;
        for (uint32_t c : walk_counts) {
            visits += c;
            visited += c > 0;
            most = std::max(most, c);
        }
        std::printf("walk weights=%s starts=%lld length=%d visits=%lld visited_triples=%.4f max_count=%u time=%.2fs\n",
            args.walk_weights == 1 ? "shuffled" : "walk", starts, args.walk_length, visits,
            static_cast<double>(visited) / std::max(train_count, 1), most,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
    }
    std::vector<Partition> parts = build_partitions(data, part, P, walk_counts);
    std::vector<uint32_t>().swap(walk_counts);
    if (args.intimate || args.adv_head_rel > 0) {
        auto begin = std::chrono::steady_clock::now();
        for (Partition& g : parts) {
            build_relation_candidates(data, g);
        }
        std::printf("%s candidates time=%.2fs", args.intimate ? "intimate" : "adv-head-rel",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
        for (const Partition& g : parts) {
            std::printf(" tails=%zu heads=%zu", g.candidates[0].rows.size(), g.candidates[1].rows.size());
        }
        std::printf("\n");
    }
    if (args.hop_neg > 0) {
        auto begin = std::chrono::steady_clock::now();
        for (Partition& g : parts) {
            build_hop_neighborhoods(data, g, args.hop_neg);
        }
        std::printf("hop-neg H=%d time=%.2fs", args.hop_neg,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
        for (const Partition& g : parts) {
            size_t empty = 0;
            for (int e = 0; e < g.visible; ++e) {
                if (g.hop.offsets[static_cast<size_t>(e) + 1] == g.hop.offsets[static_cast<size_t>(e)]) {
                    ++empty;
                }
            }
            double mean = g.visible > 0 ? static_cast<double>(g.hop.rows.size()) / g.visible : 0.0;
            std::printf(" visible=%d neigh=%zu mean=%.1f empty=%zu", g.visible, g.hop.rows.size(), mean, empty);
        }
        std::printf("\n");
    }
    InverseRelations inverse_relations;
    std::vector<float> bernoulli_p_head;
    if (args.bernoulli) {
        auto begin = std::chrono::steady_clock::now();
        bernoulli_p_head = build_bernoulli_p_head(data);
        double mean = 0.0;
        int used = 0;
        for (float p : bernoulli_p_head) {
            mean += p;
            ++used;
        }
        if (used > 0) {
            mean /= used;
        }
        std::printf("bernoulli p_head relations=%d mean=%.4f time=%.2fs\n", R, mean,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
    }
    OrphanTripleSet orphan_triples;
    if (args.inv_filter || args.orphan_neg > 0) {
        auto begin = std::chrono::steady_clock::now();
        inverse_relations = learn_inverse_relations(data);
        if (args.inv_filter) {
            std::printf("inv-filter relations=%d/%d implied_extra=%lld time=%.2fs\n", inverse_relations.mapped, R,
                inverse_relations.implied,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
        }
        if (args.orphan_neg > 0) {
            orphan_triples = build_orphan_triple_set(data, inverse_relations);
            std::printf("orphan-neg B=%d orphans=%zu/%d relations=%d/%d time=%.2fs\n", args.orphan_neg,
                orphan_triples.size(), train_count, inverse_relations.mapped, R,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
        }
    }

    // Steps per epoch: an average GPU gets batch_size full-edge equivalents per step; each GPU then
    // spreads its own units over these steps (the partition, not the schedule, balances the time).
    // --walk: every GPU trains one drawn block of batch_size per step, so that an epoch trains as
    // many triples as the train set.
    int units_per_step = std::max(1, 2 * args.batch_size / C);
    long long sum_units = 0;
    for (const Partition& g : parts) {
        sum_units += pool_units(g, C);
    }
    int steps = args.walk
        ? std::max(1, static_cast<int>(std::lround(static_cast<double>(train_count) / (static_cast<double>(P) * args.batch_size))))
        : std::max(1, static_cast<int>((sum_units + P * units_per_step / 2) / (P * units_per_step)));
    std::vector<WalkPlan> walk_plans(args.walk ? P : 0);
    for (int p = 0; p < static_cast<int>(walk_plans.size()); ++p) {
        walk_plans[p] = build_walk_plan(parts[p], C, units_per_step, static_cast<uint64_t>(args.seed) * kMaxPeers + p);
        const std::vector<double>& cdf = walk_plans[p].cdf;
        double sum_sq = 0.0;
        for (size_t b = 0; b < cdf.size(); ++b) {
            double prob = cdf[b] - (b ? cdf[b - 1] : 0.0);
            sum_sq += prob * prob;
        }
        std::printf("  walk gpu %d: blocks=%zu p_first=%.3e p_last=%.3e effective_blocks=%.1f\n", p, cdf.size(),
            cdf[0], cdf.back() - (cdf.size() > 1 ? cdf[cdf.size() - 2] : 0.0), 1.0 / sum_sq);
    }
    // Half chunks carry C positives per unit; leave room for rounding, leftovers and partial chunks.
    // bern negative rows are capacity*K. The +8 chunk slack stays while the chunk size is K
    // (K<=32 and --hard off). K>32 caps the chunk at 32, and --hard uses the same cap, so that
    // slack would be multiplied by K: capacity then counts positives (one all-half step is
    // 2*batch, plus two chunks for the last step's remainder and a partial chunk).
    int capacity = (units_per_step + 8) * C;
    if (args.bern && (K > kBernSchedCap || args.hard > 0 || args.semi_hard > 0)) {
        capacity = 2 * args.batch_size + 2 * C;
    }

    long long cross = 0;
    for (const Partition& g : parts) {
        cross += static_cast<long long>(g.pool[1].size() / 3);
    }
    std::printf(
        "%s entities=%d relations=%d train=%d dim=%d gpus=%d neg_mode=%s neg_sample_size=%d chunk=%d capacity=%d "
        "batch/gpu=%d steps/epoch=%d "
        "epochs=%d k=%u margin=%d lr_shift=%u rel_lr_shift=%u max_step=%d filter=%d inv_filter=%d deg_neg=%d intimate=%d "
        "mix_uniform=%d mix_intimate=%d hop_neg=%d orphan_neg=%d vis_hard=%d vis_hard_cand=%d vis_hard_every=%d "
        "hard=%d semi_hard=%d adv_cand=%d adv_uniform=%d adv_temp=%.4f adv_with_replace=%d adv_head_rel=%d "
        "init_spread=%d walk=%d cut=%.4f overlap=%d "
        "rel_sync=%s profile_rel=%d build=freebase"
#ifdef MOBIUSE_TRAIN_ABLATE
        " edge=%s cpu_overlap=%d comm_overlap=%d replica_push=%s"
#endif
        "\n",
        data.name.c_str(), E, R, train_count, dim, P,
        args.bern ? "bern" : (args.bernoulli ? "bernoulli" : (args.independent ? "independent" : "shared")), K, C,
        capacity, args.batch_size,
        steps, args.epochs, args.k_alpha, args.margin,
        args.lr_shift, args.lr_shift_rel, args.max_step, args.filter ? 1 : 0, args.inv_filter ? 1 : 0, deg_neg,
        args.intimate ? 1 : 0, args.mix_uniform, args.mix_intimate, args.hop_neg, args.orphan_neg, args.vis_hard,
        args.vis_hard_cand, args.vis_hard_every <= 0 ? 1 : args.vis_hard_every, args.hard, args.semi_hard,
        args.adv_cand, args.adv_uniform, args.adv_temp, args.adv_with_replace ? 1 : 0, args.adv_head_rel,
        args.init_spread,
        args.walk ? 1 : 0, static_cast<double>(cross) / train_count, args.overlap ? 1 : 0,
        args.nccl_rel ? "nccl" : (args.rel_gather ? "gather" : "reduce"), args.profile_rel ? 1 : 0
#ifdef MOBIUSE_TRAIN_ABLATE
        ,
        args.full_edge_grad ? "full-grad" : (args.full_edge ? "full" : "half"),
        args.cpu_overlap ? 1 : 0, args.comm_overlap ? 1 : 0,
        args.full_replica_push ? "full" : "ondemand"
#endif
        );
    if (args.lr_decay_epoch > 0) {
        std::printf("lr_decay_epoch=%d lr_shift_after=%u rel_lr_shift_after=%u\n", args.lr_decay_epoch,
            args.lr_shift_after, args.lr_shift_rel_after);
    }
    for (int p = 0; p < P; ++p) {
        const Partition& g = parts[p];
        std::printf("  gpu %d: owned=%d replicas=%d rows=%d edges full=%zu tail_half=%zu head_half=%zu units=%d\n", p,
            g.owned, g.visible - g.owned, g.rows, g.pool[0].size() / 3, g.pool[1].size() / 3, g.pool[2].size() / 3,
            pool_units(g, C));
    }
    std::fflush(stdout);

    // Global init with the single-GPU generator; each GPU uploads its owned rows, relations go to
    // GPU 0 and are broadcast, replicas are filled from their owners by mobius_push.
    std::mt19937 rng(args.seed);
    std::uniform_int_distribution<int> uniform(0, 255);
    // Global table in the checkpoint layout: data1 (E+R, pairs) then data2 (E+R, pairs).
    size_t host_plane = static_cast<size_t>(E + R) * pairs;
    std::vector<uint8_t> host_embed(2 * host_plane);
    auto host_row = [&](int plane, long long row) {
        return host_embed.data() + plane * host_plane + static_cast<size_t>(row) * pairs;
    };
    if (host_embed.size() <= (size_t{1} << 32)) {
        for (size_t index = 0; index < host_embed.size(); ++index) {
            host_embed[index] = static_cast<uint8_t>(uniform(rng));
        }
    } else {
        // Too slow serially (one mt19937 draw per byte): one generator per row, seeded from the
        // global one.
        uint64_t base = (static_cast<uint64_t>(rng()) << 32) | rng();
#pragma omp parallel for schedule(static)
        for (long long row = 0; row < static_cast<long long>(E) + R; ++row) {
            std::mt19937_64 row_rng(base + static_cast<uint64_t>(row) * 0x9e3779b97f4a7c15ull);
            for (int plane = 0; plane < 2; ++plane) {
                uint8_t* out = host_row(plane, row);
                for (int c = 0; c < pairs; c += 8) {
                    uint64_t bits = row_rng();
                    std::memcpy(out + c, &bits, std::min(8, pairs - c));
                }
            }
        }
    }
    // Entities start inside a window of init_spread values around 128 per coordinate (relations
    // keep the whole ring): rows that training rarely or never touches then sit near the common
    // centre, i.e. close to most queries, instead of at random points of the torus (cf. the small
    // uniform init of float KGE models).
    if (args.init_spread > 0 && args.init_spread < 256) {
        int spread = args.init_spread;
        for (int plane = 0; plane < 2; ++plane) {
            uint8_t* entities = host_row(plane, 0);
#pragma omp parallel for schedule(static)
            for (long long index = 0; index < static_cast<long long>(E) * pairs; ++index) {
                entities[index] = static_cast<uint8_t>(128 - spread / 2 + ((entities[index] * spread) >> 8));
            }
        }
    }

    std::vector<Device> devices(P);
    std::vector<int> gpu_ids(P);
    for (int p = 0; p < P; ++p) {
        gpu_ids[p] = p;
    }
    std::vector<ncclComm_t> comms(P);
    if (P > 1) {
        check_nccl(ncclCommInitAll(comms.data(), P, gpu_ids.data()), "ncclCommInitAll");
    }
    PeerRows peers{};
    size_t cells = static_cast<size_t>(capacity) * K;
    unsigned ent_shift_acc = args.lr_shift;
    unsigned rel_shift_acc = args.lr_shift_rel;
    if (args.lr_decay_epoch > 0) {
        ent_shift_acc = std::max(ent_shift_acc, args.lr_shift_after);
        rel_shift_acc = std::max(rel_shift_acc, args.lr_shift_rel_after);
    }
    int acc_width = acc_bytes(ent_shift_acc);
    int rel_acc_width = acc_bytes(rel_shift_acc);
    // Host step preparation: one flat OpenMP team, host_threads helpers per GPU (thread p*T + t);
    // nested teams cost milliseconds per step to start. Helpers only pay off once the per-row host
    // arrays outgrow the caches (Freebase: 4x faster epochs; FB15k: slower).
    int max_part_rows = 0;
    for (const Partition& g : parts) {
        max_part_rows = std::max(max_part_rows, g.rows);
    }
    int cpu_threads = args.cpu_threads > 0 ? args.cpu_threads : max_part_rows < (1 << 22) ? P : omp_get_num_procs();
    int host_threads = 1;  // a power of two (ScatterPlanBuilder)
    while (host_threads * 2 * P <= cpu_threads) {
        host_threads *= 2;
    }
    for (int p = 0; p < P; ++p) {
        Device& d = devices[p];
        Partition& g = parts[p];
        d.gpu = p;
        d.part = &g;
        check_cuda(cudaSetDevice(p), "cudaSetDevice");
        for (int q = 0; q < P; ++q) {
            if (q != p) {
                cudaError_t status = cudaDeviceEnablePeerAccess(q, 0);
                if (status != cudaSuccess && status != cudaErrorPeerAccessAlreadyEnabled) {
                    check_cuda(status, "enable peer access");
                }
                cudaGetLastError();
            }
        }
        d.entrel = embeds_create(g.rows, pairs);
        d.acc_ent = accs_create(g.owned, pairs, acc_width, 0);
        d.acc_rel = accs_create(R, pairs, rel_acc_width, g.visible);
        check_cuda(cudaMalloc(&d.grad_mask, g.grad_mask.size() * sizeof(uint32_t)), "grad_mask");
        check_cuda(cudaMemcpy(d.grad_mask, g.grad_mask.data(), g.grad_mask.size() * sizeof(uint32_t),
                       cudaMemcpyHostToDevice), "grad_mask H2D");
        // Owned rows are contiguous in local order but scattered globally: stage them per row.
        std::vector<uint8_t> owned(static_cast<size_t>(g.owned) * pairs);
        for (int plane = 0; plane < 2; ++plane) {
            uint8_t* table = plane == 0 ? d.entrel.data1 : d.entrel.data2;
            for (int local = 0; local < g.owned; ++local) {
                std::memcpy(owned.data() + static_cast<size_t>(local) * pairs, host_row(plane, g.local_to_global[local]),
                    pairs);
            }
            check_cuda(cudaMemcpy(table, owned.data(), owned.size(), cudaMemcpyHostToDevice), "owned H2D");
            if (p == 0) {
                check_cuda(cudaMemcpy(table + static_cast<size_t>(g.visible) * pairs, host_row(plane, E),
                               static_cast<size_t>(R) * pairs, cudaMemcpyHostToDevice), "relations H2D");
            }
        }
        check_cuda(cudaMalloc(&d.pos_dist, capacity * sizeof(int32_t)), "pos dist");
        check_cuda(cudaMalloc(&d.neg_head, cells * sizeof(int32_t)), "head dist");
        check_cuda(cudaMalloc(&d.neg_tail, cells * sizeof(int32_t)), "tail dist");
        check_cuda(cudaMalloc(&d.scores_head, cells * sizeof(int32_t)), "head scores");
        check_cuda(cudaMalloc(&d.scores_tail, cells * sizeof(int32_t)), "tail scores");
        if (args.vis_hard > 0) {
            check_cuda(cudaMalloc(&d.vis_pos, static_cast<size_t>(capacity) * 3 * sizeof(int)), "vis-hard pos");
            size_t vis_cells = static_cast<size_t>(capacity) * static_cast<size_t>(args.vis_hard);
            check_cuda(cudaMalloc(&d.vis_out_tail, vis_cells * sizeof(int)), "vis-hard out tail");
            check_cuda(cudaMalloc(&d.vis_out_head, vis_cells * sizeof(int)), "vis-hard out head");
            if (args.vis_hard_cand > 0) {
                size_t cand_cells = static_cast<size_t>(capacity) * static_cast<size_t>(args.vis_hard_cand);
                check_cuda(cudaMalloc(&d.vis_cand_tail, cand_cells * sizeof(int)), "vis-hard cand tail");
                check_cuda(cudaMalloc(&d.vis_cand_head, cand_cells * sizeof(int)), "vis-hard cand head");
            }
        }
        if (args.adv_cand > 0) {
            size_t adv_cells = static_cast<size_t>(capacity) * static_cast<size_t>(args.adv_cand);
            check_cuda(cudaMalloc(&d.adv_pos, static_cast<size_t>(capacity) * 3 * sizeof(int)), "adv pos");
            check_cuda(cudaMalloc(&d.adv_cand_tail, adv_cells * sizeof(int)), "adv cand tail");
            check_cuda(cudaMalloc(&d.adv_cand_head, adv_cells * sizeof(int)), "adv cand head");
            check_cuda(cudaMalloc(&d.adv_dist_tail, adv_cells * sizeof(int32_t)), "adv dist tail");
            check_cuda(cudaMalloc(&d.adv_dist_head, adv_cells * sizeof(int32_t)), "adv dist head");
        }
        for (uint8_t*& step : d.rel_step) {
            check_cuda(cudaMalloc(&step, static_cast<size_t>(R) * dim), "rel step");
        }
        check_cuda(cudaMalloc(&d.rel_acc, static_cast<size_t>(R) * dim * sizeof(int)), "rel acc");
        check_cuda(cudaMemset(d.rel_acc, 0, static_cast<size_t>(R) * dim * sizeof(int)), "rel acc zero");
        if (P > 1) {
            size_t add_bytes = static_cast<size_t>(Device::kAddAccRows) * dim * sizeof(int);
            check_cuda(cudaMalloc(&d.add_acc, add_bytes), "add acc");
            check_cuda(cudaMemset(d.add_acc, 0, add_bytes), "add acc zero");
        }
        d.work = workspace_create(capacity, C, pairs, B, args.bern);
        if (args.filter) {
            std::vector<unsigned long long> table =
                build_triple_set(data, g, args.inv_filter ? &inverse_relations : nullptr);
            unsigned long long* keys = nullptr;
            check_cuda(cudaMalloc(&keys, table.size() * sizeof(unsigned long long)), "triple set");
            check_cuda(cudaMemcpy(keys, table.data(), table.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice),
                "triple set H2D");
            d.known = TripleSet{keys, static_cast<unsigned>(table.size() - 1)};
            if (per_pos) {
                d.known_host = std::move(table);
            }
        }
        // After backward two paths gate the next step: relations (comm) and finalize -> pushed rows
        // -> replica push (main); the rest of the entity update (aux) only gates this GPU, so it
        // gets the SMs last.
        int least_priority = 0;
        int greatest_priority = 0;
        check_cuda(cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority), "priority range");
        int middle_priority = (least_priority + greatest_priority) / 2;
        check_cuda(cudaStreamCreateWithPriority(&d.comm, cudaStreamNonBlocking, greatest_priority), "stream");
        check_cuda(cudaStreamCreateWithPriority(&d.main, cudaStreamNonBlocking, middle_priority), "stream");
        check_cuda(cudaStreamCreateWithPriority(&d.aux, cudaStreamNonBlocking, least_priority), "stream");
        check_cuda(cudaStreamCreateWithFlags(&d.copy, cudaStreamNonBlocking), "stream");
        for (cudaEvent_t* event :
            {&d.read_done, &d.grad_done, &d.rel_ready, &d.rel_done, &d.push_done, &d.pushed_rows_done, &d.aux_done}) {
            check_cuda(cudaEventCreateWithFlags(event, cudaEventDisableTiming), "event");
        }
        if (args.profile_rel) {
            check_cuda(cudaEventCreate(&d.rel_prof_start), "rel profile start");
            check_cuda(cudaEventCreate(&d.rel_prof_end), "rel profile end");
        }
        if (p == 0) {
            for (int i = 0; i < Device::kDistRing; ++i) {
                check_cuda(cudaEventCreate(&d.dist_begin[i]), "dist begin");
                check_cuda(cudaEventCreate(&d.dist_end[i]), "dist end");
            }
        }
#ifdef MOBIUSE_TRAIN_ABLATE
        check_cuda(cudaEventCreateWithFlags(&d.fwd_bwd_done, cudaEventDisableTiming), "fwd_bwd event");
#endif
        size_t max_pushes = batch_max_rows(d.work.layout, neg_regions) * (P - 1);
#ifdef MOBIUSE_TRAIN_ABLATE
        // A13 full refresh may push every owner→replica edge each step; size the push buffer for that.
        if (args.full_replica_push) {
            size_t full = 0;
            for (int local = 0; local < g.owned; ++local) {
                full += static_cast<size_t>(g.rep_offsets[local + 1] - g.rep_offsets[local]);
            }
            max_pushes = std::max(max_pushes, full);
        }
#endif
        batch_buffer_create(d.buffers[0], d.work.layout, neg_regions, R, max_pushes);
        batch_buffer_create(d.buffers[1], d.work.layout, neg_regions, R, max_pushes);
        d.host.rng.seed(rng());
        d.host.threads = host_threads;
        d.host.slot_of_row.assign(g.rows, -1);
        d.host.rel_slot.assign(R, -1);
        d.host.plan_slot.assign(g.rows, -1);
        peers.data[p] = d.entrel.data1;
        peers.plane[p] = static_cast<size_t>(g.rows) * pairs;
    }
    host_embed.clear();
    host_embed.shrink_to_fit();
    if (P > 1) {
        check_nccl(ncclGroupStart(), "group");
        for (int p = 0; p < P; ++p) {
            Device& d = devices[p];
            for (uint8_t* table : {d.entrel.data1, d.entrel.data2}) {
                uint8_t* rel = table + static_cast<size_t>(d.part->visible) * pairs;
                check_nccl(ncclBroadcast(rel, rel, static_cast<size_t>(R) * pairs, ncclUint8, 0, comms[p], d.main),
                    "bcast");
            }
        }
        check_nccl(ncclGroupEnd(), "group");
        // Initial replica fill: push every owned row that has replicas.
        for (int p = 0; p < P; ++p) {
            Device& d = devices[p];
            Partition& g = *d.part;
            std::vector<int> all;
            for (int local = 0; local < g.owned; ++local) {
                for (int k = g.rep_offsets[local]; k < g.rep_offsets[local + 1]; ++k) {
                    all.insert(all.end(), {local, g.rep_row[k], g.rep_peer[k]});
                }
            }
            check_cuda(cudaSetDevice(p), "cudaSetDevice");
            int* list = nullptr;
            check_cuda(cudaMalloc(&list, std::max<size_t>(all.size(), 1) * sizeof(int)), "push list");
            check_cuda(cudaMemcpy(list, all.data(), all.size() * sizeof(int), cudaMemcpyHostToDevice), "push H2D");
            mobius_push(d.entrel, list, static_cast<int>(all.size() / 3), peers, d.main);
            check_cuda(cudaStreamSynchronize(d.main), "initial push");
            cudaFree(list);
        }
    }
    for (int p = 0; p < P; ++p) {
        check_cuda(cudaSetDevice(p), "cudaSetDevice");
        check_cuda(cudaDeviceSynchronize(), "startup sync");
    }
    std::printf("startup_time_sec=%.3f\n",
        std::chrono::duration<double>(std::chrono::steady_clock::now() - startup).count());
    std::fflush(stdout);

    std::vector<std::vector<std::vector<Chunk>>> plan(P);
    std::vector<std::vector<char>> rel_used(P, std::vector<char>(R, 0));
    std::vector<int> union_rel;
    union_rel.reserve(R);

    // CPU: build step s for every GPU into buffer `slot` (host_threads helpers per GPU).
    const int T = host_threads;
    auto batch_triplets = [&](const BatchBuffer& b) {
        int* neg = b.device + b.neg_offset;
        // bern keeps a single id list and points both sides at it; the kernel stages that row once.
        return Triplets{b.device, neg, b.count, C, b.device + b.sides_offset, B,
            args.bern ? neg : (args.independent ? neg + capacity * static_cast<size_t>(B) : nullptr), args.bern};
    };
    // A14 application-layer relation payload. Counted when the relation plan is built.
    long long rel_remote_read_bytes = 0;
    long long rel_remote_write_bytes = 0;
    // prepare wall time split (seconds summed over steps). wait/sample: max over GPUs of thread 0;
    // lookup/allocate/fill/finish/rel: team thread 0 between the barriers.
    std::vector<double> step_wait(P, 0.0);
    std::vector<double> step_sample(P, 0.0);
    std::vector<double> step_launch(P, 0.0);  // launch_gpu inside prepare_step (thread 1 of each GPU)
    double prepare_wait_sec = 0.0;
    double prepare_sample_sec = 0.0;
    double prepare_launch_sec = 0.0;
    double prepare_lookup_sec = 0.0;
    double prepare_allocate_sec = 0.0;
    double prepare_fill_sec = 0.0;
    double prepare_finish_sec = 0.0;
    double prepare_rel_sec = 0.0;
    std::vector<double> step_relprep(P, 0.0);
    std::vector<std::vector<int>> union_parts(static_cast<size_t>(P) * T);
    double prepare_rel_union_sec = 0.0;
    double prepare_rel_prep_sec = 0.0;
    double prepare_rel_region_sec = 0.0;
    std::vector<double> dist_gpu0(static_cast<size_t>(args.epochs), 0.0);
    int dist_epoch_now = 0;
    auto flush_dist = [&](int i) {
        Device& d = devices[0];
        if (!d.dist_pending[i]) {
            return;
        }
        float ms = 0.0f;
        check_cuda(cudaSetDevice(0), "cudaSetDevice");
        check_cuda(cudaEventSynchronize(d.dist_end[i]), "dist sync");
        check_cuda(cudaEventElapsedTime(&ms, d.dist_begin[i], d.dist_end[i]), "dist elapsed");
        dist_gpu0[static_cast<size_t>(d.dist_epoch[i])] += static_cast<double>(ms) / 1e3;
        d.dist_pending[i] = false;
    };
    auto seconds_since = [](std::chrono::steady_clock::time_point begin) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    };
    // plan_pushes split (seconds summed over steps). wait/merge: max over GPUs of thread 0;
    // serial: team thread 0 from the find barrier to the merge barrier (wait + merge as seen).
    std::vector<double> step_push_wait(P, 0.0);
    std::vector<double> step_push_merge(P, 0.0);
    double push_index_sec = 0.0;
    double push_find_sec = 0.0;
    double push_wait_sec = 0.0;
    double push_merge_sec = 0.0;
    double push_serial_sec = 0.0;
    double push_tail_sec = 0.0;
    // While thread 0 of each GPU samples: launch_slot >= 0: thread 1 runs launch_gpu for that slot
    // (needs T >= 3); index_slot >= 0: the remaining helpers run push_index / push_reset_flags of it.
    std::function<void(int, int)> launch_gpu;
    auto prepare_step = [&](int s, int slot, long long global_step, int index_slot, int launch_slot) {
        double step_phase[7] = {};  // lookup, allocate, fill, finish, rel; rel: union, region end
        std::chrono::steady_clock::time_point mark;
#pragma omp parallel num_threads(P * T)
        {
            int p = omp_get_thread_num() / T;
            int t = omp_get_thread_num() % T;
            bool lead = omp_get_thread_num() == 0;
            Device& d = devices[p];
            BatchBuffer& b = d.buffers[slot];
            HostState& hs = d.host;
            if (t == 0) {
                auto wait_begin = std::chrono::steady_clock::now();
                check_cuda(cudaEventSynchronize(b.copied), "wait buffer");
                step_wait[p] = seconds_since(wait_begin);
                auto sample_begin = std::chrono::steady_clock::now();
                std::fill(rel_used[p].begin(), rel_used[p].end(), 0);
                NegSampling ns{C, K, deg_neg, args.independent, args.bern, args.bernoulli,
                    d.known_host.empty() ? nullptr : &d.known_host, args.intimate, args.mix_uniform,
                    args.mix_intimate, args.hop_neg, args.orphan_neg, args.vis_hard,
                    args.orphan_neg > 0 ? &orphan_triples : nullptr,
                    args.bernoulli ? &bernoulli_p_head : nullptr, E};
                sample_local(*d.part, plan[p][s], ns, d.work.layout, hs, b
#ifdef MOBIUSE_TRAIN_ABLATE
                    , args.full_edge_grad
#endif
                    );
                // Fill [0, vis_hard): cache hit, or GPU nearest over visible / cand subset.
                if (args.vis_hard > 0 && b.count > 0) {
                    const int kv = args.vis_hard;
                    const int V = d.part->visible;
                    const int every = args.vis_hard_every <= 0 ? 1 : args.vis_hard_every;
                    const bool refresh_all = (global_step % every) == 0;
                    int m_eff = args.vis_hard_cand;
                    if (m_eff > 0) {
                        m_eff = std::min(m_eff, std::max(V - 1, 0));
                    }
                    int* neg = b.host + b.neg_offset;
                    int* neg_head = neg + d.work.layout.neg_capacity;
                    const int* pos = b.host;
                    std::vector<int> need;  // batch indices that need a GPU refresh
                    need.reserve(static_cast<size_t>(b.count));
                    for (int i = 0; i < b.count; ++i) {
                        unsigned long long key = triple_key(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
                        auto it = hs.vis_hard_cache.find(key);
                        if (!refresh_all && it != hs.vis_hard_cache.end() &&
                            static_cast<int>(it->second.first.size()) == kv &&
                            static_cast<int>(it->second.second.size()) == kv) {
                            for (int j = 0; j < kv; ++j) {
                                neg[static_cast<size_t>(i) * K + j] = it->second.first[static_cast<size_t>(j)];
                                neg_head[static_cast<size_t>(i) * K + j] = it->second.second[static_cast<size_t>(j)];
                            }
                        } else {
                            need.push_back(i);
                        }
                    }
                    if (!need.empty()) {
                        const int n_need = static_cast<int>(need.size());
                        std::vector<int> need_pos(static_cast<size_t>(n_need) * 3);
                        for (int u = 0; u < n_need; ++u) {
                            int i = need[static_cast<size_t>(u)];
                            need_pos[static_cast<size_t>(u) * 3] = pos[i * 3];
                            need_pos[static_cast<size_t>(u) * 3 + 1] = pos[i * 3 + 1];
                            need_pos[static_cast<size_t>(u) * 3 + 2] = pos[i * 3 + 2];
                        }
                        std::vector<int> host_cand_t;
                        std::vector<int> host_cand_h;
                        if (m_eff > 0) {
                            host_cand_t.assign(static_cast<size_t>(n_need) * static_cast<size_t>(m_eff), -1);
                            host_cand_h.assign(static_cast<size_t>(n_need) * static_cast<size_t>(m_eff), -1);
                            std::uniform_int_distribution<int> pick(0, std::max(V - 2, 0));
                            auto draw = [&](int replaced) {
                                if (V <= 1) {
                                    return replaced;
                                }
                                int e = pick(hs.rng);
                                return e >= replaced ? e + 1 : e;
                            };
                            for (int u = 0; u < n_need; ++u) {
                                int h = need_pos[static_cast<size_t>(u) * 3];
                                int t = need_pos[static_cast<size_t>(u) * 3 + 2];
                                for (int j = 0; j < m_eff; ++j) {
                                    host_cand_t[static_cast<size_t>(u) * m_eff + j] = draw(t);
                                    host_cand_h[static_cast<size_t>(u) * m_eff + j] = draw(h);
                                }
                            }
                        }
                        check_cuda(cudaSetDevice(p), "cudaSetDevice");
                        check_cuda(cudaDeviceSynchronize(), "vis-hard sync embeds");
                        check_cuda(cudaMemcpy(d.vis_pos, need_pos.data(), need_pos.size() * sizeof(int),
                                       cudaMemcpyHostToDevice),
                            "vis-hard pos H2D");
                        if (m_eff > 0) {
                            check_cuda(cudaMemcpy(d.vis_cand_tail, host_cand_t.data(), host_cand_t.size() * sizeof(int),
                                           cudaMemcpyHostToDevice),
                                "vis-hard cand tail H2D");
                            check_cuda(cudaMemcpy(d.vis_cand_head, host_cand_h.data(), host_cand_h.size() * sizeof(int),
                                           cudaMemcpyHostToDevice),
                                "vis-hard cand head H2D");
                        }
                        mobius_vis_hard_select(d.entrel, d.vis_pos, n_need, V, kv, args.k_alpha, d.known,
                            d.vis_out_tail, d.vis_out_head, 0, m_eff, m_eff > 0 ? d.vis_cand_tail : nullptr,
                            m_eff > 0 ? d.vis_cand_head : nullptr);
                        check_cuda(cudaDeviceSynchronize(), "vis-hard select");
                        std::vector<int> picked(static_cast<size_t>(n_need) * static_cast<size_t>(kv) * 2);
                        size_t side_bytes = static_cast<size_t>(n_need) * static_cast<size_t>(kv) * sizeof(int);
                        check_cuda(cudaMemcpy(picked.data(), d.vis_out_tail, side_bytes, cudaMemcpyDeviceToHost),
                            "vis-hard tail D2H");
                        check_cuda(cudaMemcpy(picked.data() + static_cast<size_t>(n_need) * kv, d.vis_out_head,
                                       side_bytes, cudaMemcpyDeviceToHost),
                            "vis-hard head D2H");
                        const int* out_t = picked.data();
                        const int* out_h = picked.data() + static_cast<size_t>(n_need) * kv;
                        for (int u = 0; u < n_need; ++u) {
                            int i = need[static_cast<size_t>(u)];
                            unsigned long long key = triple_key(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
                            auto& entry = hs.vis_hard_cache[key];
                            entry.first.resize(static_cast<size_t>(kv));
                            entry.second.resize(static_cast<size_t>(kv));
                            for (int j = 0; j < kv; ++j) {
                                int et = out_t[static_cast<size_t>(u) * kv + j];
                                int eh = out_h[static_cast<size_t>(u) * kv + j];
                                neg[static_cast<size_t>(i) * K + j] = et;
                                neg_head[static_cast<size_t>(i) * K + j] = eh;
                                entry.first[static_cast<size_t>(j)] = et;
                                entry.second[static_cast<size_t>(j)] = eh;
                            }
                        }
                    }
                }
                if (args.adv_cand > 0 && b.count > 0) {
                    const int M = args.adv_cand;
                    const int V = d.part->visible;
                    const int U = args.adv_uniform;
                    int* neg = b.host + b.neg_offset;
                    int* neg_head = neg + d.work.layout.neg_capacity;
                    const int* pos = b.host;
                    std::vector<int> host_cand_t(static_cast<size_t>(b.count) * static_cast<size_t>(M));
                    std::vector<int> host_cand_h(static_cast<size_t>(b.count) * static_cast<size_t>(M));
                    auto draw = [&](int replaced) {
                        if (V <= 1) {
                            return replaced;
                        }
                        int e = std::uniform_int_distribution<int>(0, V - 2)(hs.rng);
                        return e >= replaced ? e + 1 : e;
                    };
                    const Partition& g_adv = *d.part;
                    const int R_head = args.adv_head_rel;
                    for (int i = 0; i < b.count; ++i) {
                        int h = pos[i * 3];
                        int r = pos[i * 3 + 1];
                        int trel = pos[i * 3 + 2];
                        int* cand_t = host_cand_t.data() + static_cast<size_t>(i) * M;
                        int* cand_h = host_cand_h.data() + static_cast<size_t>(i) * M;
                        for (int j = 0; j < M; ++j) {
                            cand_t[j] = draw(trel);
                        }
                        if (R_head <= 0) {
                            for (int j = 0; j < M; ++j) {
                                cand_h[j] = draw(h);
                            }
                        } else {
                            // [0, M-R): always uniform. [M-R, M): up to R distinct H_r (exclude true
                            // head); shortfall filled with uniform.
                            for (int j = 0; j < M - R_head; ++j) {
                                cand_h[j] = draw(h);
                            }
                            int filled_rel = 0;
                            const int rid = r - g_adv.visible;
                            if (rid >= 0 && rid < data.num_relations) {
                                const RelationCandidates& hc = g_adv.candidates[1];
                                const int* begin = hc.rows.data() + hc.offsets[rid];
                                const int n = static_cast<int>(hc.offsets[rid + 1] - hc.offsets[rid]);
                                const int skip =
                                    static_cast<int>(std::lower_bound(begin, begin + n, h) - begin);
                                const bool has_h = skip < n && begin[skip] == h;
                                const int effective = n - (has_h ? 1 : 0);
                                if (effective > 0) {
                                    const int take = std::min(R_head, effective);
                                    if (take == effective) {
                                        for (int x = 0; x < n && filled_rel < take; ++x) {
                                            if (has_h && x == skip) {
                                                continue;
                                            }
                                            cand_h[M - R_head + filled_rel++] = begin[x];
                                        }
                                    } else {
                                        // Rejection sample up to R distinct heads. R<=M is tiny;
                                        // do not allocate O(|H_r|) scratch (some relations are huge).
                                        int* slot = cand_h + (M - R_head);
                                        int attempts = 0;
                                        const int attempt_cap = take * 32 + 64;
                                        while (filled_rel < take && attempts < attempt_cap) {
                                            ++attempts;
                                            int x = std::uniform_int_distribution<int>(0, n - 1)(hs.rng);
                                            if (has_h && x == skip) {
                                                continue;
                                            }
                                            const int e = begin[x];
                                            bool dup = false;
                                            for (int t = 0; t < filled_rel; ++t) {
                                                if (slot[t] == e) {
                                                    dup = true;
                                                    break;
                                                }
                                            }
                                            if (!dup) {
                                                slot[filled_rel++] = e;
                                            }
                                        }
                                    }
                                }
                            }
                            while (filled_rel < R_head) {
                                cand_h[M - R_head + filled_rel++] = draw(h);
                            }
                        }
                    }
                    check_cuda(cudaSetDevice(p), "cudaSetDevice");
                    check_cuda(cudaDeviceSynchronize(), "adv sync embeds");
                    check_cuda(cudaMemcpy(d.adv_pos, pos, static_cast<size_t>(b.count) * 3 * sizeof(int),
                                   cudaMemcpyHostToDevice),
                        "adv pos H2D");
                    check_cuda(cudaMemcpy(d.adv_cand_tail, host_cand_t.data(), host_cand_t.size() * sizeof(int),
                                   cudaMemcpyHostToDevice),
                        "adv cand tail H2D");
                    check_cuda(cudaMemcpy(d.adv_cand_head, host_cand_h.data(), host_cand_h.size() * sizeof(int),
                                   cudaMemcpyHostToDevice),
                        "adv cand head H2D");
                    mobius_adv_dist(d.entrel, d.adv_pos, b.count, V, M, args.k_alpha, d.adv_cand_tail, d.adv_cand_head,
                        d.adv_dist_tail, d.adv_dist_head);
                    check_cuda(cudaDeviceSynchronize(), "adv dist");
                    std::vector<int32_t> dist_t(host_cand_t.size());
                    std::vector<int32_t> dist_h(host_cand_h.size());
                    check_cuda(cudaMemcpy(dist_t.data(), d.adv_dist_tail, dist_t.size() * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost),
                        "adv dist tail D2H");
                    check_cuda(cudaMemcpy(dist_h.data(), d.adv_dist_head, dist_h.size() * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost),
                        "adv dist head D2H");
                    auto known_bad = [&](int side, int i, int e) {
                        if (d.known_host.empty()) {
                            return false;
                        }
                        int h = pos[i * 3];
                        int r = pos[i * 3 + 1];
                        int t0 = pos[i * 3 + 2];
                        unsigned long long key = side == 0 ? triple_key(h, r, e) : triple_key(e, r, t0);
                        return host_triple_set_contains(d.known_host, key);
                    };
                    auto select_side = [&](int side, int i, const int* cands, const int32_t* dists, int replaced,
                                           int* slots) {
                        std::vector<int> legal;
                        legal.reserve(static_cast<size_t>(M));
                        for (int j = 0; j < M; ++j) {
                            if (dists[j] != 0x7fffffff) {
                                legal.push_back(j);
                            }
                        }
                        int filled = 0;
                        auto take_uniform = [&]() {
                            if (legal.empty()) {
                                return replaced;
                            }
                            int pick = std::uniform_int_distribution<int>(0, static_cast<int>(legal.size()) - 1)(hs.rng);
                            int idx = legal[static_cast<size_t>(pick)];
                            if (!args.adv_with_replace) {
                                legal.erase(legal.begin() + pick);
                            }
                            return cands[idx];
                        };
                        for (int s = 0; s < U; ++s) {
                            slots[filled++] = take_uniform();
                        }
                        // With replacement the legal set is unchanged, so temperature weights are
                        // built once and reused for every probability draw.
                        std::vector<double> weight;
                        double weight_sum = 0.0;
                        auto rebuild_prob = [&]() {
                            weight.assign(legal.size(), 0.0);
                            weight_sum = 0.0;
                            if (legal.empty()) {
                                return;
                            }
                            int32_t best = dists[legal[0]];
                            for (int idx : legal) {
                                best = std::min(best, dists[idx]);
                            }
                            for (size_t u = 0; u < legal.size(); ++u) {
                                weight[u] = std::exp(-(static_cast<double>(dists[legal[u]] - best)) / args.adv_temp);
                                weight_sum += weight[u];
                            }
                        };
                        if (args.adv_with_replace) {
                            rebuild_prob();
                        }
                        for (int s = U; s < K; ++s) {
                            if (legal.empty() || (!(weight_sum > 0.0) && args.adv_with_replace)) {
                                slots[filled++] = replaced;
                                continue;
                            }
                            if (!args.adv_with_replace) {
                                rebuild_prob();
                            }
                            if (legal.empty() || !(weight_sum > 0.0)) {
                                slots[filled++] = replaced;
                                continue;
                            }
                            double dart = std::uniform_real_distribution<double>(0.0, weight_sum)(hs.rng);
                            size_t pick = legal.size() - 1;
                            double acc = 0.0;
                            for (size_t u = 0; u < legal.size(); ++u) {
                                acc += weight[u];
                                if (dart <= acc) {
                                    pick = u;
                                    break;
                                }
                            }
                            int idx = legal[pick];
                            slots[filled++] = cands[idx];
                            if (!args.adv_with_replace) {
                                legal.erase(legal.begin() + static_cast<long>(pick));
                            }
                        }
                        if (!d.known_host.empty()) {
                            for (int s = 0; s < K; ++s) {
                                for (int tries = 1; tries < kResampleTries && known_bad(side, i, slots[s]); ++tries) {
                                    slots[s] = draw(replaced);
                                }
                            }
                        }
                    };
                    for (int i = 0; i < b.count; ++i) {
                        int h = pos[i * 3];
                        int t0 = pos[i * 3 + 2];
                        select_side(0, i, host_cand_t.data() + static_cast<size_t>(i) * M,
                            dist_t.data() + static_cast<size_t>(i) * M, t0, neg + static_cast<size_t>(i) * K);
                        select_side(1, i, host_cand_h.data() + static_cast<size_t>(i) * M,
                            dist_h.data() + static_cast<size_t>(i) * M, h, neg_head + static_cast<size_t>(i) * K);
                    }
                }
                step_sample[p] = seconds_since(sample_begin);
            } else if (t == 1 && launch_slot >= 0) {
                auto launch_begin = std::chrono::steady_clock::now();
                launch_gpu(p, launch_slot);
                step_launch[p] = seconds_since(launch_begin);
            } else if (index_slot >= 0) {
                // The other helpers index the current step's plan for plan_pushes meanwhile.
                int first = launch_slot >= 0 ? 2 : 1;
                const BatchBuffer& cb = d.buffers[index_slot];
                push_index(cb, hs, t - first, T - first);
                if (t == first) {
                    push_reset_flags(cb, hs, P, T);
                }
            }
#pragma omp barrier
            if (lead) {
                mark = std::chrono::steady_clock::now();
            }
            hs.planner.scan(t);
#pragma omp barrier
            hs.planner.replay(t, hs.slot_of_row.data());
#pragma omp barrier
            if (lead) {
                step_phase[0] = seconds_since(mark);
                mark = std::chrono::steady_clock::now();
            }
            if (t == 0) {
                hs.planner.allocate(hs.rows, hs.offsets, hs.entries);
            }
#pragma omp barrier
            if (lead) {
                step_phase[1] = seconds_since(mark);
                mark = std::chrono::steady_clock::now();
            }
            hs.planner.fill(t, hs.slot_of_row.data(), hs.rows, hs.offsets, hs.entries);
#pragma omp barrier
            if (lead) {
                step_phase[2] = seconds_since(mark);
                mark = std::chrono::steady_clock::now();
            }
            finish_count(t, d.part->visible, hs, rel_used[p]);
#pragma omp barrier
            if (t == 0) {
                finish_offsets(hs, b);
            }
#pragma omp barrier
            finish_copy(t, d.part->visible, hs, b);
#pragma omp barrier
            if (lead) {
                step_phase[3] = seconds_since(mark);
                mark = std::chrono::steady_clock::now();
            }
            {
                // Relations in ascending order: team thread k collects range k, then concatenation.
                int k = omp_get_thread_num();
                int team = P * T;
                std::vector<int>& part = union_parts[k];
                part.clear();
                int r_end = static_cast<int>(1LL * R * (k + 1) / team);
                for (int r = static_cast<int>(1LL * R * k / team); r < r_end; ++r) {
                    bool used = false;
                    for (int q = 0; q < P; ++q) {
                        used = used || rel_used[q][r];
                    }
                    if (used) {
                        part.push_back(r);
                    }
                }
            }
#pragma omp barrier
#pragma omp single
            {
                union_rel.clear();
                for (const std::vector<int>& part : union_parts) {
                    union_rel.insert(union_rel.end(), part.begin(), part.end());
                }
            }
            if (lead) {
                step_phase[5] = seconds_since(mark);
            }
            auto rel_begin = std::chrono::steady_clock::now();
            if (t == 0) {
                prepare_relations_offsets(union_rel, d.part->visible, hs, b);
            }
#pragma omp barrier
            prepare_relations_copy(t, T, union_rel, hs, b);
            if (t == 0) {
                step_relprep[p] = seconds_since(rel_begin);
            }
        }
        step_phase[6] = seconds_since(mark);
        if (P > 1 && !union_rel.empty() && !args.nccl_rel) {
            long long remote_read = 0;
            long long remote_write = 0;
            account_relation_traffic(devices, args.rel_gather, dim, remote_read, remote_write);
            rel_remote_read_bytes += remote_read;
            rel_remote_write_bytes += remote_write;
        }
        step_phase[4] = seconds_since(mark);
        double wait_max = 0.0;
        double sample_max = 0.0;
        double launch_max = 0.0;
        for (int p = 0; p < P; ++p) {
            wait_max = std::max(wait_max, step_wait[p]);
            sample_max = std::max(sample_max, step_sample[p]);
            launch_max = std::max(launch_max, step_launch[p]);
        }
        prepare_wait_sec += wait_max;
        prepare_sample_sec += sample_max;
        if (launch_slot >= 0) {
            prepare_launch_sec += launch_max;
        }
        prepare_lookup_sec += step_phase[0];
        prepare_allocate_sec += step_phase[1];
        prepare_fill_sec += step_phase[2];
        prepare_finish_sec += step_phase[3];
        prepare_rel_sec += step_phase[4];
        prepare_rel_union_sec += step_phase[5];
        prepare_rel_region_sec += step_phase[6];
        double relprep_max = 0.0;
        for (int p = 0; p < P; ++p) {
            relprep_max = std::max(relprep_max, step_relprep[p]);
        }
        prepare_rel_prep_sec += relprep_max;
    };

    // H2D of a prepared step on the copy stream, ahead of the GPU reaching it.
    auto upload_step = [&](int slot) {
        for (int p = 0; p < P; ++p) {
            Device& d = devices[p];
            BatchBuffer& b = d.buffers[slot];
            check_cuda(cudaSetDevice(p), "cudaSetDevice");
            check_cuda(cudaStreamWaitEvent(d.copy, b.consumed, 0), "wait consumed");
            check_cuda(cudaMemcpyAsync(b.device, b.host, used_ints(b) * sizeof(int), cudaMemcpyHostToDevice, d.copy),
                "batch H2D");
            check_cuda(cudaEventRecord(b.copied, d.copy), "record copy");
        }
    };

    // Reduce-scatter writes into the peers' relation rows: a step reads its relations only after
    // every GPU's rel_done.
    bool rel_reduce = P > 1 && !args.nccl_rel && !args.rel_gather;
    PeerOffsets rel_begin{};
    for (int p = 0; p < P; ++p) {
        rel_begin.value[p] = parts[p].visible;
    }
    // Push payload is counted on the send side. Relation payload was counted in prepare_step.
    long long push_entries_total_prod = 0;
    double rel_sync_ms_sum = 0.0;
    long long rel_sync_steps = 0;
    // One host thread per GPU issues that GPU's work of a launch loop. A GPU only waits on events
    // that other GPUs recorded in an earlier loop, so every stream sees the serial loop's order.
    // The team has the prepare_step size: libgomp recreates pool threads when team sizes alternate.
    auto for_each_gpu = [&](auto&& body) {
        if (P == 1) {
            body(0);
            return;
        }
#pragma omp parallel num_threads(P * T)
        {
            if (omp_get_thread_num() % T == 0) {
                body(omp_get_thread_num() / T);
            }
        }
    };
    // Filled by phase 1 of every GPU, read by phase 2.
    PeerRows launch_steps{};
    PeerSlots launch_rel_offsets{};
    auto launch_phase = [&](int phase, int p, int slot) {
        auto comm_stream = [&](Device& d) {
#ifdef MOBIUSE_TRAIN_ABLATE
            // A12 off: keep CPU overlap (args.overlap) but run relation work on main with grad_right.
            if (!args.comm_overlap) {
                return d.main;
            }
#endif
            return args.overlap ? d.comm : d.main;
        };
        // Phase A: forward, positive rows (last read of embeds), left reductions.
        if (phase == 0) {
            Device& d = devices[p];
            BatchBuffer& b = d.buffers[slot];
            check_cuda(cudaSetDevice(p), "cudaSetDevice");
            for (int q = 0; q < P; ++q) {
                if (q != p) {
                    check_cuda(cudaStreamWaitEvent(d.main, devices[q].push_done, 0), "wait push");
                    if (rel_reduce) {
                        check_cuda(cudaStreamWaitEvent(d.main, devices[q].rel_done, 0), "wait peer rel");
                    }
                }
            }
            check_cuda(cudaStreamWaitEvent(d.main, b.copied, 0), "wait copy");
            int dist_i = d.dist_head % Device::kDistRing;
            if (p == 0) {
                flush_dist(dist_i);
                check_cuda(cudaEventRecord(d.dist_begin[dist_i], d.main), "record dist begin");
            }
            const Embeds& entrel = d.entrel;
            Triplets triples = batch_triplets(b);
#ifdef MOBIUSE_TRAIN_ABLATE
            // --edge full: bilateral neg distances only; scores/Hard/grad keep production chunk_sides.
            // --edge full-grad: dist+scores+grad all bilateral (relation may double-count).
            Triplets dist_triples = triples;
            Triplets learn_triples = triples;
            if (args.full_edge_grad) {
                dist_triples.chunk_sides = nullptr;
                learn_triples.chunk_sides = nullptr;
            } else if (args.full_edge) {
                dist_triples.chunk_sides = nullptr;
            }
            mobius_dist(entrel, dist_triples, args.k_alpha, d.work, d.pos_dist, d.neg_head, d.neg_tail, d.main);
#else
            Triplets learn_triples = triples;
            mobius_dist(entrel, triples, args.k_alpha, d.work, d.pos_dist, d.neg_head, d.neg_tail, d.main);
#endif
            if (p == 0) {
                check_cuda(cudaEventRecord(d.dist_end[dist_i], d.main), "record dist end");
                d.dist_epoch[dist_i] = dist_epoch_now;
                d.dist_pending[dist_i] = true;
                ++d.dist_head;
            }
            mobius_scores(learn_triples, args.margin, d.pos_dist, d.neg_head, d.neg_tail, d.scores_head, d.scores_tail,
                d.work, d.main, d.known, args.hard, args.semi_hard, args.vis_hard);
            mobius_grad_pos(entrel, learn_triples, args.k_alpha, d.scores_head, d.scores_tail, d.work, d.main);
            check_cuda(cudaEventRecord(d.read_done, d.main), "record read");
            mobius_grad_left(learn_triples, args.k_alpha, d.scores_head, d.scores_tail, d.work, d.main);
            check_cuda(cudaEventRecord(d.grad_done, d.main), "record grad");
            check_cuda(cudaStreamWaitEvent(comm_stream(d), d.grad_done, 0), "wait grad");
        }
        // Phase B (comm stream): relation step, its SUM (uint8, mod 256) across GPUs, then the
        // same H += step everywhere. Default (reduce-scatter): GPU p sums slots
        // [p*slots/P, (p+1)*slots/P) over NVLink, applies them and stores the new rows into every
        // GPU's copy; --rel-gather: every GPU sums and applies all slots itself;
        // --nccl-rel: NCCL allreduce, then mobius_rel_add.
        int slots = devices[0].buffers[slot].rel_slots;
        PeerRows& steps = launch_steps;
        PeerSlots& rel_offsets = launch_rel_offsets;
        if (phase == 1) {
            Device& d = devices[p];
            BatchBuffer& b = d.buffers[slot];
            check_cuda(cudaSetDevice(p), "cudaSetDevice");
            if (args.profile_rel) {
                check_cuda(cudaEventRecord(d.rel_prof_start, comm_stream(d)), "record rel profile start");
            }
            mobius_rel_step_split(d.acc_rel, b.device + b.rel_rows_offset, b.device + b.rel_offsets_offset,
                b.device + b.rel_entries_offset, b.rel_slots, b.host[b.rel_offsets_offset + b.rel_slots], d.work.grad1,
                d.work.grad2, args.lr_shift_rel, d.rel_step[slot], d.rel_acc, comm_stream(d), rel_reduce,
                args.max_step);
            check_cuda(cudaEventRecord(d.rel_ready, comm_stream(d)), "record rel ready");
            steps.data[p] = d.rel_step[slot];
            rel_offsets.data[p] = b.device + b.rel_offsets_offset;
        }
        if (phase == 2) {
            Device& d = devices[p];
            BatchBuffer& b = d.buffers[slot];
            check_cuda(cudaSetDevice(p), "cudaSetDevice");
            Embeds& entrel = d.entrel;
            if (P > 1 && !args.nccl_rel) {
                for (int q = 0; q < P; ++q) {
                    if (q != p) {
                        check_cuda(cudaStreamWaitEvent(comm_stream(d), devices[q].rel_ready, 0), "wait rel ready");
                    }
                }
                if (rel_reduce) {
                    mobius_rel_reduce(pairs, b.device + b.rel_rows_offset, static_cast<int>(1LL * slots * p / P),
                        static_cast<int>(1LL * slots * (p + 1) / P), steps, rel_offsets, peers, rel_begin, P, p, comm_stream(d));
                } else {
                    mobius_rel_sum_add(entrel, b.device + b.rel_rows_offset, slots, steps, P, comm_stream(d));
                }
            } else {
                mobius_rel_add(entrel, b.device + b.rel_rows_offset, slots, d.rel_step[slot], comm_stream(d));
            }
            check_cuda(cudaEventRecord(d.rel_done, comm_stream(d)), "record rel");
            if (args.profile_rel) {
                check_cuda(cudaEventRecord(d.rel_prof_end, comm_stream(d)), "record rel profile end");
            }
        }
        // Phase C (main, overlaps B): negative rows.
        if (phase == 3) {
            Device& d = devices[p];
            BatchBuffer& b = d.buffers[slot];
            check_cuda(cudaSetDevice(p), "cudaSetDevice");
            Triplets triples = batch_triplets(b);
#ifdef MOBIUSE_TRAIN_ABLATE
            // Must match Phase A learn_triples: half sides would drop the extra-side negative
            // entity rows that full-grad scores already filled.
            if (args.full_edge_grad) {
                triples.chunk_sides = nullptr;
            }
#endif
            mobius_grad_right(triples, d.work, d.main);
#ifdef MOBIUSE_TRAIN_ABLATE
            // A11 off: mark fwd+bwd complete after grad_right. Keep grad_done after grad_left so
            // relation traffic on comm can still overlap this Phase C work.
            if (!args.cpu_overlap) {
                check_cuda(cudaEventRecord(d.fwd_bwd_done, d.main), "record fwd_bwd");
            }
#endif
        }
    };
    // Phase 2 of a GPU waits on the rel_ready that every GPU records in phase 1, and its rel_done
    // must not be re-recorded before every GPU's phase 0 has waited on the previous one.
    SpinBarrier launch_barrier(P);
    launch_gpu = [&](int p, int slot) {
        launch_phase(0, p, slot);
        launch_phase(1, p, slot);
        launch_barrier.wait();
        launch_phase(2, p, slot);
        launch_phase(3, p, slot);
    };
    auto launch_step = [&](int slot) {
        if (!args.nccl_rel && !args.profile_rel) {
            for_each_gpu([&](int p) { launch_gpu(p, slot); });
            return;
        }
        for_each_gpu([&](int p) { launch_phase(0, p, slot); });
        for_each_gpu([&](int p) { launch_phase(1, p, slot); });
        if (P > 1 && args.nccl_rel) {
            int slots = devices[0].buffers[slot].rel_slots;
            check_nccl(ncclGroupStart(), "group");
            for (int p = 0; p < P; ++p) {
                Device& d = devices[p];
                cudaStream_t stream = args.overlap ? d.comm : d.main;
#ifdef MOBIUSE_TRAIN_ABLATE
                if (!args.comm_overlap) {
                    stream = d.main;
                }
#endif
                check_nccl(ncclAllReduce(d.rel_step[slot], d.rel_step[slot], static_cast<size_t>(slots) * dim,
                               ncclUint8, ncclSum, comms[p], stream), "allreduce");
            }
            check_nccl(ncclGroupEnd(), "group");
        }
        for_each_gpu([&](int p) { launch_phase(2, p, slot); });
        if (args.profile_rel && P >= 1) {
            float step_ms = 0.0f;
            for (int p = 0; p < P; ++p) {
                check_cuda(cudaSetDevice(p), "cudaSetDevice");
                check_cuda(cudaEventSynchronize(devices[p].rel_prof_end), "wait rel profile");
                float ms = 0.0f;
                check_cuda(cudaEventElapsedTime(&ms, devices[p].rel_prof_start, devices[p].rel_prof_end), "rel elapsed");
                if (ms > step_ms) {
                    step_ms = ms;
                }
            }
            rel_sync_ms_sum += step_ms;
            ++rel_sync_steps;
        }
        for_each_gpu([&](int p) { launch_phase(3, p, slot); });
    };

    // Phase D, once the next step is known: owned-entity update (replicas masked). Rows to be
    // pushed go first, then are stored into the peers' replicas (after the peers finished reading)
    // while the remaining rows are updated on the aux stream.
#ifdef MOBIUSE_TRAIN_ABLATE
    // Application-layer replica traffic (A12/A13): one entry moves both UINT8 planes (2 * pairs bytes).
    long long push_entries_total = 0;
#endif
    auto launch_push_gpu = [&](int p, int slot) {
        {
            Device& d = devices[p];
            BatchBuffer& b = d.buffers[slot];
            check_cuda(cudaSetDevice(p), "cudaSetDevice");
            Embeds& entrel = d.entrel;
            Accs& acc = d.acc_ent;
            ScatterPlan ent{b.device + b.ent_rows_offset, b.device + b.ent_offsets_offset,
                b.device + b.ent_entries_offset, b.ent_rows};
            if (P == 1) {
                mobius_add(entrel, acc, ent, d.work.grad1, d.work.grad2, args.lr_shift, d.main, d.grad_mask, nullptr, 0, args.max_step);
            } else {
                cudaStream_t aux = args.overlap ? d.aux : d.main;
#ifdef MOBIUSE_TRAIN_ABLATE
                // A12 off: remaining entity updates run on main after push (no aux∥push).
                if (!args.comm_overlap) {
                    aux = d.main;
                }
#endif
                check_cuda(cudaMemcpyAsync(b.device + b.order_offset, b.host + b.order_offset,
                               static_cast<size_t>(b.ent_rows) * sizeof(int), cudaMemcpyHostToDevice, d.copy),
                    "order H2D");
                check_cuda(cudaMemcpyAsync(b.device + b.push_offset, b.host + b.push_offset,
                               static_cast<size_t>(b.push_count) * 3 * sizeof(int), cudaMemcpyHostToDevice, d.copy),
                    "push H2D");
                check_cuda(cudaEventRecord(b.push_copied, d.copy), "record push copy");
                check_cuda(cudaStreamWaitEvent(d.main, b.push_copied, 0), "wait push copy");
                for (int q = 0; q < P; ++q) {
                    if (q != p) {
                        check_cuda(cudaStreamWaitEvent(d.main, devices[q].read_done, 0), "wait read");
                    }
                }
                const int* order = b.device + b.order_offset;
                mobius_add_split(entrel, acc, ent, d.work.grad1, d.work.grad2, args.lr_shift, d.main, d.grad_mask, order,
                    b.push_rows, args.max_step, d.add_acc, Device::kAddAccRows);
                // The remaining rows only overlap the NVLink-bound push, not the pushed rows' update.
                check_cuda(cudaEventRecord(d.pushed_rows_done, d.main), "record pushed rows");
                mobius_push(entrel, b.device + b.push_offset, b.push_count, peers, d.main);
                __atomic_fetch_add(&push_entries_total_prod, static_cast<long long>(b.push_count), __ATOMIC_RELAXED);
#ifdef MOBIUSE_TRAIN_ABLATE
                __atomic_fetch_add(&push_entries_total, static_cast<long long>(b.push_count), __ATOMIC_RELAXED);
#endif
                if (aux != d.main) {
                    check_cuda(cudaStreamWaitEvent(aux, d.pushed_rows_done, 0), "wait pushed rows");
                }
                mobius_add(entrel, acc, ent, d.work.grad1, d.work.grad2, args.lr_shift, aux, d.grad_mask, order + b.push_rows,
                    b.ent_rows - b.push_rows, args.max_step);
                check_cuda(cudaEventRecord(d.aux_done, aux), "record aux");
            }
            check_cuda(cudaEventRecord(d.push_done, d.main), "record push");
            check_cuda(cudaStreamWaitEvent(d.main, d.aux_done, 0), "wait aux");
            // With rel_reduce the peers read this batch's relation offsets until their rel_done.
            for (int q = 0; q < P; ++q) {
                if (q == p || rel_reduce) {
                    check_cuda(cudaStreamWaitEvent(d.main, devices[q].rel_done, 0), "wait rel");
                }
            }
            check_cuda(cudaEventRecord(b.consumed, d.main), "record consumed");
        }
    };
    auto launch_push = [&](int slot) {
        for_each_gpu([&](int p) { launch_push_gpu(p, slot); });
    };

    auto sync_all = [&]() {
        for (int p = 0; p < P; ++p) {
            check_cuda(cudaSetDevice(p), "cudaSetDevice");
            check_cuda(cudaStreamSynchronize(devices[p].main), "step sync");
        }
    };

    // After the last step (all GPUs idle): every stale replica is refreshed from its owner.
    auto flush_replicas = [&]() {
        if (P == 1) {
            return;
        }
        std::vector<std::vector<int>> lists(P);
        for (int q = 0; q < P; ++q) {
            Partition& g = parts[q];
            for (int i = 0; i < g.visible - g.owned; ++i) {
                if (g.dirty[i]) {
                    g.dirty[i] = 0;
                    lists[g.replica_owner[i]].insert(lists[g.replica_owner[i]].end(), {g.replica_src[i], g.owned + i, q});
                }
            }
        }
        std::vector<int*> device_lists(P, nullptr);
        for (int p = 0; p < P; ++p) {
            Device& d = devices[p];
            check_cuda(cudaSetDevice(p), "cudaSetDevice");
            check_cuda(cudaMalloc(&device_lists[p], std::max<size_t>(lists[p].size(), 1) * sizeof(int)), "flush list");
            check_cuda(cudaMemcpy(device_lists[p], lists[p].data(), lists[p].size() * sizeof(int), cudaMemcpyHostToDevice),
                "flush H2D");
            mobius_push(d.entrel, device_lists[p], static_cast<int>(lists[p].size() / 3), peers, d.main);
        }
        sync_all();
        for (int p = 0; p < P; ++p) {
            check_cuda(cudaSetDevice(p), "cudaSetDevice");
            cudaFree(device_lists[p]);
        }
    };

#ifdef MOBIUSE_TRAIN_ABLATE
    // A13: prebuild round-robin owner→replica triples once; reused every step on the full arm.
    std::vector<std::vector<int>> full_push_lists(P);
    long long replica_total = 0;
    for (int p = 0; p < P; ++p) {
        Partition& g = parts[p];
        replica_total += g.visible - g.owned;
        if (!args.full_replica_push || P == 1) {
            continue;
        }
        std::vector<std::vector<int>> by_peer(P);
        for (int local = 0; local < g.owned; ++local) {
            for (int k = g.rep_offsets[local]; k < g.rep_offsets[local + 1]; ++k) {
                int q = g.rep_peer[k];
                by_peer[q].push_back(local);
                by_peer[q].push_back(g.rep_row[k]);
            }
        }
        std::vector<int>& out = full_push_lists[p];
        for (size_t k = 0;; ++k) {
            bool any = false;
            for (int q = 0; q < P; ++q) {
                if (2 * k < by_peer[q].size()) {
                    out.push_back(by_peer[q][2 * k]);
                    out.push_back(by_peer[q][2 * k + 1]);
                    out.push_back(q);
                    any = true;
                }
            }
            if (!any) {
                break;
            }
        }
    }
    long long full_list_entries = 0;
    for (int p = 0; p < P; ++p) {
        full_list_entries += static_cast<long long>(full_push_lists[p].size() / 3);
    }
    if (args.full_replica_push && P > 1 && full_list_entries != replica_total) {
        std::fprintf(stderr, "A13 full push list entries %lld != replica_total %lld\n", full_list_entries,
            replica_total);
        std::exit(1);
    }
    std::printf("replica_total=%lld\n", replica_total);
    std::fflush(stdout);
    long long push_step_mismatch = 0;
    long long push_steps = 0;
#endif

    // After the current step's plan is fixed and the next one prepared: replica push lists for
    // the current step, then the next step's updates mark replicas stale.
    // indexed: prepare_step already ran push_index / push_reset_flags for slot. with_push: thread 0
    // of each GPU runs launch_push_gpu right after its push_merge while the others run mark_dirty.
    auto plan_pushes = [&](int slot, int next_slot, bool indexed, bool want_push) {
        if (P == 1) {
            if (want_push) {
                launch_push(slot);
            }
            return;
        }
        bool with_push = want_push && T >= 2;
#ifdef MOBIUSE_TRAIN_ABLATE
        // plan_full_push clears the owner's flags that mark_dirty sets.
        with_push = with_push && !args.full_replica_push;
#endif
        std::vector<const BatchBuffer*> next(P);
        for (int q = 0; q < P; ++q) {
            next[q] = &devices[q].buffers[next_slot];
        }
        double step_phase[3] = {};  // index, find, wait + merge
        std::chrono::steady_clock::time_point mark = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(P * T)
        {
            int p = omp_get_thread_num() / T;
            int t = omp_get_thread_num() % T;
            bool lead = omp_get_thread_num() == 0;
            BatchBuffer& b = devices[p].buffers[slot];
            HostState& hs = devices[p].host;
            if (!indexed) {
                push_index(b, hs, t, T);
                if (t == 0) {
                    push_reset_flags(b, hs, P, T);
                }
#pragma omp barrier
            }
            if (lead) {
                step_phase[0] = seconds_since(mark);
                mark = std::chrono::steady_clock::now();
            }
#ifdef MOBIUSE_TRAIN_ABLATE
            if (!args.full_replica_push) {
                push_find(p, parts, next_slot < 0 ? nullptr : &next, b, hs, t, T);
            }
#else
            push_find(p, parts, next_slot < 0 ? nullptr : &next, b, hs, t, T);
#endif
            // Keep the same barrier count on both A13 arms (full skips find but still joins here).
#pragma omp barrier
            if (lead) {
                step_phase[1] = seconds_since(mark);
                mark = std::chrono::steady_clock::now();
            }
            if (t == 0) {
                auto wait_begin = std::chrono::steady_clock::now();
                check_cuda(cudaEventSynchronize(b.push_copied), "wait push buffer");
                step_push_wait[p] = seconds_since(wait_begin);
                auto merge_begin = std::chrono::steady_clock::now();
#ifdef MOBIUSE_TRAIN_ABLATE
                if (args.full_replica_push) {
                    plan_full_push(p, b, hs, parts, full_push_lists[p]);
                } else {
                    push_merge(b, hs, P, T);
                }
#else
                push_merge(b, hs, P, T);
#endif
                step_push_merge[p] = seconds_since(merge_begin);
                if (with_push) {
                    launch_push_gpu(p, slot);
                }
            } else if (with_push && next_slot >= 0) {
                // Owner p's flags were last touched by its push_find (before the barrier above);
                // push_merge and launch_push do not read them.
                mark_dirty(p, devices[p].buffers[next_slot], parts, t - 1, T - 1);
            }
            if (!with_push) {
                // Every owner's push planning is done before any replica is marked stale again.
#pragma omp barrier
                if (lead) {
                    step_phase[2] = seconds_since(mark);
                    mark = std::chrono::steady_clock::now();
                }
                if (next_slot >= 0) {
                    mark_dirty(p, devices[p].buffers[next_slot], parts, t, T);
                }
            }
        }
        if (with_push) {
            step_phase[2] = seconds_since(mark);
            mark = std::chrono::steady_clock::now();
        }
        double wait_max = 0.0;
        double merge_max = 0.0;
        for (int p = 0; p < P; ++p) {
            wait_max = std::max(wait_max, step_push_wait[p]);
            merge_max = std::max(merge_max, step_push_merge[p]);
        }
        push_index_sec += step_phase[0];
        push_find_sec += step_phase[1];
        push_wait_sec += wait_max;
        push_merge_sec += merge_max;
        push_serial_sec += step_phase[2];
        push_tail_sec += seconds_since(mark);
#ifdef MOBIUSE_TRAIN_ABLATE
        if (args.full_replica_push) {
            long long step_sum = 0;
            for (int p = 0; p < P; ++p) {
                step_sum += devices[p].buffers[slot].push_count;
            }
            ++push_steps;
            if (step_sum != replica_total) {
                ++push_step_mismatch;
            }
        }
#endif
        if (want_push && !with_push) {
            launch_push(slot);
        }
    };

    // Epoch e+1 is scheduled while the last step of epoch e runs and its first step is that step's
    // "next" (pushes and prefetch run across the boundary); the epoch loss is copied out
    // asynchronously and printed once the following epoch is under way. Epoch times come from
    // events on GPU 0 at the boundaries.
    unsigned long long* loss_host = nullptr;
    check_cuda(cudaMallocHost(&loss_host, 2 * P * sizeof(unsigned long long)), "pinned loss");
    std::vector<cudaEvent_t> loss_ready(2 * P);
    std::vector<cudaEvent_t> boundary(args.epochs + 1);
    for (int p = 0; p < P; ++p) {
        check_cuda(cudaSetDevice(p), "cudaSetDevice");
        check_cuda(cudaEventCreateWithFlags(&loss_ready[p], cudaEventDisableTiming), "event");
        check_cuda(cudaEventCreateWithFlags(&loss_ready[P + p], cudaEventDisableTiming), "event");
    }
    check_cuda(cudaSetDevice(0), "cudaSetDevice");
    for (cudaEvent_t& e : boundary) {
        check_cuda(cudaEventCreate(&e), "event");
    }
    std::vector<PoolShuffle> shuffles(P);
    std::vector<double> schedule_plan_gpu(P, 0.0);
    double schedule_plan_sec = 0.0;  // schedule_epoch (serial shuffles + chunk plan), max over GPUs
    auto schedule = [&]() {
#pragma omp parallel num_threads(P * T)
        {
            int p = omp_get_thread_num() / T;
            int t = omp_get_thread_num() % T;
            if (args.walk) {
                if (t == 0) {
                    plan[p] = walk_schedule(walk_plans[p], steps, devices[p].host.rng);
                }
            } else {
                for (int pool = 0; pool < 3; ++pool) {
                    shuffle_pool(parts[p].pool[pool], shuffles[p], devices[p].host.rng, t, T);
                }
                if (t == 0) {
                    auto plan_begin = std::chrono::steady_clock::now();
                    plan[p] = schedule_epoch(parts[p], C, steps, devices[p].host.rng);
                    schedule_plan_gpu[p] = seconds_since(plan_begin);
                }
            }
        }
        schedule_plan_sec += *std::max_element(schedule_plan_gpu.begin(), schedule_plan_gpu.end());
    };
    auto report = [&](int epoch) {
        unsigned long long loss_sum = 0;
        std::string per_gpu;
        int half = epoch % 2;
        for (int p = 0; p < P; ++p) {
            check_cuda(cudaEventSynchronize(loss_ready[half * P + p]), "wait loss");
            unsigned long long loss = loss_host[half * P + p];
            loss_sum += loss;
            char text[64];
            int units = args.walk ? steps * units_per_step : pool_units(parts[p], C);
            std::snprintf(text, sizeof(text), "%s%.0f", p ? "," : "", static_cast<double>(loss) / units);
            per_gpu += text;
        }
        float ms = 0.0f;
        check_cuda(cudaEventSynchronize(boundary[epoch + 1]), "wait boundary");
        check_cuda(cudaEventElapsedTime(&ms, boundary[epoch], boundary[epoch + 1]), "elapsed");
        std::printf(
            "epoch %d triples=%d loss_sum=%llu loss_mean=%.4f time=%.3fs dist_sec=%.3f loss/unit=[%s]\n", epoch + 1,
            train_count, loss_sum, static_cast<double>(loss_sum) / std::max(train_count, 1), ms / 1e3,
            dist_gpu0[static_cast<size_t>(epoch)], per_gpu.c_str());
        std::fflush(stdout);
    };

    // Gather owned entity rows (and GPU 0's relations) into the single-GPU checkpoint layout
    // (data1 table then data2 table, global row order); tables[p] = GPU p's local data1 | data2.
    auto local_row = [&](const std::vector<uint8_t>& table, const Partition& g, int plane, int local) {
        return table.data() + (static_cast<size_t>(plane) * g.rows + local) * pairs;
    };
    auto global_row = [&](std::vector<uint8_t>& result, int plane, int row) {
        return result.data() + (static_cast<size_t>(plane) * (E + R) + row) * pairs;
    };
    auto gather = [&](std::vector<uint8_t>& result, std::vector<std::vector<uint8_t>>& tables) {
        for (int p = 0; p < P; ++p) {
            Device& d = devices[p];
            Partition& g = *d.part;
            check_cuda(cudaSetDevice(p), "cudaSetDevice");
            tables[p].resize(2 * static_cast<size_t>(g.rows) * pairs);
            check_cuda(cudaMemcpy(tables[p].data(), d.entrel.data1, tables[p].size(), cudaMemcpyDeviceToHost),
                "copy back");
            for (int plane = 0; plane < 2; ++plane) {
                for (int local = 0; local < g.rows; ++local) {
                    if (local < g.owned || (p == 0 && local >= g.visible)) {
                        std::memcpy(global_row(result, plane, g.local_to_global[local]),
                            local_row(tables[p], g, plane, local), pairs);
                    }
                }
            }
        }
    };
    auto save_checkpoint = [&](const std::string& path, std::vector<uint8_t>&& result) {
        Checkpoint checkpoint;
        checkpoint.rows = E + R;
        checkpoint.pairs = pairs;
        checkpoint.entities = E;
        checkpoint.relations = R;
        checkpoint.k_alpha = args.k_alpha;
        checkpoint.data = std::move(result);
        write_checkpoint(path, checkpoint);
        std::printf("wrote %s\n", path.c_str());
        std::fflush(stdout);
    };
    // Snapshot <checkpoint>.e<epoch> every save_every epochs; excluded from the training time.
    double snapshot_seconds = 0.0;
    auto snapshot = [&](int epoch) {
        auto begin = std::chrono::steady_clock::now();
        for (int p = 0; p < P; ++p) {
            check_cuda(cudaSetDevice(p), "cudaSetDevice");
            check_cuda(cudaDeviceSynchronize(), "snapshot sync");
        }
        std::vector<uint8_t> result(2 * static_cast<size_t>(E + R) * pairs);
        std::vector<std::vector<uint8_t>> tables(P);
        gather(result, tables);
        save_checkpoint(args.checkpoint + ".e" + std::to_string(epoch), std::move(result));
        snapshot_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    };

    for (int p = 0; p < P; ++p) {
        check_cuda(cudaSetDevice(p), "cudaSetDevice");
        check_cuda(cudaDeviceSynchronize(), "sync before training");
    }
    auto train_started = std::chrono::steady_clock::now();
    check_cuda(cudaSetDevice(0), "cudaSetDevice");
    check_cuda(cudaEventRecord(boundary[0], devices[0].main), "record boundary");
    schedule();
    for (int p = 0; p < P; ++p) {
        check_cuda(cudaSetDevice(p), "cudaSetDevice");
        check_cuda(cudaMemsetAsync(devices[p].work.loss, 0, sizeof(unsigned long long), devices[p].main), "zero loss");
    }
    // Host wall time per loop phase (the GPUs wait whenever the host falls behind).
    double host_seconds[6] = {};
    auto timed = [&](int phase, auto&& body) {
        auto begin = std::chrono::steady_clock::now();
        body();
        host_seconds[phase] += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    };
    int cur = 0;
    const bool early_index = P > 1 && T > 1;
    // Launch from inside prepare_step (thread 1 of each GPU, beside thread 0's sampling).
    bool fused_launch = P > 1 && T >= 3 && args.overlap && !args.nccl_rel && !args.profile_rel &&
        args.vis_hard == 0 && args.adv_cand == 0;
#ifdef MOBIUSE_TRAIN_ABLATE
    fused_launch = fused_launch && args.cpu_overlap;
#endif
    prepare_step(0, cur, 0, -1, -1);
    upload_step(cur);
    if (P > 1) {
        for (int p = 0; p < P; ++p) {
            mark_dirty(p, devices[p].buffers[cur], parts, 0, 1);
        }
    }
    const unsigned lr_shift_before = args.lr_shift;
    const unsigned lr_shift_rel_before = args.lr_shift_rel;
    for (int epoch = 0; epoch < args.epochs; ++epoch) {
        if (args.lr_decay_epoch > 0 && epoch + 1 == args.lr_decay_epoch) {
            for (int p = 0; p < P; ++p) {
                check_cuda(cudaSetDevice(p), "cudaSetDevice");
                check_cuda(cudaDeviceSynchronize(), "lr-decay sync");
            }
            unsigned ent_delta = args.lr_shift_after - args.lr_shift;
            unsigned rel_delta = args.lr_shift_rel_after - args.lr_shift_rel;
            for (int p = 0; p < P; ++p) {
                check_cuda(cudaSetDevice(p), "cudaSetDevice");
                accs_shl(devices[p].acc_ent, ent_delta);
                accs_shl(devices[p].acc_rel, rel_delta);
            }
            for (int p = 0; p < P; ++p) {
                check_cuda(cudaSetDevice(p), "cudaSetDevice");
                check_cuda(cudaDeviceSynchronize(), "lr-decay rescale sync");
            }
            args.lr_shift = args.lr_shift_after;
            args.lr_shift_rel = args.lr_shift_rel_after;
            std::printf("lr-decay epoch=%d: lr_shift %u→%u rel_lr_shift %u→%u\n", epoch + 1, lr_shift_before,
                args.lr_shift, lr_shift_rel_before, args.lr_shift_rel);
            std::fflush(stdout);
        }
        for (int s = 0; s < steps; ++s) {
            dist_epoch_now = epoch;
            int nxt = 1 - cur;
            bool last_step = s + 1 == steps;
            bool more = !last_step || epoch + 1 < args.epochs;
            long long next_global = last_step ? 1LL * (epoch + 1) * steps : 1LL * epoch * steps + (s + 1);
            if (fused_launch && more) {
                // schedule() only reorders the pools and draws from the GPUs' rng after this
                // epoch's last sample, so it may run before the last step is launched.
                if (last_step) {
                    timed(1, [&] { schedule(); });
                }
                timed(2, [&] { prepare_step(last_step ? 0 : s + 1, nxt, next_global, cur, cur); });
                timed(3, [&] { upload_step(nxt); });
                timed(4, [&] { plan_pushes(cur, nxt, true, true); });
                cur = nxt;
                continue;
            }
            timed(0, [&] { launch_step(cur); });
            if (!args.overlap) {
                sync_all();
#ifdef MOBIUSE_TRAIN_ABLATE
            } else if (!args.cpu_overlap) {
                // A11 off: all GPUs have submitted this step; wait only for main fwd+bwd.
                // Do not wait on grad_done (too early) or b.consumed (needs next batch first).
                for (int p = 0; p < P; ++p) {
                    check_cuda(cudaSetDevice(p), "cudaSetDevice");
                    check_cuda(cudaEventSynchronize(devices[p].fwd_bwd_done), "wait fwd_bwd");
                }
#endif
            }
            if (more) {
                if (last_step) {
                    timed(1, [&] { schedule(); });
                }
                timed(2, [&] { prepare_step(last_step ? 0 : s + 1, nxt, next_global, early_index ? cur : -1, -1); });
                timed(3, [&] { upload_step(nxt); });
            }
            timed(4, [&] { plan_pushes(cur, more ? nxt : -1, more && early_index, false); });
            timed(5, [&] { launch_push(cur); });
            if (!args.overlap) {
                sync_all();
            }
            cur = nxt;
        }
        int half = epoch % 2;
        for (int p = 0; p < P; ++p) {
            Device& d = devices[p];
            check_cuda(cudaSetDevice(p), "cudaSetDevice");
            check_cuda(cudaMemcpyAsync(&loss_host[half * P + p], d.work.loss, sizeof(unsigned long long),
                           cudaMemcpyDeviceToHost, d.main), "loss");
            check_cuda(cudaEventRecord(loss_ready[half * P + p], d.main), "record loss");
            check_cuda(cudaMemsetAsync(d.work.loss, 0, sizeof(unsigned long long), d.main), "zero loss");
        }
        check_cuda(cudaSetDevice(0), "cudaSetDevice");
        check_cuda(cudaEventRecord(boundary[epoch + 1], devices[0].main), "record boundary");
        if (epoch > 0) {
            report(epoch - 1);
        }
        if (args.save_every > 0 && (epoch + 1) % args.save_every == 0 && epoch + 1 < args.epochs) {
            snapshot(epoch + 1);
        }
    }
    sync_all();
    for (int i = 0; i < Device::kDistRing; ++i) {
        flush_dist(i);
    }
    flush_replicas();
    double total_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - train_started).count() - snapshot_seconds;
    if (args.epochs > 0) {
        report(args.epochs - 1);
    }
    std::printf("host_threads_per_gpu=%d host_sec launch=%.2f schedule=%.2f prepare=%.2f upload=%.2f plan_pushes=%.2f launch_push=%.2f\n",
        host_threads, host_seconds[0], host_seconds[1], host_seconds[2], host_seconds[3], host_seconds[4], host_seconds[5]);
    std::printf(
        "prepare_sec wait=%.2f sample=%.2f launch=%.2f lookup=%.2f allocate=%.2f fill=%.2f finish=%.2f rel=%.2f "
        "(union=%.2f prepare_relations=%.2f region=%.2f)\n",
        prepare_wait_sec, prepare_sample_sec, prepare_launch_sec, prepare_lookup_sec, prepare_allocate_sec, prepare_fill_sec,
        prepare_finish_sec, prepare_rel_sec, prepare_rel_union_sec, prepare_rel_prep_sec, prepare_rel_region_sec);
    std::printf("plan_pushes_sec index=%.2f find=%.2f wait=%.2f merge=%.2f wait_merge=%.2f tail=%.2f\n",
        push_index_sec, push_find_sec, push_wait_sec, push_merge_sec, push_serial_sec, push_tail_sec);
    std::printf("schedule_sec plan=%.2f\n", schedule_plan_sec);
    std::printf("train_total_time_sec=%.3f triples=%d neg_sample_size=%d epochs=%d gpus=%d\n", total_seconds,
        train_count, K, args.epochs, P);
    // A14: application-layer relation payload vs replica push (flush_replicas excluded from push total).
    std::printf(
        "comm_app_bytes rel_remote_read=%lld rel_remote_write=%lld rel_total=%lld "
        "replica_push_entries=%lld replica_push_bytes=%lld note=application_payload_not_nvlink_counter\n",
        rel_remote_read_bytes, rel_remote_write_bytes, rel_remote_read_bytes + rel_remote_write_bytes,
        push_entries_total_prod, push_entries_total_prod * 2LL * pairs);
    if (args.profile_rel) {
        std::printf("rel_sync_profile steps=%lld maxgpu_ms_sum=%.3f mean_ms_per_step=%.4f\n", rel_sync_steps,
            rel_sync_ms_sum, rel_sync_steps > 0 ? rel_sync_ms_sum / rel_sync_steps : 0.0);
    }
#ifdef MOBIUSE_TRAIN_ABLATE
    // Exclude end-of-train flush_replicas; step pushes only (matches A12/A13 transfer-volume checks).
    std::printf("push_entries_total=%lld push_app_bytes_total=%lld\n", push_entries_total,
        push_entries_total * 2LL * pairs);
    if (args.full_replica_push) {
        std::printf(
            "replica_push_check replica_total=%lld steps=%lld step_entry_mismatch=%lld "
            "mean_entries_per_step=%.4f\n",
            replica_total, push_steps, push_step_mismatch,
            push_steps > 0 ? static_cast<double>(push_entries_total) / push_steps : 0.0);
    }
#endif
    std::fflush(stdout);

    std::vector<uint8_t> result(2 * static_cast<size_t>(E + R) * pairs);
    std::vector<std::vector<uint8_t>> tables(P);
    gather(result, tables);
    // After the final flush every replica equals its owner's row and the relation copies agree.
    long long replica_mismatch = 0;
    long long relation_mismatch = 0;
    for (int p = 0; p < P; ++p) {
        Partition& g = *devices[p].part;
        for (int local = g.owned; local < g.rows; ++local) {
            bool same = true;
            for (int plane = 0; plane < 2; ++plane) {
                same &= std::memcmp(local_row(tables[p], g, plane, local),
                            global_row(result, plane, g.local_to_global[local]), pairs) == 0;
            }
            if (!same) {
                ++(local < g.visible ? replica_mismatch : relation_mismatch);
            }
        }
    }
    std::printf("consistency replica_mismatch=%lld relation_mismatch=%lld\n", replica_mismatch, relation_mismatch);
    tables.clear();
    save_checkpoint(args.checkpoint, std::move(result));

    cudaFreeHost(loss_host);
    for (int p = 0; p < P; ++p) {
        Device& d = devices[p];
        check_cuda(cudaSetDevice(p), "cudaSetDevice");
        for (BatchBuffer& b : d.buffers) {
            cudaFreeHost(b.host);
            cudaFree(b.device);
            cudaEventDestroy(b.copied);
            cudaEventDestroy(b.push_copied);
            cudaEventDestroy(b.consumed);
        }
        if (p == 0) {
            for (int i = 0; i < Device::kDistRing; ++i) {
                cudaEventDestroy(d.dist_begin[i]);
                cudaEventDestroy(d.dist_end[i]);
            }
        }
        workspace_destroy(d.work);
        cudaFree(const_cast<unsigned long long*>(d.known.keys));
        embeds_destroy(d.entrel);
        accs_destroy(d.acc_ent);
        accs_destroy(d.acc_rel);
        cudaFree(d.grad_mask);
        cudaFree(d.rel_step[0]);
        cudaFree(d.rel_step[1]);
        cudaFree(d.rel_acc);
        cudaFree(d.add_acc);
        cudaFree(d.vis_pos);
        cudaFree(d.vis_out_tail);
        cudaFree(d.vis_out_head);
        cudaFree(d.vis_cand_tail);
        cudaFree(d.vis_cand_head);
        cudaFree(d.adv_pos);
        cudaFree(d.adv_cand_tail);
        cudaFree(d.adv_cand_head);
        cudaFree(d.adv_dist_tail);
        cudaFree(d.adv_dist_head);
        if (P > 1) {
            ncclCommDestroy(comms[p]);
        }
    }
    return 0;
}
