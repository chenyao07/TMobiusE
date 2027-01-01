// UINT8 MöbiusE CUDA trainer for FB15K (INT8 pathway, split SoA embeddings).
//
// Run from mobiuse-kernel/ (or via `make train`):
//
//   ./train_bin --data ../data/FB15k
//
// Defaults: n=5120 (dim=10240), q=2 (k_alpha=1), gamma=75000, neg_sample_size=256 shared per
// chunk of 256 positives for both head and tail corruption, batch=1024 (rounded up to a multiple
// of neg_sample_size as in DGL-KE), epochs=1000, OpenMP=4 for CPU neg sampling with a pinned
// double buffer overlapped with GPU batch training; fixed-point lr 2^{-16} via Acc>>8.
// --neg-mode independent: K tail + K head negatives per positive instead, redrawn (up to 10
// draws) while the corrupted triple is a training triple.
// Prints train_total_time_sec at the end.

#include "mobius.cuh"

#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kMaxDraws = 10;  // independent: draws per negative while it hits a training triple

struct Arguments {
    std::string data = "../data/FB15k";
    int epochs = 1000;
    int batch_size = 1024;
    int neg_size = 256;
    bool independent = false;
    int num_rings = 5120;
    int32_t margin = 75000;
    unsigned k_alpha = 1;  // q = 2
    unsigned lr_shift = 8; // lr = 2^{-8-lr_shift}; up to 2K hinge terms per positive are summed
    int seed = 1;
    int gpu = 0;
    int omp_threads = 4;  // OpenMP threads for CPU negative sampling
    std::string checkpoint = "../checkpoints/mobiuse_int8_fb15k.bin";
};

void check_cuda(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(error));
        std::exit(1);
    }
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
    int num_entities = 0;
    int num_relations = 0;
    std::vector<int> triples;
};

Dataset load_fb15k(const std::string& directory) {
    const char* names[] = {"train", "valid", "test"};
    std::vector<std::vector<std::string>> columns[3];
    std::vector<std::string> entity_names;
    std::vector<std::string> relation_names;
    for (int split = 0; split < 3; ++split) {
        std::string path = directory + "/" + names[split] + ".txt";
        for (int column = 0; column < 3; ++column) {
            columns[split].push_back(read_column(path, column));
        }
        if (columns[split][0].size() != columns[split][1].size() ||
            columns[split][0].size() != columns[split][2].size()) {
            std::fprintf(stderr, "broken triple file %s\n", path.c_str());
            std::exit(1);
        }
        entity_names.insert(entity_names.end(), columns[split][0].begin(), columns[split][0].end());
        entity_names.insert(entity_names.end(), columns[split][2].begin(), columns[split][2].end());
        relation_names.insert(relation_names.end(), columns[split][1].begin(), columns[split][1].end());
    }
    std::sort(entity_names.begin(), entity_names.end());
    entity_names.erase(std::unique(entity_names.begin(), entity_names.end()), entity_names.end());
    std::sort(relation_names.begin(), relation_names.end());
    relation_names.erase(std::unique(relation_names.begin(), relation_names.end()), relation_names.end());

    Dataset data;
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

// Pinned host batch: [pos 3*cap | neg (tail) negs | neg_head negs (independent) | rows | offsets |
// entries], copied with one H2D.
struct BatchBuffer {
    int* host = nullptr;
    int* device = nullptr;
    size_t ints = 0;
    size_t neg_offset = 0;
    size_t neg_head_offset = 0;
    size_t rows_offset = 0;
    size_t offsets_offset = 0;
    size_t entries_offset = 0;
    int count = 0;
    int row_count = 0;
    int entry_count = 0;
    cudaEvent_t copied{};
};

void batch_buffer_create(BatchBuffer& buffer, const GradLayout& layout, bool independent) {
    size_t cap = static_cast<size_t>(layout.capacity);
    size_t negcap = static_cast<size_t>(layout.neg_capacity);
    // Shared: one id per negative for both sides; independent: tail and head ids per pair.
    size_t max_rows = 3 * cap + (independent ? 2 : 1) * negcap;
    buffer.neg_offset = 3 * cap;
    buffer.neg_head_offset = buffer.neg_offset + negcap;
    buffer.rows_offset = buffer.neg_head_offset + (independent ? negcap : 0);
    buffer.offsets_offset = buffer.rows_offset + max_rows;
    buffer.entries_offset = buffer.offsets_offset + max_rows + 1;
    buffer.ints = buffer.entries_offset + 7 * cap + 2 * negcap;
    check_cuda(cudaMallocHost(&buffer.host, buffer.ints * sizeof(int)), "pinned batch");
    check_cuda(cudaMalloc(&buffer.device, buffer.ints * sizeof(int)), "device batch");
    check_cuda(cudaEventCreateWithFlags(&buffer.copied, cudaEventDisableTiming), "event");
}

struct Sampler {
    int num_entities;
    int neg_size;   // K: shared negatives per chunk, or B per side per positive (independent)
    bool independent;
    int threads;
    std::vector<std::mt19937> rng;
    const std::vector<unsigned long long>* known;  // sorted training triple keys (independent)
    std::vector<int> slot_of_row;
    std::vector<int> rows;
    std::vector<int> offsets;
    std::vector<int> entries;
};

bool is_known(const std::vector<unsigned long long>& known, int h, int r, int t) {
    return std::binary_search(known.begin(), known.end(), triple_key(h, r, t));
}

void prepare_batch(
    const std::vector<int>& order,
    int begin,
    int end,
    const std::vector<int>& triples,
    const GradLayout& layout,
    Sampler& sampler,
    BatchBuffer& buffer) {
    int count = end - begin;
    int K = sampler.neg_size;
    int* pos = buffer.host;
    int* neg = buffer.host + buffer.neg_offset;
    int* neg_head = buffer.host + buffer.neg_head_offset;
    if (sampler.independent) {
        // Each OpenMP thread takes whole positives: K tail and K head negatives, never the replaced
        // entity, redrawn while the corrupted triple is a training triple (up to kMaxDraws draws).
        const std::vector<unsigned long long>& known = *sampler.known;
#pragma omp parallel num_threads(sampler.threads)
        {
            std::mt19937& rng = sampler.rng[static_cast<size_t>(omp_get_thread_num())];
            std::uniform_int_distribution<int> other(0, sampler.num_entities - 2);
#pragma omp for schedule(static)
            for (int local = 0; local < count; ++local) {
                const int* tr = triples.data() + static_cast<size_t>(order[begin + local]) * 3;
                std::memcpy(pos + local * 3, tr, 3 * sizeof(int));
                int h = tr[0];
                int r = tr[1];
                int t = tr[2];
                for (int b = 0; b < K; ++b) {
                    int e = 0;
                    for (int draw = 0; draw < kMaxDraws; ++draw) {
                        e = other(rng);
                        e += e >= t ? 1 : 0;
                        if (!is_known(known, h, r, e)) {
                            break;
                        }
                    }
                    neg[static_cast<size_t>(local) * K + b] = e;
                    for (int draw = 0; draw < kMaxDraws; ++draw) {
                        e = other(rng);
                        e += e >= h ? 1 : 0;
                        if (!is_known(known, e, r, t)) {
                            break;
                        }
                    }
                    neg_head[static_cast<size_t>(local) * K + b] = e;
                }
            }
        }
        build_scatter_plan(pos, neg, nullptr, count, K, layout, sampler.slot_of_row, sampler.rows, sampler.offsets,
            sampler.entries, 1, K, neg_head);
    } else {
        int chunks = chunk_count(count, K);
        // Each OpenMP thread takes whole chunks: copy its positives, then draw its K shared entities.
#pragma omp parallel num_threads(sampler.threads)
        {
            std::mt19937& rng = sampler.rng[static_cast<size_t>(omp_get_thread_num())];
            std::uniform_int_distribution<int> entity(0, sampler.num_entities - 1);
#pragma omp for schedule(static)
            for (int chunk = 0; chunk < chunks; ++chunk) {
                int stop = std::min((chunk + 1) * K, count);
                for (int local = chunk * K; local < stop; ++local) {
                    std::memcpy(pos + local * 3, triples.data() + static_cast<size_t>(order[begin + local]) * 3,
                        3 * sizeof(int));
                }
                for (int j = 0; j < K; ++j) {
                    neg[chunk * K + j] = entity(rng);
                }
            }
        }
        build_scatter_plan(
            pos, neg, nullptr, count, K, layout, sampler.slot_of_row, sampler.rows, sampler.offsets, sampler.entries);
    }
    std::copy(sampler.rows.begin(), sampler.rows.end(), buffer.host + buffer.rows_offset);
    std::copy(sampler.offsets.begin(), sampler.offsets.end(), buffer.host + buffer.offsets_offset);
    std::copy(sampler.entries.begin(), sampler.entries.end(), buffer.host + buffer.entries_offset);
    buffer.count = count;
    buffer.row_count = static_cast<int>(sampler.rows.size());
    buffer.entry_count = static_cast<int>(sampler.entries.size());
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
        } else if (key == "--epochs") {
            args.epochs = std::atoi(need(key).c_str());
        } else if (key == "--batch-size") {
            args.batch_size = std::atoi(need(key).c_str());
        } else if (key == "--neg-sample-size") {
            args.neg_size = std::atoi(need(key).c_str());
        } else if (key == "--neg-mode") {
            std::string mode = need(key);
            if (mode != "shared" && mode != "independent") {
                std::fprintf(stderr, "neg-mode must be shared or independent\n");
                std::exit(1);
            }
            args.independent = mode == "independent";
        } else if (key == "--num-rings") {
            args.num_rings = std::atoi(need(key).c_str());
        } else if (key == "--margin") {
            args.margin = static_cast<int32_t>(std::atoi(need(key).c_str()));
        } else if (key == "--k") {
            args.k_alpha = static_cast<unsigned>(std::atoi(need(key).c_str()));
        } else if (key == "--lr-shift") {
            args.lr_shift = static_cast<unsigned>(std::atoi(need(key).c_str()));
        } else if (key == "--seed") {
            args.seed = std::atoi(need(key).c_str());
        } else if (key == "--gpu") {
            args.gpu = std::atoi(need(key).c_str());
        } else if (key == "--omp-threads") {
            args.omp_threads = std::atoi(need(key).c_str());
        } else if (key == "--checkpoint") {
            args.checkpoint = need(key);
        } else {
            std::fprintf(stderr, "unknown argument %s\n", key.c_str());
            std::exit(1);
        }
    }
    if (args.k_alpha > 8) {
        std::fprintf(stderr, "k must be <= 8\n");
        std::exit(1);
    }
    if (args.lr_shift > kMaxLrShift) {
        std::fprintf(stderr, "lr-shift must be <= %u\n", kMaxLrShift);
        std::exit(1);
    }
    if (args.num_rings <= 0 || args.num_rings % 4 != 0) {
        std::fprintf(stderr, "num-rings must be a multiple of 4 (4 tori per 32-bit word of a plane)\n");
        std::exit(1);
    }
    // n_i <= 2K must fit the int16 gradient rows.
    if (args.neg_size <= 0 || args.neg_size > 16383) {
        std::fprintf(stderr, "neg-sample-size must be in [1, 16383]\n");
        std::exit(1);
    }
    // DGL-KE get_compatible_batch_size: round up to a multiple of neg_sample_size (shared chunks).
    if (!args.independent && args.neg_size < args.batch_size && args.batch_size % args.neg_size != 0) {
        int adjusted = (args.batch_size + args.neg_size - 1) / args.neg_size * args.neg_size;
        std::printf("batch_size %d -> %d (multiple of neg_sample_size %d)\n", args.batch_size, adjusted, args.neg_size);
        args.batch_size = adjusted;
    }
    args.batch_size = std::max(args.batch_size, 1);
    return args;
}

}  // namespace

int main(int argc, char** argv) {
    Arguments args = parse_args(argc, argv);
    check_cuda(cudaSetDevice(args.gpu), "cudaSetDevice");
    Dataset data = load_fb15k(args.data);
    int train_count = static_cast<int>(data.triples.size() / 3);
    int pairs = args.num_rings;
    int rows = data.num_entities + data.num_relations;
    int batch_size = args.batch_size;
    int K = args.neg_size;
    int B = args.independent ? K : 0;
    std::printf(
        "%s entities=%d relations=%d train=%d dim=%d (split %d+%d) neg_mode=%s neg_sample_size=%d batch=%d epochs=%d "
        "k=%u q=%u margin=%d lr_shift=%u\n",
        args.data.c_str(),
        data.num_entities,
        data.num_relations,
        train_count,
        2 * pairs,
        pairs,
        pairs,
        args.independent ? "independent" : "shared",
        K,
        batch_size,
        args.epochs,
        args.k_alpha,
        1u << args.k_alpha,
        args.margin,
        args.lr_shift);
    std::fflush(stdout);

    std::vector<unsigned long long> known;
    if (args.independent) {
        if (rows >= (1 << 21)) {
            std::fprintf(stderr, "independent negatives need fewer than 2^21 rows for triple keys\n");
            return 1;
        }
        known.reserve(train_count);
        for (int i = 0; i < train_count; ++i) {
            known.push_back(triple_key(data.triples[i * 3], data.triples[i * 3 + 1], data.triples[i * 3 + 2]));
        }
        std::sort(known.begin(), known.end());
    }

    std::mt19937 rng(args.seed);
    std::uniform_int_distribution<int> uniform(0, 255);
    std::vector<uint8_t> host_embed(2 * static_cast<size_t>(rows) * pairs);  // data1 table, then data2
    for (size_t index = 0; index < host_embed.size(); ++index) {
        host_embed[index] = static_cast<uint8_t>(uniform(rng));
    }

    int width = args.independent ? B : K;
    int32_t* device_pos_dist = nullptr;
    int32_t* device_neg_head_dist = nullptr;
    int32_t* device_neg_tail_dist = nullptr;
    int32_t* device_scores_head = nullptr;
    int32_t* device_scores_tail = nullptr;
    size_t cells = static_cast<size_t>(batch_size) * width;
    Embeds entrel = embeds_create(rows, pairs);
    Accs grad = accs_create(rows, pairs, acc_bytes(args.lr_shift));
    check_cuda(cudaMalloc(&device_pos_dist, static_cast<size_t>(batch_size) * sizeof(int32_t)), "pos dist");
    check_cuda(cudaMalloc(&device_neg_head_dist, cells * sizeof(int32_t)), "head dist");
    check_cuda(cudaMalloc(&device_neg_tail_dist, cells * sizeof(int32_t)), "tail dist");
    check_cuda(cudaMalloc(&device_scores_head, cells * sizeof(int32_t)), "head scores");
    check_cuda(cudaMalloc(&device_scores_tail, cells * sizeof(int32_t)), "tail scores");
    check_cuda(cudaMemcpy(entrel.data1, host_embed.data(), host_embed.size(), cudaMemcpyHostToDevice), "copy embed");
    host_embed.clear();
    host_embed.shrink_to_fit();

    Workspace work = workspace_create(batch_size, K, pairs, B);
    cudaStream_t stream;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");

    // Host double buffer: train current while OpenMP samples the next batch.
    BatchBuffer buffers[2];
    batch_buffer_create(buffers[0], work.layout, args.independent);
    batch_buffer_create(buffers[1], work.layout, args.independent);
    Sampler sampler;
    sampler.num_entities = data.num_entities;
    sampler.neg_size = K;
    sampler.independent = args.independent;
    sampler.threads = std::max(args.omp_threads, 1);
    sampler.known = &known;
    for (int tid = 0; tid < sampler.threads; ++tid) {
        sampler.rng.emplace_back(rng());
    }
    sampler.slot_of_row.assign(rows, -1);

    std::vector<int> order(train_count);
    std::iota(order.begin(), order.end(), 0);
    double total_seconds = 0.0;

    for (int epoch = 0; epoch < args.epochs; ++epoch) {
        auto started = std::chrono::steady_clock::now();
        std::shuffle(order.begin(), order.end(), rng);
        check_cuda(cudaMemsetAsync(work.loss, 0, sizeof(unsigned long long), stream), "zero loss");
        int cur = 0;
        prepare_batch(order, 0, std::min(batch_size, train_count), data.triples, work.layout, sampler, buffers[cur]);
        for (int begin = 0; begin < train_count; begin += batch_size) {
            int end = std::min(begin + batch_size, train_count);
            BatchBuffer& batch = buffers[cur];
            check_cuda(
                cudaMemcpyAsync(batch.device, batch.host, (batch.entries_offset + batch.entry_count) * sizeof(int),
                    cudaMemcpyHostToDevice, stream),
                "batch H2D");
            check_cuda(cudaEventRecord(batch.copied, stream), "record copy");

            Triplets triples{batch.device, batch.device + batch.neg_offset, batch.count, K, nullptr, B,
                args.independent ? batch.device + batch.neg_head_offset : nullptr};
            ScatterPlan plan{batch.device + batch.rows_offset, batch.device + batch.offsets_offset,
                batch.device + batch.entries_offset, batch.row_count};
            // Launch GPU work first, then prefetch the next batch on CPU (overlap).
            mobius_dist(entrel, triples, args.k_alpha, work, device_pos_dist, device_neg_head_dist,
                device_neg_tail_dist, stream);
            mobius_scores(triples, args.margin, device_pos_dist, device_neg_head_dist, device_neg_tail_dist,
                device_scores_head, device_scores_tail, work, stream);
            mobius_grad(entrel, triples, args.k_alpha, device_scores_head, device_scores_tail, work, stream);
            mobius_add(entrel, grad, plan, work.grad1, work.grad2, args.lr_shift, stream);

            int next_begin = end;
            if (next_begin < train_count) {
                int nxt = 1 - cur;
                // The other buffer's previous H2D must finish before it is overwritten.
                check_cuda(cudaEventSynchronize(buffers[nxt].copied), "wait buffer");
                prepare_batch(order, next_begin, std::min(next_begin + batch_size, train_count), data.triples,
                    work.layout, sampler, buffers[nxt]);
                cur = nxt;
            }
        }
        unsigned long long loss_sum = 0;
        check_cuda(cudaMemcpyAsync(&loss_sum, work.loss, sizeof(loss_sum), cudaMemcpyDeviceToHost, stream), "loss");
        check_cuda(cudaStreamSynchronize(stream), "epoch sync");
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        total_seconds += seconds;
        std::printf(
            "epoch %d triples=%d loss_sum=%llu loss_mean=%.4f time=%.3fs\n",
            epoch + 1,
            train_count,
            loss_sum,
            static_cast<double>(loss_sum) / std::max(train_count, 1),
            seconds);
        std::fflush(stdout);
    }

    std::printf(
        "train_total_time_sec=%.3f triples=%d neg_mode=%s neg_sample_size=%d epochs=%d\n",
        total_seconds,
        train_count,
        args.independent ? "independent" : "shared",
        K,
        args.epochs);
    std::fflush(stdout);

    Checkpoint checkpoint;
    checkpoint.rows = rows;
    checkpoint.pairs = pairs;
    checkpoint.entities = data.num_entities;
    checkpoint.relations = data.num_relations;
    checkpoint.k_alpha = args.k_alpha;
    checkpoint.data.resize(2 * static_cast<size_t>(rows) * pairs);
    check_cuda(cudaMemcpy(checkpoint.data.data(), entrel.data1, checkpoint.data.size(), cudaMemcpyDeviceToHost),
        "copy back");
    write_checkpoint(args.checkpoint, checkpoint);
    std::printf("wrote %s\n", args.checkpoint.c_str());
    for (BatchBuffer& buffer : buffers) {
        cudaFreeHost(buffer.host);
        cudaFree(buffer.device);
        cudaEventDestroy(buffer.copied);
    }
    for (int32_t* p : {device_pos_dist, device_neg_head_dist, device_neg_tail_dist, device_scores_head,
             device_scores_tail}) {
        cudaFree(p);
    }
    workspace_destroy(work);
    embeds_destroy(entrel);
    accs_destroy(grad);
    cudaStreamDestroy(stream);
    return 0;
}
