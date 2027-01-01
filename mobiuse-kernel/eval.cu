// Filtered evaluation of a UINT8 MöbiusE CUDA checkpoint.
//
// Run from mobiuse-kernel/ (or via `make eval`):
//
//   ./eval_bin --checkpoint ../checkpoints/mobiuse_int8_fb15k.bin --data ../data/FB15k
//
// Prints eval_total_time_sec at the end.

#include "mobius.cuh"

#include <cuda_runtime.h>

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct Pair {
    int first;
    int second;
    bool operator==(const Pair& other) const {
        return first == other.first && second == other.second;
    }
};

struct PairHash {
    size_t operator()(const Pair& pair) const {
        return (static_cast<size_t>(static_cast<unsigned>(pair.first)) << 32) ^ static_cast<unsigned>(pair.second);
    }
};

struct Triple {
    int head;
    int relation;
    int tail;
};

struct RawTriple {
    std::string head;
    std::string relation;
    std::string tail;
};

struct Dataset {
    int num_entities = 0;
    int num_relations = 0;
    std::vector<Triple> train;
    std::vector<Triple> valid;
    std::vector<Triple> test;
};

struct DistsAll {
    int num_entities = 0;
    std::unordered_map<Pair, std::vector<int32_t>, PairHash> tail_rows;
    std::unordered_map<Pair, std::vector<int32_t>, PairHash> head_rows;

    void write_tail(int head, int relation, const int32_t* values) {
        tail_rows[Pair{head, relation}].assign(values, values + num_entities);
    }

    void write_head(int relation, int tail, const int32_t* values) {
        head_rows[Pair{relation, tail}].assign(values, values + num_entities);
    }

    const int32_t* tail_row(int head, int relation) const {
        return tail_rows.at(Pair{head, relation}).data();
    }

    const int32_t* head_row(int relation, int tail) const {
        return head_rows.at(Pair{relation, tail}).data();
    }
};

struct Query {
    int head;
    int relation;
    int tail;
    const int32_t* tail_distances;
    const int32_t* head_distances;
    const std::vector<int>* forbidden_tails;
    const std::vector<int>* forbidden_heads;
};

void check_cuda(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(error));
        std::exit(1);
    }
}

std::vector<RawTriple> read_triples(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(1);
    }
    std::vector<RawTriple> triples;
    RawTriple triple;
    while (input >> triple.head >> triple.relation >> triple.tail) {
        triples.push_back(triple);
    }
    return triples;
}

int lookup_sorted(const std::vector<std::string>& names, const std::string& name) {
    auto found = std::lower_bound(names.begin(), names.end(), name);
    if (found == names.end() || *found != name) {
        std::fprintf(stderr, "unknown name %s\n", name.c_str());
        std::exit(1);
    }
    return static_cast<int>(found - names.begin());
}

Dataset load_fb15k(const std::string& directory) {
    const char* names[] = {"train", "valid", "test"};
    std::vector<RawTriple> splits[3];
    std::vector<std::string> entity_names;
    std::vector<std::string> relation_names;
    for (int split = 0; split < 3; ++split) {
        splits[split] = read_triples(directory + "/" + names[split] + ".txt");
        for (const RawTriple& triple : splits[split]) {
            entity_names.push_back(triple.head);
            entity_names.push_back(triple.tail);
            relation_names.push_back(triple.relation);
        }
    }
    std::sort(entity_names.begin(), entity_names.end());
    entity_names.erase(std::unique(entity_names.begin(), entity_names.end()), entity_names.end());
    std::sort(relation_names.begin(), relation_names.end());
    relation_names.erase(std::unique(relation_names.begin(), relation_names.end()), relation_names.end());

    Dataset data;
    data.num_entities = static_cast<int>(entity_names.size());
    data.num_relations = static_cast<int>(relation_names.size());
    std::vector<Triple>* destinations[] = {&data.train, &data.valid, &data.test};
    for (int split = 0; split < 3; ++split) {
        destinations[split]->reserve(splits[split].size());
        for (const RawTriple& raw : splits[split]) {
            int head = lookup_sorted(entity_names, raw.head);
            int relation = data.num_entities + lookup_sorted(relation_names, raw.relation);
            int tail = lookup_sorted(entity_names, raw.tail);
            destinations[split]->push_back(Triple{head, relation, tail});
        }
    }
    return data;
}

void add_filter(
    std::unordered_map<Pair, std::vector<int>, PairHash>& tails_given_hr,
    std::unordered_map<Pair, std::vector<int>, PairHash>& heads_given_rt,
    const std::vector<Triple>& triples) {
    for (const Triple& triple : triples) {
        tails_given_hr[Pair{triple.head, triple.relation}].push_back(triple.tail);
        heads_given_rt[Pair{triple.relation, triple.tail}].push_back(triple.head);
    }
}

void sort_unique(std::unordered_map<Pair, std::vector<int>, PairHash>& groups) {
    for (auto& entry : groups) {
        std::vector<int>& values = entry.second;
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
    }
}

std::vector<Pair> distinct_pairs(const std::vector<Triple>& triples, bool tail_query) {
    std::unordered_map<Pair, int, PairHash> seen;
    std::vector<Pair> pairs;
    pairs.reserve(triples.size());
    for (const Triple& triple : triples) {
        Pair pair = tail_query ? Pair{triple.head, triple.relation} : Pair{triple.relation, triple.tail};
        if (seen.insert({pair, 1}).second) {
            pairs.push_back(pair);
        }
    }
    return pairs;
}

// Ranks are optimistic (ties with the truth do not count); `tied` gets the number of such ties.
int count_better(
    const int32_t* distances, int32_t truth, const std::vector<int>& forbidden, int num_entities, long long& tied) {
    int better = 0;
    for (int entity = 0; entity < num_entities; ++entity) {
        if (distances[entity] <= truth && !std::binary_search(forbidden.begin(), forbidden.end(), entity)) {
            if (distances[entity] < truth) {
                ++better;
            } else {
                ++tied;
            }
        }
    }
    return better;
}

const std::vector<int>& group_or_empty(const std::unordered_map<Pair, std::vector<int>, PairHash>& groups, Pair key) {
    static const std::vector<int> empty;
    auto found = groups.find(key);
    if (found == groups.end()) {
        return empty;
    }
    return found->second;
}

}  // namespace

int main(int argc, char** argv) {
    std::string data_directory = "../data/FB15k";
    std::string checkpoint = "../checkpoints/mobiuse_int8_fb15k.bin";
    int gpu = 0;
    std::string split = "test";
    for (int index = 1; index < argc; ++index) {
        std::string key = argv[index];
        auto need = [&](const char* name) {
            if (index + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                std::exit(1);
            }
            return std::string(argv[++index]);
        };
        if (key == "--data") {
            data_directory = need("--data");
        } else if (key == "--checkpoint") {
            checkpoint = need("--checkpoint");
        } else if (key == "--gpu") {
            gpu = std::atoi(need("--gpu").c_str());
        } else if (key == "--split") {
            split = need("--split");
            if (split != "test" && split != "valid") {
                std::fprintf(stderr, "--split must be test or valid\n");
                std::exit(1);
            }
        } else {
            std::fprintf(stderr, "unknown argument %s\n", key.c_str());
            std::exit(1);
        }
    }

    check_cuda(cudaSetDevice(gpu), "cudaSetDevice");
    auto eval_started = std::chrono::steady_clock::now();
    Dataset data = load_fb15k(data_directory);
    Checkpoint loaded = read_checkpoint(checkpoint);
    int dim = 2 * loaded.pairs;
    unsigned k_alpha = loaded.k_alpha;
    if (loaded.entities != data.num_entities || loaded.relations != data.num_relations) {
        std::fprintf(
            stderr,
            "checkpoint has %d entities and %d relations, data has %d and %d\n",
            loaded.entities,
            loaded.relations,
            data.num_entities,
            data.num_relations);
        std::exit(1);
    }

    std::unordered_map<Pair, std::vector<int>, PairHash> tails_given_hr;
    std::unordered_map<Pair, std::vector<int>, PairHash> heads_given_rt;
    add_filter(tails_given_hr, heads_given_rt, data.train);
    add_filter(tails_given_hr, heads_given_rt, data.valid);
    add_filter(tails_given_hr, heads_given_rt, data.test);
    sort_unique(tails_given_hr);
    sort_unique(heads_given_rt);

    Embeds entrel = embeds_create(loaded.rows, loaded.pairs);
    int* device_entities = nullptr;
    int32_t* device_distances = nullptr;
    check_cuda(cudaMemcpy(entrel.data1, loaded.data.data(), loaded.data.size(), cudaMemcpyHostToDevice),
        "copy embeddings");
    loaded.data.clear();
    loaded.data.shrink_to_fit();
    std::vector<int> entities(data.num_entities);
    for (int entity = 0; entity < data.num_entities; ++entity) {
        entities[entity] = entity;
    }
    check_cuda(cudaMalloc(&device_entities, entities.size() * sizeof(int)), "entities");
    check_cuda(cudaMemcpy(device_entities, entities.data(), entities.size() * sizeof(int), cudaMemcpyHostToDevice), "copy entities");
    check_cuda(cudaMalloc(&device_distances, entities.size() * sizeof(int32_t)), "distances");

    DistsAll dists_all;
    dists_all.num_entities = data.num_entities;
    std::vector<int32_t> host_distances(data.num_entities);
    const std::vector<Triple>& targets = split == "test" ? data.test : data.valid;
    std::vector<Pair> tail_pairs = distinct_pairs(targets, true);
    std::vector<Pair> head_pairs = distinct_pairs(targets, false);
    std::printf(
        "checkpoint=%s entities=%d relations=%d dim=%d k=%u %s=%zu tail_queries=%zu head_queries=%zu\n",
        checkpoint.c_str(),
        data.num_entities,
        data.num_relations,
        dim,
        k_alpha,
        split.c_str(),
        targets.size(),
        tail_pairs.size(),
        head_pairs.size());
    std::fflush(stdout);

    for (size_t index = 0; index < tail_pairs.size(); ++index) {
        Pair pair = tail_pairs[index];
        D_tail(entrel, k_alpha, pair.first, pair.second, device_entities, data.num_entities, device_distances);
        check_cuda(
            cudaMemcpy(host_distances.data(), device_distances, host_distances.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
            "copy tail distances");
        dists_all.write_tail(pair.first, pair.second, host_distances.data());
        if ((index + 1) % 1000 == 0 || index + 1 == tail_pairs.size()) {
            std::printf("  D_tail %zu/%zu\n", index + 1, tail_pairs.size());
            std::fflush(stdout);
        }
    }
    for (size_t index = 0; index < head_pairs.size(); ++index) {
        Pair pair = head_pairs[index];
        D_head(entrel, k_alpha, pair.first, pair.second, device_entities, data.num_entities, device_distances);
        check_cuda(
            cudaMemcpy(host_distances.data(), device_distances, host_distances.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
            "copy head distances");
        dists_all.write_head(pair.first, pair.second, host_distances.data());
        if ((index + 1) % 1000 == 0 || index + 1 == head_pairs.size()) {
            std::printf("  D_head %zu/%zu\n", index + 1, head_pairs.size());
            std::fflush(stdout);
        }
    }

    std::vector<Query> queries;
    queries.reserve(targets.size());
    for (const Triple& triple : targets) {
        Query query;
        query.head = triple.head;
        query.relation = triple.relation;
        query.tail = triple.tail;
        query.tail_distances = dists_all.tail_row(triple.head, triple.relation);
        query.head_distances = dists_all.head_row(triple.relation, triple.tail);
        query.forbidden_tails = &group_or_empty(tails_given_hr, Pair{triple.head, triple.relation});
        query.forbidden_heads = &group_or_empty(heads_given_rt, Pair{triple.relation, triple.tail});
        queries.push_back(query);
    }

    double rank_sum = 0.0;
    double reciprocal_sum = 0.0;
    long long hit10 = 0;
    long long hit3 = 0;
    long long hit1 = 0;
    long long ties = 0;
    long long tied_queries = 0;
    double worst_rank_sum = 0.0;
    double worst_reciprocal_sum = 0.0;
    long long worst_hit10 = 0;
    long long worst_hit3 = 0;
    long long worst_hit1 = 0;
    double avg_rank_sum = 0.0;
    double avg_reciprocal_sum = 0.0;
    long long avg_hit10 = 0;
    long long avg_hit3 = 0;
    long long avg_hit1 = 0;
    int query_count = static_cast<int>(queries.size());
    int num_entities = data.num_entities;
#pragma omp parallel for reduction(+ : rank_sum, reciprocal_sum, hit10, hit3, hit1, ties, tied_queries, \
    worst_rank_sum, worst_reciprocal_sum, worst_hit10, worst_hit3, worst_hit1, \
    avg_rank_sum, avg_reciprocal_sum, avg_hit10, avg_hit3, avg_hit1) schedule(static)
    for (int index = 0; index < query_count; ++index) {
        const Query& query = queries[index];
        int32_t truth = query.tail_distances[query.tail];
        long long tail_ties = 0;
        long long head_ties = 0;
        int tail_rank = 1 + count_better(query.tail_distances, truth, *query.forbidden_tails, num_entities, tail_ties);
        int head_rank = 1 + count_better(query.head_distances, truth, *query.forbidden_heads, num_entities, head_ties);
        ties += tail_ties + head_ties;
        tied_queries += (tail_ties > 0) + (head_ties > 0);
        long long tail_worst = tail_rank + tail_ties;
        long long head_worst = head_rank + head_ties;
        worst_rank_sum += static_cast<double>(tail_worst + head_worst);
        worst_reciprocal_sum += 1.0 / static_cast<double>(tail_worst) + 1.0 / static_cast<double>(head_worst);
        worst_hit10 += (tail_worst <= 10) + (head_worst <= 10);
        worst_hit3 += (tail_worst <= 3) + (head_worst <= 3);
        worst_hit1 += (tail_worst <= 1) + (head_worst <= 1);
        double tail_avg = tail_rank + 0.5 * static_cast<double>(tail_ties);
        double head_avg = head_rank + 0.5 * static_cast<double>(head_ties);
        avg_rank_sum += tail_avg + head_avg;
        avg_reciprocal_sum += 1.0 / tail_avg + 1.0 / head_avg;
        avg_hit10 += (tail_avg <= 10) + (head_avg <= 10);
        avg_hit3 += (tail_avg <= 3) + (head_avg <= 3);
        avg_hit1 += (tail_avg <= 1) + (head_avg <= 1);
        rank_sum += static_cast<double>(tail_rank) + static_cast<double>(head_rank);
        reciprocal_sum += 1.0 / static_cast<double>(tail_rank) + 1.0 / static_cast<double>(head_rank);
        hit10 += (tail_rank <= 10) + (head_rank <= 10);
        hit3 += (tail_rank <= 3) + (head_rank <= 3);
        hit1 += (tail_rank <= 1) + (head_rank <= 1);
    }

    double count = static_cast<double>(query_count) * 2.0;
    std::printf(
        "%s MR=%.2f MRR=%.4f HIT@10=%.4f HIT@3=%.4f HIT@1=%.4f (n=%d)\n",
        split.c_str(),
        rank_sum / count,
        reciprocal_sum / count,
        static_cast<double>(hit10) / count,
        static_cast<double>(hit3) / count,
        static_cast<double>(hit1) / count,
        query_count * 2);
    std::printf("ties_per_query=%.4f queries_with_ties=%.4f\n", ties / count, tied_queries / count);
    std::printf(
        "%s_pessimistic MR=%.2f MRR=%.4f HIT@10=%.4f HIT@3=%.4f HIT@1=%.4f\n",
        split.c_str(),
        worst_rank_sum / count,
        worst_reciprocal_sum / count,
        static_cast<double>(worst_hit10) / count,
        static_cast<double>(worst_hit3) / count,
        static_cast<double>(worst_hit1) / count);
    std::printf(
        "%s tie_rule=average MR=%.2f MRR=%.4f HIT@10=%.4f HIT@3=%.4f HIT@1=%.4f\n",
        split.c_str(),
        avg_rank_sum / count,
        avg_reciprocal_sum / count,
        static_cast<double>(avg_hit10) / count,
        static_cast<double>(avg_hit3) / count,
        static_cast<double>(avg_hit1) / count);
    double eval_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - eval_started).count();
    std::printf("eval_total_time_sec=%.3f\n", eval_seconds);
    std::fflush(stdout);

    embeds_destroy(entrel);
    cudaFree(device_entities);
    cudaFree(device_distances);
    return 0;
}
