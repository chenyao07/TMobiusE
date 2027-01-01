# -*- coding: utf-8 -*-
#
# eval_tmobiuse.py
#
# Full-entity filtered link prediction for T4.11 checkpoints (U00 / U02 UINT8 tables, U01 FP32
# tables) with generic PyTorch tensor operations, following p1/eval/eval_full_filtered.cu:
#
#   tail side scores dist(h + r, e), head side dist(e, t - r), for every entity e;
#   lt / eq count candidates strictly below / exactly equal to the answer's distance, excluding the
#   answer and every e that forms a known triple (train + valid + test);
#   optimistic rank = 1 + lt, pessimistic = 1 + lt + eq, average = 1 + lt + eq / 2 (T4 default);
#   Hits@k counts rank <= k; MR / MRR / Hits are averaged over both sides of every triple.
#
# The answer's distance is read from the same distance row as the candidates, so FP32 ties are
# judged on identically computed values. Filtering uses a membership mask, which equals the
# reference's per-occurrence subtraction when no triple is listed twice (checked by the tests).

import argparse
import hashlib
import json
import time

import numpy as np
import torch as th

from dataset import get_dataset
from tmobiuse import fp32_dist, u8_dist
from checkpoint import read_table


class KnownEnds:
    """(anchor, relation) -> other ends over all splits, as sorted CSR arrays on the host."""

    def __init__(self, splits, n_relations, tail_side):
        hrt = np.concatenate([np.stack(split, 1) for split in splits]).astype(np.int64)
        anchor, other = (hrt[:, 0], hrt[:, 2]) if tail_side else (hrt[:, 2], hrt[:, 0])
        keys = anchor * n_relations + hrt[:, 1]
        order = np.lexsort((other, keys))
        self.keys = keys[order]
        self.other = other[order]
        self.n_relations = n_relations

    def mask_indices(self, anchor, relation):
        """(query_row, entity) index pairs of the known ends of every query."""
        query = anchor.astype(np.int64) * self.n_relations + relation
        lo = np.searchsorted(self.keys, query, 'left')
        hi = np.searchsorted(self.keys, query, 'right')
        counts = hi - lo
        rows = np.repeat(np.arange(query.shape[0]), counts)
        offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        return rows, self.other[np.repeat(lo, counts) + offsets]


class Metrics:
    """Sums are accumulated in eval_full_filtered's order (triple by triple, tail side then head
    side, sequential double additions) so the printed metrics match it digit for digit."""

    def __init__(self):
        self.ranks = ([], [])

    def add(self, side, ranks):
        self.ranks[side].append(ranks.astype(np.float64))

    def summary(self):
        ranks = np.stack([np.concatenate(self.ranks[0]), np.concatenate(self.ranks[1])], 1).reshape(-1)
        rank_sum = rr_sum = 0.0
        for value in ranks.tolist():
            rank_sum += value
            rr_sum += 1.0 / value
        count = float(max(ranks.size, 1))
        return dict(MR=rank_sum / count, MRR=rr_sum / count, HIT10=float((ranks <= 10.0).sum()) / count,
                    HIT3=float((ranks <= 3.0).sum()) / count, HIT1=float((ranks <= 1.0).sum()) / count,
                    n=int(ranks.size))


def distances(queries, entity, k, head_side, chunk_elems, integer):
    """(b, E) distances of the query vectors to every entity, in entity chunks."""
    b, dim = queries.shape
    step = max(1, chunk_elems // (b * dim))
    out = []
    q = queries.unsqueeze(1)
    for begin in range(0, entity.shape[0], step):
        e = entity[begin:begin + step].unsqueeze(0)
        x, y = (e, q) if head_side else (q, e)
        dist, _ = u8_dist(x, y, k) if integer else fp32_dist(x, y, k)
        out.append(dist)
    return th.cat(out, 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description='E01 full-entity filtered evaluation (generic tensors; UINT8 formal uses eval_bin)')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--dataset', default='FB15k')
    parser.add_argument('--format', default='sorted_names')
    parser.add_argument('--split', choices=('valid', 'test'), default='valid')
    parser.add_argument('--gpu', type=int, default=0, help='-1: CPU (code smoke tests only)')
    parser.add_argument('--query_batch', type=int, default=8)
    parser.add_argument('--chunk_elems', type=int, default=1 << 27, help='elements per (query, entity, dim) block')
    parser.add_argument('--tag', default='', help='free-form label copied into the E01_EVAL line')
    args = parser.parse_args(argv)

    begin = time.monotonic()
    cuda = args.gpu >= 0
    device = th.device('cuda', args.gpu) if cuda else th.device('cpu')
    digest = hashlib.sha256()
    with open(args.checkpoint, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    entity_np, relation_np, k = read_table(args.checkpoint)
    integer = entity_np.dtype == np.uint8
    dataset = get_dataset(args.data_path, args.dataset, args.format)
    if entity_np.shape[0] != dataset.n_entities or relation_np.shape[0] != dataset.n_relations:
        raise SystemExit('checkpoint has {} / {} rows, dataset {} / {}'.format(
            entity_np.shape[0], relation_np.shape[0], dataset.n_entities, dataset.n_relations))
    dtype = th.int16 if integer else th.float32
    entity = th.from_numpy(np.array(entity_np)).to(device=device, dtype=dtype)
    relation = th.from_numpy(np.array(relation_np)).to(device=device, dtype=dtype)
    dim = entity.shape[1]
    print('checkpoint={} entities={} relations={} dim={} k={} table={} (sha256={})'.format(
        args.checkpoint, entity.shape[0], relation.shape[0], dim, k, 'uint8' if integer else 'float32',
        digest.hexdigest()), flush=True)

    splits = (dataset.train, dataset.valid, dataset.test)
    known = [KnownEnds(splits, dataset.n_relations, True), KnownEnds(splits, dataset.n_relations, False)]
    triples = np.stack(dataset.valid if args.split == 'valid' else dataset.test, 1).astype(np.int64)
    count = triples.shape[0]
    print('full_entity_filtered split={} triples={} entities={} query_batch={} ({:.1f}s)'.format(
        args.split, count, entity.shape[0], args.query_batch, time.monotonic() - begin), flush=True)

    optimistic, pessimistic, average, unfiltered = Metrics(), Metrics(), Metrics(), Metrics()
    tie_queries = tie_mass = 0
    filtered_out = [0, 0]
    scan_begin = time.monotonic()
    with th.no_grad():
        for side in (0, 1):
            for base in range(0, count, args.query_batch):
                batch = triples[base:base + args.query_batch]
                h, r, t = (th.from_numpy(batch[:, i]).to(device) for i in range(3))
                if side == 0:
                    queries = entity[h] + relation[r]
                    answer_np, anchor_np = batch[:, 2], batch[:, 0]
                else:
                    queries = entity[t] - relation[r]
                    answer_np, anchor_np = batch[:, 0], batch[:, 2]
                queries = queries & 255 if integer else queries
                d = distances(queries, entity, k, side == 1, args.chunk_elems, integer)
                answer = th.from_numpy(answer_np).to(device)
                pos = d.gather(1, answer.unsqueeze(1))
                rows, cols = known[side].mask_indices(anchor_np, batch[:, 1])
                excluded = th.zeros(d.shape, dtype=th.bool, device=device)
                excluded[th.from_numpy(rows).to(device), th.from_numpy(cols).to(device)] = True
                excluded[th.arange(d.shape[0], device=device), answer] = True
                below_all = d < pos
                equal_all = d == pos
                lt = (below_all & ~excluded).sum(1)
                eq = (equal_all & ~excluded).sum(1)
                removed = ((below_all | equal_all) & excluded).sum() - equal_all.gather(1, answer.unsqueeze(1)).sum()
                lt_raw = below_all.sum(1)
                lt, eq, lt_raw = lt.double().cpu().numpy(), eq.double().cpu().numpy(), lt_raw.double().cpu().numpy()
                optimistic.add(side, 1.0 + lt)
                pessimistic.add(side, 1.0 + lt + eq)
                average.add(side, 1.0 + lt + eq / 2.0)
                unfiltered.add(side, 1.0 + lt_raw)
                tie_queries += int((eq > 0).sum())
                tie_mass += int(eq.sum())
                filtered_out[side] += int(removed.item())
                if (base // args.query_batch) % 200 == 0:
                    print('  side={} {}/{} ({:.1f}s)'.format(side, base, count, time.monotonic() - begin), flush=True)
    if cuda:
        th.cuda.synchronize(device)
    scan_seconds = time.monotonic() - scan_begin
    seconds = time.monotonic() - begin
    print('eval_total_time_sec={:.3f}'.format(seconds))
    print('tie_queries={} / {} tie_mass={} filtered_out_tail={} filtered_out_head={}'.format(
        tie_queries, count * 2, tie_mass, filtered_out[0], filtered_out[1]))
    results = {}
    for rule, metrics in (('optimistic', optimistic), ('pessimistic', pessimistic), ('average', average),
                          ('unfiltered_optimistic', unfiltered)):
        m = metrics.summary()
        results[rule] = m
        print('{} tie_rule={} MR={:.2f} MRR={:.4f} HIT@10={:.4f} HIT@3={:.4f} HIT@1={:.4f} (n={})'.format(
            args.split, rule, m['MR'], m['MRR'], m['HIT10'], m['HIT3'], m['HIT1'], m['n']))
    record = dict(tag=args.tag, checkpoint=args.checkpoint, checkpoint_sha256=digest.hexdigest(), split=args.split,
                  triples=count, table='uint8' if integer else 'float32', k=k, dim=dim,
                  evaluator='engine-ref.eval_ref', protocol='full_entity_filtered_train_valid_test',
                  default_tie_rule='average', eval_total_time_sec=seconds, scan_sec=scan_seconds,
                  peak_allocated_mib=th.cuda.max_memory_allocated(device) / 2 ** 20 if cuda else None, tie_queries=tie_queries,
                  tie_mass=tie_mass, filtered_out_tail=filtered_out[0], filtered_out_head=filtered_out[1],
                  metrics=results, device=th.cuda.get_device_name(device) if cuda else 'cpu')
    print('E01_EVAL ' + json.dumps(record, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
