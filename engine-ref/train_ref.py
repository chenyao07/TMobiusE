# -*- coding: utf-8 -*-
#
# E01 reference TMöbiusE training: generic FP32 (--engine fp32) or UINT8 (--engine uint8).
# Shares the bern candidate stream and SoA init with production train_bin (P=1).
#
#   python train_ref.py --engine uint8 --data_path /home/ltt/local/data/FB15k \
#       --epochs 76 --save_path results/uint8.bin --stream_lib build/librefstream.so

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np
import torch as th

from checkpoint import state_bytes, write_acc, write_table
from dataset import get_dataset
from engine import ENGINES, KnownTriples
from stream import DEFAULT_LIB, U00Stream, crc_batch


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='E01 reference TMöbiusE FP32/UINT8 training')
    parser.add_argument('--engine', choices=sorted(ENGINES), required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--dataset', default='FB15k')
    parser.add_argument('--format', default='sorted_names')
    parser.add_argument('--hidden_dim', type=int, default=10240, help='coordinates (= 2 * num_rings)')
    parser.add_argument('--bern', type=int, default=5, help='shared negative entities; each corrupts both sides')
    parser.add_argument('--batch_size', type=int, default=1024, help='full-edge equivalents per step')
    parser.add_argument('--margin', type=int, default=75000, help='byte units; FP32 uses margin / 256')
    parser.add_argument('--k', type=int, default=1, help='twist offsets 2^k')
    parser.add_argument('--lr_shift', type=int, default=3)
    parser.add_argument('--max_step', type=int, default=0)
    parser.add_argument('--filter', action='store_true', help='reject / zero known negatives (train only)')
    parser.add_argument('--init_spread', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--epochs', type=int, required=True, help='epoch cap')
    parser.add_argument('--time_budget_sec', type=float, default=0,
                        help='stop at the last epoch boundary whose cumulative training time stays within this '
                             'budget (the next epoch is predicted from the last one); 0 = run all epochs')
    parser.add_argument('--save_every', type=int, default=0)
    parser.add_argument('--save_path', default=None, help='final checkpoint; snapshots add .e<epoch>')
    parser.add_argument('--no_save', action='store_true', help='timing runs: write no checkpoint')
    parser.add_argument('--timing_warmup', type=int, default=0, help='report steady epochs after this many')
    parser.add_argument('--gpu', type=int, default=0, help='-1: CPU (code smoke tests only)')
    parser.add_argument('--prefetch', type=int, default=8)
    parser.add_argument('--stream_lib', default=DEFAULT_LIB)
    args = parser.parse_args(argv)
    if args.hidden_dim % 2:
        parser.error('--hidden_dim must be even (ring pairs)')
    if not 0 <= args.k <= 8 or not 0 <= args.lr_shift <= 14 or not 0 <= args.max_step <= 127:
        parser.error('need 0 <= k <= 8, 0 <= lr_shift <= 14, 0 <= max_step <= 127')
    if not args.no_save and not args.save_path:
        parser.error('--save_path is required unless --no_save')
    return args


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def code_commit():
    try:
        root = os.path.dirname(os.path.abspath(__file__))
        commit = subprocess.check_output(['git', '-C', root, 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL)
        dirty = subprocess.call(['git', '-C', root, 'diff', '--quiet', 'HEAD'], stderr=subprocess.DEVNULL) != 0
        return commit.decode().strip() + ('-dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'NA'


class Device:
    def __init__(self, gpu):
        self.cuda = gpu >= 0
        self.device = th.device('cuda', gpu) if self.cuda else th.device('cpu')
        if self.cuda:
            th.cuda.set_device(self.device)

    def sync(self):
        if self.cuda:
            th.cuda.synchronize(self.device)

    def name(self):
        return th.cuda.get_device_name(self.device) if self.cuda else 'cpu'

    def reset_peak(self):
        if self.cuda:
            th.cuda.reset_peak_memory_stats(self.device)

    def peaks(self):
        if not self.cuda:
            return dict(peak_allocated_mib=None, peak_reserved_mib=None)
        return dict(peak_allocated_mib=th.cuda.max_memory_allocated(self.device) / 2 ** 20,
                    peak_reserved_mib=th.cuda.max_memory_reserved(self.device) / 2 ** 20)


def main(argv=None):
    args = parse_args(argv)
    startup = time.monotonic()
    print('E01_PHASE init', flush=True)
    dev = Device(args.gpu)
    device = dev.device
    dataset = get_dataset(args.data_path, args.dataset, args.format)
    n_entities, n_relations = dataset.n_entities, dataset.n_relations
    train = np.stack(dataset.train, 1)
    # E01 fix (1): known = train only (matches v2 --filter / build_triple_set).
    known = train if args.filter else None
    stream = U00Stream(train, known, n_entities, n_relations, args.hidden_dim, args.bern, args.batch_size,
                       args.seed, args.filter, args.init_spread, args.stream_lib)
    init_sha = hashlib.sha256(stream.init_flat.tobytes()).hexdigest()
    engine = ENGINES[args.engine](stream.init_bytes, n_entities, args.k, args.margin, args.lr_shift,
                                  args.max_step, KnownTriples(known, n_entities, n_relations, device),
                                  args.bern, device)
    meta = dict(
        engine=engine.name, dataset=args.dataset, entities=n_entities, relations=n_relations,
        train=int(train.shape[0]), dim=args.hidden_dim, gpus=1, bern=args.bern,
        neg_scores_per_pos=2 * args.bern, head_tail_neg='same_entity', bern_filter=int(args.filter),
        batch_size=args.batch_size, steps_per_epoch=stream.steps,
        step_capacity=stream.capacity, epochs=args.epochs, k=args.k, margin=args.margin,
        lr_shift=args.lr_shift, max_step=args.max_step, filter=int(args.filter), init_spread=args.init_spread,
        seed=args.seed, init_sha256=init_sha, stream_lib_sha256=sha256_file(args.stream_lib),
        code_commit=code_commit(), torch=th.__version__, cuda=th.version.cuda,
        device=dev.name(), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', ''),
        argv=sys.argv, known_split='train_only', init_layout='soa_data1_then_data2')
    print('E01_REF_CONFIG ' + json.dumps(meta, sort_keys=True), flush=True)
    print('{} entities={} relations={} train={} dim={} gpus=1 bern={} batch/gpu={} steps/epoch={} '
          'epochs={} k={} margin={} lr_shift={} max_step={} filter={} init_spread={} engine={} '
          'sampling=bern neg_scores_per_pos={} head_tail_neg=same_entity bern_filter={} '
          'known=train_only init=soa'.format(
              args.dataset, n_entities, n_relations, train.shape[0], args.hidden_dim, args.bern, args.batch_size,
              stream.steps, args.epochs, args.k, args.margin, args.lr_shift, args.max_step, int(args.filter),
              args.init_spread, engine.name, 2 * args.bern, int(args.filter)), flush=True)
    dev.sync()
    print('startup_time_sec={:.3f}'.format(time.monotonic() - startup), flush=True)

    def snapshot(path):
        begin = time.monotonic()
        entity, relation = engine.tables()
        digest = write_table(path, entity.cpu().numpy(), relation.cpu().numpy(), args.k)
        print('wrote {} sha256={}'.format(path, digest), flush=True)
        if args.engine == 'uint8':
            acc_path = path + '.acc'
            acc_digest = write_acc(acc_path, engine.entity.acc.cpu().numpy(), engine.relation.acc.cpu().numpy())
            print('wrote {} sha256={}'.format(acc_path, acc_digest), flush=True)
        return time.monotonic() - begin

    print('E01_PHASE train', flush=True)
    dev.reset_peak()
    epoch_seconds = []
    snapshot_seconds = 0.0
    crc = 0
    dev.sync()
    train_begin = time.monotonic()
    epoch_begin = time.perf_counter()
    stopped_by_budget = False
    batches = stream.batches(args.epochs * stream.steps, args.prefetch)
    for epoch, step, pos, neg in batches:
        engine.step(pos.to(device).long(), neg.to(device).long())
        crc = crc_batch(crc, pos, neg)
        if step + 1 < stream.steps:
            continue
        dev.sync()
        seconds = time.perf_counter() - epoch_begin
        epoch_seconds.append(seconds)
        stats = engine.counters.drain()
        print('epoch {} triples={} loss_sum={:.0f} loss_mean={:.4f} time={:.3f}s cum_train_sec={:.3f} '
              'steps={steps} positives={positives} scored_negatives={scored_negatives} '
              'masked_negatives={masked_negatives} active_tail={active_tail} active_head={active_head} '
              'entity_row_updates={entity_row_updates} relation_row_updates={relation_row_updates} '
              'stream_crc={crc:08x}'.format(
                  epoch + 1, train.shape[0], stats['loss_sum'], stats['loss_sum'] / train.shape[0], seconds,
                  sum(epoch_seconds), crc=crc, **stats), flush=True)
        cum = sum(epoch_seconds)
        if args.time_budget_sec > 0 and epoch + 1 < args.epochs and cum + seconds > args.time_budget_sec:
            stopped_by_budget = True
            print('time_budget_stop epoch={} cum_train_sec={:.3f} budget_sec={:.3f} last_epoch_sec={:.3f}'.format(
                epoch + 1, cum, args.time_budget_sec, seconds), flush=True)
            break
        if (not args.no_save and args.save_every > 0 and (epoch + 1) % args.save_every == 0
                and epoch + 1 < args.epochs):
            if os.path.exists('{}.e{}'.format(args.save_path, epoch + 1)):
                os.remove('{}.e{}'.format(args.save_path, epoch + 1))
            snapshot_seconds += snapshot('{}.e{}'.format(args.save_path, epoch + 1))
        epoch_begin = time.perf_counter()
    batches.close()
    dev.sync()
    loop_wall = time.monotonic() - train_begin
    train_seconds = sum(epoch_seconds)
    print('E01_PHASE save', flush=True)
    print('train_total_time_sec={:.3f} triples={} bern_per_side={} epochs={} gpus=1'.format(
        train_seconds, train.shape[0], args.bern, len(epoch_seconds)), flush=True)
    summary = dict(
        time_budget_sec=args.time_budget_sec or None, stopped_by_time_budget=stopped_by_budget,
        epoch_cap=args.epochs,
        train_total_time_sec=train_seconds, train_loop_wall_sec=loop_wall, snapshot_sec=snapshot_seconds,
        epochs_run=len(epoch_seconds), stream_crc='{:08x}'.format(crc), stream_digest='{:016x}'.format(stream.digest()),
        **dev.peaks())
    steady = epoch_seconds[args.timing_warmup:]
    if args.timing_warmup and steady:
        summary.update(timing_warmup=args.timing_warmup, measured_epochs=len(steady),
                       measured_sec=sum(steady), steady_mean=statistics.mean(steady),
                       steady_sd=statistics.stdev(steady) if len(steady) > 1 else None,
                       steady_median=statistics.median(steady))
    if not args.no_save:
        if os.path.exists(args.save_path):
            os.remove(args.save_path)
        if args.engine == 'uint8' and os.path.exists(args.save_path + '.acc'):
            os.remove(args.save_path + '.acc')
        summary['final_checkpoint'] = args.save_path
        summary['final_snapshot_sec'] = snapshot(args.save_path)
    dtype = 'uint8' if args.engine == 'uint8' else 'float32'
    sizes = state_bytes(n_entities, n_relations, args.hidden_dim, dtype)
    peaks = dev.peaks()
    allocated = peaks.get('peak_allocated_mib')
    sizes['workspace_bytes_est'] = None
    if allocated is not None:
        used = sizes['embedding_bytes'] + sizes['acc_bytes']
        sizes['workspace_bytes_est'] = max(0, int(allocated * 2 ** 20) - used)
    summary.update(sizes)
    summary['state_dtype'] = dtype
    stream.close()
    print('E01_STATE_BYTES ' + json.dumps(sizes, sort_keys=True), flush=True)
    print('E01_REF_SUMMARY ' + json.dumps(summary, sort_keys=True), flush=True)
    print('E01_PHASE done', flush=True)


if __name__ == '__main__':
    main()
