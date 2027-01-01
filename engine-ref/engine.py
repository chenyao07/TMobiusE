# -*- coding: utf-8 -*-
#
# tmobiuse_engine.py
#
# T4.11 training engines for TMöbiusE in DGL-KE: U01 (FP32) and U02 (UINT8), both following the U00
# single-GPU step of t1_v2/mobiuse-dist-bern (train.cu / mobius.cu):
#
#   * per positive (h, r, t): `bern` entities e, each corrupting both sides (e, r, t) and (h, r, e).
#     The stream stores them twice, neg = [e_0 .. e_{bern-1}, e_0 .. e_{bern-1}]; 2*bern scores;
#   * pairwise hinge [margin + f(h,r,t) - f(neg)]_+ summed over the step (not averaged), a cell is
#     active iff its hinge is > 0, cells whose negative equals the replaced entity or that form a
#     known train triple (--filter, train-only) score 0;
#   * every score of a step reads the parameters of the previous step; one synchronous update of all
#     touched entity and relation rows per step.
#
# U01 obtains d loss / d x with autograd through TMobiusDistFP32 and applies plain SGD on the unit
# torus: x <- (x - lr G) mod 1 with lr = 2^-(8 + lr_shift), the step size that one byte update
# (Acc + G) >> lr_shift of U02 has in ring units. With max_step > 0 each coordinate's step is
# clipped to max_step / 256. Coordinates stay continuous, so there is no residual state.
#
# U02 is integer-only: int16 byte arithmetic for scores, int8 signs, int32 sums of the descent
# contributions per touched row (index_add_), then per row and coordinate
#   u = Acc + G,  step = u >> lr_shift (floor),  X <- (X + step) mod 256,  Acc <- u mod 2^lr_shift
# with the optional clip of step to [-max_step, max_step] (the excess is dropped, Acc keeps the low
# bits), i.e. mobius_add / mobius_rel_step + mobius_rel_add of U00 with one GPU.

import torch as th

from tmobiuse import TMobiusDistFP32, u8_dist


class KnownTriples:
    """Membership test for (h, r, t) on the GPU: sorted unique int64 keys (h * R + r) * E + t."""

    def __init__(self, triples, n_entities, n_relations, device):
        self.n_entities = n_entities
        self.n_relations = n_relations
        if triples is None:
            self.keys = None
            return
        hrt = th.as_tensor(triples, dtype=th.int64)
        keys = (hrt[:, 0] * n_relations + hrt[:, 1]) * n_entities + hrt[:, 2]
        self.keys = th.unique(keys).to(device)

    def contains(self, h, r, t):
        if self.keys is None:
            return th.zeros(th.broadcast_tensors(h, r, t)[0].shape, dtype=th.bool, device=h.device)
        query = (h * self.n_relations + r) * self.n_entities + t
        slot = th.searchsorted(self.keys, query.reshape(-1)).clamp_(max=self.keys.numel() - 1)
        return (self.keys[slot] == query.reshape(-1)).view(query.shape)


def negative_masks(pos, neg, bern, known):
    """Usable negative cells: tail side (h, r, t'), head side (h', r, t), each (B, bern) bool."""
    h, r, t = pos[:, 0:1], pos[:, 1:2], pos[:, 2:3]
    tails, heads = neg[:, :bern], neg[:, bern:]
    use_tail = (tails != t) & ~known.contains(h, r, tails)
    use_head = (heads != h) & ~known.contains(heads, r, t)
    return use_tail, use_head


class TorusEmbeddingFP32:
    """FP32 rows on [0, 1)^dim with ExternalEmbedding-style gather/trace/update and torus SGD."""

    def __init__(self, init_bytes, device):
        self.emb = th.as_tensor(init_bytes).to(device=device, dtype=th.float32).div_(256.0)
        self.trace = []

    def __call__(self, idx):
        data = self.emb[idx]
        data.requires_grad_(True)
        self.trace.append((idx.reshape(-1), data))
        return data

    def update(self, lr, max_step):
        if not self.trace:
            return 0
        idx = th.cat([i for i, _ in self.trace])
        grad = th.cat([d.grad.reshape(-1, self.emb.shape[1]) for _, d in self.trace])
        self.trace = []
        rows, inverse = th.unique(idx, return_inverse=True)
        total = th.zeros(rows.numel(), self.emb.shape[1], dtype=th.float32, device=self.emb.device)
        total.index_add_(0, inverse, grad)
        step = total.mul_(-lr)
        if max_step > 0:
            limit = max_step / 256.0
            step.clamp_(-limit, limit)
        value = self.emb.index_select(0, rows).add_(step)
        value.sub_(th.floor(value))
        value.masked_fill_(value >= 1.0, 0.0)  # x - floor(x) rounds up to 1.0 for tiny negative x
        self.emb.index_copy_(0, rows, value)
        return rows.numel()


class TorusEmbeddingUINT8:
    """UINT8 rows plus the fixed-point residual Acc in [0, 2^lr_shift) (uint8 for lr_shift <= 8,
    else int16), updated with integer arithmetic only."""

    def __init__(self, init_bytes, lr_shift, device):
        self.emb = th.as_tensor(init_bytes).to(device=device, dtype=th.uint8)
        self.acc = th.zeros(self.emb.shape, dtype=th.uint8 if lr_shift <= 8 else th.int16, device=device)

    def rows(self, idx):
        return self.emb.index_select(0, idx.reshape(-1)).view(*idx.shape, -1).to(th.int16)

    def update(self, rows, grad, lr_shift, max_step):
        """rows: unique row ids; grad: int32 (rows, dim) sums of descent contributions."""
        u = self.acc.index_select(0, rows).to(th.int32).add_(grad)
        step = u >> lr_shift
        if max_step > 0:
            step.clamp_(-max_step, max_step)
        acc = u & ((1 << lr_shift) - 1)
        value = (self.emb.index_select(0, rows).to(th.int32) + step) & 255
        self.emb.index_copy_(0, rows, value.to(th.uint8))
        self.acc.index_copy_(0, rows, acc.to(self.acc.dtype))


class StepCounters:
    """Epoch counters: device-side ones accumulate on the GPU, so reading them costs one sync per
    epoch; host-side ones are sizes the host already knows."""

    DEVICE = ('masked_negatives', 'active_tail', 'active_head')
    HOST = ('steps', 'positives', 'scored_negatives', 'entity_row_updates', 'relation_row_updates')

    def __init__(self, device):
        self.device_values = th.zeros(len(self.DEVICE), dtype=th.int64, device=device)
        self.loss = th.zeros((), dtype=th.float64, device=device)
        self.host_values = [0] * len(self.HOST)

    def add(self, loss, device_values, host_values):
        self.loss += loss
        self.device_values += th.stack(device_values).to(th.int64)
        self.host_values = [a + b for a, b in zip(self.host_values, (1,) + tuple(host_values))]

    def drain(self):
        out = dict(zip(self.DEVICE, self.device_values.tolist()))
        out.update(zip(self.HOST, self.host_values))
        out['loss_sum'] = float(self.loss.item())
        self.device_values.zero_()
        self.loss.zero_()
        self.host_values = [0] * len(self.HOST)
        return out


class TMobiusFP32Engine:
    """U01: FP32 TMöbiusE, autograd subgradients, torus SGD."""

    name = 'U01_FP32'

    def __init__(self, init_bytes, n_entities, k, margin, lr_shift, max_step, known, bern, device):
        self.entity = TorusEmbeddingFP32(init_bytes[:n_entities], device)
        self.relation = TorusEmbeddingFP32(init_bytes[n_entities:], device)
        self.k = k
        self.gamma = margin / 256.0
        self.lr = 2.0 ** -(8 + lr_shift)
        self.max_step = max_step
        self.known = known
        self.bern = bern
        self.counters = StepCounters(device)

    def step(self, pos, neg):
        bern = self.bern
        use_tail, use_head = negative_masks(pos, neg, bern, self.known)
        h = self.entity(pos[:, 0])
        r = self.relation(pos[:, 1])
        t = self.entity(pos[:, 2])
        tails = self.entity(neg[:, :bern])
        heads = self.entity(neg[:, bern:])
        p = h + r
        q = t - r
        pos_dist = TMobiusDistFP32.apply(p, t, self.k)
        tail_dist = TMobiusDistFP32.apply(p.unsqueeze(1).expand_as(tails), tails, self.k)
        head_dist = TMobiusDistFP32.apply(heads, q.unsqueeze(1).expand_as(heads), self.k)
        base = self.gamma + pos_dist.unsqueeze(1)
        tail_score = th.relu(base - tail_dist) * use_tail.to(th.float32)
        head_score = th.relu(base - head_dist) * use_head.to(th.float32)
        loss = tail_score.sum() + head_score.sum()
        loss.backward()
        entity_rows = self.entity.update(self.lr, self.max_step)
        relation_rows = self.relation.update(self.lr, self.max_step)
        masked = (~use_tail).sum() + (~use_head).sum()
        self.counters.add(loss.detach().double() * 256.0,
                          [masked, (tail_score > 0).sum(), (head_score > 0).sum()],
                          [pos.shape[0], neg.numel(), entity_rows, relation_rows])

    def tables(self):
        return self.entity.emb, self.relation.emb


class TMobiusUINT8Engine:
    """U02: UINT8 TMöbiusE, integer scores, sign gradients, int32 row sums, shift update."""

    name = 'U02_UINT8'

    def __init__(self, init_bytes, n_entities, k, margin, lr_shift, max_step, known, bern, device):
        self.entity = TorusEmbeddingUINT8(init_bytes[:n_entities], lr_shift, device)
        self.relation = TorusEmbeddingUINT8(init_bytes[n_entities:], lr_shift, device)
        self.k = k
        self.margin = int(margin)
        self.lr_shift = lr_shift
        self.max_step = max_step
        self.known = known
        self.bern = bern
        self.counters = StepCounters(device)

    @th.no_grad()
    def step(self, pos, neg):
        bern = self.bern
        dim = self.entity.emb.shape[1]
        use_tail, use_head = negative_masks(pos, neg, bern, self.known)
        h_id, r_id, t_id = pos[:, 0], pos[:, 1], pos[:, 2]
        tail_id, head_id = neg[:, :bern], neg[:, bern:]
        h = self.entity.rows(h_id)
        r = self.relation.rows(r_id)
        t = self.entity.rows(t_id)
        tails = self.entity.rows(tail_id)
        heads = self.entity.rows(head_id)
        p = (h + r) & 255
        q = (t - r) & 255
        pos_dist, pos_sign = u8_dist(p, t, self.k, need_sign=True)
        tail_dist, tail_sign = u8_dist(p.unsqueeze(1), tails, self.k, need_sign=True)
        head_dist, head_sign = u8_dist(heads, q.unsqueeze(1), self.k, need_sign=True)
        base = self.margin + pos_dist.unsqueeze(1)
        tail_score = (base - tail_dist).clamp_(min=0) * use_tail
        head_score = (base - head_dist).clamp_(min=0) * use_head
        tail_on = tail_score > 0
        head_on = head_score > 0
        n = (tail_on.sum(1) + head_on.sum(1)).to(th.int32)

        # Descent contributions (U00 GradLayout): V = n * sign(P - T) to h, r (-) and t (+);
        # tail side S = sum_j sign(P - t'_j) to h, r (+), -sign to t'_j; head side
        # S = sum_j sign(h'_j - Q) to r (+), t (-), +sign to h'_j.
        v = pos_sign.to(th.int32) * n.unsqueeze(1)
        tail_terms = tail_sign * tail_on.unsqueeze(-1)
        head_terms = head_sign * head_on.unsqueeze(-1)
        left_tail = tail_terms.sum(1, dtype=th.int32)
        left_head = head_terms.sum(1, dtype=th.int32)

        ids = th.cat([h_id, t_id, tail_id.reshape(-1), head_id.reshape(-1)])
        rows, inverse = th.unique(ids, return_inverse=True)
        b = pos.shape[0]
        grad = th.zeros(rows.numel(), dim, dtype=th.int32, device=ids.device)
        grad.index_add_(0, inverse[:b], left_tail - v)
        grad.index_add_(0, inverse[b:2 * b], v - left_head)
        grad.index_add_(0, inverse[2 * b:2 * b + b * bern], tail_terms.reshape(-1, dim).to(th.int32).neg_())
        grad.index_add_(0, inverse[2 * b + b * bern:], head_terms.reshape(-1, dim).to(th.int32))
        rel_rows, rel_inverse = th.unique(r_id, return_inverse=True)
        rel_grad = th.zeros(rel_rows.numel(), dim, dtype=th.int32, device=ids.device)
        rel_grad.index_add_(0, rel_inverse, left_tail + left_head - v)

        self.entity.update(rows, grad, self.lr_shift, self.max_step)
        self.relation.update(rel_rows, rel_grad, self.lr_shift, self.max_step)
        loss = tail_score.sum(dtype=th.int64) + head_score.sum(dtype=th.int64)
        masked = (~use_tail).sum() + (~use_head).sum()
        self.counters.add(loss.double(), [masked, tail_on.sum(), head_on.sum()],
                          [b, neg.numel(), rows.numel(), rel_rows.numel()])

    def tables(self):
        return self.entity.emb, self.relation.emb


ENGINES = {'fp32': TMobiusFP32Engine, 'uint8': TMobiusUINT8Engine}
