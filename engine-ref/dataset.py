# -*- coding: utf-8 -*-
# FB15k/WN18 text loader matching mobiuse-dist train.cu sorted-name ids.
import os
import numpy as np


class KGDatasetSortedNames:
    """train/valid/test.txt whitespace name triples; entity/relation ids = sorted unique names
    (bytewise, as train.cu std::sort on std::string). Same mapping as production text layout.
    """

    def __init__(self, path, name='FB15k'):
        self.name = name
        self.emap_fname = None
        self.rmap_fname = None
        splits = []
        for split in ('train', 'valid', 'test'):
            with open(os.path.join(path, split + '.txt'), 'rb') as f:
                tokens = f.read().split()
            assert len(tokens) % 3 == 0, 'Truncated triple in {}.txt'.format(split)
            splits.append(tokens)
        entities = sorted(set(n for tokens in splits for n in tokens[0::3] + tokens[2::3]))
        relations = sorted(set(n for tokens in splits for n in tokens[1::3]))
        self.entity2id = {n: i for i, n in enumerate(entities)}
        self.relation2id = {n: i for i, n in enumerate(relations)}
        self.n_entities = len(entities)
        self.n_relations = len(relations)
        self.train, self.valid, self.test = (
            (np.array([self.entity2id[n] for n in tokens[0::3]], dtype=np.int64),
             np.array([self.relation2id[n] for n in tokens[1::3]], dtype=np.int64),
             np.array([self.entity2id[n] for n in tokens[2::3]], dtype=np.int64))
            for tokens in splits)


def get_dataset(data_path, data_name='FB15k', format_str='sorted_names'):
    if format_str != 'sorted_names':
        raise ValueError('engine-ref only supports sorted_names (production text layout)')
    return KGDatasetSortedNames(data_path, data_name)
