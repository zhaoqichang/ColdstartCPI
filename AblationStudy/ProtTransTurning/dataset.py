# -*- coding: utf-8 -*-
"""Load published splits, retaining original row indices and duplicate observations."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from prepare_features import BERT_FILES, DATA, DRUG_MAX, FROZEN_LAYERS, PROTEIN_MAX
from verify_data import SCENARIOS, read_pairs, sha256

CACHE = DATA / 'feature' / 'ProtTransTurning_full_h24.pt'
BATCH_SIZE = 256


class FeatureStore:
    def __init__(self, cache=CACHE, device='cuda'):
        cache = Path(cache)
        self.device = device
        self.info = json.loads(cache.with_suffix('.json').read_text())
        expected = (PROTEIN_MAX, DRUG_MAX, FROZEN_LAYERS, BERT_FILES)
        if tuple(self.info[k] for k in ('protein_max', 'drug_max', 'frozen_layers', 'backbone')) != expected:
            raise ValueError('Feature version mismatch')
        if sha256(cache) != self.info['sha256']:
            raise ValueError('Feature checksum mismatch')
        data = torch.load(cache, map_location='cpu', weights_only=True, mmap=True)
        self.c_index = {k: i for i, k in enumerate(data['chem_ids'])}
        self.p_index = {k: i for i, k in enumerate(data['prot_ids'])}
        self.length = data['lengths'].numpy()
        if (self.length.max() != self.info['longest_sequence'] or self.length.min() < 1
                or self.info['pooling'] != 'full_sequence_mean_and_original_mol2vec'):
            raise ValueError('Invalid residue lengths')
        if not torch.equal(torch.diff(data['offset']), data['lengths'] + 2):
            raise ValueError('Invalid token offsets')
        if data['c_m'].shape[1:] != (DRUG_MAX, 300) or data['hidden'].shape != (int(data['offset'][-1]), 1024):
            raise ValueError('Invalid cached features')
        for key in ('c_g', 'c_m', 'hidden', 'offset', 'lengths'):
            setattr(self, key, data[key].to(device))
        self.positions = torch.arange(int(self.length.max()) + 2, device=device)

    def collate(self, pairs, max_residues):
        c, p, y = pairs.unbind(1)
        lengths = self.lengths[p]
        positions = self.positions[:max_residues + 2].unsqueeze(0)
        # Gather only tokens of this protein. BERT excludes all padding via its key mask.
        index = self.offset[p, None] + positions.clamp(max=lengths[:, None] + 1)
        return [self.c_g[c], self.c_m[c], self.hidden[index], lengths], y


class CustomDataSet(Dataset):
    def __init__(self, rows, features):
        self.rows = rows
        self.features = features
        pairs = np.asarray([(features.c_index[c], features.p_index[p], y)
                            for _, c, p, y in rows], dtype=np.int64)
        self.lengths = features.length[pairs[:, 1]]
        self.pairs = torch.from_numpy(pairs).to(features.device)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        return self.pairs[item]

    def batch(self, indices):
        index = torch.as_tensor(indices, device=self.pairs.device)
        return self.features.collate(self.pairs[index], int(self.lengths[indices].max()))

    def training_groups(self, rng):
        # Length sorting only reorders rows within the same optimizer update.
        order = rng.permutation(len(self))
        for start in range(0, len(order), BATCH_SIZE):
            group = order[start:start+BATCH_SIZE]
            yield group[np.argsort(self.lengths[group], kind='stable')]


def load_BindingDB_AIBind_dataset(features, scenarios, fold, split, data=DATA):
    drug_ban, protein_ban = [set((data / (kind + '_without_feature.txt')).read_text().split())
                             for kind in ('drug', 'protein')]
    file = data / SCENARIOS[scenarios] / ('{}_set{}.csv'.format(split, fold))
    rows = [row for row in read_pairs(file) if row[1] not in drug_ban and row[2] not in protein_ban]
    return CustomDataSet(rows, features)
