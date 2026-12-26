# -*- coding: utf-8 -*-
"""Cache only the frozen part of ProtBert. All paths are relative to this project."""
import argparse
import json
import os
import pickle
import re
from pathlib import Path

import numpy as np
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from verify_data import read_entities, read_pairs, sha256

DATA = Path(__file__).resolve().parents[2] / 'Datasets' / 'BindingDB_AIBind'
PROTEIN_MAX, DRUG_MAX = 1000, 100
FROZEN_LAYERS = 24
DRUG_SHA = 'a4f412a480017514dc6e364862b8178d7e4a738749df5b5902c8e5dfd21b4ee2'
BERT_FILES = {
    'pytorch_model.bin': '89a5b439bde4df5e6b09a7e568066a66eabacb69cbca6cbae59e98f9756db804',
    'config.json': '44c1e1229d520841e5b29f1dd2292595219061daf0c5f5dacb4f68d1272d69a3',
    'vocab.txt': '7ea18f4fe3a796c1146f9830d50334a251f368db96bdd0606e78846ca3a30607'
}


def load_protbert(folder):
    """The legacy checkpoint also contains a masked-language-model head."""
    for name, expected in BERT_FILES.items():
        if sha256(folder / name) != expected:
            raise ValueError('Unexpected ProtBert file: ' + name)
    config = BertConfig.from_pretrained(str(folder), local_files_only=True)
    bert = BertModel(config, add_pooling_layer=False)
    state = torch.load(folder / 'pytorch_model.bin', weights_only=True, map_location='cpu')
    layers = {k[5:].replace('.gamma', '.weight').replace('.beta', '.bias'): v
              for k, v in state.items() if k.startswith(('bert.embeddings.', 'bert.encoder.'))
              and not k.endswith('position_ids')}
    bert.load_state_dict(layers, strict=True)
    return bert.requires_grad_(False).eval()


def normalize_protein(sequence):
    # Encode every residue; the local cap is applied only after Bert layer 29.
    return re.sub('[UZOB]', 'X', sequence)


def truncate_drug(matrix):
    # Retain atom rows in RDKit order. Slicing a SMILES string can break a ring.
    retained = np.asarray(matrix[:DRUG_MAX], dtype=np.float32)
    if not len(retained) or retained.shape[1:] != (300,) or not np.isfinite(retained).all():
        raise ValueError('Invalid atom matrix')
    padded = np.zeros((DRUG_MAX, 300), dtype=np.float32)
    padded[:len(retained)] = retained
    return padded


def load_drugs(path, ids):
    # The reference uses the original whole-molecule vector and a capped atom matrix.
    if sha256(path) != DRUG_SHA:
        raise ValueError('Unexpected Mol2Vec cache')
    with path.open('rb') as f:
        vectors, matrices = pickle.load(f)
    global_drug = np.stack([vectors[k] for k in ids]).astype(np.float32)
    if global_drug.shape != (len(ids), 300) or not np.isfinite(global_drug).all():
        raise ValueError('Invalid Mol2Vec vectors')
    return (torch.from_numpy(global_drug),
            torch.from_numpy(np.stack([truncate_drug(matrices[k]) for k in ids])),
            [k for k in ids if len(matrices[k]) > DRUG_MAX])


@torch.no_grad()
def prepare(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    path = args.data / 'feature'
    drug_ban, protein_ban = [set((args.data / (kind + '_without_feature.txt')).read_text().split())
                             for kind in ('drug', 'protein')]
    used = [(c, p) for _, c, p, _ in read_pairs(args.data / 'full_pair.csv')
            if c not in drug_ban and p not in protein_ban]
    drugs = sorted({c for c, _ in used})
    sequences = read_entities(path / 'protein_list.txt')
    proteins = sorted({p for _, p in used}, key=lambda k: (len(sequences[k]), k))
    if (len(drugs), len(proteins), len(used)) != (6777, 4469, 50199):
        raise ValueError('Unexpected set of usable compounds or proteins')
    global_drug, local_drug, long_drugs = load_drugs(args.drug_cache, drugs)
    long_proteins = [k for k in proteins if len(sequences[k]) > PROTEIN_MAX]
    lengths = torch.tensor([len(sequences[k]) for k in proteins])
    print('Retained IDs:', len(drugs), len(proteins), 'Locally capped:', len(long_drugs), len(long_proteins))

    bert = load_protbert(args.bert)
    tokenizer = BertTokenizer(str(args.bert / 'vocab.txt'), do_lower_case=False)
    # The last six layers must run after the cache on every training step.
    bert.encoder.layer = bert.encoder.layer[:FROZEN_LAYERS]
    bert.cuda().eval()
    offset = torch.cat([torch.zeros(1, dtype=torch.long), (lengths + 2).cumsum(0)])
    hidden = torch.empty((int(offset[-1]), 1024), dtype=torch.float32)
    start = 0
    while start < len(proteins):
        # Bound the size of the reference BERT attention matrix for long sequences.
        n = min(args.batch, len(proteins) - start)
        while n > 1 and n * (int(lengths[start+n-1]) + 2)**2 > 4_200_000:
            n //= 2
        ids = proteins[start:start + n]
        seqs = [' '.join(normalize_protein(sequences[k])) for k in ids]
        inputs = tokenizer.batch_encode_plus(seqs, padding='longest', return_tensors='pt')
        n = len(ids)
        if not torch.equal(inputs.attention_mask.sum(1), lengths[start:start+n] + 2):
            raise ValueError('Residue/token alignment failed')
        if inputs.input_ids.shape[1] > bert.config.max_position_embeddings or (inputs.input_ids == tokenizer.unk_token_id).any():
            raise ValueError('Unexpected sequence tokens')
        mask = inputs.attention_mask.cuda()
        x = bert(input_ids=inputs.input_ids.cuda(), attention_mask=mask).last_hidden_state
        hidden[offset[start]:offset[start+n]].copy_(x[mask.bool()].cpu())
        start += n
        if start % 300 < n or start == len(proteins):
            print('Frozen layers 0-23:', start, '/', len(proteins))
    del bert, x, mask
    torch.cuda.empty_cache()
    if not all(torch.isfinite(x).all() for x in hidden.split(16384)):
        raise ValueError('Non-finite frozen features')
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(chem_ids=drugs, prot_ids=proteins, c_g=global_drug, c_m=local_drug,
                   lengths=lengths, offset=offset, hidden=hidden)
    tmp = args.cache.with_suffix('.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, args.cache)
    info = dict(sha256=sha256(args.cache), drug_cache_sha256=DRUG_SHA, backbone=BERT_FILES,
                protein_max=PROTEIN_MAX, drug_max=DRUG_MAX, frozen_layers=FROZEN_LAYERS,
                pooling='full_sequence_mean_and_original_mol2vec', local_drug_cap_ids=long_drugs,
                local_protein_cap_ids=long_proteins, longest_sequence=int(lengths.max()), input_tokens=int(offset[-1]))
    args.cache.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n')
    print('Feature cache ready:', args.cache, info['sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--bert', required=True, type=Path)
    parser.add_argument('--drug-cache', type=Path, default=DATA / 'feature/BindingDB_AIBind_drug.pkl')
    parser.add_argument('--cache', type=Path, default=DATA / 'feature/ProtTransTurning_full_h24.pt')
    parser.add_argument('--batch', type=int, default=12)
    prepare(parser.parse_args())
