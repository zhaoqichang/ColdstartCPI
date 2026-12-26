# -*- coding: utf-8 -*-
"""Check the frozen prefix, adapters, memory budget and strict reload on S1/0 training rows."""
import argparse
import gc
import pickle
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from dataset import CACHE, BATCH_SIZE, FeatureStore, load_BindingDB_AIBind_dataset
from prepare_features import load_protbert
from train_BindingDB_AIBind import (create_model, save_model, set_seed, split_batch,
                                   test_model, train_step, write_json)
from verify_data import sha256

REFERENCE_PROTEINS = '97eb14ecd0c92bdd95bca6ea59159e154d83781818111a50eeeb99f3258efec5'


@torch.no_grad()
def compare_features(dataset, model, reference, samples):
    if sha256(reference) != REFERENCE_PROTEINS:
        raise ValueError('Incorrect reference protein features')
    with reference.open('rb') as f:
        saved = pickle.load(f)
    model.eval()
    comparisons = []
    for group in samples:
        inputs, _ = dataset.batch(group)
        global_prot, local_prot = model.protein_features(inputs[2], inputs[3])
        for i, pos in enumerate(group):
            key = dataset.rows[pos][2]
            vector, matrix = saved[key]
            n = min(len(matrix), 1000)
            if len(matrix) != dataset.lengths[pos]:
                raise ValueError('Unexpected reference sequence length')
            x = global_prot[i].cpu().numpy()
            y = local_prot[i].cpu().numpy()
            errors = dict(protein=key, residues=len(matrix),
                          global_max=float(np.max(np.abs(vector - x))),
                          local_max=float(np.max(np.abs(matrix[:n] - y[:n]))))
            print('Initial LoRA vs original features:', errors)
            if errors['global_max'] > 0.001 or errors['local_max'] > 0.002 or np.any(y[n:]):
                raise ValueError('Initial LoRA outputs differ from original ProtBert')
            comparisons.append(errors)
    return comparisons


def exercise(dataset, bert, micro, tokens, group, temp):
    set_seed(1234)
    torch.cuda.reset_peak_memory_stats()
    model, optimizer = create_model(bert)
    model.train()
    frozen = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if not v.requires_grad}
    original = {k: v.cpu().clone() for k, v in model.trainable_state().items()}
    parts = list(split_batch(dataset, group, micro, tokens))
    if sorted(np.concatenate(parts).tolist()) != sorted(group.tolist()) or len(group) != BATCH_SIZE:
        raise ValueError('Gradient accumulation failed to preserve the optimizer group')
    loss = train_step(model, optimizer, dataset, group, micro, tokens)
    # The zero-initialized B matrix means A receives its first update on step two.
    train_step(model, optimizer, dataset, group[:4], micro, tokens)
    for name, param in model.named_parameters():
        if not param.requires_grad:
            if param.grad is not None or not torch.equal(frozen[name], param.detach().cpu()):
                raise ValueError('Backbone changed: ' + name)
        else:
            if param.grad is None or not torch.isfinite(param.grad).all():
                raise ValueError('Missing or non-finite gradient: ' + name)
            if torch.equal(param.detach().cpu(), original[name]):
                raise ValueError('No update: ' + name)

    model.eval()
    with torch.no_grad():
        for indices in parts:
            inputs, _ = dataset.batch(indices)
            output = model(inputs)
            if not torch.isfinite(output).all():
                raise ValueError('Non-finite FP32 output')
        check, _ = dataset.batch(group[:3])
        expected = model(check)
        save_model(temp, {'model': model.trainable_state()})
        for param in model.trainable_state().values():
            param.zero_()
        model.restore(torch.load(temp, map_location='cpu', weights_only=True)['model'])
        torch.testing.assert_close(model(check), expected, rtol=0, atol=0)
    return dict(micro_batch=micro, token_budget=tokens,
                peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                reserved_GiB=round(torch.cuda.max_memory_reserved() / 2**30, 3),
                train_loss=loss / len(group), accumulation_steps=len(parts),
                longest_batch_size=len(parts[0]), frozen_tensors=len(frozen),
                gradient_tensors=len(original), strict_reload=True)


def main(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 is required on this workstation')
    print('Loading full-sequence cache', args.cache)
    features = FeatureStore(args.cache)
    training = load_BindingDB_AIBind_dataset(features, 'S1', 0, 'train')
    order = np.argsort(training.lengths, kind='stable')
    unique = np.unique(training.lengths)
    print('S1/0 effective lengths:', int(unique[0]), int(unique[-1]))
    bert = load_protbert(args.bert)
    model, _ = create_model(bert)
    examples = [order[[0, len(order)//2]], order[-1:]]
    observed = compare_features(training, model, args.reference_proteins, examples)
    del model, _
    # Stress-test the longest optimizer group. No test/validation scores guide sizing.
    group = order[-BATCH_SIZE:]
    available = torch.cuda.get_device_properties(0).total_memory / 2**30
    attempts = []
    with TemporaryDirectory() as temp:
        for micro, tokens in [(32, 16384), (16, 8192), (8, 5500), (4, 5200), (1, 5200)]:
            gc.collect()
            torch.cuda.empty_cache()
            print('Testing microbatch and token limit', micro, tokens)
            t0 = time.monotonic()
            try:
                result = exercise(training, bert, micro, tokens, group, Path(temp) / 'reload.pth')
            except torch.cuda.OutOfMemoryError:
                print('CUDA OOM. Retrying with fewer tokens.')
                attempts.append(dict(micro_batch=micro, token_budget=tokens, oom=True))
                continue
            print('Preflight:', result, 'seconds:', round(time.monotonic()-t0, 2))
            attempts.append(result.copy())
            if result['peak_GiB'] < available * 0.86:
                break
        else:
            raise RuntimeError('No safe microbatch size found')
    result.update(passed=True, device=torch.cuda.get_device_name(), cache_sha256=features.info['sha256'],
                  data_sha256=sha256(args.results / 'data_manifest.json'), attempts=attempts,
                  initial_comparison=observed, longest_protein=int(unique[-1]))
    write_json(args.results / 'preflight.json', result)
    print('Preflight passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bert', required=True, type=Path)
    parser.add_argument('--reference-proteins', required=True, type=Path)
    parser.add_argument('--cache', default=CACHE, type=Path)
    parser.add_argument('--results', required=True, type=Path)
    main(parser.parse_args())
