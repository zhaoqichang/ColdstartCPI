# -*- coding: utf-8 -*-
"""Train ProtTransTurning independently on each published BindingDB_AIBind split."""
import argparse
import copy
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers

from dataset import BATCH_SIZE, CACHE, FeatureStore, load_BindingDB_AIBind_dataset
from model import ProtTransTurning
from prepare_features import DATA, load_protbert
from summarize import metrics
from verify_data import SCENARIOS, sha256

SEED = 1234
Epoch = 500
Early_stopping_patience = 20
Learning_rate = 0.0001
LoRA_learning_rate = 0.0005


def write_json(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def save_model(path, state):
    tmp = path.with_suffix('.pth.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_model(bert):
    # Each split starts with a fresh adapter and CPI head. Keep an immutable CPU template.
    model = ProtTransTurning(copy.deepcopy(bert)).cuda()
    adapters = [p for p in model.layers.parameters() if p.requires_grad]
    if sum(p.numel() for p in adapters) != 196608:
        raise ValueError('Unexpected trainable parameter count')
    optimizer = torch.optim.Adam([
        {'params': adapters, 'lr': LoRA_learning_rate},
        {'params': model.cpi.parameters(), 'lr': Learning_rate}
    ])
    return model, optimizer


def split_batch(dataset, group, micro_batch, token_budget):
    # Sort within optimizer groups, so a long protein cannot inflate all microbatches.
    end = len(group)
    while end:
        longest = int(dataset.lengths[group[end - 1]]) + 2
        n = min(micro_batch, max(1, token_budget // longest))
        start = max(0, end - n)
        yield group[start:end]
        end = start


def train_step(model, optimizer, dataset, group, micro_batch, token_budget):
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device='cuda')
    for ids in split_batch(dataset, group, micro_batch, token_budget):
        batch, labels = dataset.batch(ids)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            scores = model(batch)
            loss = F.cross_entropy(scores, labels, reduction='sum')
        # Microbatches can differ in size. Weight every observation equally.
        (loss / len(group)).backward()
        total += loss.detach()
    if not torch.isfinite(total):
        raise FloatingPointError('Non-finite training loss')
    optimizer.step()
    return total.item()


@torch.no_grad()
def test_model(model, dataset, micro_batch, token_budget):
    model.eval()
    order = np.argsort(dataset.lengths, kind='stable')
    logits = torch.empty((len(dataset), 2), device='cuda', dtype=torch.float32)
    for ids in split_batch(dataset, order, micro_batch, token_budget):
        batch, _ = dataset.batch(ids)
        # Evaluate in FP32, restoring original file order after length batching.
        logits[torch.as_tensor(ids, device='cuda')] = model(batch)
    scores = logits.softmax(1).cpu().numpy()
    predicted = np.argmax(scores, axis=1)
    result = metrics([r[3] for r in dataset.rows], scores[:, 1], predicted)
    return result, scores[:, 1], predicted


def save_predictions(path, dataset, scores, predicted):
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['row', 'head', 'tail', 'label', 'probability', 'predicted'])
        for row, score, c in zip(dataset.rows, scores, predicted, strict=True):
            writer.writerow([*row, float(score), int(c)])
    os.replace(tmp, path)


def train(args, fold, bert, features, probe, manifest):
    scenario = args.scenarios
    folder = args.results / scenario / str(fold)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'metrics.json').exists():
        print('Already completed', scenario, fold)
        return
    seed = SEED + fold
    set_seed(seed)
    training = load_BindingDB_AIBind_dataset(features, scenario, fold, 'train')
    validation = load_BindingDB_AIBind_dataset(features, scenario, fold, 'val')
    counts = manifest['runs'][f'{scenario}/{fold}']
    if [len(training), len(validation)] != [counts[s]['used'] for s in ('train', 'val')]:
        raise ValueError('Split count mismatch')
    model, optimizer = create_model(bert)
    micro_batch = probe['micro_batch']
    token_budget = probe['token_budget']
    config = dict(scenario=scenario, fold=fold, seed=seed, epochs=Epoch,
                  patience=Early_stopping_patience, selection='validation AUROC + AUPR',
                  optimizer='Adam', lr_cpi=Learning_rate, lr_lora=LoRA_learning_rate,
                  lora_layers=list(range(24, 30)), projections=['query', 'value'],
                  rank=8, alpha=16, lora_dropout=0.05, cpi_dropout=0.1, hidden=512, heads=4,
                  effective_batch=BATCH_SIZE, micro_batch=micro_batch, token_budget=token_budget,
                  mixed_precision='BF16 train / FP32 evaluation', counts=counts,
                  cache_sha256=features.info['sha256'], backbone=features.info['backbone'],
                  input_policy=features.info['pooling'], data_sha256=probe['data_sha256'],
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  transformers=transformers.__version__, cuda=torch.version.cuda)
    config_file = folder / 'config.json'
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise ValueError('Incompatible run; choose a new results directory')
    write_json(config_file, config)
    best_file, latest = folder / 'best.pth', folder / 'latest.pth'
    best_score, best_epoch, patience, start = -math.inf, 0, 0, 1
    history = []
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        model.restore(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']
        best_score, best_epoch, patience = saved['best_score'], saved['best_epoch'], saved['patience']
        start = len(history) + 1
        del saved
        print('Resuming at epoch', start)

    print(f'{scenario}/{fold} train={len(training)} val={len(validation)} seed={seed} '
          f'micro_batch={micro_batch} tokens={token_budget} effective_batch={BATCH_SIZE}')
    for epoch in range(start, Epoch + 1):
        if patience >= Early_stopping_patience:
            break
        # Per-epoch seeds also make restarts independent of previous run lengths.
        set_seed(seed + 1000 * epoch)
        rng = np.random.default_rng(seed + 1000 * epoch)
        model.train()
        model.layers.eval()
        for layer in model.layers:
            layer.attention.self.query.dropout.train()
            layer.attention.self.value.dropout.train()
        t0 = time.monotonic()
        loss_sum, observed, steps = 0.0, 0, 0
        for group in training.training_groups(rng):
            loss_sum += train_step(model, optimizer, training, group, micro_batch, token_budget)
            observed += len(group)
            steps += 1
            if steps == 1 or steps % 25 == 0:
                print(f'{scenario}/{fold} epoch={epoch} update={steps} rows={observed}/{len(training)} '
                      f'loss={loss_sum/observed:.6f} seconds={time.monotonic()-t0:.1f}')
        if observed != len(training):
            raise ValueError('Training example count mismatch')

        result, _, _ = test_model(model, validation, micro_batch, token_budget)
        valid_score = result['auroc'] + result['aupr']
        if valid_score > best_score:
            best_score, best_epoch, patience = valid_score, epoch, 0
            save_model(best_file, dict(model=model.trainable_state(), epoch=epoch,
                                       valid_score=valid_score, config=config))
        else:
            patience += 1
        record = dict(epoch=epoch, train_loss=loss_sum / observed, validation=result,
                      best_epoch=best_epoch, patience=patience, seconds=time.monotonic()-t0)
        history.append(record)
        write_json(folder / 'validation.json', history)
        print(json.dumps(record))
        save_model(latest, dict(model=model.trainable_state(), optimizer=optimizer.state_dict(),
                                history=history, best_score=best_score,
                                best_epoch=best_epoch, patience=patience))

    # Only now read the test split. Never use test metrics for model selection.
    selected = torch.load(best_file, map_location='cpu', weights_only=True)
    if selected['epoch'] != best_epoch or selected['config'] != config:
        raise ValueError('Incorrect best checkpoint')
    model.restore(selected['model'])
    test = load_BindingDB_AIBind_dataset(features, scenario, fold, 'test')
    if len(test) != counts['test']['used']:
        raise ValueError('Test count mismatch')
    result, scores, predicted = test_model(model, test, micro_batch, token_budget)
    save_predictions(folder / 'predictions.csv', test, scores, predicted)
    result.update(best_epoch=best_epoch, best_valid_score=best_score, epochs=len(history))
    write_json(folder / 'metrics.json', result)
    print('Test:', scenario, fold, json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenarios', required=True, choices=SCENARIOS)
    parser.add_argument('--bert', required=True, type=Path)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    probe = json.loads((args.results / 'preflight.json').read_text())
    file = args.results / 'data_manifest.json'
    if not probe['passed'] or sha256(file) != probe['data_sha256']:
        raise ValueError('Preflight or data verification failed')
    manifest = json.loads(file.read_text())
    for name, digest in manifest['data_sha256'].items():
        if sha256(DATA / name) != digest:
            raise ValueError('Input changed: ' + name)
    features = FeatureStore(args.cache)
    if features.info['sha256'] != probe['cache_sha256']:
        raise ValueError('Feature cache changed after preflight')
    bert = load_protbert(args.bert)
    for i_fold in range(5):
        train(args, i_fold, bert, features, probe, manifest)
        torch.cuda.empty_cache()
    print('Completed all five runs for', args.scenarios)
