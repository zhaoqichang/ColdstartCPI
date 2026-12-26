# -*- coding: utf-8 -*-
"""Audit BindingDB_AIBind predictions and compare completed runs with Table 16."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, auc, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


METRICS = ('accuracy', 'precision', 'recall', 'f1', 'auroc', 'aupr')
# Supplementary Information, page 33. Preserve parentheses exactly as printed.
# Row order: ProtTransTurning, ColdstartCPI. Column order: METRICS.
TABLE_16 = {
    'S1': (
        '0.919(0.006) 0.895(0.002) 0.895(0.001) 0.895(0.006) 0.969(0.001) 0.960(0.003)',
        '0.920(0.004) 0.897(0.001) 0.896(0.001) 0.897(0.004) 0.970(0.001) 0.962(0.002)'),
    'S2': (
        '0.874(0.013) 0.866(0.001) 0.798(0.001) 0.830(0.012) 0.930(0.011) 0.915(0.010)',
        '0.876(0.011) 0.869(0.001) 0.802(0.001) 0.834(0.010) 0.936(0.009) 0.918(0.008)'),
    'S3': (
        '0.840(0.011) 0.840(0.002) 0.733(0.002) 0.785(0.031) 0.906(0.015) 0.881(0.030)',
        '0.852(0.010) 0.848(0.001) 0.751(0.001) 0.796(0.025) 0.914(0.011) 0.891(0.024)'),
    'S4': (
        '0.772(0.007) 0.768(0.002) 0.571(0.003) 0.665(0.025) 0.826(0.013) 0.774(0.026)',
        '0.773(0.005) 0.777(0.001) 0.586(0.001) 0.668(0.019) 0.839(0.009) 0.785(0.020)'),
}


def metrics(y, probability, predicted):
    """Use class predictions for classification and positive scores for curves."""
    y = np.asarray(y)
    probability = np.asarray(probability, dtype=float)
    predicted = np.asarray(predicted)
    if y.ndim != 1 or y.shape != probability.shape or y.shape != predicted.shape:
        raise ValueError('Expected three equally sized one-dimensional arrays')
    if not np.array_equal(np.unique(y), [0, 1]) or not np.isin(predicted, [0, 1]).all():
        raise ValueError('Expected both binary labels and binary predictions')
    if not ((probability >= 0) & (probability <= 1)).all():
        raise ValueError('Invalid positive probability')
    precision, recall, _ = precision_recall_curve(y, probability)
    return {
        'accuracy': float(accuracy_score(y, predicted)),
        'precision': float(precision_score(y, predicted, zero_division=0)),
        'recall': float(recall_score(y, predicted, zero_division=0)),
        'f1': float(f1_score(y, predicted, zero_division=0)),
        'auroc': float(roc_auc_score(y, probability)),
        'aupr': float(auc(recall, precision)),
    }


def read_predictions(path):
    # Keep the original row number. A molecule-protein pair can appear more than once.
    with path.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    keys = [(int(r['row']), r['head'], r['tail'], int(r['label'])) for r in rows]
    if len({k[0] for k in keys}) != len(keys):
        raise ValueError(f'{path}: duplicate raw row number')
    scores = np.array([float(r['probability']) for r in rows])
    labels = np.array([int(r['predicted']) for r in rows])
    if np.any(((scores > 0.5) != labels) & (np.abs(scores - 0.5) > 1e-7)):
        raise ValueError(f'{path}: predicted class conflicts with probability')
    return keys, metrics([k[3] for k in keys], scores, labels)


def check_run(folder, reference):
    ids, scores = read_predictions(folder / 'predictions.csv')
    ref_ids, baseline = read_predictions(reference)
    if ids != ref_ids:
        raise ValueError(f'{folder}: row/head/tail/label alignment failed against {reference}')
    with (folder / 'metrics.json').open() as file:
        saved = json.load(file)
    for key, value in scores.items():
        if key not in saved or not np.isclose(saved[key], value, atol=1e-10, rtol=0):
            raise ValueError(f'{folder}: {key} saved={saved.get(key)}, computed={value}')
    return len(ids), scores, baseline


def save_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(results, reference, partial=False):
    per_run, summary = [], []
    report = [
        '# BindingDB_AIBind 的 LoRA 新实验与补表 16 对照',
        '',
        '每个列出的场景均已完成 5 次，逐行核对了两组预测的原始行号、分子、蛋白和标签。'
        '两组复算结果按次等权，报告均值 ± 总体标准差，使用未取整的指标计算。'
        'S1–S3 各五折，S4 为五次重复留出。AUPR 采用精确率与召回率曲线的梯形积分。',
        '',
        '**本次 LoRA 实验与主模型复算采用相同的输入规则。** 两组都先对全长蛋白编码，'
        '再对全部有效残基取均值作为全局向量，局部矩阵最多保留前 1,000 个残基。'
        '配体的全局向量沿用原脚本生成的整分子 Mol2Vec 向量，局部矩阵最多保留前 100 个原子。',
        '',
        '补表 16 的括号值按刊载形式保留。历史脚本曾将 Precision 和 Recall 的方差标成标准差，'
        '原微调记录缺失，无法确定微调行的括号含义。'
        '新实验不能还原历史成绩。由于历史训练条件无法完全核实，不能将性能差异全部归因于 LoRA。',
        '',
    ]
    for scenario, published in TABLE_16.items():
        folders = [results / scenario / str(i) for i in range(5)]
        missing = [p / f for p in folders for f in ('metrics.json', 'predictions.csv')
                   if not (p / f).is_file()]
        if missing:
            if not partial:
                raise FileNotFoundError(missing[0])
            print(f'Skipping incomplete scenario {scenario}')
            continue
        for i, folder in enumerate(folders):
            ref = reference / f'BindingDB_AIBind_{scenario}_{i}.csv'
            count, scores, baseline = check_run(folder, ref)
            for name, values in [('LoRA', scores), ('ColdstartCPI', baseline)]:
                per_run.append(dict(scenario=scenario, index=i, model=name, samples=count, **values))

        report.extend([f'## {scenario}', '',
                       '| 指标 | 本次 LoRA | 主模型复算 | 补表 16 ProtTransTurning | 补表 16 ColdstartCPI |',
                       '|---|---:|---:|---:|---:|'])
        for key, old_turning, old_main in zip(METRICS, *[line.split() for line in published]):
            cells = [key.upper() if key in ('f1', 'auroc', 'aupr') else key.capitalize()]
            for name in ('LoRA', 'ColdstartCPI'):
                values = [r[key] for r in per_run if r['scenario'] == scenario and r['model'] == name]
                mean, std = float(np.mean(values)), float(np.std(values, ddof=0))
                summary.append(dict(scenario=scenario, model=name, metric=key, n=len(values),
                                    mean=mean, std=std))
                cells.append(f'{mean:.3f} ± {std:.3f}')
            report.append('| ' + ' | '.join(cells + [old_turning, old_main]) + ' |')
        report.append('')

    if not per_run:
        print('No complete scenarios yet')
        return
    out = results / 'partial' if partial else results
    out.mkdir(exist_ok=True)
    save_csv(out / 'per_run.csv', per_run)
    save_csv(out / 'summary.csv', summary)
    (out / 'comparison.md').write_text('\n'.join(report), encoding='utf-8')
    print(f'Checked {len(per_run) // 2} paired runs. Report saved in {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--partial', action='store_true', help='Only include complete scenarios')
    args = parser.parse_args()
    summarize(args.results, args.reference, args.partial)
