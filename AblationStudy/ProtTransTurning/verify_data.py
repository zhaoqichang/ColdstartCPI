"""Verify the published BindingDB_AIBind splits without reading prediction scores."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path


SCENARIOS = {'S1': 'warm_start', 'S2': 'compound_cold_start',
             'S3': 'protein_cold_start', 'S4': 'blind_start'}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_entities(path):
    entities = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            key, value = line.split()
            if key in entities:
                raise ValueError(f'{path}: repeated ID {key}')
            entities[key] = value
    return entities


def read_pairs(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        for index, row in enumerate(csv.DictReader(f)):
            if row['label'] not in ('0', '1') or int(row.get('', index)) != index:
                raise ValueError(f'{path}: invalid label or source index at row {index}')
            yield index, row['head'], row['tail'], int(row['label'])


def check_reference(path, test):
    # Compare source row numbers before filtering, not the renumbered subset.
    with path.open(newline='', encoding='utf-8-sig') as f:
        reference = ((int(r['row']), r['head'], r['tail'], int(r['label']))
                     for r in csv.DictReader(f))
        for i, (actual, expected) in enumerate(zip_longest(test, reference)):
            if actual != expected:
                raise ValueError(f'{path}: row {i} differs: {actual} vs {expected}')


def describe(n_raw, rows, proteins):
    ids = {r[2] for r in rows}
    lengths = sorted(len(proteins[k]) for k in ids)
    positive = sum(r[3] for r in rows)
    if not 0 < positive < len(rows):
        raise ValueError('Expected both classes after filtering')
    return dict(raw=n_raw, used=len(rows), excluded=n_raw - len(rows),
                positive=positive, negative=len(rows) - positive,
                drug_ids=len({r[1] for r in rows}), protein_ids=len(ids),
                unique_sequences=len({proteins[k] for k in ids}),
                max_residues=lengths[-1], proteins_over_1000=sum(n > 1000 for n in lengths))


def verify(data, reference):
    files = ['drug_without_feature.txt', 'protein_without_feature.txt',
             'feature/drug_list.txt', 'feature/protein_list.txt', 'full_pair.csv']
    drugs = read_entities(data / 'feature/drug_list.txt')
    proteins = read_entities(data / 'feature/protein_list.txt')
    missing_drugs = set((data / 'drug_without_feature.txt').read_text().split())
    missing_proteins = set((data / 'protein_without_feature.txt').read_text().split())
    if not missing_drugs.issubset(drugs) or not missing_proteins.issubset(proteins):
        raise ValueError('Unknown ID in a missing-feature list')

    def keep(rows):
        return [r for r in rows if r[1] not in missing_drugs and r[2] not in missing_proteins]

    full = list(read_pairs(data / 'full_pair.csv'))
    if any(r[1] not in drugs or r[2] not in proteins for r in full):
        raise ValueError('Unknown ID in full_pair.csv')
    # The public data contain repeated pairs. Require exactly the same multiplicities.
    expected = Counter(r[1:] for r in full)
    used = keep(full)
    lengths = {pid: len(proteins[pid]) for pid in sorted({r[2] for r in used})}
    manifest = dict(dataset='BindingDB_AIBind', full=describe(len(full), used, proteins),
                    protein_lengths=lengths, runs={}, data_sha256={}, reference_sha256={})
    for scenario, folder in SCENARIOS.items():
        for fold in range(5):
            count = Counter()
            run = {}
            for split in ('train', 'val', 'test'):
                name = f'{folder}/{split}_set{fold}.csv'
                files.append(name)
                raw = list(read_pairs(data / name))
                count.update(r[1:] for r in raw)
                filtered = keep(raw)
                run[split] = describe(len(raw), filtered, proteins)
                if split == 'test':
                    ref = reference / f'BindingDB_AIBind_{scenario}_{fold}.csv'
                    check_reference(ref, filtered)
                    manifest['reference_sha256'][ref.name] = sha256(ref)
            if count != expected:
                raise ValueError(f'{scenario}/{fold}: combined splits differ from full_pair.csv')
            manifest['runs'][f'{scenario}/{fold}'] = run
            print(f"{scenario}/{fold} train={run['train']['used']} val={run['val']['used']} "
                  f"test={run['test']['used']} reference=matched")
    manifest['data_sha256'] = {name: sha256(data / name) for name in files}
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.data, args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(f"Verified {len(result['runs'])} runs. Max residues: {result['full']['max_residues']}. "
          f"Manifest SHA256: {sha256(args.output)}")
