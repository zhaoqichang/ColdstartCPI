"""Small synthetic checks for the ProtTransTurning evaluation."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from summarize import metrics, summarize


class TestSummary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.results = Path(tmp.name)
        self.reference = self.results / 'baseline'
        self.reference.mkdir()

    def write_case(self, index, scenario='S1'):
        folder = self.results / scenario / str(index)
        folder.mkdir(parents=True)
        y = [0, 0, 1, 1]
        prob = [0.1, 0.4, 0.35, 0.8] if index < 4 else [0.1] * 4
        pred = [int(p > 0.5) for p in prob]
        with (folder / 'predictions.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['row', 'head', 'tail', 'label', 'probability', 'predicted'])
            for i, row in enumerate([0, 1, 3, 4]):
                # The last two rows intentionally repeat a pair with distinct raw row IDs.
                writer.writerow([row, 'Drug:1', 'Protein:1', y[i], prob[i], pred[i]])
        (folder / 'metrics.json').write_text(json.dumps(metrics(y, prob, pred)))
        reference = self.reference / f'BindingDB_AIBind_{scenario}_{index}.csv'
        reference.write_bytes((folder / 'predictions.csv').read_bytes())

    def test_metrics(self):
        values = metrics([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], [0, 0, 0, 1])
        self.assertEqual(set(values), {'accuracy', 'precision', 'recall', 'f1', 'auroc', 'aupr'})
        for key, expected in zip(['accuracy', 'precision', 'recall', 'f1', 'auroc', 'aupr'],
                                 [0.75, 1., 0.5, 2/3, 0.75, 19/24]):
            self.assertAlmostEqual(values[key], expected)
        self.assertEqual(metrics([0, 1], [0.2, 0.2], [0, 0])['precision'], 0)
        with self.assertRaises(ValueError):
            metrics([0, 1], [0.1, float('nan')], [0, 1])

    def test_partial_does_not_mix_incomplete_scenarios(self):
        for i in range(5):
            self.write_case(i)
        self.write_case(0, 'S4')
        with self.assertRaises(FileNotFoundError):
            summarize(self.results, self.reference)
        self.assertFalse((self.results / 'summary.csv').exists())
        summarize(self.results, self.reference, partial=True)
        folder = self.results / 'partial'
        with (folder / 'summary.csv').open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual({row['scenario'] for row in rows}, {'S1'})
        acc = next(r for r in rows if r['metric'] == 'accuracy' and r['model'] == 'LoRA')
        self.assertAlmostEqual(float(acc['mean']), 0.7)
        self.assertAlmostEqual(float(acc['std']), 0.1)
        self.assertIn('0.919(0.006)', (folder / 'comparison.md').read_text())

    def test_reject_wrong_order_or_scores(self):
        for i in range(5):
            self.write_case(i)
        folder = self.results / 'S1' / '0'
        ref = self.reference / 'BindingDB_AIBind_S1_0.csv'
        lines = ref.read_text().splitlines()
        lines[3], lines[4] = lines[4], lines[3]
        ref.write_text('\n'.join(lines))
        with self.assertRaisesRegex(ValueError, 'alignment'):
            summarize(self.results, self.reference, partial=True)
        ref.write_bytes((folder / 'predictions.csv').read_bytes())
        path = folder / 'metrics.json'
        scores = json.loads(path.read_text())
        scores['aupr'] = 1.
        path.write_text(json.dumps(scores))
        with self.assertRaisesRegex(ValueError, 'aupr'):
            summarize(self.results, self.reference, partial=True)


if __name__ == '__main__':
    unittest.main()
