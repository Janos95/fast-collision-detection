"""Run with python3 bench/replication/test_summary.py."""
import json
from pathlib import Path
import unittest

from summarize import validate


class CheckScore(unittest.TestCase):
    def setUp(self):
        log = Path(__file__).parent/'results/rtx/c1.json'
        self.run_data = json.loads(log.read_text())

    def test_reference(self):
        self.assertEqual(len(validate(self.run_data)), 8)

    def test_duplicate_scene(self):
        scenes = self.run_data['scenes']
        scenes[-1] = scenes[0]
        with self.assertRaises(ValueError):
            validate(self.run_data)

    def test_duplicate_mode(self):
        results = self.run_data['scenes'][0]['results']
        results[-1] = results[0]
        with self.assertRaises(ValueError):
            validate(self.run_data)

    def test_gates(self):
        row = self.run_data['scenes'][0]['results'][0]
        for key, value in [('invalid',1), ('bloat',2.51), ('gpu_ms',float('nan')), ('ee_crit',101)]:
            old = row[key]
            row[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(self.run_data)
            row[key] = old

    def test_stale_summary(self):
        for key in ('avg_vt_top4','sum_gpu_ms'):
            row = self.run_data['summary'][0]
            row[key] -= .01
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(self.run_data)
            row[key] += .01


if __name__ == '__main__':
    unittest.main()
