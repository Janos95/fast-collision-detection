"""Mutation checks on the committed experimental dataset."""
import csv
import shutil
import tempfile
import unittest
from pathlib import Path

import summarize as s


class TestReport(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "results"
        shutil.copytree(s.HERE / "results", self.root)

    def test_missing_observation(self):
        file = self.root / "capacity.csv"
        file.write_text("\n".join(file.read_text().splitlines()[:-1]))
        with self.assertRaises(ValueError):
            s.reference(self.root)

    def test_repeated_solver_trial(self):
        file = self.root / "newton.jsonl"
        file.write_text(file.read_text() + file.read_text().splitlines()[0] + "\n")
        with self.assertRaises(ValueError):
            s.newton(self.root)

    def test_dropped_local_pair(self):
        file = self.root / "replay4.csv"
        with file.open() as f:
            rows = list(csv.DictReader(f))
        probe = next(r for r in rows if r["policy"] == "split2" and int(r["local"]) > int(r["direct"]))
        probe["local_hits"] = str(int(probe["local_hits"]) - 1)
        with file.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "local misses"):
            s.replay(self.root, s.reference(self.root)[0])


if __name__ == "__main__":
    unittest.main()
