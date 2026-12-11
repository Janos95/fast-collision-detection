"""Run with Python alone after checkout or against a fresh width sweep."""

import contextlib
import io
import unittest
from collections import defaultdict

import summarize as study
import widths


class TestWidths(unittest.TestCase):
    def example(self, mode):
        return next(
            row for row in study.read(widths.ROOT, "score") if row["mode"] == mode
        )

    def test_mixed_widths_check_each_side(self):
        row = self.example("parallel48")
        row.update(max_self=5, max_cross=7, max_combined=12)
        with self.assertRaisesRegex(ValueError, "Class capacity"):
            list(widths.checked([row], defaultdict(int)))

    def test_global_limit_is_shared(self):
        row = self.example("global8")
        row.update(max_self=5, max_cross=5, max_combined=10)
        with self.assertRaisesRegex(ValueError, "Combined capacity"):
            list(widths.checked([row], defaultdict(int)))

    def test_combined_peak_is_observed(self):
        row = self.example("parallel88")
        row.update(max_self=8, max_cross=8, max_combined=11)
        peaks = defaultdict(int)
        list(widths.checked([row], peaks))
        self.assertEqual(list(peaks.values()), [11])

    def test_report(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            widths.summary(widths.ROOT)
        self.assertEqual(output.getvalue(), (study.HERE / "widths.md").read_text())


if __name__ == "__main__":
    unittest.main()
