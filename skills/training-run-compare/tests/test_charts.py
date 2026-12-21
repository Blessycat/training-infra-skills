from html.parser import HTMLParser
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from charts import chart, sample


class Inspector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []
        self.elements = []

    def handle_starttag(self, tag, attrs):
        self.elements.append(tag)
        if tag not in ("meta", "br", "hr"):
            self.stack.append(tag)

    def handle_endtag(self, tag):
        assert self.stack.pop() == tag


def run(*args):
    return subprocess.run([sys.executable, "-B", str(ROOT / "scripts/compare.py"), *args, "--html"],
                          capture_output=True, text=True, cwd=ROOT / "examples")


class TestCharts(unittest.TestCase):
    def test_report_summary_and_structure(self):
        report = run("base.txt", "candidate.txt", "--facts", "facts.json")
        self.assertEqual(report.returncode, 0, report.stderr)
        for label in ("-10.00%", "-20.00%", "A 第 3 行", "不可比", "第 2 行"):
            self.assertIn(label, report.stdout)
        parser = Inspector()
        parser.feed(report.stdout)
        parser.close()
        self.assertEqual(parser.stack, [])
        self.assertEqual(parser.elements.count("svg"), 5)
        self.assertEqual(parser.elements.count("circle"), 20)
        for tag in ("script", "link", "iframe", "img"):
            self.assertNotIn(tag, parser.elements)

    def test_no_raw_log_or_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "private-experiment.txt"
            path.write_text("<script>alert('private')</script> step: 1 loss: 1.5\n", encoding="utf-8")
            result = run(path, path)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("private", result.stdout)
            self.assertNotIn(tmp, result.stdout)
            self.assertNotIn("<script", result.stdout)
            self.assertIn("证据不足", result.stdout)

    def test_excluded_nonfinite_appears_in_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metric.txt"
            path.write_text("step: 1 phase: warmup loss: NaN\nstep: 2 loss: 1\n", encoding="utf-8")
            result = run(path, path)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("窗口外首例为更新 1 的 loss，第 1 行", result.stdout)

    def test_no_interpolation(self):
        def pair(step):
            row = {"step": step, "line": step, "loss": 1}
            return {"a": row, "b": row.copy()}
        rows = [pair(i) for i in (1, 2, 4)]
        del rows[1]["b"]["loss"]
        plot = chart(rows, "loss", "Loss")
        self.assertEqual(plot.count("<circle"), 5)
        self.assertIn('class="a"><path d="M94.00 88.00 L240.00 88.00 M532.00 88.00"', plot)
        self.assertIn('class="b"><path d="M94.00 88.00 M532.00 88.00"', plot)
        self.assertEqual(chart(rows, "grad_norm", "Missing"), "")

    def test_dense_extrema(self):
        points = [(n, 0, n) for n in range(7000)]
        points[321] = (321, -2.1, 321)
        points[322] = (322, 3.5, 322)
        curve = sample(points)
        self.assertLessEqual(len(curve), 1200)
        for point in [points[0], points[321], points[322], points[-1]]:
            self.assertIn(point, curve)


if __name__ == "__main__":
    unittest.main()
