"""Exercise self-contained offline HTML using independent synthetic CLI inputs."""

import json
import subprocess
import sys
import tempfile
import unittest
from html import escape
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cli(script, *args, expected=0):
    result = subprocess.run(
        [sys.executable, "-B", ROOT / script, *map(str, args)],
        text=True, encoding="utf-8", capture_output=True,
    )
    if result.returncode != expected:
        raise AssertionError(f"{script} exited {result.returncode}: {result.stderr}")
    return result.stdout


class OfflinePage(HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.ids = []
        self.links = []
        self.scripts = []
        self.in_script = False
        self.feed(page)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "a" and attrs.get("href", "").startswith("#"):
            self.links.append(attrs["href"][1:])
        if tag == "script":
            self.scripts.append("")
            self.in_script = True
        if (tag in {"iframe", "object", "embed", "link", "base"} or "src" in attrs or
                any(k.startswith("on") for k in attrs)):
            raise AssertionError(f"Unexpected resource or active element: {tag}")

    def handle_data(self, data):
        if self.in_script:
            self.scripts[-1] += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_script = False


class LongReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.demo = cls.root / "demo"
        cli("examples/make_demo.py", cls.demo)
        cls.run_a = cls.demo / "A"

    def analyze(self, *args, script="analyze_profile"):
        return json.loads(cli(f"scripts/{script}.py", *args))

    def html(self, data, *options):
        path = self.root / (self._testMethodName + ".json")
        path.write_text(json.dumps(data), encoding="utf-8")
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            out = Path(folder) / "单独报告.html"
            stdout = cli("scripts/render_report.py", path, "--output", out, *options)
            self.assertEqual(stdout.strip(), str(out.resolve()))
            page = out.read_text(encoding="utf-8")
            self.assertTrue(page.startswith("<!doctype html>"))
            self.assertIn("Content-Security-Policy", page)
            parsed = OfflinePage(page)
            self.assertEqual(len(parsed.ids), len(set(parsed.ids)))
            self.assertFalse(set(parsed.links) - set(parsed.ids))
            self.assertEqual(parsed.scripts, [(ROOT / "assets/report.js").read_text(encoding="utf-8")])
            return page

    def test_window_switch_does_not_reuse_previous_values(self):
        for step, duration, percent in ((7, "100.000", "21.00"), (8, "104.000", "20.19")):
            with self.subTest(step=step):
                data = self.analyze(self.run_a, "--rank", 0, "--step", step)
                page = self.html(data)
                self.assertIn(f"Profiler Step {step}", page)
                self.assertIn(f"窗口 {duration} ms", page)
                self.assertIn(f"{percent}%", page)
                self.assertIn('id="subject"', page)
                self.assertEqual(page.count("data-times="), 2)
                # Step 7 has precisely 3 ms Free in 100 ms. Do not drift below 3%.
                self.assertIn("空闲偏高", page)

    def test_rank_summary_cluster_and_candidate_are_separate(self):
        opts = ("--steps", 7, 8, 9)
        single = self.analyze(self.run_a, "--rank", 1, *opts, script="step_summary")
        page = self.html(single)
        self.assertIn("Rank 1 · 3 个完整 Step", page)
        self.assertNotIn("候选轮另列", page)
        self.assertNotIn("配对差中位数", page)
        ab = self.analyze(self.run_a, "--rank", 0, *opts, "--candidate", self.demo / "B",
                          script="step_summary")
        page = self.html(ab)
        self.assertIn("配对差中位数", page)
        self.assertIn("-2.0000", page)
        cluster = self.html(self.analyze(self.run_a, "--cluster", "--step", 7))
        self.assertIn("2 个采样 Rank", cluster)
        self.assertIn("8.00 ms", cluster)
        self.assertNotIn('id="subject"', cluster)

    def test_host_only_and_partial_window(self):
        trace = self.analyze(self.demo / "host.json.gz", "--step", 9, script="trace_markers")
        page = self.html(trace)
        self.assertIn("仅有框架标记", page)
        self.assertIn("layers.1", page)
        self.assertNotIn('class="ring"', page)
        self.assertNotIn("0.00%", page)
        sub = self.html(self.analyze(self.run_a, "--rank", 0, "--start", ".019", "--end", ".022"))
        self.assertIn("100.00%", sub)
        self.assertNotIn('id="subject"', sub)
        self.assertNotIn('href="#micro"', sub)
        self.assertIn("未确认完整的前反向标记对", sub)

    def test_public_text_is_escaped_and_evidence_is_private(self):
        data = self.analyze(self.run_a, "--rank", 0, "--step", 7,
                            "--group-map", self.demo / "groups.json",
                            "--layer-map", self.demo / "layers-step7.json")
        marker = "PRIVATE_EVIDENCE_MARKER"
        attack = '</script><b onclick="unexpected()">测试&</b>'
        data.update(source_dir=marker, warnings=[marker])
        data["window"]["note"] = marker
        data["communication_groups"][0]["ranks"] = [91234567]
        data["communication"]["buckets"][0]["op"] = attack
        data["micro_steps"][0]["index"] = attack
        context = {"rank": 0, "model": attack, "provenance": marker,
                   **{k: data["window"][k] for k in ("step", "start_ns", "end_ns")}}
        path = self.root / "verified.json"
        path.write_text(json.dumps(context), encoding="utf-8")
        page = self.html(data, "--context", path)
        self.assertIn(escape(attack), page)
        for private in (attack, marker, "91234567", "Synthetic shard-only", "Synthetic device dependency"):
            self.assertNotIn(private, page)
        self.assertNotIn(str(self.root), page)

    def test_framework_input_coverage_is_not_extrapolated(self):
        data = self.analyze(self.run_a, "--rank", 0, "--step", 7)
        op = data["workload"]["operators"][0]
        op.update(count=17, framework_signatures=[
            dict(api="aten::synthetic", dtype="float", shape=f"{i},64", count=3, sum_s=.004, mean_ms=1.3333)
            for i in range(1,5)])
        page = self.html(data)
        self.assertIn("框架输入关联范围", page)
        self.assertIn("<td>17</td><td>12</td><td>4</td><td>0.016</td>", page)
        self.assertIn("<td>3,64</td>", page)
        self.assertNotIn("<td>4,64</td>", page)

    def test_new_html_only_and_static_stdout(self):
        data = self.analyze(self.run_a, "--rank", 0, "--step", 7)
        path = self.root / "static.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        page = cli("scripts/render_report.py", path, "--standalone")
        self.assertTrue(page.startswith("<!doctype html>"))
        self.assertNotIn("<script", page)
        interactive = cli("scripts/render_report.py", path)
        self.assertTrue(interactive.startswith("<!doctype html>"))
        self.assertIn("<script", interactive)
        self.assertNotIn("<!doctype html>", cli("scripts/render_report.py", path, "--fragment"))
        out = self.root / "existing.html"
        out.write_text("original", encoding="utf-8")
        for target in (out, self.root / "wrong.txt"):
            result = cli("scripts/render_report.py", path, "--output", target, expected=2)
            self.assertEqual(result, "")
        self.assertEqual(out.read_text(encoding="utf-8"), "original")
        self.assertFalse((self.root / "wrong.txt").exists())


if __name__ == "__main__":
    unittest.main()
