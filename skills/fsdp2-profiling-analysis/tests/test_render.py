"""Observable output checks for the dependency-free inline report renderer."""

import importlib.util
import re
import unittest
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "scripts" / "render_report.py"
spec = importlib.util.spec_from_file_location("render_report", PATH)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)


def report():
    return {
        "schema_version": 1,
        "rank": 0,
        "source_dir": "/data/profile",
        "window": {
            "start_s": 0,
            "end_s": 42,
            "duration_s": 42,
            "scope": "micro-step",
            "note": "仅前向与反向",
        },
        "metrics": {
            "compute": {"seconds": 23.1, "percent": 55, "status": "no_reference"},
            "uncovered_communication": {"seconds": 16.8, "percent": 40, "status": "attention"},
            "free": {"seconds": 2.1, "percent": 5, "status": "attention"},
            "overlap_seconds": 4,
        },
    }


class RenderTests(unittest.TestCase):
    def test_three_metrics_and_one_partition(self):
        html = renderer.render(report())
        self.assertEqual(html.count('class="card viz-stat"'), 3)
        self.assertEqual(html.count('class="allocation"'), 1)
        self.assertIn("计算/非通信任务（含重叠）", html)
        self.assertIn("55.00%", html)
        self.assertIn("40.00%", html)
        self.assertIn("5.00%", html)
        self.assertNotIn("<!doctype", html.lower())
        self.assertNotIn("<script", html.lower())

    def test_escapes_every_untrusted_section(self):
        data = report()
        attack = '<script>alert("x")</script>'
        data["source_dir"] = attack
        data["window"]["note"] = attack
        data["warnings"] = [attack]
        data["phases"] = [{"name": attack, "evidence": attack, "confidence": attack}]
        data["host_events"] = [{"name": attack}]
        data["communication_groups"] = [
            {
                "group": attack,
                "label": attack,
                "mapping_evidence": attack,
                "operations": [{"name": attack}],
            }
        ]
        html = renderer.render(data)
        self.assertNotIn(attack, html)
        self.assertNotIn("<script", html.lower())
        self.assertGreaterEqual(html.count("&lt;script&gt;"), 5)

    def test_internal_analysis_metadata_is_not_serialized(self):
        data = report()
        private_fields = [
            "PRIVATE_SOURCE_PATH",
            "PRIVATE_WINDOW_REASON",
            "PRIVATE_WARNING",
            "PRIVATE_PHASE_EVIDENCE",
            "PRIVATE_CONFIDENCE",
            "PRIVATE_GROUP_EVIDENCE",
        ]
        data["source_dir"], data["window"]["note"] = private_fields[:2]
        data["warnings"] = [private_fields[2]]
        data["phases"] = [
            {
                "name": "反向",
                "start_s": 10,
                "end_s": 40,
                "duration_s": 30,
                "evidence": private_fields[3],
                "confidence": private_fields[4],
            }
        ]
        data["communication_groups"] = [
            {
                "group": "group_0",
                "label": "FSDP",
                "mapping_evidence": private_fields[5],
                "operations": [{"name": "AllGather", "count": 2, "sum_s": 1.5, "union_s": 1.25}],
            }
        ]
        output = renderer.render(data)
        for private_value in private_fields:
            self.assertNotIn(private_value, output)
        for measured_value in ["30.000", "1.500", "1.250", "AllGather", "FSDP"]:
            self.assertIn(measured_value, output)

    def test_task_ranking_filters_communication_and_preserves_measured_values(self):
        data = report()
        data["top_device_tasks"] = [
            {"category": "compute", "name": "smaller", "count": 2, "sum_s": 1, "union_s": 0.5},
            {
                "category": "communication",
                "name": "excluded_comm",
                "count": 1,
                "sum_s": 30,
                "union_s": 30,
            },
            {"category": "compute", "name": "larger", "count": 3, "sum_s": 4, "union_s": 3},
        ]
        output = renderer.render(data)
        self.assertLess(output.index("larger"), output.index("smaller"))
        self.assertNotIn("excluded_comm", output)
        self.assertIn("4.000", output)
        self.assertIn("0.500", output)

    def test_missing_data_is_not_zero(self):
        html = renderer.render({"schema_version": 1})
        self.assertIn("未记录", html)
        self.assertIn("未确认", html)
        self.assertNotIn("0.00%", html)
        self.assertNotIn('class="allocation"', html)

    def test_uses_supplied_status_and_unique_root(self):
        data = report()
        data["metrics"]["free"]["status"] = "good"
        first, second = renderer.render(data), renderer.render(data)
        self.assertIn("良好", first)

        def root(s):
            return re.search(r'<section id="([^"]+)"', s).group(1)

        self.assertNotEqual(root(first), root(second))

    def test_nonfinite_width_is_not_injected(self):
        data = report()
        data["metrics"]["free"]["percent"] = float("nan")
        html = renderer.render(data)
        self.assertNotIn("width:nan", html)
        self.assertNotIn('class="allocation"', html)


if __name__ == "__main__":
    unittest.main()
