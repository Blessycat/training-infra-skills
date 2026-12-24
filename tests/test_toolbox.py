"""Exercise the documented, public interfaces from outside the source tree."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"


def call(script, *args):
    return subprocess.run([sys.executable, "-B", str(script), *map(str, args)],
                          cwd=script.parent, text=True, capture_output=True)


class Installation(unittest.TestCase):
    def test_skill_metadata(self):
        for skill in SKILLS.iterdir():
            if not skill.is_dir() or skill.name.startswith("."):
                continue
            with self.subTest(skill=skill.name):
                spec = (skill / "SKILL.md").read_text(encoding="utf-8")
                self.assertTrue(spec.startswith("---\n"))
                header, body = spec[4:].split("\n---\n", 1)
                fields = dict(line.split(": ", 1) for line in header.splitlines())
                self.assertEqual(fields["name"], skill.name)
                self.assertLessEqual(len(fields["name"]), 64)
                self.assertRegex(fields["name"], r"^[a-z0-9]+(-[a-z0-9]+)*$")
                self.assertTrue(0 < len(fields["description"]) <= 1024)
                self.assertTrue(body.strip())
                ui = (skill / "agents/openai.yaml").read_text(encoding="utf-8")
                self.assertIn("$" + skill.name, ui)
                self.assertIn("short_description:", ui)

    def test_markdown_links_stay_usable(self):
        for folder in ("skills", "workflows", "catalog", "."):
            paths = (ROOT / folder).rglob("*.md") if folder != "." else ROOT.glob("*.md")
            for path in paths:
                doc = path.read_text(encoding="utf-8")
                for link in re.findall(r"\]\(([^)\s]+)\)", doc):
                    if link.startswith(("https://", "http://", "#")):
                        continue
                    target = (path.parent / link.split("#")[0]).resolve()
                    with self.subTest(file=path, link=link):
                        self.assertTrue(target.exists())
                        target.relative_to(ROOT)
                        if folder == "skills" and path.parent != SKILLS:
                            # An individual skill must survive a directory-only install.
                            name = path.relative_to(SKILLS).parts[0]
                            target.relative_to(SKILLS / name)

    def test_preflight_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = shutil.copytree(SKILLS / "training-preflight", Path(tmp) / "one skill")
            proc = call(skill / "examples/demo.py")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("所列检查通过", proc.stdout)

    def test_compare_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = shutil.copytree(SKILLS / "training-run-compare", Path(tmp) / "one skill")
            inputs = skill / "examples"
            proc = call(skill / "scripts/compare.py", inputs / "base.txt", inputs / "controlled.txt",
                        "--facts", inputs / "controlled.json", "--json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["observed_throughput_change_pct"], 25)

            html = call(skill / "scripts/compare.py", inputs / "base.txt", inputs / "controlled.txt",
                        "--facts", inputs / "controlled.json", "--html")
            self.assertEqual(html.returncode, 0, html.stderr)
            self.assertIn("+25.00%", html.stdout)

    def test_profile_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = shutil.copytree(SKILLS / "fsdp2-profiling-analysis", Path(tmp) / "one skill")
            proc = call(skill / "examples/make_demo.py", Path(tmp) / "demo", "--report")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((Path(tmp) / "demo/report.html").is_file())


class Workflow(unittest.TestCase):
    def test_paired_windows(self):
        proc = call(ROOT / "examples/walkthrough.py")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for value in ("独立 DP 2", "+9.09%", "[70, 71, 72]", "[7, 8, 9]",
                      "Stage -2.00 ms", "Free -2.00 ms", "通信 +0.00 ms"):
            self.assertIn(value, proc.stdout)

    def test_no_correspondence(self):
        proc = call(ROOT / "examples/walkthrough.py", "--without-map")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("+9.09%", proc.stdout)
        self.assertIn("停止通信归因", proc.stdout)
        self.assertNotIn("Stage", proc.stdout)


if __name__ == "__main__":
    unittest.main()
