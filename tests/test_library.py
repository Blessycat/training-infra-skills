"""Try public commands from outside the checkout, with no training framework installed."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"
sys.path.insert(0, str(ROOT / "scripts"))
import toolbox


class Library(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="training test ")
        self.addCleanup(tmp.cleanup)
        self.cwd = Path(tmp.name)

    def call(self, *args, code=0):
        p = subprocess.run([sys.executable, "-B", *map(str, args)], text=True,
                           cwd=self.cwd, capture_output=True)
        self.assertEqual(p.returncode, code, p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        return p.stdout

    def box(self, *args, **kwargs):
        return self.call(ROOT / "scripts/toolbox.py", *args, **kwargs)

    def test_registry_and_links(self):
        entries = [toolbox.INDEX["router"], *toolbox.INDEX["skills"]]
        installed = {p.parent.name for p in SKILLS.glob("*/SKILL.md")}
        self.assertEqual(len(installed), len(entries))
        self.assertEqual(installed, set(toolbox.NATIVE))
        for entry in entries:
            self.assertIn(entry["domain"], toolbox.INDEX["domains"])
            self.assertIn(entry.get("next", entry["name"]), installed)
        external = toolbox.INDEX["external"]
        self.assertEqual(len(external), len({v["name"] for v in external}))
        self.assertFalse(installed & {v["name"] for v in external})
        for item in external:
            self.assertTrue(item["path"].endswith("/" + item["name"] + "/SKILL.md"))
        self.assertEqual(len(json.loads(self.box("list", "--json"))["records"]), len(installed))
        self.assertEqual(len(json.loads(self.box("msagent", "--json"))["records"]), len(external))

    def test_all_public_examples_standalone(self):
        for name, item in toolbox.NATIVE.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory(dir=self.cwd) as outside:
                work = Path(outside)
                skill = shutil.copytree(SKILLS / name, work / "only this skill")
                cmd = toolbox.demo_command(item, skill)
                p = subprocess.run(cmd, cwd=work, text=True, capture_output=True, env={"PYTHONUTF8": "1"})
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertTrue(p.stdout.strip())

    def test_domain_is_explicit_and_no_overwrites(self):
        dest = self.cwd / "private tools"
        args = ["install", "--domain", "data", "--dest", dest, "--grouped"]
        self.assertIn("预览", self.box(*args))
        self.assertFalse(dest.exists())
        self.box(*args, "--apply")
        names = {s["name"] for s in toolbox.NATIVE.values() if s["domain"] == "data"}
        self.assertEqual({p.parent.name for p in dest.glob("data/*/SKILL.md")}, names)
        protected = dest / "data/training-packing-check/SKILL.md"
        protected.write_text("my version")
        self.box(*args, "--apply", code=2)
        self.assertEqual(protected.read_text(), "my version")
        self.box("install", "--all", "--grouped", "--apply", "--dest", dest, code=2)
        self.assertFalse((dest / "launch").exists())

    def test_flat_and_rejected_targets(self):
        dest = self.cwd / "tools"
        self.box("install", "training-triage", "--dest", dest, "--apply")
        self.assertTrue((dest / "training-triage/SKILL.md").is_file())
        self.box("install", "--all", "--dest", SKILLS, code=2)
        self.box("install", "../training-triage", "--dest", dest, code=2)
        self.box("install", "ascend-cluster-compare", "--dest", dest, code=2)
        self.box("install", "--all", "--domain", "launch", "--dest", dest, code=2)
        (dest / "data").symlink_to(self.cwd, target_is_directory=True)
        self.box("install", "--domain", "data", "--grouped", "--dest", dest, "--apply", code=2)
        self.assertFalse((self.cwd / "training-packing-check").exists())

    def test_route_file_headers_and_prompt_examples(self):
        sys.path.insert(0, str(toolbox.ROUTER / "scripts"))
        import route
        for entry in toolbox.INDEX["skills"]:
            with self.subTest(name=entry["name"]):
                self.assertEqual(route.dispatch(entry["ask"])["recommended"], entry["name"])
                if entry["kind"] in {"recipe", "run-pair"} or entry["name"] == "fsdp2-profile-analysis":
                    continue
                cmd = toolbox.demo_command(entry, SKILLS / entry["name"])
                example = next(Path(a.split("=", 1)[-1]) for a in cmd[3:] if "/examples/" in a)
                self.assertEqual(route.detect(example), entry["kind"])
        got = json.loads(self.box("route", "通信最短的卡是哪张？", "--kind", "step-csv", "--json"))
        self.assertEqual(got["recommended"], "training-rank-skew")
        self.assertIn("Rank 2", self.box("demo", got["recommended"]))

    def test_comparison_report_feeds_spikes(self):
        a = SKILLS / "training-run-compare"
        b = SKILLS / "training-loss-spike"
        examples = a / "examples"
        candidate = self.cwd / "candidate.txt"
        candidate.write_text((examples / "candidate.txt").read_text().replace("1.81", "9.81"))
        out = self.call(a / "scripts/compare.py", examples / "base.txt", candidate,
                        "--facts", examples / "facts.json", "--json")
        path = self.cwd / "report.json"
        path.write_text(out)
        def check(side):
            return json.loads(self.call(b / "scripts/spikes.py", path, "--side", side,
                                        "--metric", "loss", "--factor", 3, "--history", 1, "--json"))
        self.assertEqual(check("a")["events"], [])
        self.assertEqual(check("b")["events"][0]["step"], 3)
        self.assertEqual(check("b")["events"][0]["line"], 3)

    def test_three_recovery_paths(self):
        script = ROOT / "examples/recovery.py"
        failed = self.call(script)
        self.assertIn("Rank 1 的 oom", failed)
        self.assertIn("有效 token 差 0", failed)
        self.assertIn("少读 D 共 1 次", failed)
        self.assertIn("多读 C 共 1 次", failed)
        partial = self.call(script, "--missing-rank")
        self.assertIn("无法确定全局先后", partial)
        self.assertNotIn("oom", partial.lower())
        self.assertIn("少读 D", partial)
        fixed = self.call(script, "--fixed")
        self.assertIn("只覆盖这一次更新", fixed)
        self.assertNotIn("多读", fixed)

    def test_standalone_reader_tracks_the_reference_implementation(self):
        source = SKILLS / "fsdp2-profile-analysis/scripts/fsdp_profile/trace_stream.py"
        for name in ("training-input-stalls", "training-kernel-hotspots"):
            self.assertEqual((SKILLS / name / "scripts/trace_stream.py").read_bytes(), source.read_bytes())

    def test_catalog_covers_every_registered_entry(self):
        index = (SKILLS / "README.md").read_text(encoding="utf-8")
        ext = (ROOT / "catalog/msagent.md").read_text(encoding="utf-8")
        for name, item in toolbox.NATIVE.items():
            self.assertIn(f"[{name}]({name}/SKILL.md)", index)
            if name != toolbox.INDEX["router"]["name"]:
                self.assertIn(item["ask"], index)
        for item in toolbox.INDEX["external"]:
            origin = toolbox.INDEX["msagent_revision"] + "/" + item["path"]
            self.assertIn(origin, ext)
            self.assertIn(item["ask"], ext)
