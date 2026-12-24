"""Try public commands from outside the checkout, with no training framework installed."""
import importlib.util
import io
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
        entries = toolbox.INDEX["skills"]
        installed = {p.parent.name for p in SKILLS.glob("*/SKILL.md")}
        self.assertEqual(len(installed), len(entries))
        self.assertEqual(installed, set(toolbox.NATIVE))
        for entry in entries:
            self.assertIn(entry["domain"], toolbox.INDEX["domains"])
            self.assertEqual(set(entry), {"name", "domain", "title", "kind", "entry", "demo"})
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
        args = ["install", "--domain", "correctness", "--dest", dest, "--grouped"]
        self.assertIn("预览", self.box(*args))
        self.assertFalse(dest.exists())
        self.box(*args, "--apply")
        names = {s["name"] for s in toolbox.NATIVE.values() if s["domain"] == "correctness"}
        self.assertEqual({p.parent.name for p in dest.glob("correctness/*/SKILL.md")}, names)
        protected = dest / "correctness/training-numerics-debug/SKILL.md"
        protected.write_text("my version")
        self.box(*args, "--apply", code=2)
        self.assertEqual(protected.read_text(), "my version")
        self.box("install", "--all", "--grouped", "--apply", "--dest", dest, code=2)
        self.assertFalse((dest / "launch").exists())

    def test_flat_and_rejected_targets(self):
        dest = self.cwd / "tools"
        self.box("install", "training-numerics-debug", "--dest", dest, "--apply")
        self.assertTrue((dest / "training-numerics-debug/SKILL.md").is_file())
        self.box("install", "--all", "--dest", SKILLS, code=2)
        self.box("install", "../training-numerics-debug", "--dest", dest, code=2)
        self.box("install", "ascend-cluster-compare", "--dest", dest, code=2)
        self.box("install", "--all", "--domain", "launch", "--dest", dest, code=2)
        (dest / "correctness").symlink_to(self.cwd, target_is_directory=True)
        self.box("install", "--domain", "correctness", "--grouped", "--dest", dest, "--apply", code=2)
        self.assertFalse((self.cwd / "training-numerics-debug").exists())

    def test_direct_commands_and_domain_filter(self):
        for domain in toolbox.INDEX["domains"]:
            with self.subTest(domain=domain):
                records = json.loads(self.box("list", "--domain", domain, "--json"))["records"]
                expected = {n for n, entry in toolbox.NATIVE.items() if entry["domain"] == domain}
                self.assertTrue(expected)
                self.assertEqual({r["name"] for r in records}, expected)
                self.assertTrue(all(r["availability"] == "bundled" for r in records))
        self.assertIn("Rank 2", self.box("demo", "training-rank-skew"))

    def test_complete_installation_uses_catalog(self):
        dest = self.cwd / "all"
        self.box("install", "--all", "--dest", dest, "--apply")
        installed = {p.parent.name for p in dest.glob("*/SKILL.md")}
        self.assertEqual(installed, set(toolbox.NATIVE))
        self.assertEqual(installed, {p.name for p in dest.iterdir()})

    def test_external_inventory(self):
        item = toolbox.INDEX["external"][0]

        def status(*args):
            result = json.loads(self.box("msagent", "--json", "--domain", item["domain"], *args))
            return next(s["availability"] for s in result["records"] if s["name"] == item["name"])

        root = self.cwd / "upstream"
        root.mkdir()
        self.assertEqual(status(), "unchecked")
        self.assertEqual(status("--msagent-root", root), "not_found")
        p = root / item["path"]
        p.parent.mkdir(parents=True)
        p.write_text("---\nname: wrong\n---\n")
        self.assertEqual(status("--msagent-root", root), "mismatched")
        p.write_text(f"---\nname: {item['name']}\n---\n")
        for base in (root, root / "skills", p.parent.parent):
            self.assertEqual(status("--msagent-root", base), "metadata_found")
        self.box("msagent", "--msagent-root", p, code=2)

    def test_comparison_report_feeds_spikes(self):
        a = SKILLS / "training-run-compare"
        b = SKILLS / "training-numerics-debug"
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
        self.assertIn("optimizer_dtype", failed)
        self.assertIn("weights_after", failed)
        self.assertIn("下一次更新 不一致", failed)
        partial = self.call(script, "--missing-rank")
        self.assertIn("无法确定全局先后", partial)
        self.assertNotIn("oom", partial.lower())
        self.assertIn("optimizer_dtype", partial)
        fixed = self.call(script, "--fixed")
        self.assertIn("只覆盖这一次更新", fixed)
        self.assertNotIn("差异字段", fixed)

    def test_standalone_reader_tracks_the_reference_implementation(self):
        source = SKILLS / "training-step-analysis/scripts/trace_stream.py"
        self.assertEqual((SKILLS / "training-rank-skew/scripts/trace_stream.py").read_bytes(),
                         source.read_bytes())
        # The independent FSDP2 reader consumes events without retaining distributedInfo.
        events = [{"name": "ProfilerStep#2", "ph": "X", "ts": 12, "dur": 20},
                  {"name": "FSDP::all_gather (block.2)", "ph": "X", "ts": 15, "dur": 5}]
        raw = json.dumps({"distributedInfo": {"rank": 1}, "traceEvents": events})
        for path in (source, SKILLS / "fsdp2-profiling-analysis/scripts/fsdp_profile/trace_stream.py"):
            with self.subTest(path=path):
                spec = importlib.util.spec_from_file_location("reader", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self.assertEqual(list(module.Reader(io.StringIO(raw), chunk_size=9).events()), events)
                with self.assertRaises(ValueError):
                    list(module.Reader(io.StringIO(raw[:-1])).events())

    def test_native_log_reader_is_identical_in_installed_skills(self):
        reference = (SKILLS / "training-preflight/scripts/native_logs.py").read_bytes()
        copies = list(SKILLS.glob("*/scripts/native_logs.py"))
        self.assertEqual(len(copies), 7)
        for path in copies:
            self.assertEqual(reference, path.read_bytes(), str(path))

    def test_plain_data_readers(self):
        copies = list(SKILLS.glob("*/scripts/plain_data.py"))
        self.assertEqual(len(copies), 2)
        self.assertEqual(copies[0].read_bytes(), copies[1].read_bytes())

    def test_typed_state_digests_are_identical(self):
        copies = list(SKILLS.glob("*/scripts/state_digest.py"))
        self.assertEqual(len(copies), 2)
        self.assertEqual(copies[0].read_bytes(), copies[1].read_bytes())

    def test_all_entrypoints(self):
        self.assertEqual(len(toolbox.NATIVE), 11)
        self.assertEqual(set(toolbox.NATIVE), {p.name for p in SKILLS.iterdir() if p.is_dir()})
        for name, item in toolbox.NATIVE.items():
            with self.subTest(skill=name):
                self.assertIn("usage:", self.box("run", name, "--help"))
                folder = shutil.copytree(SKILLS / name, self.cwd / name)
                self.assertIn("usage:", self.call(folder / item["entry"], "--help"))
        self.box("run", "../x", code=2)

    def test_catalog_covers_every_registered_entry(self):
        index = (SKILLS / "README.md").read_text(encoding="utf-8")
        ext = (ROOT / "catalog/msagent.md").read_text(encoding="utf-8")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"{len(toolbox.NATIVE)} 个 Skill", readme)
        for name in toolbox.NATIVE:
            self.assertIn(f"[{name}]({name}/SKILL.md)", index)
            self.assertIn(f"](skills/{name}/SKILL.md)", readme)
        for item in toolbox.INDEX["external"]:
            origin = toolbox.INDEX["msagent_revision"] + "/" + item["path"]
            self.assertIn(origin, ext)
            self.assertIn(f"[{item['name']}]", ext)
