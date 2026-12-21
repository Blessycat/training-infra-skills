import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/route.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import route as target


class TriageTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.tmp = Path(work.name)

    def invoke(self, *args, code=0):
        cmd = [sys.executable, "-B", str(SCRIPT), *map(str, args), "--json"]
        p = subprocess.run(cmd, text=True, capture_output=True, cwd=self.tmp)
        self.assertEqual(p.returncode, code, p.stderr)
        if code:
            self.assertFalse(p.stdout)
            self.assertNotIn("Traceback", p.stderr)
            return p.stderr
        data = json.loads(p.stdout)
        self.assertEqual(data["schema"], "training-triage/v1")
        return data

    def test_job_scenarios(self):
        cases = json.loads((EXAMPLE / "scenarios.json").read_text(encoding="utf-8"))
        self.assertEqual({c["expected"] for c in cases}, {s["name"] for s in target.NATIVE})
        for c in cases:
            with self.subTest(question=c["question"]):
                got = target.dispatch(c["question"], c.get("kind"))
                self.assertEqual(got["recommended"], c["expected"])
                self.assertNotEqual(got["recommended"], c["avoid"])
                self.assertTrue(c["guard"])

    def test_all_external_prompts_are_optional(self):
        for s in target.EXTERNAL:
            with self.subTest(skill=s["name"]):
                result = target.dispatch(s["ask"], s["kind"])
                self.assertEqual(result["recommended"], s["name"])
                self.assertEqual(result["availability"], "unchecked")
                self.assertNotEqual(target.dispatch(s["ask"]).get("provider"), "msagent")

    def test_evidence_beats_generic_symptom(self):
        q = "进程超时"
        self.assertEqual(self.invoke(q, "--kind", "rank-logs")["recommended"], "training-failure-triage")
        self.assertEqual(self.invoke(q, "--kind", "flight-recorder")["recommended"], "training-collective-check")
        self.assertIsNone(self.invoke("看看这个")["recommended"])
        self.assertIsNone(self.invoke("--kind", "trace")["recommended"])
        self.assertIsNone(self.invoke("分析文件", "--kind", "grad-trend")["recommended"])

    def test_header_without_execution_or_data_echo(self):
        p = self.tmp / "payload"
        p.write_text("#!/bin/sh\n#SBATCH --nodes=1\ntouch DO_NOT_RUN\n")
        got = self.invoke("--artifact", p)
        self.assertEqual(got["recommended"], "training-launch-audit")
        self.assertNotIn("DO_NOT_RUN", json.dumps(got))
        self.assertFalse((self.tmp / "DO_NOT_RUN").exists())
        self.invoke("--kind", "experts", "--artifact", p, code=2)

    def test_external_metadata_only(self):
        name = "ascend-cluster-compare"
        args = [name, "--msagent-root", self.tmp]
        self.assertEqual(self.invoke(*args)["availability"], "not_found")
        p = self.tmp / "skills" / "profiler" / name / "SKILL.md"
        p.parent.mkdir(parents=True)
        p.write_text("---\nname: wrong\n---\n")
        self.assertEqual(self.invoke(*args)["availability"], "mismatched")
        p.write_text(f'---\nname: "{name}"\n---\n')
        for root in [self.tmp, self.tmp / "skills", p.parent.parent]:
            self.assertEqual(self.invoke(name, "--msagent-root", root)["availability"], "metadata_found")
