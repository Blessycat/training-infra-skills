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

    def test_no_implicit_backend_or_sampler(self):
        for q in ("样本消费有差异", "仅核对样本 ID", "检查跨样本重复", "数据重复了",
                  "开启 packing 后检查样本次数", "检查样本是否重复消费"):
            with self.subTest(q=q):
                result = target.dispatch(q)
                self.assertEqual(result["recommended"], "training-sample-audit")
                self.assertIsNone(result["next"])
                self.assertNotIn("training-packing-check", json.dumps(result))
        for q in ("没有启用 packing，核对批次结构", "检查标签错位", "损失掩码是否有效"):
            self.assertEqual(target.dispatch(q)["recommended"], "training-batch-check")
        for q in ("DDP 训练逐层通信开销", "AllGather 重叠", "没有使用 FSDP 的预取逻辑"):
            self.assertNotEqual(target.dispatch(q)["recommended"], "fsdp2-profile-analysis")
        self.assertIsNone(target.dispatch("算子热点")["next"])
        self.assertEqual(target.dispatch("FSDP2 逐层通信")["recommended"], "fsdp2-profile-analysis")

    def test_distinct_input_contracts(self):
        p = self.tmp / "input"
        for row, expected in [
            (dict(update=3, count=120), "training-sample-audit"),
            (dict(input_ids=[[2]], labels=[[5]]), "training-batch-check"),
            (dict(input_ids=[2], labels=[5], cu_seqlens=[0, 1]), "training-packing-check"),
        ]:
            p.write_text(json.dumps(row))
            self.assertEqual(self.invoke("--artifact", p)["recommended"], expected)
        self.assertIsNone(self.invoke("未使用 packing", "--kind", "packs")["recommended"])
