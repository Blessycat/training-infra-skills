"""Run the same static, negative and positive checks on a synthetic short run."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "examples/slots.json"


def fake_evidence():
    return {
        "run_id": "synthetic-demo",
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "world_size": 8,
        "observed_ranks": list(range(8)),
        "updates": 5,
        "supervised_tokens_by_dp": [1200, 1180],
        "assets_loaded": True,
        "path_verified": True,
        "finite": True,
        "parameters_updated": True,
        "masks_checked": True,
        "checkpoint_written": True,
        "peak_gib": 42.0,
        "budget_gib": 55.0,
    }


def main():
    base = [sys.executable, "-B", str(ROOT / "scripts/preflight.py"), str(CONFIG), "--world-size", "8"]
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "short-run.json"
        for label, counts, expected in (("只读配置", None, 3), ("分片 1 监督为空", [1200, 0], 1),
                                        ("两份监督均非空", [1200, 1180], 0)):
            print(f"\n--- 合成演示 · {label} ---", flush=True)
            args = base.copy()
            if counts is not None:
                record = fake_evidence()
                record["supervised_tokens_by_dp"] = counts
                file.write_text(json.dumps(record), encoding="utf-8")
                args += ["--evidence", str(file)]
            code = subprocess.run(args).returncode
            if code != expected:
                raise SystemExit(f"Expected exit {expected}, got {code}")


if __name__ == "__main__":
    main()
