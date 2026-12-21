"""Run each installed skill's tests in a fresh interpreter, with no packages."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    skills = sorted(p.parent for p in (ROOT / "skills").glob("*/SKILL.md"))
    if not skills:
        raise SystemExit("No skills found")
    targets = [path / "tests" for path in skills]
    if (ROOT / "tests").is_dir():
        targets.append(ROOT / "tests")
    for path in targets:
        if not list(path.glob("test_*.py")):
            raise SystemExit(f"No regression suite: {path.name} under {path.parent.name}")
        print(f"\n--- {path.relative_to(ROOT)} ---", flush=True)
        subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(path), "-v"],
            cwd=ROOT, check=True,
        )


if __name__ == "__main__":
    main()
