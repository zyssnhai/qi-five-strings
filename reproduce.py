"""Run the published experiments in a disposable workspace and compare outcomes."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
FOLDERS = ("Keys", "Solo", "Passage", "Crossing", "FarBank", "AdaptControl", "Continuum")
FLAGS = ["-I", "-B", "-S", "-X", "utf8"]


def run(folder, script, *args):
    print(f"\n>>> {folder.name}/{script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *FLAGS, script, *args], cwd=folder, check=True)


def report(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    # Wall time and interpreter version are descriptive, not equality targets.
    del data["python"]
    if path.name == "summary.json":
        del data["times"]
    else:
        for route in data["routes"].values():
            for method in ("solo", "one", "zero", "independent"):
                del route[method]["episode_mean_us"]
    return data


def check(root, short):
    run(ROOT / "Keys", "check.py")
    run(ROOT / "Keys", "sample.py")
    # Start with no saved result, so an absent write cannot pass as a match.
    for name in FOLDERS[1:]:
        for source in (ROOT / name).rglob("*.py"):
            target = root / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)
    if short:
        run(root / "Solo", "verify.py", "--quick")
        run(ROOT, "demo.py")
        return
    for folder, name in (("Solo", "public.json"), ("Passage", "summary.json")):
        run(root / folder, "verify.py")
        relative = Path(folder) / name
        actual, expected = report(root / relative), report(ROOT / relative)
        if actual != expected:
            diff = [k for k in sorted(actual.keys() | expected.keys())
                    if actual.get(k) != expected.get(k)]
            raise AssertionError(f"{relative}: different result in {diff}")
        print(f"Matched {relative} (excluding timings and Python version).", flush=True)
    run(root / "Solo", "verify.py", "--totals")
    run(root / "Solo", "verify.py", "--timing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="8 seeds per route and two handoffs")
    options = parser.parse_args()
    with TemporaryDirectory(prefix="qi-strings-") as directory:
        check(Path(directory), options.quick)
    print("Quick checks passed." if options.quick else "All experiments matched.")
