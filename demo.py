"""Three short offline experiments, including an actual child process."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def load(name, path):
    spec = spec_from_file_location(name, ROOT / path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def twins():
    keys = load("keys", "Keys/world.py")
    left, right = (keys.World(s, "veil") for s in (17, 17 ^ (1 << 64)))
    for beat in range(35):
        if left.cue() != right.cue():
            raise AssertionError("different goals")
        a, j = left.hit(0)
        b, k = right.hit(0)
        if a != b:
            raise AssertionError("different observations")
    if j["correct"] == k["correct"]:
        raise AssertionError("missing counterexample")
    print("01  五弦琴  ·  两次演奏前 35 拍的声画逐字节相同")
    print(f"    第 {beat+1} 拍都按第一弦，目标是第 {j['target']+1} 弦。"
          f"一边弹到第 {j['actual']+1} 弦，另一边弹到第 {k['actual']+1} 弦。")


def learn(variants):
    far = load("far", "FarBank/world.py")
    print("\n02  连续琴  ·  同一旋律，分别从头学，统计换档期间的命中")
    for name, label in (("zero", "去掉路径摘要"), ("one", "只留上次移动"), ("solo", "保留路径摘要")):
        world = far.World(-271001, "f3")
        player = variants.make(name)
        hits = count = 0
        for _ in range(far.TURNS):
            goal = world.cue()
            action = player.choose(goal)
            obs, judge = world.hit(action)
            player.observe(action, obs)
            if judge["phase"] == 1:
                count += 1
                hits += judge["correct"]
        print(f"    {label}    {hits:3}/{count}")


def relay(audit):
    print("\n03  进程接续  ·  在迟来的音高到达之前交接", flush=True)
    cross = load("cross", "Crossing/world.py")
    reference = json.loads((ROOT / "Passage/summary.json").read_text(encoding="utf-8"))
    for route in ("X1", "X2"):
        timing = {name: [] for name in ("pack", "unpack", "bytes", "handoff", "spawn", "exchange")}
        rows, cuts, final, _ = audit.reference(cross, route, -4811, timing)
        cut = cuts["ear"]
        with TemporaryDirectory(prefix="qi-handoff-") as folder:
            result = audit.compare(cross, route, -4811, rows, cut, "ear", final, Path(folder), timing)
        if result not in reference["scenarios"]:
            raise AssertionError(f"{route} differs from published results")
        print(f"    {route}  已弹 {cut} 拍，余下 {result['suffix']} 拍逐拍复现，"
              f"终态一致。接续命中 {result['warm']}，重新学习命中 {result['cold']}。")
    print("\n    同一个错误也能被完整接续。")


if __name__ == "__main__":
    twins()
    verifier = load("audit", "Passage/verify.py")
    learn(verifier.p.variants)
    relay(verifier)
