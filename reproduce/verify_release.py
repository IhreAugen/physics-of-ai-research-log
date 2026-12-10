"""Re-run the shipped checkpoints in a scratch copy; no network or retraining."""
from pathlib import Path
from subprocess import check_output
import json
import math
import os
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ENV = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}

def run(directory, *args):
    return check_output([sys.executable, *args], cwd=directory, env=ENV, text=True).strip()

def compare(a, b, path="result", *, abs_tol=3e-8):
    if isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-7, abs_tol=abs_tol), (path, a, b)
    elif isinstance(a, dict):
        keys = a.keys() - {"elapsed_seconds"}
        assert keys == b.keys() - {"elapsed_seconds"}, path
        for k in keys:
            compare(a[k], b[k], f"{path}.{k}", abs_tol=abs_tol)
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (v, w) in enumerate(zip(a, b)):
            compare(v, w, f"{path}[{i}]", abs_tol=abs_tol)
    else:
        assert a == b, (path, a, b)

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def verify():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "reproduce"
        shutil.copytree(HERE, p)
        run(p / "archive", "check_attention_threshold.py")
        for n, fname in ((40, "run"), (128, "stress")):
            for seed in range(81, 88):
                actual = json.loads(run(p / "pilot", "pilot.py", str(seed), "2500", str(n), "--cached"))
                compare(read(HERE / "pilot" / f"{fname}{seed}.json"), actual)
        reverse = run(p / "pilot", "reverse_control.py", "--cached")
        assert reverse == (HERE / "pilot" / "reverse.txt").read_text().strip()
        compare(read(HERE / "pilot" / "filler_dose.json"), json.loads(run(p / "pilot", "filler_dose.py", "--cached")))
        print("PASS: analytic toy, all 14 one-layer evaluations, reverse and dose controls")

        d = p / "early_binding"
        run(d, "verify.py")
        for seed in (131, 132, 133):
            code = ("import json,numpy as np;from binding import Model,exp;"
                    f"m=Model(np.random.default_rng({seed}));"
                    f"f=np.load('weights_{seed}.npz',allow_pickle=False);"
                    "m.p={k:f[k] for k in f.files};"
                    f"print(json.dumps(exp(m,{1000+seed})))")
            # These runs evaluate the original float32 weights. Matrix
            # multiplication and softmax rounding vary across NumPy builds.
            compare(read(HERE / "early_binding" / f"result_{seed}.json"),
                    json.loads(run(d, "-c", code)), f"early_binding.result_{seed}",
                    abs_tol=2e-5)
        compare(read(HERE / "early_binding" / "stage_patch.json"),
                json.loads(run(d, "stage_patch.py")), "early_binding.stage_patch",
                abs_tol=2e-5)
        compare(read(HERE / "early_binding" / "layer1_factorial.json"),
                json.loads(run(d, "layer1_factorial.py")), "early_binding.layer1_factorial")
        print("PASS: two-layer base evaluations, numerical gradients, early and late controls")

        compare(read(HERE / "downstream" / "route_factorial.json"),
                json.loads(run(p / "downstream", "route_factorial.py")))
        print("PASS: downstream route decomposition at all three seeds")

if __name__ == "__main__":
    verify()
