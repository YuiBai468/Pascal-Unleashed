"""Summarize the recorded P40 experiments. Python standard library, no GPU needed."""
import json
from pathlib import Path
from statistics import median, mean

root = Path(__file__).resolve().parents[1] / "results"

def read(name):
    return json.loads((root / (name + ".json")).read_text(encoding="utf-8-sig"))

def matrix():
    runs = []
    for file in ("both", "fresh", "repeat-dev2"):
        data = read(file)
        assert data["shape"] == [4096]*3 and data["warmup_ms"] >= 1000
        for r in data["records"]:
            ms = median(r["samples_ms"])
            assert len(r["samples_ms"]) == 39
            assert abs(r["tflops"] - (2*4096**3)/(ms*1e9)) < 1e-6
            runs.append(r)
    for mode, goal, bound in (("fast",22.872,.005),("slow",18.7,.001)):
        rows = [r for r in runs if r["mode"] == mode]
        speeds = [r["tflops"] for r in rows]
        errors = [r["relative_frobenius"] for r in rows]
        assert len(rows) == (8 if mode=="fast" else 24) and all(r["accelerated"] for r in rows)
        passed = sum(t >= goal and e < bound for t,e in zip(speeds, errors))
        print(f"{mode:4}  min/median/max {min(speeds):.3f} / {median(speeds):.3f} / {max(speeds):.3f} TFLOPS"
              f"  max error {max(errors):.6%}  joint target {passed}/{len(rows)}")
    shapes = read("rectangles-dev2")["results"]
    for mode in ("fast", "slow"):
        rows = [r for r in shapes if r["mode"] == mode]
        print(f"{mode:4}  {sum(r['reason']==0 for r in rows)}/{len(rows)} shapes accelerated"
              f"  max subset error {max(r['relative_subset'] for r in rows):.6%}")

def samples():
    for model in ("turbo","xxx"):
        for label in ("model","check"):
            rows = [read(p.stem) for p in sorted(root.glob(f"{label}-{model}-*.json"))]
            if not rows:
                continue
            assert len({(r["steps"],r["seed"],r["width"],r["height"]) for r in rows})==1
            base = mean(r["seconds"] for r in rows if r["mode"]=="fp32")
            print(f"{model:5}  {label} FP32 {base:.3f} s")
            for r in rows:
                if r["mode"] != "fp32":
                    print(f"       {r['mode']} {r['seconds']:.3f} s"
                          f"  time saved {1-r['seconds']/base:.2%}  MSE {r['mse']:.7g}")

if __name__ == "__main__":
    matrix()
    print("ComfyUI measurements below are historical v3 dev0 only.")
    samples()
