"""Pack the contrast estimates only so index.html also works over file://."""
import json
from pathlib import Path

ROOT = Path(__file__).parent


def new_results(report, view):
    for task, result in report.items():
        for mask, estimates in result["masks"].items():
            for key in ("acc", "auc", "neutral", "invalid"):
                if key not in estimates:
                    continue
                v = estimates[key]
                view.append([task, mask, key, result["n"], result["intact"][key], v["target"],
                             sum(v["random"]) / 3, v["delta"], *v["ci"]])


def build():
    view = []
    previous = json.loads((ROOT / "t22_auc.json").read_text())
    for task, masks in previous.items():
        for mask, result in masks.items():
            for key, col in (("acc", "accuracy"), ("auc", "macro_auc"), ("neutral", "neutral"), ("invalid", "invalid")):
                s = result[col]
                values = [s["intact"], s["target"], s["random"], s["delta"], *s["delta_ci"]]
                view.append([task, mask, key, result["n"], *[v / 100 for v in values]])
    for name in ("t23_t24.json", "t25.json"):
        new_results(json.loads((ROOT / name).read_text()), view)
    return view


if __name__ == "__main__":
    data = json.dumps(build(), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (ROOT / "results.js").write_text(f"const estimates = {data};\n")
