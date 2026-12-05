"""Create small LaTeX tables directly from the recorded experiment results."""

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    report = json.loads((ROOT / "results/implementation/benchmark.json").read_text())
    lines = []
    for problem, label in (("l1", r"$\ell_1$"), ("many", "Many affine"),
                           ("l2", r"$\ell_2$")):
        values = []
        for method in ("mean", "minimum_norm"):
            rows = [r for r in report["runs"] if r["problem"] == problem
                    and r["samples"] == 64 and r["method"] == method]
            values.append(np.mean([r["final_gap"] for r in rows]))
            values.append(1000 * np.median([r["warm_seconds"] for r in rows]))
        lines.append(f"{label} & {values[0]:.3g} & {values[2]:.3g} & "
                     f"{values[1]:.2f} & {values[3]:.2f} " + r"\\")
    (ROOT / "results/implementation/table.tex").write_text(
        "\\newcommand{\\benchmarkrows}{%\n" + "\n".join(lines) + "\n}\n")
    summary = json.loads((ROOT / "results/graph/summary.json").read_text())["summary"]
    lines = []
    for n in (80, 160):
        counts = [str(next(r["successes"] for r in summary if r["n"] == n and r["a"] == a))
                  for a in range(3, 10)]
        lines.append(str(n) + " & " + " & ".join(counts) + " " + r"\\")
    (ROOT / "results/graph/table.tex").write_text(
        "\\newcommand{\\graphrows}{%\n" + "\n".join(lines) + "\n}\n")
