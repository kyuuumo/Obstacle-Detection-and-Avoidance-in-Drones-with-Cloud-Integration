"""Regenerate the two plots in the README using the stored CSV files."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).parent / "evidence"
with (root / "weights/epochs.csv").open() as fp:
    history = list(csv.DictReader(fp))
with (root / "gaps.csv").open() as fp:
    gaps = list(csv.DictReader(fp))

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "axes.titleweight": "bold", "axes.titlepad": 18, "text.color": "#172d43",
                     "axes.labelcolor": "#334c61", "xtick.color": "#465f74",
                     "ytick.color": "#465f74"})
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.65))
fig.subplots_adjust(left=.07, bottom=.22, right=.97, top=.83, wspace=.48)
for ax in (a, b):
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
a.grid(axis="y", color="#dde6ed")
a.set_title("Validation mAP over training", loc="left")
for name, label, colour in [("best1.pt", "6 Dec 2024", "#bc6426"),
                            ("best-new.pt", "21 Dec 2024", "#126c85")]:
    run = [r for r in history if r["weights"] == name]
    a.plot([int(r["epoch"]) for r in run],
           [float(r["metrics/mAP50-95(B)"]) for r in run], color=colour, label=label, lw=2)
a.set(xlim=(0, 100), ylim=(0, .55), xlabel="Epoch", ylabel="mAP at IoU 0.50–0.95")
a.yaxis.set_major_formatter(PercentFormatter(1))
a.legend(frameon=False, loc="lower right")
b.set_title("Extra error from consecutive misses", loc="left")
b.grid(axis="x", color="#dde6ed")
labels = []
for i, row in enumerate(gaps):
    value, low, high = [float(row[k]) * 100 for k in ["paired_delta_m", "lower95_m", "upper95_m"]]
    b.errorbar(value, 3-i, xerr=[[value-low], [high-value]], fmt="o", capsize=5,
               lw=2, color="#126c85", markersize=7)
    b.text(high+.42, 3-i, f"{value:.1f}", va="center", weight="bold")
    labels.append(row["motion"].capitalize() + "\n" + row["method"])
b.set_yticks(range(3,-1,-1), labels)
b.set(xlim=(0, 16), ylim=(-.6,3.6), xlabel="Paired change in position RMSE (cm)")
fig.text(.07, .033, "Saved training logs   /   Two YOLO11s checkpoints", fontsize=10)
fig.text(.61, .033, "Synthetic replay   /   95% bootstrap intervals", fontsize=10)
fig.savefig(root / "results.png", dpi=155)
