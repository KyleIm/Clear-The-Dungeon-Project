"""Plot archived benchmark measurements without rerunning them."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    folder = Path(__file__).resolve().parents[1] / "docs" / "final_analysis"
    data = pd.read_csv(folder / "benchmark_workers.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for label, rows in data.groupby("workload", sort=False):
        axes[0].plot(rows.workers, rows.steps_per_second, marker="o", label=label)
        axes[1].plot(rows.workers, rows.benchmark_cpu_percent, marker="o", label=label)
    axes[0].set(title="Archived step throughput", ylabel="Steps per second")
    axes[1].set(title="Process CPU use", ylabel="Percent of host CPU capacity")
    for ax in axes:
        ax.set(xlabel="Worker processes", xticks=sorted(data.workers.unique()))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(folder / "benchmark_workers.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
