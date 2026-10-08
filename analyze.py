#!/usr/bin/env python3
"""Read one metrics pickle and write diagnostic plots.

The pickle path is the only argument. Plots and a text summary go to
debugging/<pickle name>/, so two pickles do not share a folder.

    python analyze.py outputs/<experiment>_metrics.pkl
"""

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEBUG_DIR = Path(__file__).resolve().parent / "debugging"


def load_metrics(path: Path) -> dict:
    with open(path, "rb") as handle:
        metrics = pickle.load(handle)
    updates = metrics.get("updates") or []
    if not updates:
        raise ValueError(f"{path} has no updates")
    required = ("step_to_weight_l2", "forward_passes_total", "directional_derivatives")
    missing = [key for key in required if key not in updates[0]]
    if missing:
        raise ValueError(
            f"{path} is missing {missing}. It was written before those fields existed."
        )
    return metrics


def iqr_bounds(values: np.ndarray) -> tuple[float, float]:
    """Outliers sit outside the 1.5 IQR fence."""
    q1, q3 = np.percentile(values, [25, 75])
    span = q3 - q1
    return float(q1 - 1.5 * span), float(q3 + 1.5 * span)


def forwards_at_update(updates: list[dict]) -> dict[int, int]:
    return {row["update"]: row["forward_passes_total"] for row in updates}


def plot_step_ratio(updates: list[dict], lower: float, upper: float, path: Path):
    ratios = np.array([row["step_to_weight_l2"] for row in updates], dtype=float)
    steps = np.array([row["update"] for row in updates])
    outlier = (ratios < lower) | (ratios > upper)

    figure, axes = plt.subplots(2, 1, figsize=(8, 7))
    axes[0].hist(ratios, bins=min(40, max(5, len(ratios) // 2)), color="steelblue")
    axes[0].axvline(lower, color="crimson", linestyle="--", label="IQR fence")
    axes[0].axvline(upper, color="crimson", linestyle="--")
    axes[0].set_xlabel("step_l2 / weight_l2")
    axes[0].set_ylabel("updates")
    axes[0].set_title("How large each step is relative to the weights")
    axes[0].legend()

    axes[1].scatter(steps[~outlier], ratios[~outlier], s=12, label="typical")
    if outlier.any():
        axes[1].scatter(steps[outlier], ratios[outlier], s=28, color="crimson", label="outlier")
    axes[1].set_xlabel("update")
    axes[1].set_ylabel("step_l2 / weight_l2")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_curve(updates, evals, update_to_forwards, y_key, test_key, ylabel, path: Path):
    """Train is one point per update. Test exists only on eval updates."""
    train_x = [row["forward_passes_total"] for row in updates]
    train_y = [row[y_key] for row in updates]
    test_x = []
    test_y = []
    for row in evals:
        if row["update"] not in update_to_forwards:
            continue
        test_x.append(update_to_forwards[row["update"]])
        test_y.append(row[test_key])

    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(train_x, train_y, label="train")
    if test_x:
        axis.plot(test_x, test_y, marker="o", linestyle="none", label="test")
    axis.set_xlabel("probe forward passes")
    axis.set_ylabel(ylabel)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return len(test_x)


def plot_derivatives(updates: list[dict], path: Path):
    """Pool c_i across updates. Direction 0 is the only one that includes vectors."""
    width = max(len(row["directional_derivatives"]) for row in updates)
    columns = []
    for index in range(width):
        columns.append(
            [
                row["directional_derivatives"][index]
                for row in updates
                if len(row["directional_derivatives"]) > index
            ]
        )

    figure, axes = plt.subplots(width, 1, figsize=(8, 2.2 * width), sharex=True)
    if width == 1:
        axes = [axes]
    for index, (axis, values) in enumerate(zip(axes, columns)):
        axis.hist(values, bins=min(40, max(5, len(values) // 2)), color="seagreen")
        axis.set_ylabel(f"direction {index}")
    axes[-1].set_xlabel("directional derivative c_i")
    figure.suptitle("Directional derivatives by direction")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_derivatives_vs_forwards(updates: list[dict], path: Path):
    """c_i at each update, against the probe-forward count."""
    width = max(len(row["directional_derivatives"]) for row in updates)
    figure, axes = plt.subplots(width, 1, figsize=(8, 2.2 * width), sharex=True)
    if width == 1:
        axes = [axes]
    for index, axis in enumerate(axes):
        xs = []
        ys = []
        for row in updates:
            if len(row["directional_derivatives"]) <= index:
                continue
            xs.append(row["forward_passes_total"])
            ys.append(row["directional_derivatives"][index])
        axis.plot(xs, ys)
        axis.set_ylabel(f"direction {index}")
    axes[-1].set_xlabel("probe forward passes")
    figure.suptitle("Directional derivatives versus forward passes")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def write_summary(updates, ratios, lower, upper, test_points, path: Path):
    outlier_rows = [
        row
        for row in updates
        if row["step_to_weight_l2"] < lower or row["step_to_weight_l2"] > upper
    ]
    lines = [
        f"updates: {len(updates)}",
        f"test points: {test_points}",
        f"step_to_weight_l2 median: {float(np.median(ratios)):.6g}",
        f"step_to_weight_l2 min: {float(np.min(ratios)):.6g}",
        f"step_to_weight_l2 max: {float(np.max(ratios)):.6g}",
        f"IQR fence: [{lower:.6g}, {upper:.6g}]",
        f"outliers: {len(outlier_rows)}",
    ]
    for row in outlier_rows:
        lines.append(
            f"  update {row['update']} forwards {row['forward_passes_total']} "
            f"ratio {row['step_to_weight_l2']:.6g}"
        )
    path.write_text("\n".join(lines) + "\n")


def analyze(pickle_path: Path, debug_dir: Path):
    metrics = load_metrics(pickle_path)
    updates = metrics["updates"]
    evals = metrics.get("evals") or []
    # One folder per pickle. The folder name is the pickle's file name.
    run_dir = debug_dir / pickle_path.stem
    run_dir.mkdir(parents=True, exist_ok=True)

    ratios = np.array([row["step_to_weight_l2"] for row in updates], dtype=float)
    lower, upper = iqr_bounds(ratios)
    plot_step_ratio(updates, lower, upper, run_dir / "step_to_weight_l2.png")

    lookup = forwards_at_update(updates)
    test_points = plot_curve(
        updates, evals, lookup, "train_loss", "test_loss", "loss",
        run_dir / "loss_vs_forwards.png",
    )
    plot_curve(
        updates, evals, lookup, "train_accuracy", "test_accuracy", "accuracy",
        run_dir / "accuracy_vs_forwards.png",
    )
    plot_derivatives(updates, run_dir / "directional_derivatives.png")
    plot_derivatives_vs_forwards(updates, run_dir / "directional_derivatives_vs_forwards.png")
    write_summary(updates, ratios, lower, upper, test_points, run_dir / "summary.txt")
    print(f"wrote plots to {run_dir}")


def main():
    parser = argparse.ArgumentParser(description="Plot one metrics pickle into debugging/.")
    parser.add_argument("pickle", type=Path, help="Path to a metrics pickle.")
    args = parser.parse_args()
    if not args.pickle.is_file():
        print(f"error: {args.pickle} not found", file=sys.stderr)
        sys.exit(2)
    analyze(args.pickle, DEBUG_DIR)


if __name__ == "__main__":
    main()
