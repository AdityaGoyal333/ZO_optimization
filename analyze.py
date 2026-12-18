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


DEBUG_DIR = Path(__file__).resolve().parent / "debugging_gradientclipping"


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


def _hist_bins(values) -> int:
    """Bin count NumPy can actually place inside the data range.

    Clipped ratios sit on 0.0015 and differ only by rounding. That span is
    too small for tens of finite edges, so those series get one bin.
    """
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return 1
    low = float(np.min(array))
    high = float(np.max(array))
    requested = min(40, max(5, array.size // 2))
    if low == high:
        return 1
    edges = np.linspace(low, high, requested + 1)
    if np.any(edges[:-1] >= edges[1:]):
        return 1
    return requested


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
    axes[0].hist(ratios, bins=_hist_bins(ratios), color="steelblue")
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


def _mark_final(axis, x, y, legend, text, y_offset):
    """Star one final score and write its value next to the marker.

    The legend stays a short name. The number is drawn on the point, because
    a star alone does not say what the score was. Two finals share one x, so
    opposite offsets keep the two numbers from landing on each other.
    """
    axis.scatter([x], [y], marker="*", s=140, zorder=5, label=legend)
    axis.annotate(
        text,
        xy=(x, y),
        xytext=(-6, y_offset),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8,
        annotation_clip=False,
    )


def plot_accuracy(metrics, updates, evals, update_to_forwards, path: Path):
    """Minibatch accuracy, full training pool, test pool, and the two baselines.

    The full-pool and test points sit at the probe-forward count of that
    update. Those forwards are not themselves probe forwards. Final scores
    are starred when the pickle recorded them, with the number written on
    the marker.
    """
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(
        [row["forward_passes_total"] for row in updates],
        [row["train_accuracy"] for row in updates],
        label="train minibatch",
        alpha=0.7,
    )
    pool = metrics.get("train_pool_evals") or []
    pool_x, pool_y = _xy(pool, update_to_forwards, "train_pool_accuracy")
    if pool_x:
        axis.plot(pool_x, pool_y, marker="o", label="train pool")
    test_x, test_y = _xy(evals, update_to_forwards, "test_accuracy")
    if test_x:
        axis.plot(test_x, test_y, marker="o", linestyle="none", label="test")

    config = metrics.get("config") or {}
    if "uniform_random_accuracy" in config:
        axis.axhline(
            config["uniform_random_accuracy"],
            color="gray",
            linestyle="--",
            label="uniform 1/C",
        )
    if "prevalence_random_accuracy" in config:
        axis.axhline(
            config["prevalence_random_accuracy"],
            color="black",
            linestyle=":",
            label="prevalence sum p^2",
        )
    final = metrics.get("final") or None
    if final and final.get("update") in update_to_forwards:
        x = update_to_forwards[final["update"]]
        _mark_final(axis, x, final["train_accuracy"], "final train", f"{final['train_accuracy']:.4f}", 10)
        _mark_final(axis, x, final["test_accuracy"], "final test", f"{final['test_accuracy']:.4f}", -10)
    axis.set_xlabel("probe forward passes")
    axis.set_ylabel("accuracy")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _xy(rows, update_to_forwards, y_key):
    xs = []
    ys = []
    for row in rows:
        if row["update"] not in update_to_forwards or y_key not in row:
            continue
        xs.append(update_to_forwards[row["update"]])
        ys.append(row[y_key])
    return xs, ys


def _loss_at(rows, update, key):
    """Value recorded for this update, or None if that pass was not stored."""
    for row in reversed(rows):
        if row.get("update") == update and key in row:
            return row[key]
    return None


def plot_curve(updates, evals, update_to_forwards, y_key, test_key, ylabel, path: Path, metrics=None):
    """Train minibatch is one point per update. Test exists only on eval updates.

    On the loss plot, the full training pool is a third curve, from
    train_pool_evals. The starred values are the final full-pool losses.
    metrics["final"] stores accuracies only, so those losses are read from
    the train-pool and test records at that same update.
    """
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
    axis.plot(train_x, train_y, label="train minibatch")
    # Full fixed training pool. Same x lookup as the test points: the
    # probe-forward count at that update, not the forwards spent scoring it.
    # Only the loss plot has this series. train_pool_loss is the field.
    if ylabel == "loss":
        pool_x, pool_y = _xy(
            (metrics or {}).get("train_pool_evals") or [],
            update_to_forwards,
            "train_pool_loss",
        )
        if pool_x:
            axis.plot(pool_x, pool_y, marker="o", label="train pool")
    if test_x:
        axis.plot(test_x, test_y, marker="o", linestyle="none", label="test")
    final = (metrics or {}).get("final") or None
    if ylabel == "loss" and final and final.get("update") in update_to_forwards:
        x = update_to_forwards[final["update"]]
        train_loss = _loss_at(metrics.get("train_pool_evals") or [], final["update"], "train_pool_loss")
        test_loss = _loss_at(evals, final["update"], "test_loss")
        if train_loss is not None:
            _mark_final(axis, x, train_loss, "final train", f"{train_loss:.6f}", 10)
        if test_loss is not None:
            _mark_final(axis, x, test_loss, "final test", f"{test_loss:.6f}", -10)
    axis.set_xlabel("probe forward passes")
    axis.set_ylabel(ylabel)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return len(test_x)


def plot_derivatives(
    updates: list[dict],
    path: Path,
    value_key: str = "directional_derivatives",
    series_title: str = "Directional derivatives by direction",
    xlabel: str = "directional derivative c_i",
):
    """Pool one scalar per direction across updates.

    Direction 0 is the only one that includes vectors. value_key selects the
    probe estimate or, for an Adam pickle, the true projection q_i^T grad L.
    """
    width = max(len(row[value_key]) for row in updates)
    columns = []
    for index in range(width):
        columns.append(
            [
                row[value_key][index]
                for row in updates
                if len(row[value_key]) > index
            ]
        )

    figure, axes = plt.subplots(width, 1, figsize=(8, 2.2 * width), sharex=True)
    if width == 1:
        axes = [axes]
    for index, (axis, values) in enumerate(zip(axes, columns)):
        axis.hist(values, bins=_hist_bins(values), color="seagreen")
        axis.set_ylabel(f"direction {index}")
    axes[-1].set_xlabel(xlabel)
    figure.suptitle(series_title)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_derivatives_vs_forwards(
    updates: list[dict],
    path: Path,
    value_key: str = "directional_derivatives",
    series_title: str = "Directional derivatives versus forward passes",
):
    """One curve per direction index, against the probe-forward count."""
    width = max(len(row[value_key]) for row in updates)
    figure, axes = plt.subplots(width, 1, figsize=(8, 2.2 * width), sharex=True)
    if width == 1:
        axes = [axes]
    for index, axis in enumerate(axes):
        xs = []
        ys = []
        for row in updates:
            if len(row[value_key]) <= index:
                continue
            xs.append(row["forward_passes_total"])
            ys.append(row[value_key][index])
        axis.plot(xs, ys)
        axis.set_ylabel(f"direction {index}")
    axes[-1].set_xlabel("probe forward passes")
    figure.suptitle(series_title)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _rank_label(index: int, width: int) -> str:
    """Name of the index-th value after sorting one update from large to small."""
    if index == 0:
        return "largest"
    if index == width - 1:
        return "smallest"
    teen = 10 <= (index + 1) % 100 <= 20
    suffix = "th" if teen else {1: "st", 2: "nd", 3: "rd"}.get((index + 1) % 10, "th")
    return f"{index + 1}{suffix} largest"


def _derivatives_by_size(
    updates: list[dict], value_key: str = "directional_derivatives"
) -> list[list[tuple[int, float]]]:
    """One series per rank. Series 0 is the largest value at each update.

    Each update is sorted on its own. A point in series k can come from a
    different q_i than the point before it.
    """
    width = max(len(row[value_key]) for row in updates)
    series = [[] for _ in range(width)]
    for row in updates:
        ordered = sorted(row[value_key], reverse=True)
        for index, value in enumerate(ordered):
            series[index].append((row["forward_passes_total"], value))
    return series


def plot_derivatives_by_size(
    updates: list[dict],
    path: Path,
    value_key: str = "directional_derivatives",
    series_title: str = "Directional derivatives from largest to smallest",
):
    """Histogram of the largest value across updates, then the next, down to the smallest."""
    series = _derivatives_by_size(updates, value_key)
    width = len(series)
    # sharey keeps the count axis identical, so a tall bar means the same
    # number of updates in every panel.
    figure, axes = plt.subplots(width, 1, figsize=(8, 2.2 * width), sharex=True, sharey=True)
    if width == 1:
        axes = [axes]
    for index, (axis, points) in enumerate(zip(axes, series)):
        values = [value for _, value in points]
        axis.hist(values, bins=_hist_bins(values), color="seagreen")
        axis.set_ylabel(_rank_label(index, width))
    axes[-1].set_xlabel("directional derivative")
    figure.suptitle(series_title)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_derivatives_by_size_vs_forwards(
    updates: list[dict],
    path: Path,
    value_key: str = "directional_derivatives",
    series_title: str = "Directional derivatives from largest to smallest",
):
    """Largest value versus probe forwards, then the next, down to the smallest."""
    series = _derivatives_by_size(updates, value_key)
    width = len(series)
    # sharey keeps one derivative scale, so the smallest panel is not
    # stretched to look as tall as the largest.
    figure, axes = plt.subplots(width, 1, figsize=(8, 2.2 * width), sharex=True, sharey=True)
    if width == 1:
        axes = [axes]
    for index, (axis, points) in enumerate(zip(axes, series)):
        axis.plot([forward for forward, _ in points], [value for _, value in points])
        axis.set_ylabel(_rank_label(index, width))
    axes[-1].set_xlabel("probe forward passes")
    figure.suptitle(series_title)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_weight_l2(updates: list[dict], path: Path):
    """Length of the participating weights before each step.

    This is weight_l2 from the update record. The probes restore the weights
    before it is measured, so the series is the trajectory of ||W||.
    """
    if "weight_l2" not in updates[0]:
        return
    xs = [row["forward_passes_total"] for row in updates]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(xs, [row["weight_l2"] for row in updates])
    axis.set_xlabel("probe forward passes")
    axis.set_ylabel("weight L2")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_step_l2(updates: list[dict], path: Path):
    """Step length that was actually applied, one point per update.

    Both pickles store this as step_l2. For zeroth-order it is the clipped
    length, step_l2_before times the clip factor. For Adam it is the L2 of
    the weight change Adam wrote. Adam has no separate unclipped length.
    """
    if "step_l2" not in updates[0]:
        return
    xs = [row["forward_passes_total"] for row in updates]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(xs, [row["step_l2"] for row in updates])
    axis.set_xlabel("probe forward passes")
    axis.set_ylabel("step L2")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_step_l2_before(updates: list[dict], path: Path):
    """Step length before clipping, one point per update.

    step_l2_before is ||ΔW|| from the directional derivatives, before
    MAX_STEP_TO_WEIGHT_L2 shrinks the step. Only a zeroth-order pickle
    has this field. Adam records step_l2 alone.
    """
    if "step_l2_before" not in updates[0]:
        return
    xs = [row["forward_passes_total"] for row in updates]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(xs, [row["step_l2_before"] for row in updates])
    axis.set_xlabel("probe forward passes")
    axis.set_ylabel("step L2 before clipping")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def write_summary(updates, ratios, lower, upper, test_points, metrics, evals, path: Path):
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
    final = metrics.get("final") or None
    if final:
        lines.append(f"final train accuracy: {final['train_accuracy']:.4f}")
        lines.append(f"final test accuracy: {final['test_accuracy']:.4f}")
        train_loss = _loss_at(metrics.get("train_pool_evals") or [], final.get("update"), "train_pool_loss")
        test_loss = _loss_at(evals, final.get("update"), "test_loss")
        if train_loss is not None:
            lines.append(f"final train loss: {train_loss:.6f}")
        if test_loss is not None:
            lines.append(f"final test loss: {test_loss:.6f}")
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
        metrics,
    )
    plot_accuracy(metrics, updates, evals, lookup, run_dir / "accuracy_vs_forwards.png")
    plot_derivatives(updates, run_dir / "directional_derivatives.png")
    plot_derivatives_vs_forwards(updates, run_dir / "directional_derivatives_vs_forwards.png")
    plot_derivatives_by_size(updates, run_dir / "directional_derivatives_by_size.png")
    plot_derivatives_by_size_vs_forwards(
        updates, run_dir / "directional_derivatives_by_size_vs_forwards.png"
    )
    # Adam stores q_i^T grad L beside the probe estimate. A zeroth-order
    # pickle has no such list, so these four files are skipped.
    if updates and "true_directional_derivatives" in updates[0]:
        true_key = "true_directional_derivatives"
        plot_derivatives(
            updates,
            run_dir / "true_directional_derivatives.png",
            value_key=true_key,
            series_title="True directional derivatives by direction",
            xlabel="q_i^T grad L",
        )
        plot_derivatives_vs_forwards(
            updates,
            run_dir / "true_directional_derivatives_vs_forwards.png",
            value_key=true_key,
            series_title="True directional derivatives versus forward passes",
        )
        plot_derivatives_by_size(
            updates,
            run_dir / "true_directional_derivatives_by_size.png",
            value_key=true_key,
            series_title="True directional derivatives from largest to smallest",
        )
        plot_derivatives_by_size_vs_forwards(
            updates,
            run_dir / "true_directional_derivatives_by_size_vs_forwards.png",
            value_key=true_key,
            series_title="True directional derivatives from largest to smallest",
        )
    plot_weight_l2(updates, run_dir / "weight_l2_vs_forwards.png")
    plot_step_l2(updates, run_dir / "step_l2_vs_forwards.png")
    plot_step_l2_before(updates, run_dir / "step_l2_before_vs_forwards.png")
    write_summary(updates, ratios, lower, upper, test_points, metrics, evals, run_dir / "summary.txt")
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
