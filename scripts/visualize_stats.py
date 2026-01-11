from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
from matplotlib.patches import Patch

plt.style.use(["science", "no-latex", "dark_background"])

rng = np.random.default_rng()


def plot_statistics_boxplots(
    # rrt_data: np.ndarray,
    blast_data: np.ndarray,
    # rrt_wps: np.ndarray,
    blast_wps: np.ndarray,
) -> None:
    """Generate box plots for execution time, path metric, and number of waypoints.

    :param rrt_data: Array with RRT time and metric.
    :type rrt_data: np.ndarray
    :param gcs_data: Array with GCS time and metric.
    :type gcs_data: np.ndarray
    :param rrt_wps: Array with RRT waypoints.
    :type rrt_wps: np.ndarray
    :param gcs_wps: Array with GCS waypoints.
    :type gcs_wps: np.ndarray
    """

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))

    # Data structured for grouped plotting
    # samples_by_metric = {
    #     "Execution Time": [[rrt_data[:, 0]], [gcs_data[:, 0]]],
    #     "Path Metric": [[rrt_data[:, 1]], [gcs_data[:, 1]]],
    #     "Number of Waypoints": [[rrt_wps], [gcs_wps]],
    # }
    samples_by_metric = {
        "Execution Time": [[blast_data[:, 0]]],
        "Path Metric": [[blast_data[:, 1]]],
        "Number of Waypoints": [[blast_wps]],
    }

    groups = ["Panda Robot"]
    # series = ["RRT", "TANGO"]
    series = ["TANGO+BLAST"]

    panels = [
        ("Execution Time", "Execution Time", "Time [s]"),
        ("Path Metric", "Path Metric", "PDF Score"),
        ("Number of Waypoints", "Number of Waypoints", "Waypoints"),
    ]
    # panels = [
    #     ("Execution Time", "Time [s]"),
    #     ("Path Metric", "PDF Score"),
    #     ("Number of Waypoints", "Waypoints"),
    # ]

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    group_centers = np.arange(len(groups))

    # Adjusted spacing for two series
    box_width = 0.3
    series_spacing = 0.35
    jitter = 0.04
    whisker_percentiles = (5.0, 95.0)

    for ax, (metric_key, title, ylabel) in zip(axes, panels, strict=False):
        ax.set_title(title)
        for gi, _ in enumerate(groups):
            for si, _ in enumerate(series):
                pos = (
                    group_centers[gi] + (si - (len(series) - 1) / 2.0) * series_spacing
                )
                data = samples_by_metric[metric_key][si][gi]

                # Box plot for each series
                ax.boxplot(
                    data,
                    positions=[pos],
                    widths=box_width,
                    patch_artist=True,
                    showfliers=False,  # Fliers are shown by scatter
                    whis=whisker_percentiles,
                    medianprops={"linewidth": 1.2, "color": "black"},
                    boxprops={
                        "facecolor": colors[si],
                        "alpha": 0.35,
                        "edgecolor": colors[si],
                    },
                    whiskerprops={"color": colors[si], "linewidth": 1.2},
                    capprops={"color": colors[si], "linewidth": 1.2},
                )

                # Jittered scatter for individual data points
                xj = pos + rng.normal(scale=jitter, size=len(data)) * 0.7
                ax.scatter(
                    xj, data, s=6, alpha=0.35, color=colors[si], edgecolors="none"
                )

        ax.set_xticks(group_centers)
        ax.set_xticklabels(groups)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)

    # Figure-level legend and title
    legend_patches = [
        Patch(facecolor=colors[i], edgecolor=colors[i], alpha=0.45, label=series[i])
        for i in range(len(series))
    ]

    fig.legend(
        handles=legend_patches, loc="upper center", ncol=len(series), frameon=False
    )
    # fig.suptitle("RRT vs TANGO Statistics Comparison", y=1.0)

    fig.tight_layout(rect=[0, 0, 1, 0.92])


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser("Visualize BLAST results from .npy files")
    parser.add_argument(
        "--results-dir", type=str, help="Directory to read results from"
    )
    # parser.add_argument("--rrt-file", type=str, help="Location to RRT .npy file")

    args = parser.parse_args()

    # files = [args.rrt_file, args.gcs_file, args.rrt_wp_file, args.gcs_wp_file]
    # timestamps = [Path(f).name.split("_")[0] for f in files]
    # if len(set(timestamps)) > 1:
    #     msg = f"Mismatching timestamps in filenames: {timestamps}"
    #     raise ValueError(msg)

    blast_data = np.load(
        str(Path(args.results_dir) / "scatter_blast.npy"), allow_pickle=True
    )
    blast_wps = np.load(str(Path(args.results_dir) / "blast_wp.npy"), allow_pickle=True)

    num_rows = blast_data.shape[0]
    if not all(arr.shape[0] == num_rows for arr in [blast_data, blast_wps]):
        shapes = [
            blast_data.shape[0],
            blast_wps.shape[0],
        ]
        msg = f"Mismatching number of rows in data files: {shapes}"
        raise ValueError(msg)

    # get the best run time for blast
    idx = np.argsort(blast_data[:, 0])
    blast_data = blast_data[idx]
    blast_wps = blast_wps[idx]
    msg = f"Best BLAST index at: {idx[0]}"
    logging.info(msg)

    plot_statistics_boxplots(blast_data, blast_wps)

    _, ax = plt.subplots(1, 2, sharey=True)

    # fig.suptitle("RRT+TANGO", fontsize=16)
    ax[0].scatter(
        blast_data[1:, 0],
        blast_data[1:, 1],
        marker="x",
        color="red",
        label="BLAST",
        # alpha=0.25,
    )
    ax[1].scatter(
        blast_wps[1:],
        blast_data[1:, 1],
        marker="+",
        color="blue",
        label="BLAST",
        # alpha=0.25
    )

    ax[0].set_xlabel("Time [s]")
    ax[0].set_ylabel("PDF Score")
    ax[0].legend()
    ax[0].grid()

    ax[1].set_xlabel("Time [s]")
    ax[1].set_ylabel("PDF Score")
    # ax[0].legend()
    # ax[1].grid()
    ax[1].set_xlabel("Number of Waypoints")
    # ax[1].set_ylabel("Riemmanian Metric")git
    ax[1].legend()
    ax[1].grid()
    # ax[1].grid()
    plt.show()


if __name__ == "__main__":
    main()
