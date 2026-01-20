from __future__ import annotations

import argparse
import logging

import h5py as h5
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
from matplotlib.patches import Patch

plt.style.use(["science", "no-latex", "dark_background"])

rng = np.random.default_rng()


def plot_statistics_boxplots(
    blast_time: np.ndarray[float],
    blast_hausdorff: np.ndarray[float],
    blast_path_energy: np.ndarray[float],
    blast_actuation_energy: np.ndarray[float],
    scp_time: np.ndarray[float],
    scp_hausdorff: np.ndarray[float],
    scp_path_energy: np.ndarray[float],
    scp_actuation_energy: np.ndarray[float],
) -> None:
    """Generate box plots according to trajectory execution times, the path energy and the Hausdorff distance

    :param blast_time: BLAST trajectrory execution time
    :type blast_time: np.ndarray
    :param blast_hausdorff: BLAST Hausdorff distance
    :type blast_hausdorff: np.ndarray
    :param blast_path_energy: BLAST path energy
    :type blast_path_energy: np.ndarray
    :param scp_time: SCP trajectory execution time
    :type scp_time: np.ndarray
    :param scp_hausdorff: SCP Hausdorff distance
    :type scp_hausdorff: np.ndarray
    :param scp_path_energy: SCP path energy
    :type scp_path_energy: np.ndarray
    """

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    # Data structured for grouped plotting
    # samples_by_metric = {
    #     "Execution Time": [[rrt_data[:, 0]], [gcs_data[:, 0]]],
    #     "Path Metric": [[rrt_data[:, 1]], [gcs_data[:, 1]]],
    #     "Number of Waypoints": [[rrt_wps], [gcs_wps]],
    # }

    samples_by_metric = {
        "Execution Time": [[scp_time], [blast_time]],
        "Path Metric": [[scp_path_energy], [blast_path_energy]],
        "Distance": [[scp_hausdorff], [blast_hausdorff]],
        "Energy": [[scp_actuation_energy], [blast_actuation_energy]],
    }

    groups = ["Panda Robot"]
    # series = ["RRT", "TANGO"]
    series = ["SCP", "BLAST"]

    panels = [
        ("Execution Time", "Execution Time", "Time [s]"),
        ("Path Metric", "Path Metric", "Path Energy"),
        ("Distance", "Distance", "Hausdorff Distance"),
        ("Energy", "Energy", "Actuation Energy"),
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
    parser = argparse.ArgumentParser("Visualize SCP/BLAST results from .h5 files")
    parser.add_argument(
        "--results-file", type=str, help="Directory to read results from"
    )
    # parser.add_argument("--rrt-file", type=str, help="Location to RRT .npy file")

    args = parser.parse_args()

    # files = [args.rrt_file, args.gcs_file, args.rrt_wp_file, args.gcs_wp_file]
    # timestamps = [Path(f).name.split("_")[0] for f in files]
    # if len(set(timestamps)) > 1:
    #     msg = f"Mismatching timestamps in filenames: {timestamps}"
    #     raise ValueError(msg)

    with h5.File(args.results_file, "r") as h5f:
        blast_times = []
        scp_times = []
        blast_path_energies = []
        scp_path_energies = []
        blast_hausdorff = []
        scp_hausdorff = []
        blast_actuation_energy = []
        scp_actuation_energy = []
        blast_trial = []
        scp_trial = []

        for key in h5f:
            if key.startswith("trial_"):
                if "blast_time" in h5f[key]:
                    blast_times.append(h5f[key]["blast_time"][()])
                    blast_trial.append(h5f[key].attrs["trial_number"])
                if "scp_time" in h5f[key]:
                    scp_times.append(h5f[key]["scp_time"][()])
                    scp_trial.append(h5f[key].attrs["trial_number"])
                if "blast_path_energy" in h5f[key]:
                    blast_path_energies.append(h5f[key]["blast_path_energy"][()])
                if "scp_path_energy" in h5f[key]:
                    scp_path_energies.append(h5f[key]["scp_path_energy"][()])
                if "blast_hausdorff" in h5f[key]:
                    blast_hausdorff.append(h5f[key]["blast_hausdorff"][()])
                if "scp_hausdorff" in h5f[key]:
                    scp_hausdorff.append(h5f[key]["scp_hausdorff"][()])
                if "blast_actuation_energy" in h5f[key]:
                    blast_actuation_energy.append(
                        h5f[key]["blast_actuation_energy"][()]
                    )
                if "scp_actuation_energy" in h5f[key]:
                    scp_actuation_energy.append(h5f[key]["scp_actuation_energy"][()])
        blast_times = np.array(blast_times)
        scp_times = np.array(scp_times)
        blast_path_energies = np.array(blast_path_energies)
        scp_path_energies = np.array(scp_path_energies)
        blast_hausdorff = np.array(blast_hausdorff)
        scp_hausdorff = np.array(scp_hausdorff)
        blast_actuation_energy = np.array(blast_actuation_energy)
        scp_actuation_energy = np.array(scp_actuation_energy)
        blast_trial = np.array(blast_trial)
        scp_trial = np.array(scp_trial)

        n_trials = h5f["n_trials"][()]
        msg = f"Number of trials: {n_trials}"
        logging.info(msg)
        gcs_success_rate = h5f["gcs_trials"] / n_trials
        msg = f"GCS-Success rate: {gcs_success_rate:.4f}"
        logging.info(msg)
        blast_success_rate = blast_trial.shape[0] / n_trials
        msg = f"BLAST-Success rate: {blast_success_rate:.4f}"
        logging.info(msg)
        scp_success_rate = scp_trial.shape[0] / n_trials
        msg = f"SCP-Success rate: {scp_success_rate:.4f}\n"
        logging.info(msg)

        msg = f"BLAST - Best Path Energy (trial): {blast_trial[np.argmin(blast_path_energies)]}"
        logging.info(msg)
        msg = f"BLAST - Best Actuaction Energy (trial): {blast_trial[np.argmin(blast_actuation_energy)]}"
        logging.info(msg)
        msg = f"BLAST - Shortest Hausdorff (trial): {blast_trial[np.argmin(blast_hausdorff)]}"
        logging.info(msg)
        msg = f"BLAST - Shortest runtime (trial): {blast_trial[np.argmin(blast_times)]}"
        logging.info(msg)
        msg = (
            f"BLAST - Longest runtime (trial): {blast_trial[np.argmax(blast_times)]}\n"
        )
        logging.info(msg)

        msg = (
            f"SCP - Best Path Energy (trial): {scp_trial[np.argmin(scp_path_energies)]}"
        )
        logging.info(msg)
        msg = f"SCP - Best Actuaction Energy (trial): {scp_trial[np.argmin(scp_actuation_energy)]}"
        logging.info(msg)
        msg = f"SCP - Shortest Hausdorff (trial): {scp_trial[np.argmin(scp_hausdorff)]}"
        logging.info(msg)
        msg = f"SCP - Shortest runtime (trial): {scp_trial[np.argmin(scp_times)]}"
        logging.info(msg)
        msg = f"SCP - Longest runtime (trial): {scp_trial[np.argmax(scp_times)]}"
        logging.info(msg)

        plot_statistics_boxplots(
            blast_times,
            blast_hausdorff,
            blast_path_energies,
            blast_actuation_energy,
            scp_times,
            scp_hausdorff,
            scp_path_energies,
            scp_actuation_energy,
        )

    plt.show()


if __name__ == "__main__":
    main()
