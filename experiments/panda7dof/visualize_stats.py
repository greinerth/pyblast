from __future__ import annotations

import argparse
import logging

import h5py as h5
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
from matplotlib.patches import Patch
from util.defs import QD_L, QD_U, QDD_L, QDD_U, TAU_L, TAU_U

plt.style.use(["science", "no-latex", "dark_background"])

rng = np.random.default_rng()


def plot_statistics_boxplots(
    blast_time: np.ndarray[float],
    blast_hausdorff: np.ndarray[float],
    blast_path_length: np.ndarray[float],
    blast_path_energy: np.ndarray[float],
    blast_actuation_energy: np.ndarray[float],
    blast_computation_time: np.ndarray[float],
    scp_time: np.ndarray[float],
    scp_hausdorff: np.ndarray[float],
    scp_path_length: np.ndarray[float],
    scp_path_energy: np.ndarray[float],
    scp_actuation_energy: np.ndarray[float],
    scp_computation_time: np.ndarray[float],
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

    fig, axes = plt.subplots(2, 3, figsize=(14, 4))

    # Data structured for grouped plotting
    # samples_by_metric = {
    #     "Execution Time": [[rrt_data[:, 0]], [gcs_data[:, 0]]],
    #     "Path Metric": [[rrt_data[:, 1]], [gcs_data[:, 1]]],
    #     "Number of Waypoints": [[rrt_wps], [gcs_wps]],
    # }

    samples_by_metric = {
        "Execution Time": [[scp_time], [blast_time]],
        "Path Metric": [[scp_path_energy], [blast_path_energy]],
        "Path Length": [[scp_path_length], [blast_path_length]],
        "Computation Time": [[scp_computation_time], [blast_computation_time]],
        "Distance": [[scp_hausdorff], [blast_hausdorff]],
        "Energy": [[scp_actuation_energy], [blast_actuation_energy]],
    }

    groups = ["Panda Robot"]
    # series = ["RRT", "TANGO"]
    series = ["SCP", "BLAST"]

    panels = [
        ("Execution Time", "Execution Time", "Time [s]"),
        ("Path Metric", "Path Metric", "Path Energy"),
        ("Path Length", "Path Length", "Path Length"),
        ("Computation Time", "Computation Time [s]", "Computation Time [s]"),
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

    for ax, (metric_key, title, ylabel) in zip(axes.reshape(-1), panels, strict=False):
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

    fig.tight_layout(rect=[0, 0, 1, 0.92])


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser("Visualize SCP/BLAST results from .h5 files")
    parser.add_argument(
        "--results-file", type=str, help="Directory to read results from"
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=0.01,
        help="Threshold when actuation entities are classified as violation [defaults 0.01]",
    )

    args = parser.parse_args()
    eps = abs(args.eps)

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
        blast_length = []
        scp_length = []
        blast_computation_time = []
        scp_computation_time = []
        blast_hausdorff = []
        scp_hausdorff = []
        blast_actuation_energy = []
        scp_actuation_energy = []
        blast_trial = []
        scp_trial = []
        blast_nctrl_points = []
        scp_nctrl_points = []
        scp_torque_violations = []
        blast_torque_violations = []
        scp_velocity_violations = []
        blast_velocity_violations = []
        scp_acceleration_violations = []
        blast_acceleration_violations = []

        gamma_1 = h5f["gamma_1"][()]
        gamma_2 = h5f["gamma_2"][()]
        gamma_3 = h5f["gamma_3"][()]
        gamma_4 = h5f["gamma_4"][()]
        bspline_degree = h5f["bspline_degree"][()]
        sdot_max = h5f["sdot_max"][()]
        bezier_degree = h5f["bezier_degree"][()]
        n_trials = h5f["n_trials"][()]
        ttimeout = h5f["ttimeout"][()]
        drm_trials = h5f["drm_trials"][()]
        densification = h5f["densification"][()]

        logging.info("\n%s", "=" * 50)
        logging.info(" HYPERPARAMETERS ".center(50, "="))
        logging.info("=" * 50)
        logging.info("BLAST:")
        logging.info("  Gamma 1:         %s", gamma_1)
        logging.info("  Gamma 2:         %s", gamma_2)
        logging.info("  Gamma 3:         %s", gamma_3)
        logging.info("  Gamma 4:         %s", gamma_4)
        logging.info("  sdot_max:        %s", sdot_max)
        logging.info("  B-Spline degree: %s", bspline_degree)
        logging.info("SCP:")
        logging.info("  Bezier degree:   %s\n", bezier_degree)
        logging.info("Experiment Parameters".center(50, "="))
        logging.info("=" * 50)
        logging.info("  Trials: %s", n_trials)
        logging.info("  DRM Trials: %s", drm_trials)
        logging.info("  Densification: %s", densification)
        logging.info("  Ttimeout: %s", ttimeout)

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
                if "blast_path_length" in h5f[key]:
                    blast_length.append(h5f[key]["blast_path_length"][()])
                if "scp_path_length" in h5f[key]:
                    scp_length.append(h5f[key]["scp_path_length"][()])
                if "dt_blast" in h5f[key]:
                    blast_computation_time.append(h5f[key]["dt_blast"][()])
                if "scp_computation_time" in h5f[key]:
                    scp_computation_time.append(h5f[key]["scp_computation_time"][()])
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
                if "dt_scp" in h5f[key]:
                    scp_computation_time.append(h5f[key]["dt_scp"][()])
                if "blast_nctrl_points" in h5f[key]:
                    blast_nctrl_points.append(h5f[key]["blast_nctrl_points"][()])
                if "scp_nctrl_points" in h5f[key]:
                    scp_nctrl_points.append(h5f[key]["scp_nctrl_points"][()])
                if "scp_qd" in h5f[key]:
                    qd = h5f[key]["scp_qd"][:]
                    velocity_violations = np.any(
                        (qd < QD_L[None] - eps) | (qd > QD_U[None] + eps), axis=1
                    )
                    if np.any(velocity_violations):
                        scp_velocity_violations.append(key)
                if "blast_qd" in h5f[key]:
                    qd = h5f[key]["blast_qd"][:]
                    velocity_violations = np.any(
                        (qd < QD_L[None] - eps) | (qd > QD_U[None] + eps), axis=1
                    )
                    if np.any(velocity_violations):
                        blast_velocity_violations.append(key)
                if "scp_qdd" in h5f[key]:
                    qdd = h5f[key]["scp_qdd"][:]
                    acceleration_violations = np.any(
                        (qdd < QDD_L[None] - eps) | (qdd > QDD_U[None] + eps), axis=1
                    )
                    if np.any(acceleration_violations):
                        scp_acceleration_violations.append(key)
                if "blast_qdd" in h5f[key]:
                    qdd = h5f[key]["blast_qdd"][:]
                    acceleration_violations = np.any(
                        (qdd < QDD_L[None] - eps) | (qdd > QDD_U[None] + eps), axis=1
                    )
                    if np.any(acceleration_violations):
                        blast_acceleration_violations.append(key)
                if "scp_tau" in h5f[key]:
                    tau = h5f[key]["scp_tau"][:]
                    tau_violations = np.any(
                        (tau < TAU_L[None] - eps) | (tau > TAU_U[None] + eps), axis=1
                    )
                    if np.any(tau_violations):
                        scp_torque_violations.append(key)
                if "blast_tau" in h5f[key]:
                    tau = h5f[key]["blast_tau"][:]
                    tau_violations = np.any(
                        (tau < TAU_L[None] - eps) | (tau > TAU_U[None] + eps), axis=1
                    )
                    if np.any(tau_violations):
                        blast_torque_violations.append(key)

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
        blast_length = np.array(blast_length)
        scp_length = np.array(scp_length)
        blast_computation_time = np.array(blast_computation_time)
        scp_computation_time = np.array(scp_computation_time)

        n_trials = h5f["n_trials"][()]
        drm_trials = h5f["drm_trials"][()]
        drm_success_rate = drm_trials / n_trials
        blast_success_rate = blast_trial.shape[0] / drm_trials
        scp_success_rate = scp_trial.shape[0] / drm_trials

        logging.info("\n%s", "=" * 55)
        logging.info(" SUCCESS RATES ".center(55, "="))
        logging.info("=" * 55)
        logging.info("%s", f"  Number of trials:   {n_trials}")
        logging.info("%s", f"  DRM Success rate:   {drm_success_rate:6.4f}")
        logging.info("%s", f"  BLAST Success rate: {blast_success_rate:6.4f}")
        logging.info("%s", f"  SCP Success rate:   {scp_success_rate:6.4f}\n")

        logging.info("=" * 77)
        logging.info(" STATISTICS ".center(77, "="))
        logging.info("=" * 77)
        logging.info("%s", f"  {'Metric':<20} | {'BLAST':<24} | {'SCP':<24}")
        logging.info("-" * 77)
        logging.info(
            "%s",
            f"  {'Execution Time':<20} | {np.mean(blast_times):8.4f} +/- {np.std(blast_times):<8.4f} | {np.mean(scp_times):8.4f} +/- {np.std(scp_times):<8.4f}",
        )
        logging.info(
            "%s",
            f"  {'Path Energy':<20} | {np.mean(blast_path_energies):8.4f} +/- {np.std(blast_path_energies):<8.4f} | {np.mean(scp_path_energies):8.4f} +/- {np.std(scp_path_energies):<8.4f}",
        )
        logging.info(
            "%s",
            f"  {'Path Length':<20} | {np.mean(blast_length):8.4f} +/- {np.std(blast_length):<8.4f} | {np.mean(scp_length):8.4f} +/- {np.std(scp_length):<8.4f}",
        )
        logging.info(
            "%s",
            f"  {'Computation Time':<20} | {np.mean(blast_computation_time):8.4f} +/- {np.std(blast_computation_time):<8.4f} | {np.mean(scp_computation_time):8.4f} +/- {np.std(scp_computation_time):<8.4f}",
        )
        logging.info(
            "%s",
            f"  {'Hausdorff':<20} | {np.mean(blast_hausdorff):8.4f} +/- {np.std(blast_hausdorff):<8.4f} | {np.mean(scp_hausdorff):8.4f} +/- {np.std(scp_hausdorff):<8.4f}",
        )
        logging.info(
            "%s",
            f"  {'Actuation Energy':<20} | {np.mean(blast_actuation_energy):8.4f} +/- {np.std(blast_actuation_energy):<8.4f} | {np.mean(scp_actuation_energy):8.4f} +/- {np.std(scp_actuation_energy):<8.4f}",
        )
        logging.info(
            "%s",
            f"  {'Control Points':<20} | {np.mean(blast_nctrl_points):8.4f} +/- {np.std(blast_nctrl_points):<8.4f} | {np.mean(scp_nctrl_points):8.4f} +/- {np.std(scp_nctrl_points):<8.4f}\n",
        )

        logging.info("=" * 60)
        logging.info(" EXTREMES (TRIAL ID) ".center(60, "="))
        logging.info("=" * 60)
        logging.info("%s", f"  {'Metric':<25} | {'BLAST':<12} | {'SCP':<12}")
        logging.info("-" * 60)
        logging.info(
            "%s",
            f"  {'Best Path Energy':<25} | {blast_trial[np.argmin(blast_path_energies)]:<12} | {scp_trial[np.argmin(scp_path_energies)]:<12}",
        )
        logging.info(
            "%s",
            f"  {'Best Path Length':<25} | {blast_trial[np.argmin(blast_length)]:<12} | {scp_trial[np.argmin(scp_length)]:<12}",
        )
        logging.info(
            "%s",
            f"  {'Best Computation Time':<25} | {blast_trial[np.argmin(blast_computation_time)]:<12} | {scp_trial[np.argmin(scp_computation_time)]:<12}",
        )
        logging.info(
            "%s",
            f"  {'Best Actuation Energy':<25} | {blast_trial[np.argmin(blast_actuation_energy)]:<12} | {scp_trial[np.argmin(scp_actuation_energy)]:<12}",
        )
        logging.info(
            "%s",
            f"  {'Shortest Hausdorff':<25} | {blast_trial[np.argmin(blast_hausdorff)]:<12} | {scp_trial[np.argmin(scp_hausdorff)]:<12}",
        )
        logging.info(
            "%s",
            f"  {'Shortest Runtime':<25} | {blast_trial[np.argmin(blast_times)]:<12} | {scp_trial[np.argmin(scp_times)]:<12}",
        )
        logging.info(
            "%s",
            f"  {'Longest Runtime':<25} | {blast_trial[np.argmax(blast_times)]:<12} | {scp_trial[np.argmax(scp_times)]:<12}\n",
        )

        logging.info("=" * 55)
        logging.info(" VIOLATIONS ".center(55, "="))
        logging.info("=" * 55)
        logging.info("%s", f"  {'Type':<20} | {'BLAST':<12} | {'SCP':<12}")
        logging.info("-" * 55)
        nblast_vel_violations = len(blast_velocity_violations)
        nblast_trials = len(blast_trial)
        nscp_vel_violations = len(scp_velocity_violations)
        nscp_trials = len(scp_trial)
        nblast_acceleration_violations = len(blast_acceleration_violations)
        nscp_acceleration_violations = len(scp_acceleration_violations)

        logging.info(
            "%s",
            f"  {'Velocity':<20} | {f'{nblast_vel_violations}/{nblast_trials}':^12} | {f'{nscp_vel_violations}/{nscp_trials}':^12}",
        )
        logging.info(
            "%s",
            f"  {'Acceleration':<20} | {f'{nblast_acceleration_violations}/{nblast_trials}':^12} | {f'{nscp_acceleration_violations}/{nscp_trials}':^12}",
        )
        logging.info(
            "%s",
            f"  {'Torque':<20} | {f'{len(blast_torque_violations)}/{nblast_trials}':^12} | {f'{len(scp_torque_violations)}/{nscp_trials}':^12}\n",
        )

        shared_velocity_violations = set(scp_velocity_violations) & set(
            blast_velocity_violations
        )
        shared_acceleration_violations = set(scp_acceleration_violations) & set(
            blast_acceleration_violations
        )
        shared_torque_violations = set(scp_torque_violations) & set(
            blast_torque_violations
        )
        logging.info("=" * 55)
        logging.info(" VIOLATION TRIALS ".center(55, "="))
        logging.info("=" * 55)
        logging.info(
            "BLAST VECLOCITY VIOLATIONS: %s",
            sorted(blast_velocity_violations, key=lambda x: int(x.split("_")[1])),
        )
        logging.info(
            "BLAST ACCELERATION VIOLATIONS: %s",
            sorted(blast_acceleration_violations, key=lambda x: int(x.split("_")[1])),
        )
        logging.info(
            "BLAST TORQUE VIOLATIONS: %s",
            sorted(blast_torque_violations, key=lambda x: int(x.split("_")[1])),
        )
        logging.info(
            "SCP VECLOCITY VIOLATIONS: %s",
            sorted(scp_velocity_violations, key=lambda x: int(x.split("_")[1])),
        )
        logging.info(
            "SCP ACCELERATION VIOLATIONS: %s",
            sorted(scp_acceleration_violations, key=lambda x: int(x.split("_")[1])),
        )
        logging.info(
            "SCP TORQUE VIOLATIONS: %s",
            sorted(scp_torque_violations, key=lambda x: int(x.split("_")[1])),
        )

        logging.info("=" * 55)
        logging.info(" SHARED VIOLATIONS ".center(55, "="))
        logging.info("=" * 55)
        logging.info(
            "%s",
            f"Shared veclocity violation trials: {sorted(shared_velocity_violations, key=lambda x: int(x.split('_')[1]))}",
        )

        logging.info(
            "%s",
            f"Shared acceleration violation trials: {sorted(shared_acceleration_violations, key=lambda x: int(x.split('_')[1]))}",
        )

        logging.info(
            "%s",
            f"Shared torque violation trials: {sorted(shared_torque_violations, key=lambda x: int(x.split('_')[1]))}",
        )

        plot_statistics_boxplots(
            blast_times,
            blast_hausdorff,
            blast_length,
            blast_path_energies,
            blast_actuation_energy,
            blast_computation_time,
            scp_times,
            scp_hausdorff,
            scp_length,
            scp_path_energies,
            scp_actuation_energy,
            scp_computation_time,
        )

    plt.show()


if __name__ == "__main__":
    main()
