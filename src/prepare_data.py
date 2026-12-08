"""Prepare the Cranfield runs, point labels, and fixed train/calibration/test folds.

Each runs/<run_id>.npz stores the 23 main signals, PT417 separately, point
labels, and fault classes. Row index is elapsed time in seconds at 1 Hz.
In both label arrays, 0 means normal and -1 means ignored recovery. Positive
point labels are 1, while positive fault classes identify cases 1 through 6.
Only the signal arrays are model input. No scaler is fitted at this stage.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.io import loadmat


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_DIR / "MultiphaseFlowFacilitydataset" / "CVACaseStudy"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "prepared"
SAMPLE_RATE_HZ = 1
MAIN_CHANNEL_COUNT = 23
BASELINES = {1: 90, 2: 90, 3: 100, 4: 0, 5: 0, 6: 0}

# Channel order and units follow Table 1 in the benchmark paper (p. 78).
CHANNELS = (
    ("PT312", "air_delivery_pressure", "MPa"),
    ("PT401", "riser_bottom_pressure", "MPa"),
    ("PT408", "riser_top_pressure", "MPa"),
    ("PT403", "top_separator_pressure", "MPa"),
    ("PT501", "three_phase_separator_pressure", "MPa"),
    ("PT408", "riser_differential_pressure", "MPa"),
    ("PT403", "vc404_differential_pressure", "MPa"),
    ("FT305", "air_input_flow", "Sm3/s"),
    ("FT104", "water_input_flow", "kg/s"),
    ("FT407", "riser_top_flow", "kg/s"),
    ("LI405", "top_separator_level", "m"),
    ("FT406", "top_separator_output_flow", "kg/s"),
    ("FT407", "riser_top_density", "kg/m3"),
    ("FT406", "top_separator_output_density", "kg/m3"),
    ("FT104", "water_input_density", "kg/m3"),
    ("FT407", "riser_top_temperature", "degC"),
    ("FT406", "top_separator_output_temperature", "degC"),
    ("FT104", "water_input_temperature", "degC"),
    ("LI504", "three_phase_separator_gas_liquid_level", "%"),
    ("VC501", "vc501_position", "%"),
    ("VC302", "vc302_position", "%"),
    ("VC101", "vc101_position", "%"),
    ("PO1", "water_pump_current", "A"),
    ("PT417", "two_inch_line_pressure", "MPa"),
)

# The values below are transcribed as printed in Tables 4–9 (pp. 79–80).
PAPER_EVENTS = {
    "Set1_1": ((1566, 5181),),
    "Set1_2": ((657, 3777),),
    "Set1_3": ((691, 3691),),
    "Set2_1": ((2244, 6616),),
    "Set2_2": ((476, 2656),),
    "Set2_3": ((331, 2467),),
    "Set3_1": ((1136, 8352),),
    "Set3_2": ((333, 5871),),
    "Set3_3": ((596, 9566),),
    "Set4_1": ((953, 6294),),
    "Set4_2": ((851, 3851),),
    "Set4_3": ((241, 3241),),
    "Set5_1": ((686, 1172), (1772, 2253)),
    "Set5_2": ((1633, 2955), (7031, 7553), (8057, 10608)),
    "Set6_1": ((1723, 2800),),
    "Set6_2": ((1037, 4830),),
}
PLOT_CHANNELS = {
    "T1": 8,
    "Set2_1": 9,
    "Set3_1": 7,
    "Set5_1": 6,
    "Set5_2": 6,
    "Set6_1": 24,
}


@dataclass(frozen=True)
class Event:
    start: int
    end: int
    recovery_end: int
    paper_start: int
    paper_end: int

    @property
    def paper_start_index(self):
        return self.paper_start - 1


@dataclass(frozen=True)
class Run:
    run_id: str
    source_file: str
    source_variable: str
    fault_case: int
    operating_condition: str
    signals: np.ndarray
    labels: np.ndarray
    evolution: np.ndarray | None
    events: tuple[Event, ...]


def signal_matrix(variables, name):
    matrix = variables.get(name)
    if matrix is None or matrix.ndim != 2 or matrix.shape[1] != len(CHANNELS):
        raise ValueError(f"{name}: expected an N x {len(CHANNELS)} process matrix")
    if len(matrix) == 0 or not np.isrealobj(matrix):
        raise ValueError(f"{name}: expected a nonempty real process matrix")
    return matrix


def annotate_fault(evolution, fault_case, source_variable, recovery_samples):
    baseline = BASELINES[fault_case]
    if not np.isfinite(evolution).all() or not np.isclose(
        evolution[0], baseline, rtol=0, atol=1e-8
    ):
        raise ValueError(f"{source_variable}: invalid evolution or starting baseline")

    if fault_case <= 3:
        active = evolution < baseline - 1e-8
    elif fault_case == 4:
        active = evolution > baseline
    else:
        active_value = 1 if fault_case == 5 else 100
        if not np.isin(evolution, (baseline, active_value)).all():
            raise ValueError(f"{source_variable}: unexpected fault evolution value")
        active = evolution == active_value

    edges = np.flatnonzero(np.diff(active, prepend=False, append=False)).tolist()
    starts, ends = edges[::2], edges[1::2]
    paper_events = PAPER_EVENTS[source_variable]
    if len(starts) != len(paper_events):
        raise ValueError(
            f"{source_variable}: found {len(starts)} fault intervals, "
            f"but the paper lists {len(paper_events)}"
        )

    labels = active.astype(np.int8)
    events = []
    next_starts = [*starts[1:], len(labels)]
    for start, end, next_start, (paper_start, paper_end) in zip(
        starts, ends, next_starts, paper_events
    ):
        recovery_end = min(end + recovery_samples, next_start)
        labels[end:recovery_end] = -1
        events.append(Event(start, end, recovery_end, paper_start, paper_end))
    return labels, tuple(events)


def load_runs(data_dir, recovery_samples):
    runs = []
    for fault_case in range(7):
        source_file = "Training.mat" if fault_case == 0 else f"FaultyCase{fault_case}.mat"
        variables = loadmat(data_dir / source_file)
        run_count = 2 if fault_case in (5, 6) else 3

        for repeat in range(1, run_count + 1):
            name = f"T{repeat}" if fault_case == 0 else f"Set{fault_case}_{repeat}"
            signals = signal_matrix(variables, name)
            steady = 1 <= fault_case <= 4 and repeat > 1
            operating_condition = "steady" if steady else "changing"
            evolution = None
            events = ()
            if fault_case == 0:
                labels = np.zeros(len(signals), dtype=np.int8)
            else:
                evo_name = f"EvoFault{fault_case}_{repeat}"
                values = variables.get(evo_name)
                if values is None or values.shape not in (
                    (len(signals), 1),
                    (1, len(signals)),
                ) or not np.isrealobj(values):
                    raise ValueError(f"{source_file}: {evo_name} must align with {name}")
                evolution = values.reshape(-1)
                labels, events = annotate_fault(evolution, fault_case, name, recovery_samples)

            run_id = hashlib.sha256(f"cranfield:{name}".encode("ascii")).hexdigest()[:12]
            runs.append(
                Run(
                    run_id, source_file, name, fault_case, operating_condition,
                    signals, labels, evolution, events,
                )
            )
    return runs


def build_splits(runs):
    normal = {run.source_variable: run.run_id for run in runs if run.fault_case == 0}
    fault_runs = [run for run in runs if run.fault_case != 0]
    all_ids = Counter(run.run_id for run in runs)
    folds = {}
    for name, test_repeat, fit, calibration in (
        ("A", 1, "T3", "T2"),
        ("B", 2, "T1", "T3"),
        ("C", 3, "T2", "T1"),
    ):
        suffix = f"_{test_repeat}"
        fault_fit, fault_test = [], []
        for run in fault_runs:
            group = fault_test if run.source_variable.endswith(suffix) else fault_fit
            group.append(run.run_id)
        fold = {
            "normal_fit": [normal[fit]],
            "normal_calibration": [normal[calibration]],
            "normal_test": [normal[f"T{test_repeat}"]],
            "fault_fit": fault_fit,
            "fault_test": fault_test,
        }
        if Counter(run_id for group in fold.values() for run_id in group) != all_ids:
            raise ValueError(f"Fold {name}: roles overlap or omit runs")
        folds[name] = fold
    test_ids = Counter(
        run_id
        for fold in folds.values()
        for role in ("normal_test", "fault_test")
        for run_id in fold[role]
    )
    if test_ids != all_ids:
        raise ValueError("Each run must appear exactly once in the outer test folds")
    return folds


def write_table(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def channel_stats(runs):
    for run in runs:
        for column, signal in enumerate(run.signals.T, 1):
            finite_values = signal[np.isfinite(signal)]
            yield (
                run.run_id,
                column,
                len(signal) - len(finite_values),
                finite_values.min() if len(finite_values) else "",
                finite_values.max() if len(finite_values) else "",
            )


def write_tables(directory, runs):
    write_table(
        directory / "runs.csv",
        ("run_id", "source_file", "source_variable", "fault_case", "operating_condition",
         "samples", "normal_samples", "anomaly_samples", "recovery_samples", "events"),
        (
            (
                run.run_id, run.source_file, run.source_variable, run.fault_case,
                run.operating_condition, len(run.labels), np.count_nonzero(run.labels == 0),
                np.count_nonzero(run.labels == 1), np.count_nonzero(run.labels == -1),
                len(run.events),
            )
            for run in runs
        ),
    )
    write_table(
        directory / "channels.csv",
        ("column", "instrument", "quantity", "unit", "main_feature"),
        (
            (column, *channel, int(column <= MAIN_CHANNEL_COUNT))
            for column, channel in enumerate(CHANNELS, 1)
        ),
    )
    write_table(
        directory / "channel_stats.csv",
        ("run_id", "column", "nonfinite_samples", "min_finite", "max_finite"),
        channel_stats(runs),
    )
    # Keep the printed paper boundaries. The comparison provisionally treats
    # them as 1-based inclusive positions, unlike the 0-based MAT intervals.
    write_table(
        directory / "events.csv",
        ("run_id", "event_number", "fault_case", "start_index", "end_index_exclusive",
         "recovery_end_index_exclusive", "paper_start_s", "paper_end_s",
         "paper_start_index_assuming_1_based", "paper_end_index_exclusive_assuming_inclusive_end",
         "start_delta_samples_mat_minus_paper", "end_delta_samples_mat_minus_paper"),
        (
            (run.run_id, number, run.fault_case, event.start, event.end, event.recovery_end,
             event.paper_start, event.paper_end, event.paper_start_index, event.paper_end,
             event.start - event.paper_start_index, event.end - event.paper_end)
            for run in runs
            for number, event in enumerate(run.events, 1)
        ),
    )


def plot_run(run, column, path):
    instrument, quantity, unit = CHANNELS[column - 1]
    figure = Figure(figsize=(11, 5 if run.events else 3), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2 if run.events else 1, sharex=True, squeeze=False).ravel()
    time = np.arange(len(run.labels)) / SAMPLE_RATE_HZ
    axes[0].plot(time, run.signals[:, column - 1], color="#25618a", linewidth=0.8)
    axes[0].set_ylabel(f"{instrument} ({unit})")
    axes[0].set_title(f"{run.source_variable} / {quantity.replace('_', ' ')}")
    axes[-1].set_xlabel("Elapsed time (s)")

    if run.events:
        axes[1].plot(time, run.evolution, color="#3c4145", linewidth=0.8)
        axes[1].set_ylabel("Fault evolution")
        for axis in axes:
            for index, event in enumerate(run.events):
                axis.axvspan(event.start, event.end, color="#c54b35", alpha=0.17,
                             label="MAT fault interval" if index == 0 else None)
                if event.end < event.recovery_end:
                    axis.axvspan(event.end, event.recovery_end, color="#e5a029", alpha=0.23,
                                 label="Ignored recovery" if index == 0 else None)
            if run.source_variable == "Set2_1":
                axis.axvline(run.events[0].paper_start_index, color="#6c4aa5", linestyle="--",
                             label="Paper start (converted)")
        axes[0].legend(loc="upper right")
    figure.savefig(path, dpi=140)
    figure.clear()


def export(runs, folds, output_dir, recovery_seconds):
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        (staging / "runs").mkdir()
        (staging / "plots").mkdir()
        write_tables(staging, runs)

        for run in runs:
            fault_classes = np.where(run.labels == 1, run.fault_case, run.labels)
            np.savez_compressed(
                staging / "runs" / f"{run.run_id}.npz",
                signals=run.signals[:, :MAIN_CHANNEL_COUNT],
                pt417_pressure=run.signals[:, MAIN_CHANNEL_COUNT],
                labels=run.labels,
                fault_classes=fault_classes.astype(np.int8),
            )
            if run.source_variable in PLOT_CHANNELS:
                plot_run(run, PLOT_CHANNELS[run.source_variable],
                         staging / "plots" / f"{run.source_variable}.png")

        manifest = staging / "splits.json"
        manifest.write_text(
            json.dumps(
                {"sample_rate_hz": SAMPLE_RATE_HZ, "recovery_seconds": recovery_seconds,
                 "folds": folds},
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        # Publish the split manifest last so incomplete exports are identifiable.
        target_manifest = output_dir / manifest.name
        target_manifest.unlink(missing_ok=True)
        for path in sorted(staging.rglob("*")):
            if path.is_file() and path != manifest:
                target = output_dir / path.relative_to(staging)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
        manifest.replace(target_manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="directory containing the MAT files")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--recovery-seconds", type=int, default=30)
    args = parser.parse_args()
    if args.recovery_seconds < 0:
        parser.error("--recovery-seconds must be nonnegative")

    try:
        runs = load_runs(args.data_dir, args.recovery_seconds * SAMPLE_RATE_HZ)
        folds = build_splits(runs)
        export(runs, folds, args.output_dir, args.recovery_seconds)
    except (OSError, ValueError) as error:
        parser.exit(status=1, message=f"Data preparation failed: {error}\n")

    print(f"Runs: {len(runs)}, samples: {sum(len(run.labels) for run in runs):,}")
    print(f"Fault intervals: {sum(len(run.events) for run in runs)}")
    output_path = args.output_dir.resolve()
    if output_path.is_relative_to(PROJECT_DIR):
        output_path = output_path.relative_to(PROJECT_DIR)
    print(f"Output: {output_path.as_posix()}")


if __name__ == "__main__":
    main()
