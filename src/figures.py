"""Generate PNG figures for the course report from saved experiment outputs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS = (
    ("pca", "PCA", "#356AA0"),
    ("isolation_forest", "孤立森林", "#25857A"),
    ("random_forest", "随机森林", "#BE5B37"),
)
FOLDS = ("A", "B", "C")
FAULTS = ("F1", "F2", "F3", "F4", "F5", "F6")
INK = "#27374A"
GREY = "#58687B"
GRID = "#E0E7EE"
ORANGE = "#BE5B37"
BLUE = "#356AA0"
TEAL = "#25857A"
FAULT_FILL = "#F8E2CD"


def configure_style():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    fonts = ("Microsoft YaHei", "Noto Sans SC", "Source Han Sans CN",
             "Noto Sans CJK SC", "SimHei", "WenQuanYi Micro Hei", "PingFang SC")
    family = next((name for name in fonts if name in installed), None)
    if family is None:
        raise RuntimeError("Install one Chinese font, such as Noto Sans SC, to render chart labels")
    plt.rcParams.update({
        "font.family": [family, "DejaVu Sans"],
        "font.size": 10,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9AABBB",
        "xtick.color": GREY,
        "ytick.color": GREY,
        "text.color": INK,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "legend.frameon": False,
    })


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def save(figure, path):
    figure.savefig(path, dpi=200, facecolor="white")
    plt.close(figure)


def grid(axis, direction="y"):
    axis.set_axisbelow(True)
    axis.grid(axis=direction, color=GRID, linewidth=0.75)


def percent(axis, orientation="y"):
    ticks = axis.yaxis if orientation == "y" else axis.xaxis
    ticks.set_major_formatter(PercentFormatter(1, decimals=0))


def draw_heatmap(axis, matrix, rows, columns, title, cmap, *, counts=None):
    image = axis.imshow(matrix, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    axis.set_xticks(range(len(columns)), labels=columns)
    axis.set_yticks(range(len(rows)), labels=rows)
    axis.set_title(title)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for (row, col), value in np.ndenumerate(matrix):
        label = f"{value:.1%}"
        if counts is not None:
            label += f"\n{counts[row, col]:,}"
        axis.text(col, row, label, ha="center", va="center",
                  color="white" if value >= 0.64 else INK, fontsize=8.5)
    return image


def plot_data_overview(path, runs):
    totals = [sum(int(r[key]) for r in runs) for key in
              ("normal_samples", "anomaly_samples", "recovery_samples")]
    fault_points = [sum(int(r["anomaly_samples"]) for r in runs if int(r["fault_case"]) == case)
                    for case in range(1, 7)]
    event_counts = [sum(int(r["events"]) for r in runs if int(r["fault_case"]) == case)
                    for case in range(1, 7)]
    figure, (status, faults) = plt.subplots(1, 2, figsize=(10.6, 4.3), layout="constrained",
                                            gridspec_kw={"width_ratios": [0.88, 1.3]})
    figure.suptitle("Cranfield 数据分布", fontsize=15, fontweight="bold")

    bars = status.barh(["正常", "异常", "恢复期"], totals, color=[BLUE, ORANGE, "#A7B3BE"])
    status.bar_label(bars, labels=[f"{v:,}" for v in totals], padding=5)
    status.set_xlim(0, max(totals) * 1.25)
    status.invert_yaxis()
    status.set_title("逐点标注")
    status.set_xlabel("采样点数")
    grid(status, "x")

    bars = faults.barh(FAULTS, fault_points, color=TEAL)
    faults.bar_label(bars, labels=[f"{n:,}  ·  {e} 个事件" for n, e in zip(fault_points, event_counts)],
                     padding=5, fontsize=9)
    faults.set_xlim(0, max(fault_points) * 1.36)
    faults.invert_yaxis()
    faults.set_title("各故障类型的异常采样点")
    faults.set_xlabel("异常采样点数")
    grid(faults, "x")
    save(figure, path)


def plot_model_metrics(path, metrics):
    keys = ("accuracy", "precision", "recall", "f1")
    labels = ("准确率", "精确率", "召回率", "F1")
    positions = np.arange(len(keys))
    figure, axis = plt.subplots(figsize=(9.2, 4.5), layout="constrained")
    for index, (model, name, color) in enumerate(MODELS):
        values = [float(metrics[model, "stats"]["pooled"][key]) for key in keys]
        bars = axis.bar(positions + (index - 1) * .24, values, .22, label=name, color=color)
        axis.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=3, fontsize=8.5)
    axis.set_xticks(positions, labels)
    axis.set_ylim(0, 1.08)
    axis.set_yticks(np.arange(0, 1.01, .2))
    axis.set_title("三种检测方法的总体表现")
    axis.set_ylabel("合并三折测试窗口")
    percent(axis)
    grid(axis)
    axis.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3)
    save(figure, path)


def plot_fold_metrics(path, metrics):
    figure, axes = plt.subplots(1, 2, figsize=(9.1, 3.8), layout="constrained")
    figure.suptitle("不同测试折的检测表现", fontsize=15, fontweight="bold")
    labels = [name for _, name, _ in MODELS]
    for axis, (key, title, cmap) in zip(axes, (
        ("test_false_positive_rate", "正常窗口误报率", "Oranges"),
        ("recall", "异常窗口召回率", "Blues"),
    )):
        values = np.array([[float(metrics[model, "stats"][fold][key]) for fold in FOLDS]
                           for model, _, _ in MODELS])
        image = draw_heatmap(axis, values, labels, [f"{name} 折" for name in FOLDS], title, cmap)
        bar = figure.colorbar(image, ax=axis, shrink=.84, ticks=[0, .25, .5, .75, 1])
        percent(bar.ax)
    save(figure, path)


def plot_pr_curves(path, predictions):
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True, layout="constrained")
    figure.suptitle("精确率–召回率曲线", fontsize=15, fontweight="bold")
    for axis, fold in zip(axes, FOLDS):
        for model, name, color in MODELS:
            selected = [r for r in predictions[model] if r["fold"] == fold and r["label"] != "-1"]
            truth = np.array([int(r["label"]) for r in selected])
            scores = np.array([float(r["score"]) for r in selected])
            precision, recall, _ = precision_recall_curve(truth, scores)
            ap = average_precision_score(truth, scores)
            axis.step(recall, precision, where="post", color=color, linewidth=1.6,
                      label=f"{name}  AP {ap:.3f}")
        axis.axhline(truth.mean(), color=GREY, linestyle=":", linewidth=1, label="异常窗占比")
        axis.set(xlim=(0, 1), ylim=(0, 1.02), title=f"{fold} 折", xlabel="召回率")
        axis.set_xticks([0, .5, 1])
        percent(axis, "x")
        percent(axis)
        grid(axis)
        axis.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel("精确率")
    save(figure, path)


def plot_feature_ablation(path, metrics, f5):
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained")
    figure.suptitle("滑窗统计特征的影响", fontsize=15, fontweight="bold")
    positions = np.arange(len(MODELS))
    for axis, values, title in (
        (axes[0], {key: float(value["pooled"]["f1"]) for key, value in metrics.items()}, "总体 F1"),
        (axes[1], f5, "F5 段塞流召回率"),
    ):
        for index, (feature, label, color) in enumerate((
            ("last", "23 维末点特征", "#8398AD"),
            ("stats", "115 维滑窗特征", TEAL),
        )):
            group = [values[model, feature] for model, _, _ in MODELS]
            bars = axis.bar(positions + (index - .5) * .33, group, .30, label=label, color=color)
            axis.bar_label(bars, labels=[f"{v:.1%}" for v in group], padding=3, fontsize=8)
        axis.set_xticks(positions, labels=[name for _, name, _ in MODELS])
        axis.set_ylim(0, .96)
        axis.set_title(title)
        percent(axis)
        grid(axis)
    axes[0].legend(loc="upper left", fontsize=8.5)
    save(figure, path)


def plot_long_tail(path, rows):
    pooled = [r for r in rows if r["fold"] == "pooled"]
    figure, axes = plt.subplots(1, 2, figsize=(9.7, 4.2), layout="constrained")
    figure.suptitle("异常训练样本量与类别权重的影响", fontsize=15, fontweight="bold")
    for axis, (field, title) in zip(axes, (
        ("recall", "总召回率"),
        ("test_false_positive_rate", "正常窗口误报率"),
    )):
        for weight, label, color, marker in (
            ("balanced_subsample", "开启类别权重", BLUE, "o"),
            ("none", "关闭类别权重", ORANGE, "s"),
        ):
            group = sorted((r for r in pooled if r["class_weight"] == weight),
                           key=lambda r: int(r["retention_pct"]))
            x = [int(r["retention_pct"]) for r in group]
            y = [float(r[f"{field}_mean"]) for r in group]
            errors = [float(r[f"{field}_std"] or 0) for r in group]
            axis.errorbar(x, y, yerr=errors, color=color, marker=marker, linewidth=1.6,
                          capsize=4, label=label)
        axis.set(title=title, xlabel="异常训练窗口保留比例", ylim=(0, .5 if field == "recall" else .065))
        axis.set_xticks([25, 50, 100], labels=["25%", "50%", "100%"])
        if field == "test_false_positive_rate":
            axis.set_yticks([0, .02, .04, .06])
        percent(axis)
        grid(axis)
    axes[0].legend(loc="lower right", fontsize=9)
    figure.supxlabel("100% 保留组运行一次，其余误差条表示三个采样种子的标准差", fontsize=9)
    save(figure, path)


def plot_long_tail_faults(path, rows):
    lookup = {
        (r["class_weight"], int(r["retention_pct"]), int(r["fault_class"])): float(r["recall_mean"])
        for r in rows if r["fold"] == "pooled"
    }
    groups = (
        ("balanced_subsample", 100, "100% · 加权"),
        ("balanced_subsample", 50, "50% · 加权"),
        ("balanced_subsample", 25, "25% · 加权"),
        ("none", 50, "50% · 无权重"),
        ("none", 25, "25% · 无权重"),
    )
    values = np.array([[lookup[weight, rate, case] for case in range(1, 7)]
                       for weight, rate, _ in groups])
    figure, axis = plt.subplots(figsize=(8.5, 4), layout="constrained")
    image = draw_heatmap(axis, values, [label for _, _, label in groups], FAULTS,
                         "异常样本减少后的分故障召回率", "PuBuGn")
    bar = figure.colorbar(image, ax=axis, ticks=[0, .25, .5, .75, 1], shrink=.9)
    percent(bar.ax)
    save(figure, path)


def plot_confusion(path, rows):
    pooled = {int(r["fault_class"]): r for r in rows if r["fold"] == "pooled"}
    counts = np.array([[int(pooled[truth][f"pred_{fault}"]) for fault in FAULTS]
                       for truth in range(1, 7)])
    support = counts.sum(axis=1)
    proportions = np.divide(counts, support[:, None], out=np.zeros(counts.shape, dtype=float),
                            where=support[:, None] > 0)
    figure, axis = plt.subplots(figsize=(7.4, 5.3), layout="constrained")
    image = draw_heatmap(axis, proportions, [f"{f}  ({n:,})" for f, n in zip(FAULTS, support)],
                         FAULTS, "六类故障诊断混淆矩阵", "Blues", counts=counts)
    axis.set(xlabel="预测类型", ylabel="真实类型（窗口数）")
    bar = figure.colorbar(image, ax=axis, ticks=[0, .25, .5, .75, 1], shrink=.88,
                          label="占该真实类别的比例")
    percent(bar.ax)
    save(figure, path)


def run_windows(rows, run_id):
    return sorted((r for r in rows if r["run_id"] == run_id), key=lambda r: int(r["end_index"]))


def read_signals(output_root, run_id, *fields):
    with np.load(output_root / "prepared/runs" / f"{run_id}.npz", allow_pickle=False) as data:
        return tuple(data[field] for field in fields)


def plot_t3(path, signals, water_column, air_column, windows, rate):
    times = np.arange(len(signals)) / rate
    ends = [float(r["end_time_s"]) for r in windows]
    scores = [float(r["score"]) for r in windows]
    threshold, = {float(r["threshold"]) for r in windows}
    alarms = sum(int(r["prediction"]) for r in windows)
    figure, (air, water, pca) = plt.subplots(3, 1, sharex=True, figsize=(10.7, 6),
                                            layout="constrained", gridspec_kw={"height_ratios": [1, 1, 1.3]})
    figure.suptitle(f"T3 正常工况下的 PCA 误报（C 折，{alarms:,}/{len(windows):,} 窗告警）",
                    fontsize=15, fontweight="bold")
    air.plot(times, signals[:, air_column], color=TEAL, linewidth=.8)
    air.set_ylabel("空气流量\n(Sm³/s)")
    water.plot(times, signals[:, water_column], color=BLUE, linewidth=.8)
    water.set_ylabel("水流量\n(kg/s)")
    pca.plot(ends, scores, color=ORANGE, linewidth=.95, label="PCA 重构误差")
    pca.axhline(threshold, color=INK, linestyle="--", linewidth=1.2,
                label=f"C 折正常校准阈值  {threshold:.1f}")
    pca.set(ylabel="异常分数", xlabel="运行时间（秒）", xlim=(0, times[-1]))
    pca.legend(loc="upper left", fontsize=9)
    if max(scores) > 15 * threshold and threshold > 0:
        pca.set_yscale("symlog", linthresh=threshold)
    for axis in (air, water, pca):
        grid(axis)
    save(figure, path)


def plot_f5(path, signals, column, variants, events, rate):
    figure, (pressure, score) = plt.subplots(2, 1, sharex=True, figsize=(10.4, 5.1),
                                             layout="constrained")
    figure.suptitle("F5 段塞流的差压波形与 PCA 检测分数（Set5_1）",
                    fontsize=15, fontweight="bold")
    times = np.arange(len(signals)) / rate
    pressure.plot(times, signals[:, column], color=TEAL, linewidth=.9)
    pressure.set_ylabel("立管差压（MPa）")
    for mode, label, color in (
        ("last", "末点特征", "#748CA4"),
        ("stats", "滑窗特征", BLUE),
    ):
        rows = variants[mode]
        ends = [float(r["end_time_s"]) for r in rows]
        ratios = [float(r["score"]) / float(r["threshold"]) for r in rows]
        score.plot(ends, ratios, linewidth=1.05, label=label, color=color)
    score.axhline(1, color=INK, linestyle="--", linewidth=1, label="各模型阈值")
    for axis in (pressure, score):
        for index, event in enumerate(events):
            axis.axvspan(int(event["start_index"]) / rate, int(event["end_index_exclusive"]) / rate,
                         color=FAULT_FILL, alpha=.7, label="F5 标注区间" if index == 0 else None,
                         zorder=0)
        grid(axis)
    pressure.legend(loc="upper right")
    score.set(yscale="symlog", ylabel="异常分数 / 阈值", xlabel="运行时间（秒）",
              xlim=(0, times[-1]))
    score.legend(loc="upper right", ncol=3, fontsize=8.5)
    save(figure, path)


def plot_f6(path, output_root, reports, gates, runs, events, predictions, rate):
    details = [r for r in reports["event_diagnosis"]["local_expert"]["details"]
               if r["true_fault"] == "F6" and r["alarm_index"] is not None]
    if not details:
        raise ValueError("No F6 local alarm was found in the saved replay")
    figure, axes = plt.subplots(len(details), 1, figsize=(9.8, 2.95 * len(details)),
                                squeeze=False, layout="constrained")
    figure.suptitle("F6 管线增压的 PT417 补充告警", fontsize=15, fontweight="bold")
    for axis, detail in zip(axes.ravel(), details):
        run_id = detail["run_id"]
        signal, = read_signals(output_root, run_id, "pt417_pressure")
        windows = run_windows(predictions, run_id)
        starts = np.array([int(r["start_index"]) for r in windows])
        ends = np.array([int(r["end_index"]) for r in windows])
        prefix = np.r_[0.0, np.cumsum(signal)]
        means = (prefix[ends + 1] - prefix[starts]) / (ends - starts + 1)
        event = next(r for r in events if r["run_id"] == run_id
                     and int(r["event_number"]) == detail["event_number"])
        start = int(event["start_index"]) / rate
        alarm = detail["alarm_index"] / rate
        end = int(event["end_index_exclusive"]) / rate
        threshold = float(gates[windows[0]["fold"]])
        axis.axvspan(start, end, color=FAULT_FILL, alpha=.7, zorder=0)
        axis.plot(np.arange(len(signal)) / rate, signal, color="#8EA3B5", linewidth=.8,
                  label="原始压力")
        axis.plot(ends / rate, means, color=TEAL, linewidth=1.45, label="30 秒窗口均值")
        axis.axhline(threshold, color=INK, linestyle="--", label=f"折内阈值 {threshold:.4f} MPa")
        axis.axvline(start, color=ORANGE, linestyle=":", linewidth=1.3, label="故障起点")
        axis.axvline(alarm, color=BLUE, linewidth=1.3, label=f"本地告警（延迟 {alarm-start:g} 秒）")
        axis.set(xlim=(max(0, start-100), min(end, alarm+100)),
                 ylabel="压力（MPa）", xlabel="运行时间（秒）",
                 title=f"{runs[run_id]['source_variable']}（{windows[0]['fold']} 折）")
        axis.legend(loc="upper left", ncol=2, fontsize=8)
        grid(axis)
    save(figure, path)


def plot_agent_comparison(path, report):
    keys = (
        ("metrics", "fixed_rule", "fixed_rule", "两票规则"),
        ("local_expert_metrics", "agent", "local_expert", "本地 + PT417"),
        ("metrics", "agent", "agent", "加入智能体"),
    )
    events = [report[part]["event"][branch] for part, branch, _, _ in keys]
    diagnoses = [report["event_diagnosis"][branch] for _, _, branch, _ in keys]
    positions = np.arange(len(keys))
    labels = [label for _, _, _, label in keys]
    figure, axes = plt.subplots(1, 3, figsize=(11.6, 4.25), layout="constrained")
    figure.suptitle("智能体回放与本地告警对照", fontsize=15, fontweight="bold")
    correct = np.array([d["correctly_diagnosed_events"] for d in diagnoses])
    detected = np.array([e["matched_events"] for e in events])
    total = np.array([e["true_events"] for e in events])
    base = np.zeros(len(keys))
    for values, label, color in (
        (correct, "正确诊断", TEAL),
        (detected - correct, "已检出，类型未判对", "#EAB988"),
        (total - detected, "漏检", "#DDE7EF"),
    ):
        bars = axes[0].bar(positions, values, .65, bottom=base, color=color, label=label)
        axes[0].bar_label(bars, labels=[str(v) if v else "" for v in values], label_type="center",
                          color="white" if color == TEAL else INK, fontsize=9)
        base += values
    axes[0].set_ylim(0, 23)
    axes[0].set_title("事件诊断结果")
    axes[0].set_ylabel("事件数")
    axes[0].legend(loc="upper left", bbox_to_anchor=(-.03, -.2), ncol=2, fontsize=8)
    for axis, title, field, color in (
        (axes[1], "正常时段误报", "false_alarm_events", ORANGE),
        (axes[2], "中位检测延迟", "median_detection_delay_s", BLUE),
    ):
        values = [e[field] for e in events]
        bars = axis.bar(positions, values, .61, color=color)
        unit = "次" if field == "false_alarm_events" else "秒"
        axis.bar_label(bars, labels=[f"{v:g} {unit}" for v in values], padding=4, fontsize=9)
        axis.set_ylim(0, max(values) * 1.18)
        axis.set_title(title)
        axis.set_ylabel(unit)
    for axis in axes:
        axis.set_xticks(positions, labels, fontsize=8)
        grid(axis)
    save(figure, path)


def generate(output_root, destination):
    runs = read_table(output_root / "prepared/runs.csv")
    runs_by_id = {r["run_id"]: r for r in runs}
    source_names = {r["source_variable"]: r["run_id"] for r in runs}
    events = read_table(output_root / "prepared/events.csv")
    channels = {r["quantity"]: int(r["column"]) - 1
                for r in read_table(output_root / "prepared/channels.csv")}
    rate = read_json(output_root / "features/feature_manifest.json")["sample_rate_hz"]
    metrics, f5, predictions = {}, {}, {}
    for model, _, _ in MODELS:
        for feature in ("last", "stats"):
            base = output_root / model / feature
            metrics[model, feature] = {r["fold"]: r for r in read_table(base / "metrics.csv")}
            f5[model, feature] = float(next(r["recall"] for r in read_table(base / "fault_recall.csv")
                                            if r["fold"] == "pooled" and r["fault_class"] == "5"))
        predictions[model] = read_table(output_root / model / "stats/predictions.csv")

    destination.mkdir(parents=True, exist_ok=True)
    files = []

    def draw(name, plot, *arguments):
        path = destination / f"{name}.png"
        plot(path, *arguments)
        files.append(path)

    draw("01_data_overview", plot_data_overview, runs)
    draw("02_detector_metrics", plot_model_metrics, metrics)
    draw("03_fold_comparison", plot_fold_metrics, metrics)
    draw("04_precision_recall", plot_pr_curves, predictions)
    draw("05_feature_ablation", plot_feature_ablation, metrics, f5)
    tail = output_root / "long_tail/stats"
    draw("06_long_tail", plot_long_tail, read_table(tail / "summary.csv"))
    draw("07_long_tail_fault_recall", plot_long_tail_faults,
         read_table(tail / "fault_recall_summary.csv"))
    draw("08_fault_confusion", plot_confusion,
         read_table(output_root / "fault_classifier/stats/class_metrics.csv"))

    t3 = source_names["T3"]
    signals, = read_signals(output_root, t3, "signals")
    draw("09_t3_pca_false_alarms", plot_t3, signals, channels["water_input_flow"],
         channels["air_input_flow"], run_windows(predictions["pca"], t3), rate)

    f5_run = source_names["Set5_1"]
    signals, = read_signals(output_root, f5_run, "signals")
    last = read_table(output_root / "pca/last/predictions.csv")
    variants = {"last": run_windows(last, f5_run),
                "stats": run_windows(predictions["pca"], f5_run)}
    draw("10_f5_slugging", plot_f5, signals, channels["riser_differential_pressure"],
         variants, [r for r in events if r["run_id"] == f5_run], rate)

    cached = output_root / "agent/cached/summary.json"
    if cached.is_file():
        reports = read_json(cached)
        draw("12_agent_comparison", plot_agent_comparison, reports)
    else:
        reports = None
        print("Skipped 12_agent_comparison: run the saved-log evaluation first.")

    # Use the exact pressure thresholds recorded by the matching source replay.
    sources = []
    if reports and reports.get("cached_replay", {}).get("source_log"):
        log = Path(reports["cached_replay"]["source_log"].replace("\\", "/"))
        sources.append(PROJECT_DIR / log.parent / "summary.json")
    sources.append(output_root / "agent/offline/summary.json")
    for source in sources:
        if not source.is_file():
            continue
        local = read_json(source)
        gates = local.get("local_expert", {}).get("pressure_gates_mpa")
        if gates and "event_diagnosis" in local:
            draw("11_f6_pt417_alarm", plot_f6, output_root, local, gates, runs_by_id,
                 events, predictions["pca"], rate)
            break
    else:
        print("Skipped 11_f6_pt417_alarm: no replay with recorded pressure thresholds was found.")
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", type=Path, default=PROJECT_DIR / "outputs")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        configure_style()
        files = generate(args.outputs_dir, args.output_dir or args.outputs_dir / "figures")
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(status=1, message=f"Figure generation failed: {error}\n")
    for path in files:
        path = path.resolve()
        print(path.relative_to(PROJECT_DIR) if path.is_relative_to(PROJECT_DIR) else path)


if __name__ == "__main__":
    main()
