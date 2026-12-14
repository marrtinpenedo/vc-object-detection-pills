"""Campaign-specific comparisons using the existing CSVs and training logs."""

from collections import Counter
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .plots import points
from .sources import table
from .style import BEST, COLORS, EQUAL, SHAPES, THAW, compact_log_ticks, footer, loss_scale, mark_coincidence, save, series_line

NO_RARE = "map_without_ibuphil_600_mg"
MAP_FIELDS = ("map", NO_RARE)
MAP_LABELS = ("COCO mAP · 8 classes", "mAP without Ibuphil 600 mg · 7 classes")
MODELS = {"yolo": "YOLOv10-S", "cascade": "Cascade R-CNN"}


def percent(rows, field):
    return [100 * float(row[field]) if row[field] not in ("", None) else np.nan for row in rows]


def map_bars(ax, rows, labels):
    x = np.arange(len(rows))
    bars = []
    for i, (metric, label) in enumerate(zip(MAP_FIELDS, MAP_LABELS)):
        bars.append(ax.bar(x + (i-.5)*.37, percent(rows, metric), width=.35, label=label, color=COLORS[i]))
        ax.bar_label(bars[-1], fmt="%.1f", fontsize=8, padding=3)
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 109), ylabel="Validation mAP (%)")
    ax.grid(axis="y")
    return bars


def class_effects(out, directories):
    photo = [r for r in table(directories["002"] / "por_clase.csv") if r["metric"] == "ap"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained", sharey=True)
    for i, detector in enumerate(MODELS):
        x = percent(photo, detector + "_delta")
        for ax in axes:
            ax.scatter(x, range(len(x)), s=38, marker=SHAPES[i], color=COLORS[i], label=MODELS[detector])
    axes[0].invert_yaxis()
    for ax, title in zip(axes, ("Full range", "Detail · ±10 pp")):
        ax.set(title=title, xlabel="Photometry minus control · Δ AP (pp)", yticks=range(len(photo)),
               yticklabels=[f"{r['class']} (n={r['n_valid']})" for r in photo])
        ax.axvline(0, color="#64748b", lw=.9)
        ax.grid(axis="x")
    axes[1].set_xlim(-10, 10)
    handles, _ = axes[0].get_legend_handles_labels()
    footer(fig, handles, 2)
    save(fig, out / "exp-002/ap-by-class.png")

    inputs = []
    for exp in ("004", "005"):
        rows = table(directories[exp] / "por_clase.csv")
        arms = list(dict.fromkeys(r["arm"] for r in rows))
        names = {r["name"]: r["ground_truth"] for r in rows}
        ap = {(r["arm"], r["name"]): float(r["ap"]) * 100 for r in rows}
        pairs = [(arm, "A" if arm == "C" else "B") for arm in arms if arm in "CDE"]
        delta = np.array([[ap[a, name] - ap[b, name] for a, b in pairs] for name in names])
        inputs.append((names, arms, ap, pairs, delta))
    limit = max(abs(delta).max() for *_, delta in inputs)
    for (names, arms, ap, pairs, delta), (exp, detector) in zip(inputs, zip(("004", "005"), MODELS.values())):
        labels = [f"{name} (n={n})" for name, n in names.items()]
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3), layout="constrained",
                                 gridspec_kw={"width_ratios": [len(arms), len(pairs)]})
        for ax, data, columns, low, high, cmap, title in (
            (axes[0], np.array([[ap[arm, name] for arm in arms] for name in names]),
             arms, 0, 100, "Blues", "AP by class (%)"),
            (axes[1], delta, [f"{a}−{b}" for a, b in pairs], -limit, limit, "RdBu", "Δ AP (pp)"),
        ):
            heat = ax.imshow(data, vmin=low, vmax=high, cmap=cmap, aspect="auto")
            ax.set(xticks=range(len(columns)), xticklabels=columns, title=title)
            for (i, j), value in np.ndenumerate(data):
                col = "white" if value > .65*high or (low < 0 and value < .65*low) else "#182334"
                ax.text(j, i, f"{value:+.1f}" if low < 0 else f"{value:.1f}", ha="center", va="center", color=col)
            fig.colorbar(heat, ax=ax, shrink=.78)
        axes[0].set(yticks=range(len(names)), yticklabels=labels)
        axes[1].set_yticks([])
        fig.suptitle(f"{detector} · Validation support and matched contrasts")
        save(fig, out / f"exp-{exp}/ap-by-class.png")

    rows = table(directories["004"].parent / "evidence/resumen.csv")
    fig, ax = plt.subplots(figsize=(11, 4.2), layout="constrained")
    footer(fig, map_bars(ax, rows, [r["arm"] for r in rows]), 2)
    ax.axvline(4.5, ls="--", color="#64748b", lw=.8)
    ax.set_xlabel("YOLOv10-S (A–E)                                  Cascade R-CNN (A–D)")
    fig.suptitle("EXP-004 / EXP-005 · Common validation")
    save(fig, out / "exp-004-005/map-by-condition.png")


def freeze_duration(out, summary):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained", sharex=True)
    runs = summary["runs"]
    arms = list(runs["2026"])
    duration = [0 if arm == "control" else int(arm.split("-")[-1]) for arm in arms]
    for ax, (metric, title) in zip(axes.flat, (
        ("map", "COCO mAP · 8 classes"), ("map_without_ibuphil", MAP_LABELS[1]),
        ("recall", "Recall · score 0.25, IoU 0.50"), ("precision", "Precision · score 0.25, IoU 0.50"),
    )):
        values = [percent([row[arm] for arm in arms], metric) for row in runs.values()]
        for index, (seed, row) in enumerate(zip(runs, values)):
            series_line(ax, duration, row, index, marker=SHAPES[index], lw=1, alpha=.65, label=seed)
        ax.errorbar(duration, [mean(group) for group in zip(*values)], yerr=[stdev(group) for group in zip(*values)],
                    color="#263549", marker="o", capsize=3, label="Mean ± sample SD", zorder=5)
        ax.set(title=title, ylabel="%", xticks=duration)
        ax.grid()
    footer(fig, axes[0, 0].get_legend_handles_labels()[0], 4)
    for ax in axes[-1]:
        ax.set_xlabel("Frozen epochs")
    fig.suptitle("EXP-007 C · Common validation of best checkpoints")
    save(fig, out)


def split_histories(out, groups, title, *, window=None, show_loss=False, map_limits=None):
    """Use shared row scales for like quantities; display thaw and best as separate events."""
    fields = [("val/map", "Internal COCO mAP (%)")]
    if show_loss:
        fields.append(("train/cls_loss", "Train classification loss"))
    fig, axes = plt.subplots(len(fields), len(groups), figsize=(max(9, 3.55*len(groups)), 3.4*len(fields)+.75),
                             squeeze=False, layout="constrained", sharex=True, sharey="row")
    labels = list(dict.fromkeys(label for runs in groups.values() for label in runs))
    handles = {}
    equal = equal_points = best = thaw = False
    for axis_row, (field, label) in zip(axes, fields):
        all_values = []
        for ax, (group, runs) in zip(axis_row, groups.items()):
            repeated = []
            for name, (rows, best_step, thaw_step) in runs.items():
                index = labels.index(name)
                x, y = points(rows, field, scale=100 if field == "val/map" else 1)
                all_values.extend(y)
                handles[name] = series_line(ax, x, y, index, lw=1.35, label=name)
                repeated.append((name, x, y))
                if window is None and field == "val/map" and best_step in x:
                    ax.scatter(best_step, y[x.index(best_step)], marker="D", s=28,
                               fc="white", ec=COLORS[index % len(COLORS)], zorder=7)
                    best = True
                if window is None and thaw_step is not None and min(x) <= thaw_step <= max(x):
                    ax.axvline(thaw_step, lw=.9, ls="--", color=COLORS[index % len(COLORS)], alpha=.45)
                    thaw = True
            equal |= bool(mark_coincidence(ax, repeated))
            if window:
                coincident = Counter((x, y) for _, xs, ys in repeated for x, y in zip(xs, ys))
                overlaps = [(x, y) for (x, y), count in coincident.items() if count > 1]
                if overlaps:
                    ax.scatter(*zip(*overlaps), s=32, ec=EQUAL.get_color(), fc="white", zorder=6)
                    equal_points = True
                ax.set(xticks=window, xlim=(min(window)-.2, max(window)+.2))
                ax.axvline(1, lw=1, ls="--", color="#64748b", zorder=1)
                thaw = True
            ax.set_title(group)
            ax.grid()
        axis_row[0].set_ylabel(label)
        if "loss" in field:
            loss_scale(axis_row[0], all_values)
        elif map_limits:
            axis_row[0].set_ylim(map_limits)
    fig.suptitle(title)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch relative to last frozen epoch" if window else "Epoch")
    equal_marker = Line2D([], [], ls="none", marker="o", mfc="white", color=EQUAL.get_color(),
                          label="Exactly coincident points")
    events = ((equal, EQUAL), (equal_points, equal_marker), (best, BEST), (thaw, THAW))
    key = [*handles.values(), *(handle for active, handle in events if active)]
    footer(fig, key, min(5, len(key)))
    save(fig, out)


def exp008_maps(out, rows):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained", sharey=True)
    for ax, budget in zip(axes, ("30", "100")):
        cohort = [r for r in rows if r["budget"] == budget]
        x = [int(r["freeze_epochs"]) for r in cohort]
        for i, (metric, label) in enumerate(zip(MAP_FIELDS, MAP_LABELS)):
            ax.scatter(x, percent(cohort, metric), s=47, marker=SHAPES[i], color=COLORS[i], label=label)
        ax.set(title=f"{budget} total epochs", xlabel="Frozen epochs", xticks=x)
        ax.grid(axis="y")
    axes[0].set_ylabel("Validation mAP (%)")
    footer(fig, axes[0].get_legend_handles_labels()[0], 2)
    fig.suptitle("EXP-008 · Common validation of best checkpoints")
    save(fig, out)


def final_validation(out, root):
    rows = table(root / "seleccion/comparacion_por_semilla.csv")
    contrasts = table(root / "c/contrastes.csv")
    labels = {"F-D": "F−D · Photometry with geometry", "E-C": "E−C · Photometry without geometry",
              "D-B": "D−B · Freezing with geometry"}
    seeds = ("2026", "2027", "2028")
    for result in ("selection", "contrasts"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.75), layout="constrained", sharex=True, sharey=True)
        for ax, metric, title in zip(axes, MAP_FIELDS, MAP_LABELS):
            if result == "contrasts":
                selected = {r["contrast"]: r for r in contrasts if r["metric"] == metric}
                for idx, seed in enumerate(seeds):
                    ax.scatter([100*float(selected[key][f"delta_{seed}"]) for key in labels],
                               range(len(labels)), marker=SHAPES[idx], label=seed, s=44, color=COLORS[idx], alpha=.9)
                ax.set(yticks=range(len(labels)), yticklabels=labels.values(), xlabel="Paired Δ (pp)")
                ax.axvline(0, lw=.85, color="#64748b")
            else:
                for idx, seed in enumerate(seeds):
                    group = {r["backend"]: r for r in rows if r["seed"] == seed}
                    for j, backend in enumerate(MODELS):
                        r = group[backend]
                        value = 100*float(r[metric])
                        ax.scatter(value, j, marker=SHAPES[idx], s=46, color=COLORS[idx], label=seed if not j else None)
                        if r["checkpoint_propuesto"] == "True":
                            ax.scatter(value, j, s=165, facecolor="none", edgecolor="#172237", lw=1.15)
                ax.set(yticks=range(len(MODELS)), yticklabels=list(MODELS.values()), xlabel="Validation (%)")
            ax.set_title(title)
            ax.set_ylim(len(labels)-.6 if result == "contrasts" else 1.6, -.6)
            ax.grid(axis="x")
        extra = [Line2D([], [], marker="o", mfc="white", color="#172237", ls="none",
                        label="Proposed checkpoint")] if result == "selection" else []
        footer(fig, [*axes[0].get_legend_handles_labels()[0], *extra], 4)
        fig.suptitle("EXP-009 · Validation by seed" if extra else "EXP-009 C · Paired validation contrasts")
        save(fig, out / f"validation-{result}.png")


def final_test(out, root):
    rows = table(root / "ap_por_iou.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    series = []
    handles = []
    for i, (key, name) in enumerate(MODELS.items()):
        selected = [r for r in rows if r["backend"] == key]
        x = [float(r["iou"]) for r in selected]
        y = percent(selected, "ap")
        handles.append(series_line(ax, x, y, i, label=name, marker=SHAPES[i], lw=1.5))
        series.append((name, x, y))
    mark_coincidence(ax, series)
    equal_x = [x for x, a, b in zip(series[0][1], series[0][2], series[1][2]) if a == b]
    footer(fig, [*handles, Line2D([], [], color=EQUAL.get_color(), ls=":", lw=2,
                                 label=f"Equal from IoU {min(equal_x):.2f} to {max(equal_x):.2f}")], 3)
    ax.set(title="EXP-009 · Held-out test · 47 annotations across 7 classes",
           xlabel="COCO IoU threshold", ylabel="AP (%)", xticks=x, ylim=(0, 105))
    ax.grid()
    save(fig, out / "test-ap-by-iou.png")

    rows = table(root / "por_clase.csv")
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    for i, (key, name) in enumerate(MODELS.items()):
        selected = [r for r in rows if r["backend"] == key]
        y = np.arange(len(selected))
        ax.barh(y + (i-.5)*.37, percent(selected, "ap"), height=.34, color=COLORS[i], label=name)
    ax.set(yticks=y, yticklabels=[f"{r['name']}  (n={r['ground_truth']})" for r in selected],
           xlim=(0, 106), xlabel="COCO AP (%)", title="EXP-009 · Held-out test · AP and support")
    for index, row in enumerate(selected):
        if not int(row["ground_truth"]):
            ax.text(2, index, "No ground truth · AP undefined", va="center")
    ax.invert_yaxis()
    ax.grid(axis="x")
    footer(fig, ax.get_legend_handles_labels()[0], 2)
    save(fig, out / "test-ap-by-class.png")


def eda(out, raw):
    splits = list(raw)
    geometry = {}
    for split, data in raw.items():
        images = {r["id"]: r for r in data["images"]}
        geometry[split] = np.array([(w*h/(images[r["image_id"]]["width"]*images[r["image_id"]]["height"]), w/h)
                                    for r in data["annotations"] for _, _, w, h in [r["bbox"]]])
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.2), layout="constrained")
    for j, (scale, label) in enumerate(((100, "Box area / image area (%)"), (1, "Width / height"))):
        values = np.concatenate([g[:, j] for g in geometry.values()]) * scale
        bins = np.geomspace(values.min(), values.max(), 23)
        ax = axes[j]
        for i, split in enumerate(splits):
            values = geometry[split][:, j] * scale
            ax.hist(values, bins=bins, weights=np.ones(len(values))*100/len(values), histtype="step",
                    lw=1.7, color=COLORS[i], label=split)
        ax.set(xscale="log", xlabel=label, ylabel="Annotations in split (%)")
        ticks = (.5, 1, 2) if j else (.1, .5, 1, 2, 5, 10, 20, 50)
        compact_log_ticks(ax.xaxis, ticks, ax.get_xlim())
    ax = axes[2]
    stacked = np.array([np.histogram(geometry[split][:, 0], [0, .01, .1, np.inf])[0]*100/len(geometry[split])
                        for split in splits])
    for i, label in enumerate(("<1%", "1–<10%", "≥10%")):
        ax.bar(splits, stacked[:, i], bottom=stacked[:, :i].sum(axis=1), color=COLORS[i+3], label=label)
    ax.set(ylabel="Annotations in split (%)", title="Box area groups")
    footer(fig, [*axes[0].get_legend_handles_labels()[0], *ax.get_legend_handles_labels()[0]], 6)
    for ax in axes:
        ax.grid(axis="y")
    fig.suptitle("EDA · Geometry of dataset annotations")
    save(fig, out)
