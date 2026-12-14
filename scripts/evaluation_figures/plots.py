"""Render PR curves, archived training histories and operating-point examples."""

from collections import defaultdict
from io import BytesIO
from pathlib import Path
from textwrap import wrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont

from scripts.baseline_metrics import OPERATING_IOU, OPERATING_SCORE

from .style import BEST, COLORS, EQUAL, INK, THAW, footer, loss_scale, mark_coincidence, save, series_line

CREDIT = ("Photo: Mohamed Attia / Roboflow 100 (pills-sxdht), CC BY 4.0.",
          "Detection overlays: Martín Rodríguez Penedo and Santiago Pereira Olmeda.")


def pr_figure(path, curves, metrics, subtitle):
    classes = list(curves["classes"].values())
    support = {row["name"]: row["ground_truth"] for row in metrics["per_class"]}
    ious = ("0.50", "0.75")
    groups_by_iou = []
    for iou in ious:
        grouped = defaultdict(list)
        for item in classes:
            values = tuple(item[iou])
            if any(value is not None for value in values):
                grouped[values].append(item["name"])
        groups_by_iou.append(grouped)
    key_height = max(.9, .23 * (max(map(len, groups_by_iou)) + 2))
    fig, grid = plt.subplots(2, 2, figsize=(10, 3.65 + key_height), layout="constrained",
                             gridspec_kw={"height_ratios": [3.15, key_height]}, sharex="row", sharey="row")
    fig.suptitle(f"Precision–recall\n{subtitle}\n{metrics['images']} images · {metrics['instances']} annotations")
    recall = np.asarray(curves["recall"])
    for ax, key_ax, iou, grouped in zip(grid[0], grid[1], ious, groups_by_iou):
        series = []
        handles = []
        for ordinal, (values, names) in enumerate(grouped.items()):
            # Exact full-curve matches have a single entry with all class names and supports.
            label = ", ".join(f"{name} ({support[name]})" for name in names)
            if len(names) > 1:
                label = f"{len(names)} coincident · " + label
            y = np.array(values, dtype=float)
            handles.append(series_line(ax, recall, y, ordinal, label="\n".join(wrap(label, 60)), lw=1.8))
            series.append((label, recall, y))
        if mark_coincidence(ax, series):
            handles.append(EQUAL)
        key_ax.set_axis_off()
        key_ax.legend(handles=handles, loc="upper left", fontsize=8.5, title="Class (ground-truth count)",
                      title_fontsize=8.5, borderaxespad=0, labelspacing=.24)
        ax.set(title=f"IoU {iou}", xlabel="Recall", xlim=(-.015, 1.015), ylim=(-.035, 1.045),
               xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6))
        ax.grid()
    absent = [name for name, count in support.items() if not count]
    if absent:
        footer(fig, [Line2D([], [], lw=0, label="No ground truth: " + ", ".join(absent))], 1)
    grid[0, 0].set_ylabel("Interpolated precision")
    save(fig, path)


def points(rows, field, x_field="step", scale=1):
    selected = [row for row in rows if field in row]
    return [row[x_field] for row in selected], [row[field] * scale for row in selected]


def history(path, runs, title, *, cascade=False, window=None, fields=None,
            x_field="step", common=None):
    """Plot separate metrics and losses. Each run has rows, best internal step, and a thaw event."""
    if fields is None:
        fields = (
            [("val/map", "Internal COCO mAP (%)"), ("total_loss", "Train total loss"),
             ("loss_cls_stage0", "Train ROI classification · stage 0"),
             ("loss_box_reg_stage0", "Train ROI regression · stage 0"), ("lr", "Learning rate")]
            if cascade else
            [("val/map", "Internal COCO mAP (%)"), ("train/cls_loss", "Train classification loss"),
             ("val/cls_loss", "Validation classification loss"), ("val/dfl_loss", "Validation DFL"),
             ("lr/pg0", "Learning rate · group 0")]
        )
    fields = [(field, name) for field, name in fields if any(
        field in row for rows, _, _ in runs.values() for row in rows
    )]
    cols = min(3, len(fields))
    nrows = (len(fields) + cols - 1) // cols
    width = max(4.1 * cols, 9.5 if len(runs) > 3 else 5.5)
    fig, axes = plt.subplots(nrows, cols, figsize=(width, 2.68 * nrows + 1.1),
                             squeeze=False, layout="constrained")
    fig.suptitle(title)
    handles = []
    repeated = {}
    has_best = False
    has_thaw = False
    for ax, (field, label) in zip(axes.flat, fields):
        lines = []
        present = []
        for index, (name, (rows, best, thaw)) in enumerate(runs.items()):
            x, y = points(rows, field, x_field=x_field, scale=100 if field == "val/map" else 1)
            line = series_line(ax, x, y, index, lw=1.38, label=name)
            if ax is axes.flat[0]:
                handles.append(line)
            present.extend(y)
            lines.append((name, x, y))
            if field == "val/map" and best in x and np.isfinite(y[x.index(best)]):
                ax.scatter(best, y[x.index(best)], edgecolors=line.get_color(), marker="D", s=32,
                           facecolors="white", linewidths=1.2, zorder=7)
                has_best = True
            if thaw is not None and rows[0][x_field] <= thaw <= rows[-1][x_field]:
                ax.axvline(thaw, ls="--", lw=.9, color=line.get_color(), alpha=.55, zorder=1)
                has_thaw = True
        repeated[field] = mark_coincidence(ax, lines)
        if window:
            ax.axvspan(*window, color="#e2e8f0", zorder=0)
        if "loss" in field:
            loss_scale(ax, present)
        if "baseline · yolo" in title and field == "val/cls_loss":
            peak = max(present)
            epoch = x[y.index(peak)]
            ax.annotate(f"Epoch {epoch:g} · {peak:,.0f}", (epoch, peak), xytext=(12, -12), textcoords="offset points",
                        fontsize=8, arrowprops={"arrowstyle": "-", "color": INK})
        ax.set_title(label)
        ax.grid()
    active = len(fields)
    if common and len(axes.flat) > active:
        ax = axes.flat[active]
        step, internal, rescored = common
        ax.set_title(f"Best checkpoint · epoch {step}")
        bars = ax.barh([1, 0], np.array([internal, rescored])*100, color=COLORS[:2], height=.48)
        ax.bar_label(bars, fmt="%.3f%%", padding=4)
        ax.set(xlim=(0, 104), yticks=[1, 0], yticklabels=["Internal", "Common re-evaluation"],
               xlabel="COCO mAP (%)")
        ax.grid(axis="x")
        active += 1
    for ax in list(axes.flat)[active:]:
        ax.set_axis_off()
    unit = "Epoch" if x_field == "epoch" or not cascade else "Iteration"
    for ax in list(axes.flat)[:len(fields)]:
        ax.set_xlabel(unit)
        ax.tick_params(labelbottom=True)
    handles += [handle for enabled, handle in (
        (has_best, BEST), (has_thaw, THAW), (any(repeated.values()), EQUAL),
        (bool(window), Line2D([], [], color="#e2e8f0", lw=7, label="Diagnostic window · epochs 1–5")),
    ) if enabled]
    footer(fig, handles, min(5, len(handles)))
    save(fig, path)
    return repeated


def photo_font(size, bold=False):
    family = font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "regular")
    return ImageFont.truetype(font_manager.findfont(family), size)


def example(source, truth_image, groups, names, title, reason=None):
    """Use numbered callouts and a dedicated key to retain class, score and match identity."""
    with Image.open(BytesIO(source)) as raw:
        photo = raw.convert("RGB")
    if photo.size != (truth_image["width"], truth_image["height"]):
        raise ValueError(f"{truth_image['id']}: photo dimensions differ from pinned annotations")
    side = sorted(photo.size)[-1]
    scale = 544 / side
    photo = photo.resize(tuple(round(value * scale) for value in photo.size), Image.Resampling.LANCZOS)
    records = [(kind, row) for kind in ("tp", "fp", "fn") for row in groups[kind]]
    key_x = 38 + photo.width
    key_font = photo_font(19, True)
    title_font = photo_font(24, True)
    labels = [f"{kind.upper()} · {names[row['category_id']]}" for kind, row in records]
    label_width = max((key_font.getbbox(label)[2] for label in labels), default=0)
    width = max(photo.width + 420, 890, key_x + 44 + label_width + 16, 32 + title_font.getbbox(title)[2])
    height = max(photo.height + 132, len(records)*64 + 177)
    canvas = Image.new("RGB", (width, height), "white")
    canvas.paste(photo, (16, 62))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 13), title, font=title_font, fill=INK)
    draw.text((key_x, 64), f"Score ≥ {OPERATING_SCORE:.2f} · IoU ≥ {OPERATING_IOU:.2f}",
              font=photo_font(19, True), fill=INK)
    if reason:
        draw.text((key_x, 94), reason, font=photo_font(17), fill=INK)
    styles = {"tp": ("#137255", "#75f3be"), "fp": ("#af3445", "#ff8c9a"), "fn": ("#8b6206", "#ffe185")}
    used = []
    for index, (kind, row) in enumerate(records, 1):
        x, y, w, h = row["bbox"]
        rect = tuple(round(v) for v in (16+x*scale, 62+y*scale, 16+(x+w)*scale, 62+(y+h)*scale))
        dark, light = styles[kind]
        if kind == "tp":
            draw.rectangle(rect, outline="#111827", width=5)
            draw.rectangle(rect, outline=light, width=2)
        else:
            left, top, right, bottom = rect
            # Dashed FP and dotted FN preserve any coincident solid TP boundary.
            stride = 19 if kind == "fp" else 10
            for start in range(left, right, stride):
                for edge in (top, bottom):
                    draw.line((start, edge, min(start + stride//2, right), edge), fill=dark, width=5)
                    draw.line((start, edge, min(start + stride//2, right), edge), fill=light, width=2)
            for start in range(top, bottom, stride):
                for edge in (left, right):
                    draw.line((edge, start, edge, min(start + stride//2, bottom)), fill=dark, width=5)
                    draw.line((edge, start, edge, min(start + stride//2, bottom)), fill=light, width=2)
        used.append((rect, dark, index))
        yy = 124 + (index - 1)*64
        draw.rounded_rectangle((key_x, yy, key_x + 33, yy + 28), radius=5, fill=dark)
        draw.text((key_x + 16, yy + 14), str(index), font=photo_font(16, True), fill="white", anchor="mm")
        draw.text((key_x+44, yy-1), labels[index-1], font=key_font, fill=INK)
        detail = f"Prediction score {row['score']:.4f}" if "score" in row else "Ground truth · no prediction score"
        draw.text((key_x+44, yy+25), detail, font=photo_font(16), fill=INK)

    occupied = []
    for (left, top, right, bottom), color, index in used:
        anchor = (left, top)
        low_x, high_x = 35, photo.width - 3
        low_y, high_y = 81, photo.height + 43
        # Reserve each 32px badge before drawing a leader back to its box corner.
        candidates = {(min(max(px, low_x), high_x), min(max(py, low_y), high_y))
                      for px in (left, right) for py in (top-18, top+18, bottom+18, bottom-18)}
        candidates.update((px, py) for px in range(low_x, high_x+1, 35) for py in range(low_y, high_y+1, 35))
        available = (p for p in candidates if all(abs(p[0]-q[0]) >= 34 or abs(p[1]-q[1]) >= 34 for q in occupied))
        pos = min(available, key=lambda p: ((p[0]-left)**2 + (p[1]-top)**2, p))
        occupied.append(pos)
        draw.line((*anchor, *pos), fill="white", width=4)
        draw.line((*anchor, *pos), fill=color, width=2)
    for pos, (_, color, index) in zip(occupied, used):
        px, py = pos
        draw.rounded_rectangle((px-16, py-16, px+16, py+16), radius=7, fill=color, outline="white", width=2)
        draw.text(pos, str(index), font=photo_font(16, True), fill="white", anchor="mm")
    if not records:
        draw.text((key_x, 127), "No matches at the operating point", font=photo_font(16), fill=INK)
    for i, line in enumerate(CREDIT):
        draw.text((16, height-52+i*22), line, font=photo_font(15), fill=INK)
    return canvas


def save_photo(image, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)
