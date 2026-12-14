"""Reproduce the issue #5 visual derivatives on CPU from the archived exports."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from PIL import Image, ImageDraw

from scripts.baseline_data import REVISION
from scripts.exp009_followup.recipes import CONFIRMATION_ARMS

from . import comparisons as compare
from .plots import CREDIT, example, history, photo_font, pr_figure, save_photo
from .sources import (ROOT, assignment_ids, dataset, digest, experiment, exports, json_bytes, read_histories,
                      reference, score_export, table)
from .style import INK, configure, footer, loss_scale, mark_coincidence, save, series_line

PHASE = "phase-c"
FREEZE25 = "phase-c/s2028/freeze-25"
DIRECTORIES = {experiment(str(path.relative_to(ROOT))): path.relative_to(ROOT) / "results/analysis"
               for path in (ROOT / "experiments").glob("exp-*") if path.is_dir()}


def model(archive, member, metadata=None):
    if metadata and metadata.get("backend") in compare.MODELS:
        return metadata["backend"]
    exp = experiment(archive or member)
    return "cascade" if exp in {"005", "008"} or "exp005-" in member or "/cascade/" in member or (
        exp == "009" and ("-d-validation" in archive or member.startswith("cascade/"))
    ) else "yolo"


def run_id(archive, path):
    parts = PurePosixPath(path).parts
    if not archive:
        run = parts[3:-1]
        if run and run[-1] in {"training", "train", "evaluation"}:
            run = run[:-1]
        return "/".join(run) or "ensemble"
    if parts[0] == "jobs":
        scope = PurePosixPath(archive).name.removesuffix("-validation.tar.xz")
        return "/".join((scope, parts[1].removeprefix("eval-").removeprefix("train-"), parts[2]))
    return "test/" + parts[0]


def bucket(archive, path):
    exp = experiment(archive or path)
    if archive and "exp005-" in path:
        exp = "005"
    return "baseline" if exp == "baseline" else "exp-" + exp


def write_tsv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)


def aliases(archive, parent):
    yield parent + "/predictions.json"
    if parent.startswith("jobs/eval-exp00"):
        yield PurePosixPath(parent).parts[1].removeprefix("eval-")
    if "test-projection" in archive:
        yield f"exp-009-final-test/{parent}/predictions.json"


def evaluation_figures(out, packages, truth, render=True):
    hashes = {split: digest(json_bytes(records)) for split, records in truth.items()}
    cache = {}
    mapped = {}
    records = []
    targets = set()
    for arc, files in packages.items():
        for path in sorted(files):
            if not path.endswith("/predictions.json"):
                continue
            parent = path.rsplit("/", 1)[0]
            meta, metrics, curves, groups, prediction_hash, assignment_hash = score_export(
                files, parent, truth, hashes, cache
            )
            split = meta.get("split", "valid")
            name = run_id(arc, path)
            exp = bucket(arc, path)
            detector = model(arc, path, meta)
            id_name = "YOLOv10-S + Cascade R-CNN" if exp == "exp-003" else compare.MODELS[detector]
            kind = meta.get("checkpoint_kind")
            short_name = name.rsplit("/attempt-", 1)[0].split("/")[-1] if arc else name.replace("/", " · ")
            if arc and "validation" in arc:
                short_name = name.split("/")[0].removeprefix("exp009-").removeprefix("exp008-") + " · " + short_name
            title_parts = [exp if exp == "baseline" else exp.upper(), id_name, split, short_name]
            if exp != "exp-003":
                title_parts.append(kind or "archived checkpoint")
            title = " · ".join(title_parts)
            figure = Path(exp, "evaluation", name, "pr.png")
            curve_hash = digest(json_bytes(curves))
            if figure in targets:
                raise ValueError(f"{path}: duplicate derivative path {figure}")
            targets.add(figure)
            if render:
                pr_figure(out / figure, curves, metrics, title)
            if digest(json_bytes(assignment_ids(groups))) != assignment_hash:
                raise ValueError(f"{path}: presentation changed the TP/FP/FN assignments")
            if digest(json_bytes(curves)) != curve_hash:
                raise ValueError(f"{path}: presentation changed the PR arrays")
            for key in aliases(arc, parent):
                mapped[key] = (split, detector, groups, figure, reference(arc, path), title)
            op = metrics["operating_point"]
            records.append((reference(arc, path), split, prediction_hash, hashes[split],
                            "verified" if "coco_sha256" in meta else "not archived", metrics["map"],
                            curve_hash, assignment_hash, op["tp"], op["fp"], op["fn"],
                            figure.as_posix() if render else ""))
    write_tsv(out / "evaluations.tsv", ["predictions", "split", "predictions SHA-256", "COCO SHA-256",
                                      "archived COCO SHA-256", "mAP", "PR SHA-256", "assignments SHA-256",
                                      "TP", "FP", "FN", "figure"], records)
    print(f"{len(records)} evaluated exports · {len(cache)} unique split/prediction pairs", flush=True)
    return mapped


def prepare_histories(packages):
    histories = defaultdict(dict)
    thaw_steps = {row["arm"]: row["first_unfrozen_step"] for row in table(DIRECTORIES["008"] / "transicion.csv")}
    for arc, path, rows, status, thaw in read_histories(packages):
        exp = bucket(arc, path)
        name = run_id(arc, path)
        detector = model(arc, path)
        if exp == "exp-008":
            arm = name.split("/")[1]
            budget, frozen = map(int, re.fullmatch(r"e(\d+)-f(\d+)", arm).groups())
            if 0 < frozen < budget:
                thaw = int(thaw_steps[arm])
        histories[exp][name] = (rows, status["best_step"], thaw, detector, reference(arc, path))
    return histories


def core(run):
    return run[:3]


def epoch_history(run):
    rows, best, thaw = core(run)
    validation = [row for row in rows if "val/map" in row]
    stride = validation[0]["step"]
    if any(row["step"] != index * stride for index, row in enumerate(validation, 1)):
        raise ValueError("Validation steps are not equally spaced by epoch")
    epochs = {row["step"]: int(row["step"] / stride) for row in validation}
    selected = [dict(row, epoch=epochs[row["step"]]) for row in validation]
    return selected, epochs.get(best), epochs.get(thaw)


def show_histories(out, histories):
    index = []
    repeats = []
    for exp, runs in histories.items():
        for run, data in runs.items():
            rows, best, thaw, detector, source = data
            figure = Path(exp, "training", run, "history.png")
            fields = None
            if exp == "baseline" and detector == "cascade":
                fields = [("val/map", "Internal COCO mAP (%)"), ("total_loss", "Train total loss"), ("lr", "LR")]
                fields += [(f"{field}_stage{n}", f"{label} · stage {n}") for field, label in
                           (("loss_cls", "ROI classification"), ("loss_box_reg", "ROI regression")) for n in range(3)]
                fields += [("loss_rpn_cls", "RPN classification"), ("loss_rpn_loc", "RPN localization")]
            elif exp == "baseline" and detector == "yolo":
                fields = [("val/map", "Internal COCO mAP (%)"), ("lr/pg0", "Learning rate · group 0")]
                fields += [(f"{split}/{loss}_loss", f"{label} · {loss}") for split, label in
                           (("train", "Train"), ("val", "Validation")) for loss in ("box", "cls", "dfl")]
            common = None
            if exp == "exp-007" and run == FREEZE25:
                phase_root = ROOT / DIRECTORIES["007"].parent / PHASE
                internal = json.loads((phase_root / "s2028/freeze-25/train/status.json").read_bytes())
                reevaluation = json.loads((phase_root / "eval-c-s2028/freeze-25/metrics.json").read_bytes())
                common = (best, internal["best_validation_map"], reevaluation["map"])
            label = run.removesuffix("/attempt-01").removesuffix("/attempt-02").replace("/", " · ")
            history(out / figure, {label: (rows, best, thaw)},
                    f"{compare.MODELS[detector]} · {exp} · {label}",
                    cascade=detector == "cascade", fields=fields, common=common)
            index.append((source, figure.as_posix()))
    for exp in ("001", "002", "004", "005", "006", "007", "008"):
        groups = defaultdict(dict)
        for run, data in histories["exp-" + exp].items():
            rows, best, thaw, detector, _ = data
            if exp in ("001", "006"):
                key, label = detector, run.replace("/", " · ")
            elif exp == "002":
                key, label = detector, run.split("/")[-1]
            elif exp in ("004", "005"):
                key, label = detector, run.split("/")[-2].split("-")[-1].upper()
            elif exp == "008":
                label = run.split("/")[1]
                key = label[1:4].lstrip("0")
            else:
                phase, seed, label = run.split("/")
                key = f"{phase}-{seed}"
            groups[key][label] = (rows, best, thaw)
        if exp == "007":
            # Use the exact training sources referenced by phase C for reused arms.
            based = histories["exp-007"]
            for seed in ("s2026", "s2027", "s2028"):
                by_arm = groups[f"phase-c-{seed}"]
                for phase in ("phase-a", "phase-b"):
                    prefix = f"{phase}-{seed}"
                    for label, series in groups.get(prefix, {}).items():
                        by_arm.setdefault(label, series)
                if seed == "s2026":
                    by_arm.setdefault("control", core(based["phase-a/s2026/control"]))
        for key, runs in groups.items():
            cascade = key == "cascade" or exp == "008"
            figure = Path(f"exp-{exp}", f"history-{key}.png")
            same = history(out / figure, runs, f"EXP-{exp} · {key}", cascade=cascade,
                           window=(1, 5) if exp in ("001", "006") else None)
            for field, edges in same.items():
                repeats.extend((figure.as_posix(), field, start[0], end[0], start[1], end[1], ", ".join(names))
                               for (start, end), names in sorted(edges.items()))
    write_tsv(out / "histories.tsv", ["source", "figure"], index)
    write_tsv(out / "coincident-history-segments.tsv",
              ["figure", "metric", "start x", "end x", "start y", "end y", "series"], repeats)
    print(f"{len(index)} individual training histories", flush=True)
    phase = histories["exp-007"]
    summary = json.loads((ROOT / DIRECTORIES["007"] / "phase-c/summary.json").read_bytes())
    compare.freeze_duration(out / "exp-007/freeze-duration.png", summary)
    prefix = {}
    for seed, arms in summary["training"].items():
        prefix[seed] = {}
        for arm in [a for a in arms if a.startswith("freeze-")]:
            matches = [core(data) for name, data in phase.items() if name.endswith(f"/s{seed}/{arm}")]
            selected, *_ = matches
            prefix[seed][arm] = (selected[0][:5], None, None)
    frozen_prefix(out / "exp-007/frozen-prefix.png", prefix)


def frozen_prefix(path, prefix):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.9), layout="constrained", sharex=True, sharey="row")
    handles = []
    for row, (field, label, factor) in enumerate((
        ("val/map", "Internal COCO mAP (%)", 100), ("val/cls_loss", "Validation classification loss", 1),
    )):
        values = []
        for ax, (seed, runs) in zip(axes[row], prefix.items()):
            series = [(arm, [p["step"] for p in rows], [factor*p[field] for p in rows])
                      for arm, (rows, _, _) in runs.items()]
            first = series[0]
            identical = all((x, y) == first[1:] for _, x, y in series)
            for i, (name, x, y) in enumerate(series[:1] if identical else series):
                values.extend(y)
                line = series_line(ax, x, y, i, lw=1.5, marker="o", label=name if not identical else
                                   f"{len(series)} exactly coincident freeze durations")
                if row == 0 and not handles:
                    handles.append(line)
            if not identical:
                mark_coincidence(ax, series)
            ax.set(xticks=range(1, 6), title=f"Seed {seed}" if row == 0 else None)
            ax.grid()
        axes[row, 0].set_ylabel(label)
        if "loss" in field:
            loss_scale(axes[row, 0], values)
    footer(fig, handles, 1)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    fig.suptitle("EXP-007 C · Shared first five frozen epochs\nFreeze 5, 10, 15, 20, 25 and 30")
    save(fig, path)


def selected_runs(histories, phase):
    for name, run in histories.items():
        package, arm, _ = name.split("/")
        if package == phase:
            yield arm, run


def late_validation_losses(out, histories):
    fields = [("val/cls_loss", "Validation classification loss"), ("val/dfl_loss", "Validation DFL")]
    for exp in ("001", "002", "004"):
        runs = {}
        for run, data in histories[f"exp-{exp}"].items():
            rows, _, _, detector, _ = data
            if detector == "yolo":
                label = run.split("/")[1].removeprefix("exp004-").upper() if exp == "004" else (
                    run.replace("/yolo/", "/").replace("/", " · ")
                )
                runs[label] = ([row for row in rows if row["step"] > 5], None, None)
        history(out / f"exp-{exp}/late-validation-loss.png", runs,
                f"EXP-{exp} · YOLOv10-S validation loss · from epoch 6", fields=fields)


def campaign_comparisons(out, histories):
    late_validation_losses(out, histories)
    compare.class_effects(out, DIRECTORIES)
    exp008 = histories["exp-008"]
    compare.exp008_maps(out / "exp-008/map-by-budget.png", table(DIRECTORIES["008"] / "resumen.csv"))
    exp008 = {name.split("/")[1]: epoch_history(run) for name, run in exp008.items()}
    offsets = range(-1, 3)
    all_windows = {}
    for budget in (30, 100):
        windows = {}
        for row in table(DIRECTORIES["008"] / "diagnosticos/diagnostico_descongelacion.csv"):
            if int(row["budget"]) != budget:
                continue
            frozen = int(row["freeze"])
            group = {}
            for arm, label in ((row["arm"], "Temporary"), (f"e{budget:03d}-f{budget:03d}", "Permanent")):
                group[label] = ([dict(exp008[arm][0][frozen+offset-1], step=offset)
                                 for offset in offsets], None, None)
            windows[f"Freeze {frozen}"] = group
        all_windows[budget] = windows
    scores = [100 * row["val/map"] for windows in all_windows.values() for series in windows.values()
              for rows, _, _ in series.values() for row in rows]
    pad = (max(scores) - min(scores)) * .06
    for budget, windows in all_windows.items():
        compare.split_histories(out / f"exp-008/thaw-window-{budget}.png", windows,
                                f"EXP-008 · {budget} epochs · Temporary and permanent freezing",
                                window=offsets, map_limits=(min(scores)-pad, max(scores)+pad))

    exp009 = histories["exp-009"]
    a = dict(selected_runs(exp009, "exp009-a"))
    b = dict(selected_runs(exp009, "exp009-b"))
    for parts, title, mode, offsets in (
        (a, "EXP-009 A · Training and internal validation", "history-a", None),
        (a, "EXP-009 A · Internal validation around unfreezing", "thaw-window-a", range(-1, 4)),
    ):
        groups = defaultdict(dict)
        for arm, run in parts.items():
            frozen, recipe = arm.split("-")
            if offsets and run[2] is None:
                continue
            if offsets:
                last = run[2] - 1
                run = ([dict(row, step=offset) for offset, row in zip(offsets, run[0][last-2:last+3])], None, None)
            groups["Control" if recipe == "control" else "Affine + Mosaic"][f"Freeze {int(frozen[1:])}"] = core(run)
        compare.split_histories(out / f"exp-009/{mode}.png", groups, title, window=offsets, show_loss=offsets is None)

    directory = DIRECTORIES["009"]
    d = dict(selected_runs(exp009, "exp009-d"))
    for phase, stored in (("B", {**a, **b}), ("D", {"e100-f000": histories["exp-008"]["exp008/e100-f000/attempt-01"], **d})):
        rows = table(directory / f"{phase.lower()}/resumen.csv")
        runs = {r["seed"] if phase == "D" else r["arm"]: epoch_history(stored[r["arm"]]) for r in rows}
        fig, ax = plt.subplots(figsize=(11 if phase == "B" else 7.5, 4.1), layout="constrained")
        labels = [r["seed"] if phase == "D" else r["arm"].replace("-photo", "\n+ photometry") for r in rows]
        footer(fig, compare.map_bars(ax, rows, labels), 2)
        ax.set_title(f"EXP-009 {phase} · Common validation of best checkpoints")
        save(fig, out / f"exp-009/phase-{phase.lower()}-validation.png")
        history(out / f"exp-009/phase-{phase.lower()}-history.png", runs,
                f"EXP-009 {phase} · Internal training history by {'seed' if phase == 'D' else 'recipe'}",
                cascade=phase == "D", x_field="epoch",
                fields=[("val/map", "Internal COCO mAP (%)")])
    c = dict(selected_runs(exp009, "exp009-c"))
    recipes = {arm: {"2026": core({**a, **b}[source]), **{
        seed: core(c[f"{arm.lower()}-s{seed}"]) for seed in ("2027", "2028")
    }} for arm, source in CONFIRMATION_ARMS.items()}
    for selected in ("ABC", "DEF"):
        compare.split_histories(out / f"exp-009/phase-c-{selected.lower()}.png",
                                {f"Recipe {arm}": recipes[arm] for arm in selected},
                                "EXP-009 C · Internal validation by recipe and seed", map_limits=(0, 100))
    compare.final_validation(out / "exp-009", directory)
    compare.final_test(out / "exp-009", directory / "test")


def validated_manifest(packages, truth):
    manifests = [files["prepared-manifest.json"] for files in packages.values()
                 if "prepared-manifest.json" in files]
    if not manifests or len({digest(manifest) for manifest in manifests}) != 1:
        raise ValueError("Archived prepared dataset manifests are absent or differ")
    manifest = json.loads(manifests[0])
    if manifest["revision"] != REVISION or any(
        manifest["files"][f"coco/{split}.json"] != digest(json_bytes(rows)) for split, rows in truth.items()
    ):
        raise ValueError("The annotations differ from the pinned prepared dataset manifest")
    return manifest


def examples(out, data, truth, manifest, mapped):
    available = {split: {im["id"]: im for im in records["images"]} for split, records in truth.items()}
    names = {c["id"]: c["name"] for c in truth["train"]["categories"]}
    errors = {(r["backend"], int(r["image_id"])): r for r in table(
        DIRECTORIES["009"] / "test/errores_operativos.csv"
    )}
    reason = {"duplicado": "Duplicate detection", "confusion_de_clase": "Class confusion",
              "sin_solape_iou50": "No match at IoU 0.50", "omision": "Missed annotation"}
    index = []
    here = Path(__file__).parent
    with (here / "examples.tsv").open(encoding="utf-8", newline="") as stream:
        selections = list(csv.DictReader(stream, delimiter="\t"))
    for selected in selections:
        split, detector, groups, pr, source, _ = mapped[selected["evaluation"]]
        original = selected["original"]
        # The README uses scene 3 from the same raw export referenced by the following row.
        name = PurePosixPath(original).name if original.startswith("experiments/") else original.split("/")[-1]
        if original.startswith("docs/assets/"):
            name = "correct-3.jpg"
        ident = int(name.removesuffix(".jpg").split("-")[-1])
        info = available[split][ident]
        matches = groups[ident]
        observed = "/".join(str(len(matches[kind])) for kind in ("tp", "fp", "fn"))
        if observed != selected["tp/fp/fn"]:
            raise ValueError(f"{original}: expected TP/FP/FN {selected['tp/fp/fn']}, got {observed}")
        photo = (data / split / info["file_name"]).read_bytes()
        if digest(photo) != manifest["files"][f"images/{split}/{info['file_name']}"]:
            raise ValueError(f"{split} image {ident}: does not match the pinned photo")
        error = errors.get((detector, ident)) if split == "test" else None
        if error and not any(
            names[box["category_id"]] == error["detection_class"]
            and box["score"] == float(error["score"]) and box["bbox"] == json.loads(error["bbox_xywh"])
            for box in matches[error["event"]]
        ):
            raise ValueError(f"{original}: error box differs from the archived test diagnostics")
        derived = pr.parent / "examples" / name.replace(".jpg", ".png")
        if not (out / derived).exists():
            image = example(photo, info, matches, names, f"{compare.MODELS[detector]} · {split} image {ident}",
                            reason[error["reason"]] if error else None)
            save_photo(image, out / derived)
        index.append((original, source, ident, observed, derived.as_posix()))
    write_tsv(out / "photos.tsv", ["original", "predictions", "image ID", "TP/FP/FN", "figure"], index)
    test_errors = list(dict.fromkeys(row[-1] for row in index
                                    if "/evaluation/test/" in row[-1] and "/failure-" in row[-1]))
    for i, figure in enumerate(sorted(test_errors), 1):
        with Image.open(out / figure) as image:
            save_photo(image.copy(), out / f"exp-009/test-error-{i}.png")
    print(f"{len(index)} historical photo entries · {len(set(r[-1] for r in index))} unique derivatives", flush=True)


def preview(out):
    original = ROOT / DIRECTORIES["002"].parent / "preview.jpg"
    with Image.open(original) as source:
        # The historical three-column grid has eight rows and a central gutter at y=1198.
        for n, (top, bottom) in enumerate(((0, 1198), (1198, source.height)), 1):
            block = source.crop((0, top, source.width, bottom)).convert("RGB")
            header_height = 30 if n == 2 else 0
            canvas = Image.new("RGB", (block.width, block.height + header_height + 70), "white")
            if header_height:
                canvas.paste(source.crop((0, 0, source.width, header_height)), (0, 0))
            canvas.paste(block, (0, header_height))
            draw = ImageDraw.Draw(canvas)
            draw.text((16, block.height+header_height+4), f"Photometric recipe demonstration · block {n}/2",
                      font=photo_font(17, True), fill=INK)
            for i, line in enumerate(CREDIT):
                draw.text((16, block.height+header_height+27+i*18), line, font=photo_font(14), fill=INK)
            save_photo(canvas, out / f"exp-002/photometry-preview-{n}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Pinned source dataset with train, valid and test")
    parser.add_argument("--output", type=Path, required=True, help="New directory for figures and verification indexes")
    parser.add_argument("--verify-only", action="store_true", help="Replay every evaluation without writing images")
    parser.add_argument("--annotations-only", action="store_true", help="Skip photo-based derivatives")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    configure()
    raw, truth = dataset(args.dataset)
    packages = exports()
    manifest = validated_manifest(packages, truth)
    mapped = evaluation_figures(args.output, packages, truth, render=not args.verify_only)
    if not args.verify_only:
        histories = prepare_histories(packages)
        show_histories(args.output, histories)
        campaign_comparisons(args.output, histories)
        compare.eda(args.output / "eda/geometry.png", raw)
        if not args.annotations_only:
            examples(args.output, args.dataset, truth, manifest, mapped)
            preview(args.output)


if __name__ == "__main__":
    main()
