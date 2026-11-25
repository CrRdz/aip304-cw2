"""Regenerate coursework figures and a five-page report from measured outputs.

The full class-frequency and confusion plots accompany the notebook. The report
uses readable summaries and never substitutes demonstration results for a full
experiment. No model selection takes place in this module.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps


NAMES = {"majority": "Majority", "frozen": "Frozen CNN", "finetune": "Fine-tuned",
         "weighted": "Fine-tuned + weights", "augmented": "Fine-tuned + augmentation"}
ORDER = list(NAMES)
COLOURS = {"frozen": "#64748b", "finetune": "#197278", "weighted": "#d88c33",
           "augmented": "#9a548b"}


def _json(path):
    return json.loads(Path(path).read_text())


def _csv(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def _save_table(path, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _inputs(manifest_csv, result_dir):
    folder = Path(result_dir)
    manifest = _csv(manifest_csv)
    protocol, selection, summary = [_json(folder / name) for name in
                                   ("protocol.json", "selection.json", "test_summary.json")]
    if any(value.get("mode") != "full" for value in (protocol, selection, summary)):
        raise ValueError("Coursework evidence requires full experiment results, not demo mode")
    manifest_sha = hashlib.sha256(Path(manifest_csv).read_bytes()).hexdigest()
    if manifest_sha != summary["manifest_sha256"] or manifest_sha != protocol["manifest_sha256"]:
        raise ValueError("Report manifest differs from the evaluated manifest")
    if summary["selected_model"] != selection["selected_model"]:
        raise ValueError("Test summary and validation selection disagree")
    if set(summary["models"]) != set(ORDER):
        raise ValueError("Expected the majority baseline and all four preplanned CNN models")
    if int(summary["n_test"]) != sum(row["partition"] == "test" for row in manifest):
        raise ValueError("Test sample count differs from the manifest")
    return manifest, protocol, selection, summary


def _class_counts(manifest, class_names):
    counts = np.zeros((len(class_names), 3), dtype=int)
    for row in manifest:
        counts[int(row["class_id"]), ("train", "val", "test").index(row["partition"])] += 1
    return counts


def _finish(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)


def generate_figures(manifest_csv, image_root, result_dir, figure_dir):
    """Create every report table/figure plus the full class-level notebook plots."""
    manifest, protocol, selection, summary = _inputs(manifest_csv, result_dir)
    folder, output, root = Path(result_dir), Path(figure_dir), Path(image_root)
    output.mkdir(parents=True, exist_ok=True)
    classes = summary["class_names"]
    selected = summary["selected_model"]
    counts = _class_counts(manifest, classes)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "savefig.facecolor": "white"})
    paths = {}
    # This full plot is intentionally large; the report uses a nine-host summary.
    fig, ax = plt.subplots(figsize=(12, max(10, len(classes)*0.31)))
    left = np.zeros(len(classes))
    for i, (partition, colour) in enumerate(zip(("train", "val", "test"),
                                               ("#197278", "#d8ae52", "#8296ab"))):
        ax.barh(np.arange(len(classes)), counts[:, i], left=left, label=partition, color=colour)
        left += counts[:, i]
    for i, total in enumerate(left):
        ax.text(total + 2, i, str(int(total)), va="center", fontsize=10)
    ax.set_yticks(np.arange(len(classes)), labels=classes)
    ax.invert_yaxis()
    ax.set_xlabel("Retained images (official partitions)")
    ax.set_title(f"Class frequencies after audit: {len(classes)} classes, n={len(manifest):,}")
    ax.legend(frameon=False)
    ax.set_xlim(0, left.max()*1.13)
    fig.tight_layout()
    paths["class_frequencies"] = _finish(fig, output / "class_frequencies.png")
    _save_table(output / "class_frequencies.csv", [
        {"class_id": i, "class_name": name, "train": int(counts[i, 0]),
         "val": int(counts[i, 1]), "test": int(counts[i, 2])}
        for i, name in enumerate(classes)])

    hosts = sorted({row["host"] for row in manifest})
    host_counts = np.array([[sum(row["host"] == host and row["partition"] == part for row in manifest)
                            for part in ("train", "val", "test")] for host in hosts])
    fig, ax = plt.subplots(figsize=(7.0, 2.65))
    left = np.zeros(len(hosts))
    for i, (part, colour) in enumerate(zip(("Train", "Validation", "Test"),
                                          ("#197278", "#d8ae52", "#8296ab"))):
        ax.barh(hosts, host_counts[:, i], left=left, label=part, color=colour)
        left += host_counts[:, i]
    for i, value in enumerate(left):
        ax.text(value+3, i, str(int(value)), va="center", fontsize=10)
    ax.set_xlim(0, left.max()*1.14)
    ax.set_xlabel("Retained images")
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    fig.tight_layout()
    paths["host_frequencies"] = _finish(fig, output / "host_frequencies.png")
    _save_table(output / "host_frequencies.csv", [{"host": h, "train": int(v[0]),
                "val": int(v[1]), "test": int(v[2])} for h, v in zip(hosts, host_counts)])

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4))
    for name in ORDER[1:]:
        result = selection["models"][name]
        history = result["history"]
        x = [row["epoch"] for row in history]
        axes[0].plot(x, [row["train_loss"] for row in history], label=NAMES[name], color=COLOURS[name])
        axes[1].plot(x, [row["val_macro_f1"] for row in history], color=COLOURS[name])
        best = next(row for row in history if row["epoch"] == result["best_epoch"])
        axes[1].scatter([best["epoch"]], [best["val_macro_f1"]], color=COLOURS[name], marker="o", s=42)
    axes[0].set_ylabel("Mean batch optimisation loss")
    axes[1].set_ylabel("Validation macro-F1")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_xticks(range(1, protocol["epochs"]+1))
        ax.grid(alpha=0.18)
    axes[1].set_ylim(0, 1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.19, 1, 1))
    paths["learning_curves"] = _finish(fig, output / "learning_curves.png")

    cm = np.asarray(summary["models"][selected]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(16, 14))
    rendered = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), labels=classes, rotation=90, fontsize=10)
    ax.set_yticks(range(len(classes)), labels=classes, fontsize=10)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"{NAMES[selected]}: all test classes (n={summary['n_test']:,})")
    fig.colorbar(rendered, ax=ax, label="Image count", shrink=0.7)
    fig.tight_layout()
    paths["confusion_matrix"] = _finish(fig, output / "confusion_matrix.png")
    _save_table(output / "confusion_matrix.csv", [
        {"true_class": name, **{other: int(cm[i, j]) for j, other in enumerate(classes)}}
        for i, name in enumerate(classes)])
    pairs = sorted(((int(cm[i, j]), classes[i], classes[j]) for i in range(len(classes))
                    for j in range(len(classes)) if i != j and cm[i, j] > 0),
                   key=lambda item: (-item[0], item[1], item[2]))
    if pairs:
        _save_table(output / "confusion_pairs.csv", [{"true_class": true, "predicted_class": pred,
                    "count": n} for n, true, pred in pairs])

    comparison = []
    for name in ORDER:
        metrics = summary["models"][name]
        training = selection["models"].get(name)
        comparison.append({"model": name, "selected": int(name == selected),
                           "val_macro_f1": training["validation"]["macro_f1"] if training else "",
                           "test_macro_f1": metrics["macro_f1"], "test_accuracy": metrics["accuracy"],
                           "test_balanced_accuracy": metrics["balanced_accuracy"],
                           "best_epoch": training["best_epoch"] if training else "",
                           "training_seconds": training["training_seconds"] if training else 0,
                           "cache_seconds": training["cache_seconds"] if training else 0})
    _save_table(output / "model_comparison.csv", comparison)
    differences = []
    for reference, variant in [("frozen", "finetune"), ("finetune", "weighted"), ("finetune", "augmented")]:
        differences.append({"reference": reference, "variant": variant,
                            "val_macro_f1_difference": selection["models"][variant]["validation"]["macro_f1"]-selection["models"][reference]["validation"]["macro_f1"],
                            "test_macro_f1_difference": summary["models"][variant]["macro_f1"]-summary["models"][reference]["macro_f1"]})
    _save_table(output / "controlled_differences.csv", differences)

    predictions = _csv(folder / selected / "test_predictions.csv")
    if len(predictions) != summary["n_test"]:
        raise ValueError("Incomplete prediction gallery source")
    # Predetermined, reproducible examples, rather than choosing flattering scores.
    examples = []
    host_by_id = {row["image_id"]: row["host"] for row in manifest}
    for correct in ("1", "0"):
        candidates = sorted((row for row in predictions if row["correct"] == correct), key=lambda row: row["image_id"])
        group, seen_hosts = [], set()
        for row in candidates:
            host = host_by_id[row["image_id"]]
            if host not in seen_hosts:
                group.append(row)
                seen_hosts.add(host)
            if len(group) == 2:
                break
        if len(group) < 2:
            group.extend(row for row in candidates if row not in group)
        examples.extend(group[:2])
    if examples:
        _save_table(output / "gallery_examples.csv", examples)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.7))
    for ax, row in zip(axes.flat, examples):
        with Image.open(root / row["path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            ax.imshow(image)
        outcome = "Correct" if row["correct"] == "1" else "Error"
        label = (outcome + "\nTrue: " + row["true_class_name"] + "\nPred: " + row["predicted_class_name"]
                 + f"\nSoftmax score: {float(row['confidence']):.3f}")
        wrapped = "\n".join(textwrap.fill(line, 34) for line in label.splitlines())
        ax.set_xlabel(wrapped, fontsize=11, color="#164e52" if outcome == "Correct" else "#963b31")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in list(axes.flat)[len(examples):]:
        ax.text(0.5, 0.5, "No example in this outcome group", ha="center", va="center")
        ax.set_axis_off()
    fig.tight_layout(h_pad=2.0, w_pad=1.5)
    paths["prediction_gallery"] = _finish(fig, output / "prediction_gallery.png")
    paths["comparison_csv"] = str(output / "model_comparison.csv")
    paths["differences_csv"] = str(output / "controlled_differences.csv")
    (output / "figure_manifest.json").write_text(json.dumps(paths, indent=2) + "\n")
    return paths


def _tex(value):
    """Escape literal values; only reviewed template syntax is executable TeX."""
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(char, char) for char in str(value))


def build_report(manifest_csv, image_root, result_dir, figure_dir, output_pdf,
                 audit_path=None, *, compile_pdf=True):
    """Regenerate measured LaTeX inputs and optionally compile the report.

    Author-editable prose lives in reports/latex/main.tex, with BibTeX references.
    No experiment is rerun or selected here. With no TeX installed, callers can
    export the complete source folder using compile_pdf=False.
    """
    import shutil
    import subprocess
    from pypdf import PdfReader

    manifest, protocol, selection, summary = _inputs(manifest_csv, result_dir)
    paths = generate_figures(manifest_csv, image_root, result_dir, figure_dir)
    audit = _json(audit_path or Path(manifest_csv).parent / "data_audit.json")
    environment = _json(Path(result_dir) / "environment.json")
    selected = summary["selected_model"]
    selected_result = selection["models"][selected]
    counts = _class_counts(manifest, summary["class_names"])
    unique_test = len({row["pixel_sha256"] for row in manifest if row["partition"] == "test"})
    output_pdf = Path(output_pdf)
    source = output_pdf.parent / "latex"
    for name in ["main.tex", "references.bib"]:
        if not (source / name).is_file():
            raise FileNotFoundError(f"Missing report source: {source / name}. Restore the bundled LaTeX template.")
    (source / "generated").mkdir(parents=True, exist_ok=True)
    (source / "figures").mkdir(exist_ok=True)
    for key in ["host_frequencies", "learning_curves", "prediction_gallery"]:
        shutil.copy2(paths[key], source / "figures" / f"{key}.png")

    differences = _csv(Path(figure_dir) / "controlled_differences.csv")
    test_delta = {row["variant"]: 100 * float(row["test_macro_f1_difference"]) for row in differences}
    val_delta = {row["variant"]: 100 * float(row["val_macro_f1_difference"]) for row in differences}
    highest = max(ORDER[1:], key=lambda name: summary["models"][name]["macro_f1"])
    pct = lambda value: f"{100 * value:.2f}"
    values = {
        "ClassCount": len(summary["class_names"]), "RawSubsetCount": f"{audit['raw_subset_count']:,}",
        "RetainedCount": f"{len(manifest):,}", "TrainCount": f"{int(counts[:, 0].sum()):,}",
        "ValCount": int(counts[:, 1].sum()), "TestCount": summary["n_test"],
        "UnreadableCount": audit["unreadable_count"], "ExcludedCount": audit["excluded_count"],
        "CrossDuplicateGroups": audit["cross_partition_duplicate_group_count"],
        "ConflictDuplicateGroups": audit["conflicting_label_group_count"],
        "UniqueTestCount": unique_test, "RepeatedTestCount": summary["n_test"] - unique_test,
        "Seed": protocol["seed"], "Epochs": protocol["epochs"], "BatchSize": protocol["batch_size"],
        "ImageSize": protocol["image_size"], "Optimizer": protocol["optimizer"],
        "HeadLR": f"{protocol['head_lr']:g}", "StageLR": f"{protocol['stage4_lr']:g}",
        "WeightDecay": f"{protocol['weight_decay']:g}", "SelectedModel": NAMES[selected],
        "SelectedEpoch": selected_result["best_epoch"],
        "SelectedValFOne": pct(selected_result["validation"]["macro_f1"]),
        "SelectedTestFOne": pct(summary["models"][selected]["macro_f1"]),
        "FineTuneTestDelta": f"{test_delta['finetune']:+.2f}",
        "WeightedTestDelta": f"{test_delta['weighted']:+.2f}",
        "AugmentedTestDelta": f"{test_delta['augmented']:+.2f}",
        "AugmentedValDelta": f"{val_delta['augmented']:+.2f}",
        "HighestTestModel": NAMES[highest], "HighestTestFOne": pct(summary["models"][highest]["macro_f1"]),
        "HighestTestValFOne": pct(selection["models"][highest]["validation"]["macro_f1"]),
        "Hardware": environment.get("hardware", environment["platform"]),
        "PythonVersion": environment["python"], "TorchVersion": environment["torch"],
        "TorchvisionVersion": environment["torchvision"], "Device": environment["device"],
        "TrainingMinutes": f"{sum(v['training_seconds'] for v in selection['models'].values()) / 60:.1f}",
        "CacheMinutes": f"{sum(v['cache_seconds'] for v in selection['models'].values()) / 60:.1f}",
    }
    lines = ["% Generated from frozen experiment records. Do not edit measured values by hand."]
    for key, value in values.items():
        lines.append("\\newcommand{\\" + key + "}{" + _tex(value) + "}")

    def table_macro(name, rows):
        content = "\n".join(" & ".join(_tex(value) for value in row) + r" \\" for row in rows)
        lines.append("\\newcommand{\\" + name + "}{%\n" + content + "\n}")

    table_macro("ResultsTableRows", [
        [NAMES[name] + (" *" if name == selected else ""),
         pct(selection["models"][name]["validation"]["macro_f1"]) if name in selection["models"] else "--",
         pct(summary["models"][name]["macro_f1"]), pct(summary["models"][name]["accuracy"]),
         pct(summary["models"][name]["balanced_accuracy"])] for name in ORDER])
    table_macro("DifferenceTableRows", [
        [NAMES[row["variant"]] + " vs " + NAMES[row["reference"]],
         f"{100 * float(row['val_macro_f1_difference']):+.2f} pp",
         f"{100 * float(row['test_macro_f1_difference']):+.2f} pp"] for row in differences])
    matrix = np.asarray(summary["models"][selected]["confusion_matrix"])
    pairs = sorted(((int(matrix[i, j]), name, summary["class_names"][j])
                    for i, name in enumerate(summary["class_names"]) for j in range(len(matrix))
                    if i != j and matrix[i, j] > 0), key=lambda x: (-x[0], x[1], x[2]))[:5]
    table_macro("ConfusionTableRows", [[true, pred, n] for n, true, pred in pairs])
    examples = {row["image_id"]: row for row in _csv(Path(figure_dir) / "gallery_examples.csv")}
    apple = examples.get("apple_black_rot_175.jpg")
    banana = examples.get("banana_black_leaf_streak_banana black sigatoka (58).jpg")
    if apple and banana and apple["correct"] == "0" and banana["correct"] == "0":
        interpretation = (
            f"The grass-background apple image is labelled {apple['true_class_name']}, but predicted as "
            f"{apple['predicted_class_name']} with score {float(apple['confidence']):.3f}: the error crosses host "
            f"boundaries. The banana image includes large leaves and a building background; it is labelled "
            f"{banana['true_class_name']} but predicted as {banana['predicted_class_name']} with score "
            f"{float(banana['confidence']):.3f}. This high-confidence error within one host demonstrates "
            "that a large softmax score need not imply correctness.")
    else:
        interpretation = ("The gallery records specific correct and incorrect decisions. Background, viewpoint, "
                          "lesion size and similar symptoms are possible sources of error, but their causal roles "
                          "were not tested. The confusion matrix remains the quantitative error evidence.")
    lines.append(r"\newcommand{\GalleryInterpretation}{" + _tex(interpretation) + "}")
    if highest != selected:
        ranking = (
            f"{NAMES[highest]} has the highest observed test macro-F1 ({pct(summary['models'][highest]['macro_f1'])}%), "
            f"but its validation score ({pct(selection['models'][highest]['validation']['macro_f1'])}%) is below "
            f"the selected model's {pct(selected_result['validation']['macro_f1'])}%. The final model remains "
            f"{NAMES[selected].lower()}. This reversal exposes uncertainty from one validation split; switching "
            "after observing test scores would invalidate the selection protocol.")
    else:
        ranking = ("The validation-selected model also ranks first on test macro-F1. Agreement on this split "
                   "does not establish that the ranking persists across seeds or datasets.")
    lines.append(r"\newcommand{\RankingInterpretation}{" + _tex(ranking) + "}")
    (source / "generated/results.tex").write_text("\n".join(lines) + "\n")
    (source / "generated/provenance.json").write_text(json.dumps({
        "manifest_sha256": summary["manifest_sha256"], "selected_model": selected,
        "result_sources": {name: hashlib.sha256((Path(result_dir) / name).read_bytes()).hexdigest()
                           for name in ["protocol.json", "selection.json", "test_summary.json", "environment.json"]}
    }, indent=2) + "\n")
    if not compile_pdf:
        return source / "main.tex"
    pdflatex, bibtex = shutil.which("pdflatex"), shutil.which("bibtex")
    if not pdflatex or not bibtex:
        raise RuntimeError("LaTeX sources are ready in reports/latex. Install pdfLaTeX and BibTeX, "
                           "or use compile_pdf=False and compile main.tex in Overleaf.")
    build = source / "build"
    build.mkdir(exist_ok=True)
    for name in ["main.tex", "references.bib"]:
        shutil.copy2(source / name, build / name)
    for name in ["generated", "figures"]:
        shutil.copytree(source / name, build / name, dirs_exist_ok=True)
    latex_cmd = [pdflatex, "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    transcript = []
    for command in [latex_cmd, [bibtex, "main"], latex_cmd, latex_cmd]:
        result = subprocess.run(command, cwd=build, capture_output=True, text=True, timeout=120)
        transcript.append(result.stdout + result.stderr)
        (build / "compile-output.log").write_text("\n".join(transcript))
        if result.returncode:
            raise RuntimeError(f"LaTeX compilation failed; inspect {build / 'compile-output.log'}\n"
                               + (result.stdout + result.stderr)[-2500:])
    pages = len(PdfReader(build / "main.pdf").pages)
    if pages > 5:
        raise RuntimeError(f"LaTeX report has {pages} pages; the coursework limit is five.")
    shutil.copy2(build / "main.pdf", output_pdf)
    return output_pdf
