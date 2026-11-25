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
from xml.sax.saxutils import escape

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


def build_report(manifest_csv, image_root, result_dir, figure_dir, output_pdf, audit_path=None):
    """Build exactly five pages from audited data and frozen full-test results.

    Student identity fields remain blank, as requested. This function regenerates
    its figures, ensuring the notebook can reproduce every report table/visual.
    """
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image as RLImage
    from pypdf import PdfReader

    manifest, protocol, selection, summary = _inputs(manifest_csv, result_dir)
    paths = generate_figures(manifest_csv, image_root, result_dir, figure_dir)
    audit = _json(audit_path or Path(manifest_csv).parent / "data_audit.json")
    environment = _json(Path(result_dir) / "environment.json")
    selected = summary["selected_model"]
    selected_result = selection["models"][selected]
    selected_test = summary["models"][selected]
    counts = _class_counts(manifest, summary["class_names"])
    unique_test_rgb = len({row['pixel_sha256'] for row in manifest if row['partition'] == 'test'})
    repeated_test_rgb = summary['n_test'] - unique_test_rgb
    output_pdf = Path(output_pdf)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    width = A4[0] - 96
    navy, teal = colors.HexColor("#203047"), colors.HexColor("#197278")
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=10, leading=13.5,
                          textColor=navy, spaceAfter=7, alignment=TA_LEFT)
    heading = ParagraphStyle("heading", parent=body, fontName="Helvetica-Bold", fontSize=15,
                             leading=18, spaceBefore=5, spaceAfter=10)
    subhead = ParagraphStyle("subhead", parent=body, fontName="Helvetica-Bold", fontSize=11,
                             leading=14, textColor=teal, spaceBefore=5, spaceAfter=6)
    title = ParagraphStyle("title", parent=heading, fontSize=23, leading=27, spaceAfter=10)
    caption = ParagraphStyle("caption", parent=body, leading=12.5, textColor=colors.HexColor("#4e5e70"))
    cell = ParagraphStyle("cell", parent=body, fontSize=10, leading=12, spaceAfter=0)
    story = []

    def p(text, style=body):
        story.append(Paragraph(text, style))

    def table(headers, rows, widths):
        values = [[Paragraph(escape(str(value)), cell) for value in row] for row in [headers]+rows]
        item = Table(values, colWidths=widths, repeatRows=1, hAlign="LEFT")
        item.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eff2")),
                                  ("LINEBELOW", (0, 0), (-1, 0), 0.7, teal),
                                  ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                  ("TOPPADDING", (0, 0), (-1, -1), 6),
                                  ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                                  ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7f9")])]))
        story.append(item)
        story.append(Spacer(1, 9))

    def figure(key, max_height):
        with Image.open(paths[key]) as im:
            iw, ih = im.size
        scale = min(width/iw, max_height/ih)
        story.append(RLImage(paths[key], width=iw*scale, height=ih*scale, hAlign="CENTER"))

    def pct(value):
        return f"{100*value:.2f}"

    p("Plant disease recognition<br/>in the wild", title)
    p("AIP304 Coursework 2 | Option 1: CNN image classification", subhead)
    p("Student name(s): ____________________ &nbsp; Student ID(s): ____________________")
    p("1. Problem, context and data", heading)
    p("We classify a single RGB photograph into its host-disease category. Similar symptoms, small lesions and variable backgrounds make this a harder setting than uniform leaf photography. PlantSeg provides in-the-wild images with image labels and lesion masks [1, 2]; this Option 1 study uses only image-level labels. ResNet-18 supplies generic ImageNet features [3]. We compare a frozen feature extractor with controlled adaptations, following the distinction in the PyTorch transfer-learning tutorial [4].")
    p(f"The prescribed nine-host subset contains <b>{len(summary['class_names'])} classes</b>. Labels and the official train/validation/test assignments are read from v7 metadata. The audited manifest retains <b>{len(manifest):,} images</b>: {int(counts[:,0].sum()):,} training, {int(counts[:,1].sum()):,} validation and {int(counts[:,2].sum()):,} test. Potato and tomato late blight, for example, remain distinct host-disease classes.")
    table(["Table 1. Audit item", "Observed result"], [
        ["Original subset / retained", f"{audit['raw_subset_count']:,} / {audit['retained_count']:,}"],
        ["Unreadable / excluded images", f"{audit['unreadable_count']} / {audit['excluded_count']}"],
        ["Cross-partition exact-duplicate groups", audit['cross_partition_duplicate_group_count']],
        ["Conflicting-label duplicate groups", audit['conflicting_label_group_count']],
        ["Test filenames / unique RGB hashes", f"{summary['n_test']} / {unique_test_rgb}"],
    ], [width*0.68, width*0.32])
    figure("host_frequencies", 178)
    p("Figure 1. Retained samples by host and original partition; counts label host totals. The notebook retains the complete labelled class-frequency plot and exact per-class counts.", caption)
    story.append(PageBreak())

    p("2. Method and controlled comparisons", heading)
    p(f"Each model starts independently from <b>ResNet18_Weights.IMAGENET1K_V1</b> with the same seed ({protocol['seed']}) and fresh {len(summary['class_names'])}-way linear head. No PlantSeg- or PlantWild-trained weights are used. The stem and residual stages 1-3 are frozen; their batch-normalisation statistics stay fixed. Stage 4 is also frozen in the baseline, and trainable in the three variants.")
    table(["Table 2. Configuration", "Single change / reference"], [
        ["Majority", "Always predict the largest training class."],
        ["Frozen CNN", "Train only the linear head."],
        ["Fine-tuned", "Unfreeze stage 4; compare with frozen CNN."],
        ["Fine-tuned + weights", "Inverse-square-root frequency loss weights; compare with fine-tuned."],
        ["Fine-tuned + augmentation", "Horizontal flips and mild colour jitter; compare with fine-tuned."],
    ], [width*0.33, width*0.67])
    p(f"All CNNs receive {protocol['image_size']} x {protocol['image_size']} whole-frame RGB inputs with ImageNet mean/std normalisation. Resizing avoids cropping away symptoms, but can distort aspect ratio. Augmentation uses horizontal flip probability 0.5, brightness/contrast/saturation jitter 0.1 and hue jitter 0.02, on training images only. The loss is cross-entropy; class weights are computed from training counts and normalised to mean one.")
    p(f"The fixed budget is <b>{protocol['epochs']} epochs</b> per CNN, batch size {protocol['batch_size']}, {escape(protocol['optimizer'])}, head learning rate {protocol['head_lr']:g}, stage-4 rate {protocol['stage4_lr']:g}, and weight decay {protocol['weight_decay']:g}. There is no test-driven stopping. Each checkpoint maximises validation macro-F1, retaining the earliest epoch on ties. The final configuration uses the same validation criterion. Frozen stages may be cached as float32 features; augmented inputs are encoded afresh.")
    figure("learning_curves", 205)
    p("Figure 2. Training batch-mean loss (averaged by batch size) and validation macro-F1. Dots mark selected checkpoints. Weighted loss is not exact whole-epoch weighted cross-entropy and is not directly comparable with the unweighted curves; selection uses validation F1.", caption)
    story.append(PageBreak())

    p("3. Frozen evaluation and results", heading)
    p("All planned configurations and selected checkpoints were frozen before test inference. Validation/test transforms are deterministic, models use evaluation mode, and gradients are disabled. Macro-F1 averages class-wise F1 over the fixed class list with undefined values set to zero. Balanced accuracy averages recall over classes with test support. Neither filenames nor host metadata enter the model.")
    table(["Table 3. Model", "Val F1", "Test F1", "Accuracy", "Bal. acc."], [
        [NAMES[name] + (" *" if name == selected else ""),
         pct(selection['models'][name]['validation']['macro_f1']) if name in selection['models'] else "-",
         pct(summary['models'][name]['macro_f1']), pct(summary['models'][name]['accuracy']),
         pct(summary['models'][name]['balanced_accuracy'])] for name in ORDER
    ], [width*0.39]+[width*0.1525]*4)
    p(f"All metric entries are percentages; * marks the validation-selected model. Evaluation uses n={summary['n_test']:,} test images. The selected model is <b>{escape(NAMES[selected])}</b>, checkpoint epoch {selected_result['best_epoch']}, with validation macro-F1 {pct(selected_result['validation']['macro_f1'])}% and test macro-F1 {pct(selected_test['macro_f1'])}%. Selection did not use the best test score.")
    differences = _csv(Path(figure_dir)/"controlled_differences.csv")
    table(["Table 4. Controlled change", "Val F1 change", "Test F1 change"], [
        [NAMES[row['variant']] + " vs " + NAMES[row['reference']],
         f"{100*float(row['val_macro_f1_difference']):+.2f} pp",
         f"{100*float(row['test_macro_f1_difference']):+.2f} pp"] for row in differences
    ], [width*0.56, width*0.22, width*0.22])
    test_delta = {row['variant']: 100*float(row['test_macro_f1_difference']) for row in differences}
    val_delta = {row['variant']: 100*float(row['val_macro_f1_difference']) for row in differences}
    p(f"Fine-tuning changes test macro-F1 by <b>{test_delta['finetune']:+.2f} percentage points</b> relative to the frozen CNN. Adding class weights changes it by {test_delta['weighted']:+.2f} points, while augmentation changes it by {test_delta['augmented']:+.2f} points relative to unweighted fine-tuning. Augmentation's validation change is {val_delta['augmented']:+.2f} points. These measured effects are specific to this seed, split and budget; they are not significance tests.")
    highest_test = max(ORDER[1:], key=lambda name: summary['models'][name]['macro_f1'])
    if highest_test != selected:
        p(f"<b>Validation and test rankings differ.</b> {escape(NAMES[highest_test])} has the highest observed test macro-F1 ({pct(summary['models'][highest_test]['macro_f1'])}%), but its validation score ({pct(selection['models'][highest_test]['validation']['macro_f1'])}%) is below the selected model's {pct(selected_result['validation']['macro_f1'])}%. The final model remains {escape(NAMES[selected]).lower()}. This reversal exposes uncertainty from one validation split; switching after observing test scores would invalidate the selection protocol.")
    else:
        p("The validation-selected configuration also ranks first on test macro-F1. Agreement on this split does not establish that the ranking will persist across seeds or new datasets.")
    matrix = np.asarray(selected_test['confusion_matrix'])
    error_pairs = sorted(((int(matrix[i,j]), name, summary['class_names'][j])
                          for i, name in enumerate(summary['class_names']) for j in range(len(matrix))
                          if i != j and matrix[i,j] > 0), key=lambda x: (-x[0], x[1], x[2]))[:5]
    if error_pairs:
        table(["Table 5. True class", "Predicted class", "Count"],
              [[true, pred, n] for n,true,pred in error_pairs], [width*0.44, width*0.44, width*0.12])
    p("Table 5 lists the largest off-diagonal counts of the selected model. The notebook supplies the full confusion matrix (true classes on rows), class-wise precision, recall, F1 and support. Counts reflect both difficulty and class frequency; they do not isolate a biological cause of error.", caption)
    story.append(PageBreak())

    p("4. Inspecting successes and failures", heading)
    p(f"Figure 3 uses the frozen <b>{escape(NAMES[selected])}</b> test predictions. It selects up to two correct and two incorrect examples in image-identifier order, taking different hosts where available. These reproducible examples illustrate outcomes; they are not a random sample from which to estimate error frequency.")
    figure("prediction_gallery", 456)
    p("Figure 3. True and predicted host-disease labels and the maximum softmax score. Scores are uncalibrated model outputs, not verified probabilities of disease. Missing outcome groups, if any, are labelled explicitly. Images originate from PlantSeg v7 [1, 2]; the gallery manifest preserves their original identifiers.", caption)
    p("Interpreting the images", subhead)
    examples = _csv(Path(figure_dir)/"gallery_examples.csv")
    example_map = {row['image_id']: row for row in examples}
    apple_error = example_map.get('apple_black_rot_175.jpg')
    banana_error = example_map.get('banana_black_leaf_streak_banana black sigatoka (58).jpg')
    if apple_error and banana_error and apple_error['correct'] == '0' and banana_error['correct'] == '0':
        p(f"The grass-background apple image is labelled {escape(apple_error['true_class_name'])}, but predicted as {escape(apple_error['predicted_class_name'])} with score {float(apple_error['confidence']):.3f}: the error crosses host boundaries. The banana image includes large leaves and a building background; it is labelled {escape(banana_error['true_class_name'])} but predicted as {escape(banana_error['predicted_class_name'])} with score {float(banana_error['confidence']):.3f}. This is a high-confidence error within one host, demonstrating that a large softmax score need not imply correctness.")
        p("The successful examples are close views of fruit with prominent lesions. Background, viewpoint and lesion scale are plausible contributors to the contrasting errors, but no causal or localisation experiment was performed. Success also does not prove lesion-based attention. Original source watermarks remain visible and image identifiers are preserved for traceability.")
    else:
        p("The recorded examples expose specific successful and unsuccessful class decisions. Small lesions, background texture, illumination and symptom similarity may offer misleading cues, but those are hypotheses rather than established causes. No localisation or causal attribution experiment was performed. Success does not prove attention to a diseased region; the full matrix and per-class scores remain the quantitative error evidence.")
    story.append(PageBreak())

    p("5. Interpretation, reproducibility and disclosure", heading)
    p("Scope and limitations", subhead)
    p(f"This is a single-seed, {protocol['epochs']}-epoch comparison on one supplied split, not evidence of statistical significance or diagnostic reliability. Continuing validation gains at the epoch limit leave convergence unresolved. The closed-set model cannot reject unseen diseases or healthy plants. Within-partition duplicates are retained: {summary['n_test']} test filenames contain {unique_test_rgb} unique decoded RGB hashes ({repeated_test_rgb} repeated copies), so samples are not all independent scenes. Resized, cropped or recompressed near-duplicates remain unresolved. Whole-frame resizing can alter shape and dilute small symptoms.")
    p("Reproduction", subhead)
    total_training = sum(v['training_seconds'] for v in selection['models'].values())
    total_cache = sum(v['cache_seconds'] for v in selection['models'].values())
    hardware = environment.get('hardware', environment['platform'])
    p(f"Recorded environment: {escape(hardware)}; Python {escape(environment['python'])}, PyTorch {escape(environment['torch'])}, torchvision {escape(environment['torchvision'])}, device {escape(environment['device'])}. Recorded training/validation time totals {total_training/60:.1f} minutes; feature-cache preparation totals {total_cache/60:.1f} minutes separately. These exclude download, audit and final testing. The notebook includes full training and a separately labelled short demonstration. Seeds are fixed; identical floating-point results across devices are not guaranteed.")
    p("The v7 archive is verified against MD5 9358a66dff88cdd15c4fe009763c40a3. A frozen manifest and recorded protocol/checkpoint hashes link inputs, selected models and results. Cross-partition identical copies retain their original test partition preferentially, then validation, then training; conflicting-label groups are excluded. No image is reassigned. All report figures and tables regenerate from notebook outputs.")
    p("References", subhead)
    for reference in [
        "[1] Wei, T. et al. (2025). A Large-Scale In-the-wild Dataset for Plant Disease Segmentation, v7. Zenodo. doi:10.5281/zenodo.17719108.",
        "[2] Wei, T. et al. (2026). A Large-Scale In-the-wild Dataset for Plant Disease Segmentation. Scientific Data 13, 205. doi:10.1038/s41597-025-06513-4.",
        "[3] He, K., Zhang, X., Ren, S. & Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR, 770-778. doi:10.1109/CVPR.2016.90.",
        "[4] Chilamkurthy, S. (2025, Jan 27). Transfer Learning for Computer Vision Tutorial. PyTorch. docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html.",
    ]:
        p(escape(reference))
    p("AI use and contributions", subhead)
    p("OpenAI Codex (GPT-6-based agent) assisted code, experiment orchestration, literature lookup, analysis, visualisation and report drafting. Outputs were checked through dataset checksums, protocol/manifest hashes, numerical tests, executed experiments and report rendering. The human author remains responsible for understanding and verifying the submitted work. No synthetic experiment results are reported.")
    p("Member name / ID: ____________________<br/>Implementation, experiments, analysis, writing and demonstration contributions: ____________________")

    def page_decoration(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#dce4e8"))
        canvas.line(48, 39, A4[0]-48, 39)
        canvas.setFont("Helvetica", 10)
        canvas.setFillColor(colors.HexColor("#637386"))
        canvas.drawString(48, 24, "AIP304 CW2 | Option 1")
        canvas.drawRightString(A4[0]-48, 24, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(output_pdf), pagesize=A4, rightMargin=48, leftMargin=48,
                            topMargin=42, bottomMargin=51, title="Plant disease recognition in the wild",
                            author="", subject="AIP304 Coursework 2 - Option 1")
    doc.build(story, onFirstPage=page_decoration, onLaterPages=page_decoration)
    pages = len(PdfReader(output_pdf).pages)
    if pages != 5:
        raise RuntimeError(f"Report layout produced {pages} pages instead of five; inspect and correct before submission")
    return output_pdf
