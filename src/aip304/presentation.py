"""Regenerate coursework figures, diagnostic tables, and the LaTeX report from measured outputs.

All data-derived visualisations and summary tables are computed directly from frozen
experiment artefacts without rerunning training or altering model selection.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps


NAMES = {
    "majority": "Majority",
    "frozen": "Frozen CNN",
    "finetune": "Fine-tuned",
    "weighted": "Fine-tuned + weights",
    "augmented": "Fine-tuned + augmentation",
}
SHORT_NAMES = {
    "majority": "Majority",
    "frozen": "Frozen CNN",
    "finetune": "Fine-tuned",
    "weighted": "+ Weights",
    "augmented": "+ Augmentation",
}
ORDER = list(NAMES)
COLOURS = {
    "frozen": "#64748B",
    "finetune": "#0D9488",
    "weighted": "#D97706",
    "augmented": "#9D174D",
}
PARTITION_COLOURS = {
    "train": "#1E4E79",
    "val": "#E09F3E",
    "test": "#7A9CC6",
}
INK = "#0F172A"
MUTED = "#475569"
GRID_COLOR = "#E2E8F0"
SPINE_COLOR = "#94A3B8"
CARD_BG = "#F8FAFC"

FIGURE_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": SPINE_COLOR,
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 9.0,
    "grid.color": GRID_COLOR,
    "grid.linewidth": 0.7,
    "grid.linestyle": "--",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "editorial_teal_navy",
    ["#F8FAFC", "#DBEAFE", "#93C5FD", "#3B82F6", "#1D4ED8", "#1E3A8A"],
)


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
    protocol, selection, summary = [
        _json(folder / name) for name in ("protocol.json", "selection.json", "test_summary.json")
    ]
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


def _finish(fig, path, dpi=300):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white", pad_inches=0.06)
    plt.close(fig)
    return str(path)


def _short_class(name: str, max_len: int = 28) -> str:
    replacements = {
        "wheat bacterial leaf streak (black chaff)": "wheat bact. streak",
        "tomato yellow leaf curl virus": "tomato YLCV",
        "zucchini yellow mosaic virus": "zucchini YMV",
        "soybean frog eye leaf spot": "soybean frogeye spot",
        "corn northern leaf blight": "corn N. leaf blight",
        "banana cordana leaf spot": "banana cordana spot",
        "banana black leaf streak": "banana black streak",
        "tomato bacterial leaf spot": "tomato bacterial spot",
        "tomato septoria leaf spot": "tomato septoria spot",
        "citrus greening disease": "citrus greening",
        "soybean bacterial blight": "soybean bact. blight",
    }
    short = replacements.get(name, name)
    return short if len(short) <= max_len else short[: max_len - 1] + "."


def _spearman_corr(x, y) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    def _avg_ranks(arr):
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty(len(arr), dtype=float)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return ranks

    rx, ry = _avg_ranks(x), _avg_ranks(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def _macro_f1_subset(y_true, y_pred, num_classes: int) -> float:
    truth = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    cm = np.bincount(num_classes * truth + pred, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(num_classes), where=(support + predicted) > 0)
    return float(f1.mean())


def _support_strata(train_counts: np.ndarray):
    q25, q75 = np.quantile(train_counts, [0.25, 0.75])
    m_rare = train_counts <= q25
    m_mid = (train_counts > q25) & (train_counts < q75)
    m_comm = train_counts >= q75
    return [
        ("Rare", f"Rare ({int(train_counts[m_rare].min())}–{int(train_counts[m_rare].max())})", m_rare),
        ("Medium", f"Medium ({int(train_counts[m_mid].min())}–{int(train_counts[m_mid].max())})", m_mid),
        ("Common", f"Common ({int(train_counts[m_comm].min())}–{int(train_counts[m_comm].max())})", m_comm),
    ]


def _compute_sensitivity_audit(manifest, image_root, result_dir, num_classes: int):
    """Run deterministic perceptual DCT-hash + RGB MAD near-duplicate & URL-overlap sensitivity checks."""
    root = Path(image_root)
    folder = Path(result_dir)
    n = 32
    k = np.arange(8)[:, None]
    idx = np.arange(n)[None, :]
    dct_basis = np.cos(np.pi * (2 * idx + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    dct_basis[0] /= np.sqrt(2.0)

    def _fingerprint(rel_path):
        with Image.open(root / rel_path) as source:
            img = ImageOps.exif_transpose(source).convert("RGB").resize((32, 32), Image.Resampling.LANCZOS)
            rgb = np.asarray(img, dtype=np.float32)
            gray = np.asarray(img.convert("L"), dtype=np.float32)
            coeff = (dct_basis @ gray @ dct_basis.T).ravel()
            phash = (coeff > np.median(coeff)).astype(np.uint8)
            return rgb, phash

    with ThreadPoolExecutor(max_workers=8) as pool:
        fingerprints = list(pool.map(_fingerprint, [row["path"] for row in manifest]))

    thumbs = np.stack([item[0] for item in fingerprints])
    hashes = np.stack([item[1] for item in fingerprints])
    parts = np.array([row["partition"] for row in manifest])
    cids = np.array([int(row["class_id"]) for row in manifest])
    iids = [row["image_id"] for row in manifest]

    def _cross_hits(p1: str, p2: str):
        i1 = np.where(parts == p1)[0]
        i2 = np.where(parts == p2)[0]
        h1, h2 = hashes[i1].astype(np.int32), hashes[i2].astype(np.int32)
        dist = h1.sum(1, keepdims=True) + h2.sum(1, keepdims=True).T - 2 * (h1 @ h2.T)
        aa, bb = np.where(dist <= 6)
        hits = []
        for a, b in zip(aa, bb):
            u, v = i1[a], i2[b]
            mad = float(np.abs(thumbs[u] - thumbs[v]).mean())
            if mad <= 5.0:
                hits.append((u, v, cids[u] != cids[v]))
        return hits

    tr_te = _cross_hits("train", "test")
    va_te = _cross_hits("val", "test")
    tr_va = _cross_hits("train", "val")
    test_match_tr = {iids[v] for _, v, _ in tr_te}
    test_match_any = test_match_tr | {iids[v] for _, v, _ in va_te}
    test_conflict_tr = {iids[v] for _, v, diff in tr_te if diff}

    train_urls = {
        str(row.get("source_url", "")).strip()
        for row in manifest
        if row["partition"] == "train" and str(row.get("source_url", "")).strip().startswith(("http://", "https://"))
    }
    test_url_overlap = {
        row["image_id"]
        for row in manifest
        if row["partition"] == "test" and str(row.get("source_url", "")).strip() in train_urls
    }

    subsets = [
        ("Official test split", set()),
        ("Excl. near-duplicates", test_match_any),
        ("Excl. shared train URL", test_url_overlap),
    ]
    rows = []
    for label, excluded_ids in subsets:
        entry = {"cohort": label, "n_test": sum(row["partition"] == "test" and row["image_id"] not in excluded_ids for row in manifest)}
        for name in ORDER:
            preds = _csv(folder / name / "test_predictions.csv")
            kept = [row for row in preds if row["image_id"] not in excluded_ids]
            entry[name] = _macro_f1_subset(
                [int(r["true_class_id"]) for r in kept],
                [int(r["predicted_class_id"]) for r in kept],
                num_classes,
            )
        rows.append(entry)

    meta = {
        "train_test_pairs": len(tr_te),
        "val_test_pairs": len(va_te),
        "train_val_pairs": len(tr_va),
        "unique_test_match_train": len(test_match_tr),
        "unique_test_match_any": len(test_match_any),
        "unique_test_conflict_train": len(test_conflict_tr),
        "unique_val_match_train": len({iids[v] for _, v, _ in tr_va}),
        "unique_test_url_overlap": len(test_url_overlap),
        "cohorts": rows,
    }
    return meta


def _letterbox_image(image: Image.Image, target_w: int = 360, target_h: int = 270, bg=(241, 245, 249)):
    """Place an uncropped RGB photograph cleanly inside a uniform frame without removing lesions."""
    canvas = Image.new("RGB", (target_w, target_h), bg)
    fitted = ImageOps.contain(image, (target_w, target_h), method=Image.Resampling.LANCZOS)
    offset = ((target_w - fitted.width) // 2, (target_h - fitted.height) // 2)
    canvas.paste(fitted, offset)
    return canvas


def plot_class_frequencies(classes, counts):
    """Full 43-class stacked horizontal bar chart for the notebook."""
    order = np.argsort(-counts.sum(axis=1))
    sorted_classes = [classes[i] for i in order]
    sorted_counts = counts[order]
    fig, ax = plt.subplots(figsize=(10.5, max(9.5, len(classes) * 0.28)))
    left = np.zeros(len(classes))
    for i, (part, label) in enumerate((("train", "Train"), ("val", "Validation"), ("test", "Test"))):
        ax.barh(
            np.arange(len(classes)),
            sorted_counts[:, i],
            left=left,
            height=0.72,
            label=label,
            color=PARTITION_COLOURS[part],
            edgecolor="white",
            linewidth=0.4,
        )
        left += sorted_counts[:, i]
    for i, total in enumerate(left):
        ax.text(total + 3, i, f"{int(total)}", va="center", fontsize=8.3, color=INK, fontweight="medium")
    ax.set_yticks(np.arange(len(classes)), labels=sorted_classes, fontsize=8.5)
    ax.invert_yaxis()
    ax.xaxis.grid(True, alpha=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("Retained images (official PlantSeg v7 partitions)")
    ax.set_title(
        f"43 Host–Disease Classes Ranked by Total Support (n = {int(counts.sum()):,}; train ratio 11.8×)",
        loc="left",
        pad=10,
    )
    ax.legend(loc="lower right", ncol=3, fontsize=9)
    ax.set_xlim(0, left.max() * 1.12)
    fig.tight_layout()
    return fig


def plot_host_frequencies(hosts, host_counts, class_per_host=None):
    """Sorted 9-host stacked horizontal bar chart."""
    totals = host_counts.sum(axis=1)
    order = np.argsort(-totals)
    hosts_s = [hosts[i] for i in order]
    counts_s = host_counts[order]
    totals_s = totals[order]
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    left = np.zeros(len(hosts_s))
    for i, (part, label) in enumerate((("train", "Train"), ("val", "Validation"), ("test", "Test"))):
        ax.barh(
            np.arange(len(hosts_s)),
            counts_s[:, i],
            left=left,
            height=0.66,
            label=label,
            color=PARTITION_COLOURS[part],
            edgecolor="white",
            linewidth=0.5,
        )
        left += counts_s[:, i]
    labels = [
        f"{h.capitalize()} ({class_per_host[h]} cls)" if class_per_host else h.capitalize()
        for h in hosts_s
    ]
    ax.set_yticks(np.arange(len(hosts_s)), labels=labels)
    ax.invert_yaxis()
    for i, total in enumerate(totals_s):
        ax.text(total + 14, i, f"{int(total):,}", va="center", fontsize=8.8, color=INK, fontweight="bold")
    ax.set_xlim(0, totals_s.max() * 1.16)
    ax.xaxis.grid(True, alpha=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("Retained images")
    ax.legend(loc="lower right", ncol=1, fontsize=8.8)
    fig.tight_layout()
    return fig


def plot_dataset_overview(manifest, classes, counts, image_root):
    """Figure 1: Representative field training gallery + host composition + 43-class long-tail profile."""
    root = Path(image_root)
    fig = plt.figure(figsize=(10.8, 4.65))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.05], wspace=0.22)

    # Panel (a): 3x3 representative field training images (first per host in manifest order)
    train_rows = [r for r in manifest if r["partition"] == "train"]
    first_by_host = {}
    for row in train_rows:
        if row["host"] not in first_by_host:
            first_by_host[row["host"]] = row
    rep_rows = [first_by_host[h] for h in sorted(first_by_host)]

    left_gs = GridSpecFromSubplotSpec(3, 3, subplot_spec=outer[0], hspace=0.10, wspace=0.06)
    for idx, row in enumerate(rep_rows):
        ax = fig.add_subplot(left_gs[idx // 3, idx % 3])
        with Image.open(root / row["path"]) as src:
            img = ImageOps.exif_transpose(src).convert("RGB")
            w, h = img.size
            framed = _letterbox_image(img, 360, 255, bg=(241, 245, 249))
            ax.imshow(framed)
        # Sleek dark bottom translucent caption strip
        caption = _short_class(row["class_name"], max_len=24)
        ax.text(
            0.03,
            0.04,
            f"{caption}\n{w}×{h} px",
            transform=ax.transAxes,
            fontsize=6.7,
            color="white",
            fontweight="medium",
            va="bottom",
            ha="left",
            linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.12", facecolor="#0F172A", alpha=0.78, edgecolor="none"),
        )
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#CBD5E1")
            spine.set_linewidth(0.7)
        ax.set_xticks([])
        ax.set_yticks([])
        if idx == 0:
            ax.set_title("(a) Representative training images (one per host, uncropped)", loc="left", fontsize=9.8, pad=6)

    # Right column: (b) Host totals & (c) 43-class training support profile
    right_gs = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.15, 1.0], hspace=0.44)

    # Panel (b): Sorted 9-host stacked bars
    ax_b = fig.add_subplot(right_gs[0])
    hosts = sorted({row["host"] for row in manifest})
    cls_per_host = {h: len({row["class_name"] for row in manifest if row["host"] == h}) for h in hosts}
    host_mat = np.array(
        [[sum(r["host"] == h and r["partition"] == p for r in manifest) for p in ("train", "val", "test")] for h in hosts]
    )
    order = np.argsort(-host_mat.sum(axis=1))
    hosts_s = [hosts[i] for i in order]
    mat_s = host_mat[order]
    left_acc = np.zeros(len(hosts_s))
    for i, (part, label) in enumerate((("train", "Train (2,906)"), ("val", "Val (460)"), ("test", "Test (853)"))):
        ax_b.barh(
            np.arange(len(hosts_s)),
            mat_s[:, i],
            left=left_acc,
            height=0.68,
            label=label,
            color=PARTITION_COLOURS[part],
            edgecolor="white",
            linewidth=0.45,
        )
        left_acc += mat_s[:, i]
    ax_b.set_yticks(
        np.arange(len(hosts_s)),
        labels=[f"{h.capitalize()} ({cls_per_host[h]})" for h in hosts_s],
        fontsize=8.3,
    )
    ax_b.invert_yaxis()
    for i, total in enumerate(left_acc):
        ax_b.text(total + 15, i, f"{int(total):,}", va="center", fontsize=8.0, color=INK, fontweight="bold")
    ax_b.set_xlim(0, left_acc.max() * 1.17)
    ax_b.xaxis.grid(True, alpha=0.75)
    ax_b.set_axisbelow(True)
    ax_b.set_xlabel("Retained images (host label shows class count)", fontsize=8.5, labelpad=2)
    ax_b.set_title("(b) Retained images by host and official split", loc="left", fontsize=9.8, pad=6)
    ax_b.legend(loc="lower right", fontsize=7.8, handlelength=1.2, borderaxespad=0.2)

    # Panel (c): 43-class training-support long-tail profile
    ax_c = fig.add_subplot(right_gs[1])
    train_c = counts[:, 0]
    rank_order = np.argsort(-train_c)
    ranked_vals = train_c[rank_order]
    q25, med, q75 = np.quantile(train_c, [0.25, 0.5, 0.75])
    min_comm = int(train_c[train_c >= q75].min())
    max_rare = int(train_c[train_c <= q25].max())
    bar_colors = [
        "#1E4E79" if v >= q75 else ("#60A5FA" if v > q25 else "#E09F3E") for v in ranked_vals
    ]
    x = np.arange(1, len(ranked_vals) + 1)
    ax_c.bar(x, ranked_vals, width=0.78, color=bar_colors, edgecolor="none")
    ax_c.axhline(med, color=MUTED, linestyle="--", linewidth=0.9)
    ax_c.text(43.2, med + 5, f"Median = {int(med)}", ha="right", va="bottom", fontsize=7.6, color=MUTED, fontweight="bold")

    # Annotate top & bottom extremes cleanly without touching legend
    ax_c.annotate(
        f"citrus canker\n(n={int(ranked_vals[0])})",
        xy=(1.2, ranked_vals[0]),
        xytext=(7.5, ranked_vals[0] - 25),
        fontsize=7.5,
        fontweight="bold",
        color="#1E4E79",
        arrowprops=dict(arrowstyle="->", color="#1E4E79", lw=0.85, connectionstyle="arc3,rad=-0.10"),
    )
    ax_c.annotate(
        f"banana cordana spot\n(n={int(ranked_vals[-1])}, 11.8× smaller)",
        xy=(43, ranked_vals[-1] + 2),
        xytext=(15.5, 114),
        fontsize=7.4,
        fontweight="bold",
        color="#B45309",
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.85, connectionstyle="arc3,rad=0.14"),
    )
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#1E4E79", label=f"Common ≥{min_comm} (11)"),
        Patch(facecolor="#60A5FA", label="Middle 50% (21)"),
        Patch(facecolor="#E09F3E", label=f"Rare ≤{max_rare} (11)"),
    ]
    ax_c.legend(handles=handles, loc="upper right", fontsize=7.1, ncol=1, handlelength=1.0,
                labelspacing=0.32, borderpad=0.35, frameon=True,
                facecolor="white", edgecolor="#E2E8F0", framealpha=0.95)
    ax_c.set_xlim(0.2, 43.8)
    ax_c.set_ylim(0, ranked_vals.max() * 1.15)
    ax_c.set_xticks([1, 11, 22, 33, 43])
    ax_c.yaxis.grid(True, alpha=0.75)
    ax_c.set_axisbelow(True)
    ax_c.set_xlabel("Class rank (43 host–disease classes)", fontsize=8.5, labelpad=2)
    ax_c.set_ylabel("Train images", fontsize=8.5)
    ax_c.set_title("(c) 43-class training support imbalance (11.8× ratio)", loc="left", fontsize=9.8, pad=6)

    return fig


def plot_learning_curves(comparisons, epochs):
    """Figure 2: 3-panel optimisation dynamics (train loss, unweighted val loss, val macro-F1)."""
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.25))
    plt.subplots_adjust(wspace=0.28, top=0.80, bottom=0.16)

    styles = {
        "frozen": dict(ls="--", lw=1.8, marker="s", ms=4.2, zorder=2),
        "finetune": dict(ls="-", lw=2.0, marker="o", ms=4.0, zorder=3),
        "weighted": dict(ls="-.", lw=1.9, marker="^", ms=4.3, zorder=3),
        "augmented": dict(ls="-", lw=2.4, marker="D", ms=4.4, zorder=4),
    }

    for name in ORDER[1:]:
        result = comparisons[name]
        history = result["history"]
        x = [row["epoch"] for row in history]
        tr_loss = [row["train_loss"] for row in history]
        val_loss = [row["val_loss"] for row in history]
        val_f1 = [100 * row["val_macro_f1"] for row in history]
        st = styles[name]
        color = COLOURS[name]

        axes[0].plot(x, tr_loss, label=NAMES[name], color=color, linestyle=st["ls"], linewidth=st["lw"],
                     marker=st["marker"], markersize=st["ms"], markerfacecolor="white", markeredgewidth=1.2, zorder=st["zorder"])
        axes[1].plot(x, val_loss, color=color, linestyle=st["ls"], linewidth=st["lw"],
                     marker=st["marker"], markersize=st["ms"], markerfacecolor="white", markeredgewidth=1.2, zorder=st["zorder"])
        axes[2].plot(x, val_f1, color=color, linestyle=st["ls"], linewidth=st["lw"],
                     marker=st["marker"], markersize=st["ms"], markerfacecolor="white", markeredgewidth=1.2, zorder=st["zorder"])

        best = next(row for row in history if row["epoch"] == result["best_epoch"])
        axes[2].scatter(
            [best["epoch"]], [100 * best["val_macro_f1"]],
            color=color, edgecolor="white", linewidth=1.3, s=68, zorder=6,
        )

    # Panel (a) formatting & clean non-overlapping annotation
    axes[0].set_title("(a) Training optimisation loss", loc="left", fontsize=9.8, pad=8)
    axes[0].set_ylabel("Mean batch loss")
    axes[0].set_ylim(-0.08, 3.05)
    if epochs >= 6:
        ft_ep5_acc = 100 * comparisons["finetune"]["history"][4]["train_accuracy"]
        axes[0].annotate(
            f"Stage-4 memorisation\n({ft_ep5_acc:.1f}% acc by ep 5)",
            xy=(5.2, 0.06), xytext=(4.2, 0.43),
            fontsize=7.3, color="#0F766E", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#99F6E4", alpha=0.95, lw=0.8),
            arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.85),
        )

    # Panel (b) formatting & clean annotation in open upper-right whitespace
    aug_hist = comparisons["augmented"]["history"]
    min_vl_row = min(aug_hist, key=lambda r: r["val_loss"])
    axes[1].set_title("(b) Validation loss (unweighted CE)", loc="left", fontsize=9.8, pad=8)
    axes[1].set_ylabel("Cross-entropy loss")
    axes[1].set_ylim(0.75, 2.30)
    if epochs >= 6:
        axes[1].annotate(
            f"Lowest val loss\n({min_vl_row['val_loss']:.3f} at ep {min_vl_row['epoch']})",
            xy=(min_vl_row["epoch"], min_vl_row["val_loss"] + 0.025), xytext=(4.6, 1.82),
            ha="center", fontsize=7.4, color=COLOURS["augmented"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FDF2F8", edgecolor="#FBCFE8", alpha=0.96, lw=0.8),
            arrowprops=dict(arrowstyle="->", color=COLOURS["augmented"], lw=0.85),
        )

    # Panel (c) formatting & zero-crossing checkpoint callouts
    axes[2].set_title("(c) Validation macro-F1 (%)", loc="left", fontsize=9.8, pad=8)
    axes[2].set_ylabel("Macro-F1 (%)")
    axes[2].set_ylim(24, 78) if epochs >= 6 else axes[2].set_ylim(0, 100)
    if epochs >= 6:
        wt_ep1_lift = 100 * (comparisons["weighted"]["history"][0]["val_macro_f1"]
                             - comparisons["finetune"]["history"][0]["val_macro_f1"])
        aug_best = next(r for r in aug_hist if r["epoch"] == comparisons["augmented"]["best_epoch"])
        ft_ep = comparisons["finetune"]["best_epoch"]
        wt_ep = comparisons["weighted"]["best_epoch"]
        axes[2].annotate(
            f"Early weight lift\n({wt_ep1_lift:+.1f} pp at ep 1)",
            xy=(1.05, 100 * comparisons["weighted"]["history"][0]["val_macro_f1"] + 0.8),
            xytext=(2.45, 70.5),
            ha="center", fontsize=7.3, color="#B45309", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFBEB", edgecolor="#FDE68A", alpha=0.95, lw=0.8),
            arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.85, connectionstyle="arc3,rad=0.14"),
        )
        axes[2].annotate(
            f"Aug. selected\n{100 * aug_best['val_macro_f1']:.2f}% (ep {aug_best['epoch']})",
            xy=(aug_best["epoch"], 100 * aug_best["val_macro_f1"] + 0.7), xytext=(6.25, 73.2),
            ha="center", fontsize=7.4, color=COLOURS["augmented"], fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=COLOURS["augmented"], lw=0.85, connectionstyle="arc3,rad=-0.10"),
        )
        peak_note = f"FT & Weighted\npeak at ep {ft_ep}" if ft_ep == wt_ep else f"FT ep {ft_ep}, Wt ep {wt_ep}"
        ft_best_f1 = 100 * comparisons["finetune"]["validation"]["macro_f1"]
        axes[2].annotate(
            peak_note,
            xy=(ft_ep, ft_best_f1 - 0.7), xytext=(5.5, 57.5),
            ha="center", fontsize=7.3, color=MUTED,
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8),
        )

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_xticks(range(1, epochs + 1))
        ax.set_xlim(0.7, epochs + 0.35)
        ax.grid(True, alpha=0.8)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.99),
        ncol=4, frameon=False, fontsize=9.0, handlelength=2.2, columnspacing=1.6,
    )
    return fig


def plot_support_and_hosts(per_class_by_model, train_counts, selected_preds, manifest):
    """Figure 3: (a) Test macro-F1 across training-support quartiles; (b) Host vs exact accuracy."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.9, 4.0), gridspec_kw={"width_ratios": [1.06, 1.0], "wspace": 0.42})
    fig.subplots_adjust(top=0.75, bottom=0.16)

    # Panel (a): Stratified Test Macro-F1 by training-support quartile
    strata = _support_strata(train_counts)
    models = ORDER[1:]
    x = np.arange(len(strata))
    width = 0.19
    offsets = (np.arange(len(models)) - 1.5) * width

    vals = {}
    for m_idx, name in enumerate(models):
        f1 = np.array([float(r["f1"]) for r in per_class_by_model[name]])
        means = [100 * float(f1[mask].mean()) for _, _, mask in strata]
        vals[name] = means
        bars = ax_a.bar(
            x + offsets[m_idx], means, width=width * 0.92,
            label=NAMES[name], color=COLOURS[name], edgecolor="white", linewidth=0.5, zorder=3,
        )
        for bx, val in zip(bars, means):
            ax_a.text(
                bx.get_x() + bx.get_width() / 2, val + 0.9, f"{val:.1f}",
                ha="center", va="bottom", fontsize=7.0,
                fontweight="bold" if name == "augmented" else "normal",
                color=COLOURS[name] if name == "augmented" else MUTED,
            )

    rare_aug = vals["augmented"][0]
    rare_ft = vals["finetune"][0]
    rare_wt = vals["weighted"][0]
    ax_a.annotate(
        f"+{rare_aug - rare_ft:.2f} pp vs FT\n(weights: {rare_wt - rare_ft:+.2f} pp)",
        xy=(offsets[3], rare_aug + 3.6),
        xytext=(0.35, 81.5),
        ha="center",
        fontsize=7.7,
        fontweight="bold",
        color=COLOURS["augmented"],
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FDF2F8", edgecolor="#FBCFE8", lw=0.85),
        arrowprops=dict(arrowstyle="->", color=COLOURS["augmented"], lw=0.9, connectionstyle="arc3,rad=0.12"),
    )

    ax_a.set_xticks(x, [f"{label}\n(k={int(mask.sum())} cls)" for _, label, mask in strata], fontsize=8.4)
    ax_a.set_ylim(38, 90)
    ax_a.set_ylabel("Mean test class F1 (%)")
    ax_a.yaxis.grid(True, alpha=0.8)
    ax_a.set_axisbelow(True)
    ax_a.set_title("(a) Test F1 by training-support stratum", loc="left", fontsize=9.8, pad=36)
    ax_a.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, fontsize=7.7,
                handlelength=1.2, columnspacing=1.0, borderaxespad=0.0)

    # Panel (b): Per-host Host Accuracy vs Exact Disease Accuracy dumbbell chart
    host_by_cid = {int(r["class_id"]): r["host"] for r in manifest}
    hosts = sorted(set(host_by_cid.values()))
    host_stats = []
    for h in hosts:
        h_preds = [r for r in selected_preds if host_by_cid[int(r["true_class_id"])] == h]
        n_h = len(h_preds)
        exact_acc = 100 * sum(int(r["correct"]) for r in h_preds) / n_h
        host_acc = 100 * sum(host_by_cid[int(r["predicted_class_id"])] == h for r in h_preds) / n_h
        errs = [r for r in h_preds if int(r["correct"]) == 0]
        within_err = sum(host_by_cid[int(r["predicted_class_id"])] == h for r in errs)
        k_cls = len({int(r["class_id"]) for r in manifest if r["host"] == h})
        host_stats.append(dict(host=h, n=n_h, k=k_cls, exact_acc=exact_acc, host_acc=host_acc,
                               within_err=within_err, tot_err=len(errs)))
    host_stats.sort(key=lambda d: -d["exact_acc"])

    y = np.arange(len(host_stats))
    for i, st in enumerate(host_stats):
        ax_b.plot([st["exact_acc"], st["host_acc"]], [i, i], color="#CBD5E1", linewidth=3.2, solid_capstyle="round", zorder=2)
        ax_b.scatter([st["exact_acc"]], [i], color=COLOURS["augmented"], s=58, zorder=4,
                     label="Exact class accuracy" if i == 0 else None)
        ax_b.scatter([st["host_acc"]], [i], color="#1E4E79", marker="D", s=46, zorder=4,
                     label="Host-level accuracy" if i == 0 else None)
        gap = st["host_acc"] - st["exact_acc"]
        ax_b.text(
            st["host_acc"] + 1.5, i,
            f"Δ={gap:.1f} pp ({st['within_err']}/{st['tot_err']} within)",
            va="center", ha="left", fontsize=7.5, color=MUTED,
        )

    ax_b.set_yticks(y, [f"{d['host'].capitalize()} (n={d['n']}, {d['k']} cls)" for d in host_stats], fontsize=8.3)
    ax_b.invert_yaxis()
    ax_b.set_xlim(50, 128)
    ax_b.set_xticks([50, 60, 70, 80, 90, 100])
    ax_b.xaxis.grid(True, alpha=0.8)
    ax_b.set_axisbelow(True)
    ax_b.set_xlabel("Accuracy on test split (%)")
    ax_b.set_title("(b) Host vs. exact disease accuracy (selected model)", loc="left", fontsize=9.8, pad=36)
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.04), ncol=2, fontsize=7.9,
                handletextpad=0.35, columnspacing=1.1, borderaxespad=0.0)

    return fig, host_stats


def plot_confusion_matrix(cm, classes, selected, n_test):
    """Full 43x43 row-normalised confusion heatmap with host divider lines (for the notebook)."""
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0) * 100
    fig, ax = plt.subplots(figsize=(15.5, 13.8))
    im = ax.imshow(norm, cmap=HEATMAP_CMAP, vmin=0, vmax=100)
    hosts = [name.split()[0] for name in classes]
    for i in range(1, len(hosts)):
        if hosts[i] != hosts[i - 1]:
            ax.axhline(i - 0.5, color="#475569", linewidth=0.9, alpha=0.7)
            ax.axvline(i - 0.5, color="#475569", linewidth=0.9, alpha=0.7)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] > 0:
                ax.text(
                    j, i, str(int(cm[i, j])),
                    ha="center", va="center", fontsize=6.5,
                    color="white" if norm[i, j] >= 55 else INK,
                    fontweight="bold" if i == j else "normal",
                )
    ax.set_xticks(range(len(classes)), labels=classes, rotation=90, fontsize=8.5)
    ax.set_yticks(range(len(classes)), labels=classes, fontsize=8.5)
    ax.set_xlabel("Predicted class", fontsize=10.5)
    ax.set_ylabel("True class", fontsize=10.5)
    ax.set_title(f"{NAMES[selected]}: full 43-class test confusion matrix (n={n_test:,}; colour = row recall %)", loc="left", fontsize=11.5, pad=10)
    cbar = fig.colorbar(im, ax=ax, shrink=0.72, pad=0.02)
    cbar.set_label("Row percentage (%)", fontsize=9.5)
    fig.tight_layout()
    return fig


def plot_confusion_focus(cm, classes, selected_preds, manifest):
    """Figure 4: (a) 9x9 Host-level confusion heatmap; (b) 10-class high-error disease sub-matrix."""
    fig = plt.figure(figsize=(11.8, 4.55))
    ax_a = fig.add_axes([0.095, 0.20, 0.325, 0.71])
    ax_b = fig.add_axes([0.595, 0.20, 0.325, 0.71])
    cax = fig.add_axes([0.935, 0.20, 0.015, 0.71])

    # Panel (a): 9x9 Host confusion matrix
    host_by_cid = {int(r["class_id"]): r["host"] for r in manifest}
    hosts = sorted(set(host_by_cid.values()))
    h_idx = {h: i for i, h in enumerate(hosts)}
    hcm = np.zeros((len(hosts), len(hosts)), dtype=int)
    for r in selected_preds:
        hcm[h_idx[host_by_cid[int(r["true_class_id"])]], h_idx[host_by_cid[int(r["predicted_class_id"])]]] += 1
    h_pct = 100.0 * hcm / hcm.sum(axis=1, keepdims=True)

    im_a = ax_a.imshow(h_pct, cmap=HEATMAP_CMAP, vmin=0, vmax=100)
    for i in range(len(hosts)):
        for j in range(len(hosts)):
            val = hcm[i, j]
            if val > 0:
                txt = f"{val}\n({h_pct[i, j]:.0f}%)" if i == j else f"{val}"
                ax_a.text(
                    j, i, txt,
                    ha="center", va="center",
                    fontsize=6.9 if i == j else 7.6,
                    fontweight="bold" if (i == j or val >= 4) else "normal",
                    color="white" if h_pct[i, j] >= 52 else (COLOURS["augmented"] if (i != j and val >= 4) else INK),
                )
    ax_a.set_xticks(range(len(hosts)), [h.capitalize() for h in hosts], rotation=38, ha="right", fontsize=8.3)
    ax_a.set_yticks(range(len(hosts)), [f"{h.capitalize()} ({hcm[i].sum()})" for i, h in enumerate(hosts)], fontsize=8.3)
    ax_a.set_xlabel("Predicted host", fontsize=8.8)
    ax_a.set_ylabel("True host (test n)", fontsize=8.8)
    host_acc_pct = 100.0 * float(np.trace(hcm)) / max(int(hcm.sum()), 1)
    ax_a.set_title(f"(a) 9-host confusion ({host_acc_pct:.1f}% host acc.)", loc="left", fontsize=9.8, pad=8)
    for spine in ax_a.spines.values():
        spine.set_visible(True)
        spine.set_color("#CBD5E1")

    # Panel (b): Top 10 highest-error classes (sorted by host for clean block structure)
    fn = cm.sum(axis=1) - np.diag(cm)
    fp = cm.sum(axis=0) - np.diag(cm)
    tot_err = fn + fp
    top10 = sorted(np.argsort(-tot_err)[:10].tolist())
    sub = cm[np.ix_(top10, top10)]
    sub_row_tot = cm[top10].sum(axis=1, keepdims=True)
    sub_pct = 100.0 * sub / np.maximum(sub_row_tot, 1)
    short_labels = [_short_class(classes[i], max_len=21) for i in top10]

    im_b = ax_b.imshow(sub_pct, cmap=HEATMAP_CMAP, vmin=0, vmax=100)
    sub_hosts = [classes[i].split()[0] for i in top10]
    for i in range(1, len(sub_hosts)):
        if sub_hosts[i] != sub_hosts[i - 1]:
            ax_b.axhline(i - 0.5, color="#334155", linewidth=1.15)
            ax_b.axvline(i - 0.5, color="#334155", linewidth=1.15)
    for i in range(len(top10)):
        for j in range(len(top10)):
            val = sub[i, j]
            if val > 0:
                ax_b.text(
                    j, i, str(int(val)),
                    ha="center", va="center",
                    fontsize=7.7,
                    fontweight="bold" if (i == j or val >= 4) else "normal",
                    color="white" if sub_pct[i, j] >= 52 else (COLOURS["augmented"] if (i != j and val >= 4) else INK),
                )
    ax_b.set_xticks(range(len(top10)), short_labels, rotation=40, ha="right", fontsize=7.9)
    ax_b.set_yticks(range(len(top10)), [f"{short_labels[i]} ({int(sub_row_tot[i, 0])})" for i in range(len(top10))], fontsize=7.9)
    ax_b.set_xlabel("Predicted class", fontsize=8.8)
    ax_b.set_ylabel("True class (test n)", fontsize=8.8)
    ax_b.set_title("(b) Top-10 highest-error classes (counts)", loc="left", fontsize=9.8, pad=8)
    for spine in ax_b.spines.values():
        spine.set_visible(True)
        spine.set_color("#CBD5E1")

    # Shared colorbar on the far right (aligned to the exact square heatmap height)
    fig.canvas.draw()
    pos_b = ax_b.get_position()
    cax.set_position([pos_b.x1 + 0.016, pos_b.y0, 0.015, pos_b.height])
    cbar = fig.colorbar(im_b, cax=cax)
    cbar.ax.tick_params(labelsize=7.8)
    cbar.set_label("Row recall / error share (%)", fontsize=8.3)

    return fig, hcm, hosts


def plot_prediction_gallery(examples, image_root, all_predictions=None, logits_npz=None,
                            class_names=None, manifest=None):
    """Figure 5: Clean editorial 2x2 qualitative cards with top-2 probabilities + confidence distribution."""
    root = Path(image_root)
    has_diag = all_predictions is not None and manifest is not None
    host_by_cid = {int(r["class_id"]): r["host"] for r in manifest} if manifest else {}

    # Compute top-2 probabilities per example when logits are available
    top2_by_id = {}
    if logits_npz is not None and class_names is not None:
        id_map = {str(img_id): i for i, img_id in enumerate(logits_npz["image_ids"])}
        for row in examples:
            idx = id_map.get(row["image_id"])
            if idx is not None:
                lg = logits_npz["logits"][idx]
                probs = np.exp(lg - lg.max())
                probs = probs / probs.sum()
                order = np.argsort(probs)[::-1][:2]
                top2_by_id[row["image_id"]] = [(class_names[int(k)], float(probs[int(k)])) for k in order]

    if has_diag:
        fig = plt.figure(figsize=(10.9, 4.95))
        outer = GridSpec(1, 2, figure=fig, width_ratios=[1.48, 0.94], wspace=0.25)
        cards_gs = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0], hspace=0.40, wspace=0.14)
    else:
        fig = plt.figure(figsize=(7.6, 5.8))
        cards_gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.14)

    for idx, row in enumerate(examples[:4]):
        card = GridSpecFromSubplotSpec(2, 1, subplot_spec=cards_gs[idx // 2, idx % 2],
                                       height_ratios=[2.45, 1.05], hspace=0.05)
        ax_img = fig.add_subplot(card[0])
        ax_bar = fig.add_subplot(card[1])

        is_correct = str(row["correct"]) == "1"
        if is_correct:
            badge_text, accent, bar_fill, bg_tint = "CORRECT", "#0F766E", "#99F6E4", "#F0FDFA"
        else:
            same_host = (
                host_by_cid.get(int(row["true_class_id"])) == host_by_cid.get(int(row["predicted_class_id"]))
                if host_by_cid else row["true_class_name"].split()[0] == row["predicted_class_name"].split()[0]
            )
            if same_host:
                badge_text, accent, bar_fill, bg_tint = "SAME-HOST", "#B45309", "#FDE68A", "#FFFBEB"
            else:
                badge_text, accent, bar_fill, bg_tint = "CROSS-HOST", "#BE123C", "#FECDD3", "#FFF1F2"

        with Image.open(root / row["path"]) as src:
            img = ImageOps.exif_transpose(src).convert("RGB")
            framed = _letterbox_image(img, 450, 240, bg=(241, 245, 249))
            ax_img.imshow(framed, aspect="auto")
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for sp in ax_img.spines.values():
            sp.set_visible(True)
            sp.set_color(accent)
            sp.set_linewidth(1.3)

        ax_img.set_title(
            f"{badge_text} · {_short_class(row['true_class_name'], 21)}",
            loc="left", fontsize=8.0, fontweight="bold", color=accent, pad=4,
        )

        # Soft pastel probability bars with crisp solid leading edge & 100% legible dark text
        top2 = top2_by_id.get(row["image_id"]) or [(row["predicted_class_name"], float(row["confidence"]))]
        ax_bar.set_facecolor(bg_tint)
        y_pos = np.arange(len(top2))
        fills = [bar_fill, "#E2E8F0"][: len(top2)]
        edges = [accent, "#94A3B8"][: len(top2)]
        for yi, (cname, prob) in enumerate(top2):
            ax_bar.barh([yi], [prob], height=0.66, color=fills[yi], edgecolor=edges[yi], linewidth=0.75)
            prefix = "#1 " if yi == 0 else "#2 "
            ax_bar.text(
                0.025, yi, f"{prefix}{_short_class(cname, 20)}",
                va="center", ha="left", fontsize=7.5,
                fontweight="bold" if yi == 0 else "normal",
                color=INK,
            )
            ax_bar.text(
                0.975, yi, f"{prob:.3f}",
                va="center", ha="right", fontsize=7.5,
                fontweight="bold" if yi == 0 else "normal",
                color=accent if yi == 0 else MUTED,
            )
        ax_bar.set_xlim(0, 1.0)
        ax_bar.set_ylim(-0.5, max(1.5, len(top2) - 0.5))
        ax_bar.invert_yaxis()
        ax_bar.set_xticks([])
        ax_bar.set_yticks([])
        for sp in ax_bar.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")
            sp.set_linewidth(0.75)

    if has_diag:
        ax_d = fig.add_subplot(outer[1])
        correct_c = np.array([float(r["confidence"]) for r in all_predictions if str(r["correct"]) == "1"])
        same_c = np.array([
            float(r["confidence"]) for r in all_predictions
            if str(r["correct"]) == "0" and host_by_cid[int(r["true_class_id"])] == host_by_cid[int(r["predicted_class_id"])]
        ])
        cross_c = np.array([
            float(r["confidence"]) for r in all_predictions
            if str(r["correct"]) == "0" and host_by_cid[int(r["true_class_id"])] != host_by_cid[int(r["predicted_class_id"])]
        ])
        groups = [
            (f"Correct\n(n={len(correct_c)})", correct_c, "#0F766E"),
            (f"Same-host\nerr (n={len(same_c)})", same_c, "#D97706"),
            (f"Cross-host\nerr (n={len(cross_c)})", cross_c, "#BE123C"),
        ]
        positions = np.arange(len(groups))
        rng = np.random.default_rng(42)
        for pos, (label, data, color) in enumerate(groups):
            if len(data) == 0:
                continue
            jitter = rng.uniform(-0.17, 0.17, size=len(data))
            ax_d.scatter(data, np.full_like(data, pos) + jitter, color=color, alpha=0.22, s=11, edgecolor="none", zorder=2)
            q25, med, q75 = np.quantile(data, [0.25, 0.50, 0.75])
            ax_d.plot([q25, q75], [pos, pos], color=color, linewidth=5.5, solid_capstyle="round", alpha=0.88, zorder=3)
            ax_d.scatter([med], [pos], color="white", edgecolor=color, linewidth=1.8, s=55, zorder=4)
            ax_d.text(
                med, pos - 0.28, f"med {med:.2f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=color,
            )

        all_err = np.concatenate([same_c, cross_c])
        if len(all_err) > 0:
            hi_err = int((all_err >= 0.80).sum())
            ax_d.axvline(0.80, color="#BE123C", linestyle="--", linewidth=1.1, alpha=0.85, zorder=5)
            ax_d.text(
                0.77, 2.70,
                f"Overconfident errors (≥0.80):\n{hi_err}/{len(all_err)} ({100 * hi_err / len(all_err):.1f}%)",
                ha="right", va="bottom", fontsize=7.5, fontweight="bold", color="#BE123C",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.85),
            )
        ax_d.set_yticks(positions, [g[0] for g in groups], fontsize=8.3)
        ax_d.invert_yaxis()
        ax_d.set_xlim(0.12, 1.04)
        ax_d.set_ylim(2.85, -0.55)
        ax_d.xaxis.grid(True, alpha=0.8)
        ax_d.set_axisbelow(True)
        ax_d.set_xlabel("Maximum softmax probability", fontsize=8.8)
        ax_d.set_title("(b) Confidence calibration diagnostic", loc="left", fontsize=9.8, pad=10)

        fig.text(0.125, 0.945, "(a) Deterministic test prediction cards (top-2 softmax probabilities)",
                 fontsize=9.8, fontweight="bold", color=INK)

    return fig


def generate_figures(manifest_csv, image_root, result_dir, figure_dir):
    """Create every report/notebook figure and data-derived table from frozen outputs."""
    manifest, protocol, selection, summary = _inputs(manifest_csv, result_dir)
    folder, output = Path(result_dir), Path(figure_dir)
    output.mkdir(parents=True, exist_ok=True)
    classes = summary["class_names"]
    selected = summary["selected_model"]
    counts = _class_counts(manifest, classes)
    plt.rcParams.update(FIGURE_STYLE)
    paths = {}

    # 1. Full 43-class frequencies (notebook) + 9-host frequencies + Figure 1 dataset overview
    fig = plot_class_frequencies(classes, counts)
    paths["class_frequencies"] = _finish(fig, output / "class_frequencies.png", dpi=220)
    _save_table(output / "class_frequencies.csv", [
        {"class_id": i, "class_name": name, "train": int(counts[i, 0]),
         "val": int(counts[i, 1]), "test": int(counts[i, 2])}
        for i, name in enumerate(classes)
    ])

    hosts = sorted({row["host"] for row in manifest})
    cls_per_host = {h: len({r["class_name"] for r in manifest if r["host"] == h}) for h in hosts}
    host_counts = np.array([
        [sum(row["host"] == host and row["partition"] == part for row in manifest) for part in ("train", "val", "test")]
        for host in hosts
    ])
    fig = plot_host_frequencies(hosts, host_counts, cls_per_host)
    paths["host_frequencies"] = _finish(fig, output / "host_frequencies.png")
    _save_table(output / "host_frequencies.csv", [
        {"host": h, "train": int(v[0]), "val": int(v[1]), "test": int(v[2])} for h, v in zip(hosts, host_counts)
    ])

    fig = plot_dataset_overview(manifest, classes, counts, image_root)
    paths["dataset_overview"] = _finish(fig, output / "dataset_overview.png")

    # 2. Figure 2: 3-panel learning curves
    fig = plot_learning_curves(selection["models"], protocol["epochs"])
    paths["learning_curves"] = _finish(fig, output / "learning_curves.png")

    # 3. Full confusion matrix (notebook) + Figure 4 focused confusion analysis
    cm = np.asarray(summary["models"][selected]["confusion_matrix"])
    fig = plot_confusion_matrix(cm, classes, selected, summary["n_test"])
    paths["confusion_matrix"] = _finish(fig, output / "confusion_matrix.png", dpi=200)
    _save_table(output / "confusion_matrix.csv", [
        {"true_class": name, **{other: int(cm[i, j]) for j, other in enumerate(classes)}}
        for i, name in enumerate(classes)
    ])
    pairs = sorted(
        ((int(cm[i, j]), classes[i], classes[j]) for i in range(len(classes)) for j in range(len(classes))
         if i != j and cm[i, j] > 0),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    if pairs:
        _save_table(output / "confusion_pairs.csv", [
            {"true_class": true, "predicted_class": pred, "count": n} for n, true, pred in pairs
        ])

    predictions = _csv(folder / selected / "test_predictions.csv")
    if len(predictions) != summary["n_test"]:
        raise ValueError("Incomplete prediction gallery source")

    fig, hcm, host_order = plot_confusion_focus(cm, classes, predictions, manifest)
    paths["confusion_focus"] = _finish(fig, output / "confusion_focus.png")
    _save_table(output / "host_confusion.csv", [
        {"true_host": h, **{other: int(hcm[i, j]) for j, other in enumerate(host_order)}}
        for i, h in enumerate(host_order)
    ])

    # 4. Figure 3: Support strata & per-host accuracy decomposition
    per_class_by_model = {name: _csv(folder / name / "test_per_class.csv") for name in ORDER[1:]}
    fig, host_stats = plot_support_and_hosts(per_class_by_model, counts[:, 0], predictions, manifest)
    paths["support_and_hosts"] = _finish(fig, output / "support_and_hosts.png")
    _save_table(output / "host_performance.csv", host_stats)

    strata_rows = []
    for short_name, label, mask in _support_strata(counts[:, 0]):
        row = {"stratum": short_name, "label": label, "num_classes": int(mask.sum())}
        for name in ORDER[1:]:
            f1 = np.array([float(r["f1"]) for r in per_class_by_model[name]])
            row[name] = float(f1[mask].mean())
        strata_rows.append(row)
    _save_table(output / "support_strata.csv", strata_rows)

    # 5. Model comparison & controlled differences CSVs
    comparison = []
    for name in ORDER:
        metrics = summary["models"][name]
        training = selection["models"].get(name)
        comparison.append({
            "model": name, "selected": int(name == selected),
            "val_macro_f1": training["validation"]["macro_f1"] if training else "",
            "test_macro_f1": metrics["macro_f1"], "test_accuracy": metrics["accuracy"],
            "test_balanced_accuracy": metrics["balanced_accuracy"],
            "best_epoch": training["best_epoch"] if training else "",
            "training_seconds": training["training_seconds"] if training else 0,
            "cache_seconds": training["cache_seconds"] if training else 0,
        })
    _save_table(output / "model_comparison.csv", comparison)

    differences = []
    for reference, variant in [("frozen", "finetune"), ("finetune", "weighted"), ("finetune", "augmented")]:
        differences.append({
            "reference": reference, "variant": variant,
            "val_macro_f1_difference": selection["models"][variant]["validation"]["macro_f1"]
            - selection["models"][reference]["validation"]["macro_f1"],
            "test_macro_f1_difference": summary["models"][variant]["macro_f1"]
            - summary["models"][reference]["macro_f1"],
        })
    _save_table(output / "controlled_differences.csv", differences)

    # 6. Figure 5: Deterministic prediction gallery + confidence calibration diagnostic
    examples = []
    host_by_id = {row["image_id"]: row["host"] for row in manifest}
    for correct in ("1", "0"):
        candidates = sorted((row for row in predictions if row["correct"] == correct), key=lambda r: r["image_id"])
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
    logits_path = folder / selected / "test_logits.npz"
    logits_npz = np.load(logits_path) if logits_path.is_file() else None
    fig = plot_prediction_gallery(
        examples, image_root,
        all_predictions=predictions, logits_npz=logits_npz, class_names=classes, manifest=manifest,
    )
    paths["prediction_gallery"] = _finish(fig, output / "prediction_gallery.png")

    # 7. Sensitivity audit CSV (perceptual near-duplicates & shared source URLs)
    sensitivity = _compute_sensitivity_audit(manifest, image_root, result_dir, len(classes))
    _save_table(output / "sensitivity_audit.csv", sensitivity["cohorts"])
    (output / "sensitivity_meta.json").write_text(json.dumps(sensitivity, indent=2) + "\n")

    paths["comparison_csv"] = str(output / "model_comparison.csv")
    paths["differences_csv"] = str(output / "controlled_differences.csv")
    paths["sensitivity_csv"] = str(output / "sensitivity_audit.csv")
    (output / "figure_manifest.json").write_text(json.dumps(paths, indent=2) + "\n")
    return paths


def _tex(value):
    """Escape literal values; only reviewed template syntax is executable TeX."""
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(value))


def build_report(manifest_csv, image_root, result_dir, figure_dir, output_pdf,
                 audit_path=None, *, compile_pdf=True):
    """Regenerate measured LaTeX macros/figures and optionally compile the 5-page report."""
    import shutil
    import subprocess
    from pypdf import PdfReader

    manifest, protocol, selection, summary = _inputs(manifest_csv, result_dir)
    paths = generate_figures(manifest_csv, image_root, result_dir, figure_dir)
    audit = _json(audit_path or Path(manifest_csv).parent / "data_audit.json")
    environment = _json(Path(result_dir) / "environment.json")
    training_counts = _json(Path(result_dir) / "training_counts.json")
    sensitivity = _json(Path(figure_dir) / "sensitivity_meta.json")

    selected = summary["selected_model"]
    selected_result = selection["models"][selected]
    classes = summary["class_names"]
    counts = _class_counts(manifest, classes)

    # Unique RGB counts per split
    unique_by_split = {
        p: len({r["pixel_sha256"] for r in manifest if r["partition"] == p}) for p in ("train", "val", "test")
    }
    total_by_split = {p: sum(r["partition"] == p for r in manifest) for p in ("train", "val", "test")}

    # Majority baseline validation score (consistent with notebook)
    maj_id = int(training_counts["majority_class_id"])
    val_labels = [int(r["class_id"]) for r in manifest if r["partition"] == "val"]
    maj_val_f1 = _macro_f1_subset(val_labels, [maj_id] * len(val_labels), len(classes))
    maj_val_acc = sum(y == maj_id for y in val_labels) / len(val_labels)

    # Resolution & aspect-ratio stats
    widths = np.array([int(r["width"]) for r in manifest])
    heights = np.array([int(r["height"]) for r in manifest])
    ar = widths / heights
    extreme_ar_n = int(((ar > 1.5) | (ar < (1.0 / 1.5))).sum())

    # Weights & imbalance stats
    tr_counts_arr = counts[:, 0]
    te_counts_arr = counts[:, 2]
    w_arr = np.array(training_counts["weights"], dtype=float)

    # Stratified F1 & Spearman correlation
    per_cls = {name: _csv(Path(result_dir) / name / "test_per_class.csv") for name in ORDER[1:]}
    strata = _support_strata(tr_counts_arr)
    strata_f1 = {
        name: [100 * float(np.array([float(r["f1"]) for r in per_cls[name]])[mask].mean()) for _, _, mask in strata]
        for name in ORDER[1:]
    }
    rho_ft = _spearman_corr(tr_counts_arr, [float(r["f1"]) for r in per_cls["finetune"]])
    rho_wt = _spearman_corr(tr_counts_arr, [float(r["f1"]) for r in per_cls["weighted"]])
    rho_aug = _spearman_corr(tr_counts_arr, [float(r["f1"]) for r in per_cls["augmented"]])

    # Error & confidence diagnostics on selected model
    preds = _csv(Path(result_dir) / selected / "test_predictions.csv")
    host_by_cid = {int(r["class_id"]): r["host"] for r in manifest}
    correct_preds = [r for r in preds if r["correct"] == "1"]
    error_preds = [r for r in preds if r["correct"] == "0"]
    same_host_err = [r for r in error_preds if host_by_cid[int(r["true_class_id"])] == host_by_cid[int(r["predicted_class_id"])]]
    cross_host_err = [r for r in error_preds if host_by_cid[int(r["true_class_id"])] != host_by_cid[int(r["predicted_class_id"])]]
    host_correct_n = sum(host_by_cid[int(r["true_class_id"])] == host_by_cid[int(r["predicted_class_id"])] for r in preds)
    hi_conf_err = sum(float(r["confidence"]) >= 0.80 for r in error_preds)
    med_conf_ok = float(np.median([float(r["confidence"]) for r in correct_preds]))
    med_conf_err = float(np.median([float(r["confidence"]) for r in error_preds]))

    # Epoch-level dynamics
    hist_ft = selection["models"]["finetune"]["history"]
    hist_wt = selection["models"]["weighted"]["history"]
    hist_ag = selection["models"]["augmented"]["history"]
    hist_fr = selection["models"]["frozen"]["history"]

    output_pdf = Path(output_pdf)
    source = output_pdf.parent / "latex"
    for name in ["main.tex", "references.bib"]:
        if not (source / name).is_file():
            raise FileNotFoundError(f"Missing report source: {source / name}. Restore the bundled LaTeX template.")
    (source / "generated").mkdir(parents=True, exist_ok=True)
    (source / "figures").mkdir(exist_ok=True)
    for key in ["dataset_overview", "learning_curves", "support_and_hosts", "confusion_focus", "prediction_gallery", "host_frequencies"]:
        shutil.copy2(paths[key], source / "figures" / f"{key}.png")

    differences = _csv(Path(figure_dir) / "controlled_differences.csv")
    test_delta = {row["variant"]: 100 * float(row["test_macro_f1_difference"]) for row in differences}
    val_delta = {row["variant"]: 100 * float(row["val_macro_f1_difference"]) for row in differences}
    hardware = environment.get("hardware") or environment["platform"]
    if environment["device"].startswith("cuda"):
        hardware = f"{environment['gpu']} (CUDA {environment['cuda']})"

    pct = lambda value: f"{100 * value:.2f}"
    values = {
        "ClassCount": len(classes),
        "FullDatasetCount": f"{audit['full_dataset_metadata_count']:,}",
        "RawSubsetCount": f"{audit['raw_subset_count']:,}",
        "RetainedCount": f"{len(manifest):,}",
        "RawTrainCount": f"{audit['raw_partition_counts']['train']:,}",
        "RawValCount": f"{audit['raw_partition_counts']['val']:,}",
        "RawTestCount": f"{audit['raw_partition_counts']['test']:,}",
        "TrainCount": f"{total_by_split['train']:,}",
        "ValCount": total_by_split["val"],
        "TestCount": summary["n_test"],
        "UnreadableCount": audit["unreadable_count"],
        "ExcludedCount": audit["excluded_count"],
        "ConflictExcludedCount": audit["exclusion_reason_counts"].get("conflicting_duplicate_labels", 0),
        "CrossExcludedCount": audit["exclusion_reason_counts"].get("cross_partition_duplicate", 0),
        "CrossDuplicateGroups": audit["cross_partition_duplicate_group_count"],
        "ConflictDuplicateGroups": audit["conflicting_label_group_count"],
        "UniqueTrainCount": f"{unique_by_split['train']:,}",
        "RepeatedTrainCount": total_by_split["train"] - unique_by_split["train"],
        "UniqueValCount": unique_by_split["val"],
        "RepeatedValCount": total_by_split["val"] - unique_by_split["val"],
        "UniqueTestCount": unique_by_split["test"],
        "RepeatedTestCount": total_by_split["test"] - unique_by_split["test"],
        "MinWidth": int(widths.min()), "MaxWidth": f"{int(widths.max()):,}",
        "MinHeight": int(heights.min()), "MaxHeight": f"{int(heights.max()):,}",
        "MedWidth": int(np.median(widths)), "MedHeight": int(np.median(heights)),
        "ExtremeARCount": f"{extreme_ar_n:,}", "ExtremeARPct": f"{100 * extreme_ar_n / len(manifest):.1f}",
        "MaxAR": f"{float(ar.max()):.1f}",
        "MajorityClass": classes[maj_id],
        "MaxTrainCount": int(tr_counts_arr.max()), "MinTrainCount": int(tr_counts_arr.min()),
        "MinTrainClass": classes[int(tr_counts_arr.argmin())],
        "TrainImbalanceRatio": f"{tr_counts_arr.max() / tr_counts_arr.min():.1f}",
        "MaxTestCount": int(te_counts_arr.max()), "MinTestCount": int(te_counts_arr.min()),
        "TestImbalanceRatio": f"{te_counts_arr.max() / te_counts_arr.min():.1f}",
        "MinWeight": f"{w_arr.min():.3f}", "MaxWeight": f"{w_arr.max():.3f}",
        "WeightRatio": f"{w_arr.max() / w_arr.min():.2f}",
        "MajorityValFOne": pct(maj_val_f1), "MajorityValAcc": pct(maj_val_acc),
        "Seed": protocol["seed"], "Epochs": protocol["epochs"], "BatchSize": protocol["batch_size"],
        "ImageSize": protocol["image_size"], "Optimizer": protocol["optimizer"],
        "HeadLR": f"{protocol['head_lr']:g}", "StageLR": f"{protocol['stage4_lr']:g}",
        "WeightDecay": f"{protocol['weight_decay']:g}",
        "FrozenParams": f"{selection['models']['frozen']['trainable_parameters']:,}",
        "FrozenParamPct": f"{100 * selection['models']['frozen']['trainable_parameters'] / selection['models']['frozen']['total_parameters']:.2f}",
        "FineTuneParams": f"{selection['models']['finetune']['trainable_parameters']:,}",
        "FineTuneParamPct": f"{100 * selection['models']['finetune']['trainable_parameters'] / selection['models']['finetune']['total_parameters']:.2f}",
        "TotalParams": f"{selection['models']['finetune']['total_parameters']:,}",
        "SelectedModel": NAMES[selected], "SelectedEpoch": selected_result["best_epoch"],
        "SelectedValFOne": pct(selected_result["validation"]["macro_f1"]),
        "SelectedTestFOne": pct(summary["models"][selected]["macro_f1"]),
        "SelectedTestAcc": pct(summary["models"][selected]["accuracy"]),
        "SelectedTestBalAcc": pct(summary["models"][selected]["balanced_accuracy"]),
        "FineTuneValDelta": f"{val_delta['finetune']:+.2f}",
        "FineTuneTestDelta": f"{test_delta['finetune']:+.2f}",
        "WeightedValDelta": f"{val_delta['weighted']:+.2f}",
        "WeightedTestDelta": f"{test_delta['weighted']:+.2f}",
        "AugmentedValDelta": f"{val_delta['augmented']:+.2f}",
        "AugmentedTestDelta": f"{test_delta['augmented']:+.2f}",
        "RareAugDelta": f"{strata_f1['augmented'][0] - strata_f1['finetune'][0]:+.2f}",
        "RareWeightDelta": f"{strata_f1['weighted'][0] - strata_f1['finetune'][0]:+.2f}",
        "MidAugDelta": f"{strata_f1['augmented'][1] - strata_f1['finetune'][1]:+.2f}",
        "CommonAugDelta": f"{strata_f1['augmented'][2] - strata_f1['finetune'][2]:+.2f}",
        "SpearmanFT": f"{rho_ft:.3f}", "SpearmanWT": f"{rho_wt:.3f}", "SpearmanAug": f"{rho_aug:.3f}",
        "EpOneWeightDelta": f"{100 * (hist_wt[0]['val_macro_f1'] - hist_ft[0]['val_macro_f1']):+.2f}",
        "EpTwoWeightDelta": f"{100 * (hist_wt[1]['val_macro_f1'] - hist_ft[1]['val_macro_f1']):+.2f}",
        "FrozenEpEightTrainAcc": pct(hist_fr[-1]["train_accuracy"]),
        "FineTuneEpFiveTrainAcc": pct(hist_ft[4]["train_accuracy"]),
        "FineTuneEpEightTrainAcc": pct(hist_ft[-1]["train_accuracy"]),
        "WeightedEpEightTrainAcc": pct(hist_wt[-1]["train_accuracy"]),
        "AugEpFourTrainAcc": pct(hist_ag[3]["train_accuracy"]),
        "FineTuneEpFourTrainAcc": pct(hist_ft[3]["train_accuracy"]),
        "AugMinValLoss": f"{min(h['val_loss'] for h in hist_ag):.3f}",
        "TotalErrors": len(error_preds),
        "HostCorrectCount": host_correct_n,
        "HostAcc": f"{100 * host_correct_n / len(preds):.2f}",
        "SameHostErrors": len(same_host_err),
        "SameHostErrorPct": f"{100 * len(same_host_err) / len(error_preds):.1f}",
        "CrossHostErrors": len(cross_host_err),
        "CrossHostErrorPct": f"{100 * len(cross_host_err) / len(error_preds):.1f}",
        "HighConfErrors": hi_conf_err,
        "HighConfErrorPct": f"{100 * hi_conf_err / len(error_preds):.1f}",
        "CorrectMedianConf": f"{med_conf_ok:.3f}",
        "ErrorMedianConf": f"{med_conf_err:.3f}",
        "NearDupTrainTestPairs": sensitivity["train_test_pairs"],
        "NearDupTrainTestUnique": sensitivity["unique_test_match_train"],
        "NearDupAnyTestUnique": sensitivity["unique_test_match_any"],
        "NearDupConflictTest": sensitivity["unique_test_conflict_train"],
        "UrlOverlapTestUnique": sensitivity["unique_test_url_overlap"],
        "AugNoNearDupFOne": pct(sensitivity["cohorts"][1]["augmented"]),
        "AugNoUrlFOne": pct(sensitivity["cohorts"][2]["augmented"]),
        "Hardware": hardware,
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

    # Table 3: Main model results (including Majority validation macro-F1 + best epoch)
    table_macro("ResultsTableRows", [
        [
            NAMES[name] + (" *" if name == selected else ""),
            str(selection["models"][name]["best_epoch"]) if name in selection["models"] else "--",
            pct(selection["models"][name]["validation"]["macro_f1"]) if name in selection["models"] else pct(maj_val_f1),
            pct(summary["models"][name]["macro_f1"]),
            pct(summary["models"][name]["accuracy"]),
            pct(summary["models"][name]["balanced_accuracy"]),
        ]
        for name in ORDER
    ])

    # Table 4: Controlled single-factor deltas (Val, Test, and Support-Quartile breakdown)
    diff_rows = []
    for row in differences:
        ref, var = row["reference"], row["variant"]
        diff_rows.append([
            f"{SHORT_NAMES[var]} vs. {SHORT_NAMES[ref]}",
            f"{100 * float(row['val_macro_f1_difference']):+.2f}",
            f"{100 * float(row['test_macro_f1_difference']):+.2f}",
            f"{strata_f1[var][0] - strata_f1[ref][0]:+.2f}",
            f"{strata_f1[var][1] - strata_f1[ref][1]:+.2f}",
            f"{strata_f1[var][2] - strata_f1[ref][2]:+.2f}",
        ])
    table_macro("DifferenceTableRows", diff_rows)

    # Table 5: Lowest-F1 classes with denominators & dominant error target
    cm = np.asarray(summary["models"][selected]["confusion_matrix"])
    aug_pc = sorted(per_cls[selected], key=lambda r: float(r["f1"]))[:6]
    diag_rows = []
    for row in aug_pc:
        cid = int(row["class_id"])
        off = cm[cid].copy()
        off[cid] = 0
        top_j = int(off.argmax())
        top_cnt = int(off[top_j])
        sup = int(row["support"])
        tp = int(cm[cid, cid])
        diag_rows.append([
            _short_class(row["class_name"], 24),
            f"{tp}/{sup}",
            f"{100 * float(row['f1']):.1f}",
            f"{_short_class(classes[top_j], 21)} ({top_cnt})",
        ])
    table_macro("WorstClassTableRows", diag_rows)

    # Table 6: Sensitivity audit across all 5 methods
    sens_rows = []
    for cohort in sensitivity["cohorts"]:
        sens_rows.append([
            cohort["cohort"],
            str(cohort["n_test"]),
            pct(cohort["frozen"]),
            pct(cohort["finetune"]),
            pct(cohort["weighted"]),
            pct(cohort["augmented"]),
        ])
    table_macro("SensitivityTableRows", sens_rows)

    (source / "generated/results.tex").write_text("\n".join(lines) + "\n")
    (source / "generated/provenance.json").write_text(json.dumps({
        "manifest_sha256": summary["manifest_sha256"],
        "selected_model": selected,
        "result_sources": {
            name: hashlib.sha256((Path(result_dir) / name).read_bytes()).hexdigest()
            for name in ["protocol.json", "selection.json", "test_summary.json", "environment.json"]
        },
    }, indent=2) + "\n")

    if not compile_pdf:
        return source / "main.tex"
    pdflatex, bibtex = shutil.which("pdflatex"), shutil.which("bibtex")
    if not pdflatex or not bibtex:
        raise RuntimeError(
            "LaTeX sources are ready in reports/latex. Install pdfLaTeX and BibTeX, "
            "or use compile_pdf=False and compile main.tex in Overleaf."
        )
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
            raise RuntimeError(
                f"LaTeX compilation failed; inspect {build / 'compile-output.log'}\n"
                + (result.stdout + result.stderr)[-2500:]
            )
    pages = len(PdfReader(build / "main.pdf").pages)
    if pages > 5:
        raise RuntimeError(f"LaTeX report has {pages} pages; the coursework limit is five.")
    shutil.copy2(build / "main.pdf", output_pdf)
    return output_pdf
